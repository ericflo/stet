package main

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"math"
	"math/big"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// --- automated ephemeral Season 3 examiner (1x RTX 5090 vLLM) ----------------------------------
//
// Season 3 synthesizes its 640 fresh reasoning items once at each round draw using pinned
// thinkingmachines/Inkling-2-Mini via vLLM. Running a 1x RTX 5090 continuously would cost ~$450/mo,
// whereas each round needs it only from draw until POST /api/v1/admin/rounds/{id}/exam (~14-18 min
// cold start + synthesis, ~$0.15-$0.20/round).
//
// When stet-cloud runs with --examiner-addr (e.g. 127.0.0.1:8000), it automatically:
//   1. Watches GET /api/v1/admin/work for any open round with ExamAt == 0.
//   2. Rents one verified 1x RTX 5090 on Vast.ai (within --max, --max-hourly, --daily-budget, and
//      --examiner-max-price) running the pinned immutable vLLM Docker digest and pinned
//      Inkling-2-Mini revision with a fresh per-instance 256-bit --api-key, a fresh per-instance
//      ECDSA P-256 TLS certificate, a persistent deployment owner label, and a container-side
//      self-destruct TTL watchdog that survives controller exit.
//   3. Probes https://<ip>:<port>/v1/models over a peer-verified pinned-certificate TLS connection,
//      then enables a local loopback reverse proxy on --examiner-addr that forwards over that same
//      pinned TLS transport injecting Authorization: Bearer <api_key>.
//   4. Destroys its owned Vast.ai instance immediately once every open round has ExamAt > 0 or
//      once hard --examiner-timeout expires (enforced even during Stet server outages, and backed
//      by the container-side self-destruct timer), logging spend to spent.jsonl.

const (
	defaultExaminerImage    = "vllm/vllm-openai@sha256:d24e5fc73f0b859bd76c9d2f6f6fa4da3001afd7637f2610876420f3027ea6c7"
	defaultExaminerModel    = "thinkingmachines/Inkling-2-Mini"
	defaultExaminerRevision = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
	examinerLabelPrefix     = "stet-examiner"
	examinerServerName      = "stet-examiner.internal"
	examinerDiskGB          = 80
	examinerDownloadGB      = 18.0 // pinned Inkling-2-Mini model weight pull billed on metered-ingress hosts
	examinerStopGrace       = 3 * time.Minute
)

// errRentRejected marks a provider response that definitively refused to create an instance
// (HTTP 4xx or 2xx with explicit success=false), as opposed to ambiguous timeouts / 5xx or
// incomplete 2xx responses where Vast may still have created the contract and a stale listing
// may briefly omit it.
var errRentRejected = errors.New("examiner rental rejected by provider")

// errRentNotSent marks a transport failure proven to have occurred before any connection was
// established or request bytes were sent (such as dial ECONNREFUSED or non-timeout DNS failure).
var errRentNotSent = errors.New("examiner rental request was not sent")

// ExaminerConfig configures the automated ephemeral vLLM examiner GPU and local auth proxy.
type ExaminerConfig struct {
	Addr     string        // local loopback listen address, e.g. 127.0.0.1:8000 (empty disables)
	Timeout  time.Duration // hard wall-clock TTL for an examiner GPU (default 45m)
	MaxPrice float64       // max $/h for the 1x RTX 5090 examiner (default $1.50/h)
	Image    string        // pinned immutable vLLM Docker image digest
	Model    string        // pinned Hugging Face model ID
	Revision string        // pinned Hugging Face commit SHA
}

// ExaminerBudget passes the fleet's live machine, hourly, and daily budget limits into Reconcile
// so an examiner rental never exceeds --max, --max-hourly, or --daily-budget. Zero MaxWorkers or
// MaxHourly is honored as an explicit zero ceiling (no examiner rental permitted); AccountingErr
// defers new rentals while still allowing teardown and timeout cleanup.
// ExaminerAdmissionSnapshot is a live fleet admission snapshot returned by RefreshAdmission
// right before renting an ephemeral examiner GPU so slow offer searches re-check slots, hourly
// spend, concurrent examiners, and daily spend together.
type ExaminerAdmissionSnapshot struct {
	LiveWorkers    int
	HourlyWorkers  float64
	ExaminerLive   int
	ExaminerHourly float64
	SpentToday     float64
}

type ExaminerBudget struct {
	LiveWorkers       int
	MaxWorkers        int
	HourlyNow         float64 // live worker $/h (excluding any already-active examiner)
	MaxHourly         float64
	SpentToday        float64
	DailyBudget       float64
	AccountingErr     error
	CurrentSpentToday func() (float64, error)                   // optional fresh today-spend reader recomputed after cleanup, before rent
	RefreshAdmission  func() (ExaminerAdmissionSnapshot, error) // optional unified pre-rent refresh (workers + examiners + daily spend)
}

// ExaminerOffer is one eligible 1x RTX 5090 offer on Vast.ai.
type ExaminerOffer struct {
	ID              string
	Card            string
	Price           float64
	DiskCost        float64
	TransferDollars float64 // one-time cold-start download charge for the 18 GB model pull on metered-ingress hosts
	CUDA            float64
	Region          string
	InetDown        float64
}

// effectiveHourly returns the conservative first-hour outlay for an ephemeral examiner offer
// (hourly rental + disk rate plus any one-time cold-start model download charge).
func (o ExaminerOffer) effectiveHourly() float64 {
	eff := o.Price
	if nonNegFinite(o.TransferDollars) && o.TransferDollars > 0 {
		eff += o.TransferDollars
	}
	return eff
}

// ExaminerLaunch is what RentExaminer passes to Vast.ai.
type ExaminerLaunch struct {
	Label      string
	Image      string
	Model      string
	Revision   string
	APIKey     string
	CertPEM    []byte
	KeyPEM     []byte
	TTLSeconds int
	ExpireAt   int64 // absolute UTC Unix deadline for container-side self-destruct watchdog
	HFToken    string
	DiskGB     int
}

// examinerStateUsable reports whether an examiner instance's provider state can serve or
// progress toward serving exams; "stopped", "unknown", and any other non-usable status must
// be destroyed and retried rather than retained.
func examinerStateUsable(state string) bool {
	return state == "running" || state == "starting"
}

// ExaminerInstance is one live or stopped examiner instance returned by Vast.ai.
type ExaminerInstance struct {
	ID                    string
	Label                 string
	State                 string // starting | running | stopped | unknown
	Status                string
	Stopped               bool `json:"stopped,omitempty"`
	Offline               bool `json:"offline,omitempty"`
	Unconfirmed           bool `json:"unconfirmed,omitempty"`
	PublicIP              string
	HostPort              string
	Price                 float64
	BasePrice             float64                      `json:"base_price,omitempty"`
	DiskCost              float64                      `json:"disk_cost,omitempty"`
	DiskCostUnknown       bool                         `json:"disk_cost_unknown,omitempty"`
	TransferDollars       float64                      `json:"transfer_dollars,omitempty"`
	TransferEstimated     bool                         `json:"transfer_estimated,omitempty"`
	ObservedTransferCost  float64                      `json:"observed_transfer_cost,omitempty"`
	TransferObserved      bool                         `json:"transfer_observed,omitempty"`
	ObservedTransferDown  float64                      `json:"observed_transfer_down,omitempty"`
	TransferDownObserved  bool                         `json:"transfer_down_observed,omitempty"`
	TransferDownUnpriced  bool                         `json:"transfer_down_unpriced,omitempty"`
	ObservedTransferUp    float64                      `json:"observed_transfer_up,omitempty"`
	TransferUpObserved    bool                         `json:"transfer_up_observed,omitempty"`
	TransferUpUnpriced    bool                         `json:"transfer_up_unpriced,omitempty"`
	ObservedTransferTotal float64                      `json:"observed_transfer_total,omitempty"`
	TransferTotalObserved bool                         `json:"transfer_total_observed,omitempty"`
	TransferTotalUnpriced bool                         `json:"transfer_total_unpriced,omitempty"`
	TransferCharges       []transferCharge             `json:"transfer_charges,omitempty"`
	DatedTransfer         map[string]dayTransferCharge `json:"dated_transfer,omitempty"`
	PartialRate           bool                         `json:"partial_rate,omitempty"`
	RateConflict          bool                         `json:"rate_conflict,omitempty"`
	Created               time.Time
	ObservedLiveAt        time.Time        `json:"observed_live_at,omitempty"`
	StoppedAt             time.Time        `json:"stopped_at,omitzero"`
	StoppedSeen           time.Time        `json:"stopped_seen,omitzero"`
	ResumeAt              time.Time        `json:"resume_at,omitzero"`
	Segments              []billingSegment `json:"segments,omitempty"`
}

func (i ExaminerInstance) transferReading() transferReading {
	tr := transferReading{
		Effective:     max(0, i.ObservedTransferCost),
		Observed:      i.TransferObserved,
		Down:          max(0, i.ObservedTransferDown),
		DownObserved:  i.TransferDownObserved,
		DownUnpriced:  i.TransferDownUnpriced,
		Up:            max(0, i.ObservedTransferUp),
		UpObserved:    i.TransferUpObserved,
		UpUnpriced:    i.TransferUpUnpriced,
		Total:         max(0, i.ObservedTransferTotal),
		TotalObserved: i.TransferTotalObserved,
		TotalUnpriced: i.TransferTotalUnpriced,
	}
	if tr.DownObserved || tr.UpObserved || tr.TotalObserved {
		tr.Observed = true
		dir := 0.0
		if tr.DownObserved {
			dir += tr.Down
		}
		if tr.UpObserved {
			dir += tr.Up
		}
		if dir > tr.Effective {
			tr.Effective = dir
		}
		if tr.TotalObserved && tr.Total > tr.Effective {
			tr.Effective = tr.Total
		}
	}
	return tr
}

func (i ExaminerInstance) transferState() transferState {
	return transferState{
		Observed:      i.ObservedTransferCost,
		HasObserved:   i.TransferObserved,
		Down:          i.ObservedTransferDown,
		DownObserved:  i.TransferDownObserved,
		DownUnpriced:  i.TransferDownUnpriced,
		Up:            i.ObservedTransferUp,
		UpObserved:    i.TransferUpObserved,
		UpUnpriced:    i.TransferUpUnpriced,
		Total:         i.ObservedTransferTotal,
		TotalObserved: i.TransferTotalObserved,
		TotalUnpriced: i.TransferTotalUnpriced,
		Charges:       cloneTransferCharges(i.TransferCharges),
		Dated:         cloneDatedTransfer(i.DatedTransfer),
	}
}

func (i *ExaminerInstance) setTransferState(ts transferState) {
	i.ObservedTransferCost = ts.Observed
	i.TransferObserved = ts.HasObserved
	i.ObservedTransferDown = ts.Down
	i.TransferDownObserved = ts.DownObserved
	i.TransferDownUnpriced = ts.DownUnpriced
	i.ObservedTransferUp = ts.Up
	i.TransferUpObserved = ts.UpObserved
	i.TransferUpUnpriced = ts.UpUnpriced
	i.ObservedTransferTotal = ts.Total
	i.TransferTotalObserved = ts.TotalObserved
	i.TransferTotalUnpriced = ts.TotalUnpriced
	i.TransferCharges = cloneTransferCharges(ts.Charges)
	i.DatedTransfer = cloneDatedTransfer(ts.Dated)
}

func cloneExaminerInstance(i ExaminerInstance) ExaminerInstance {
	i.TransferCharges = cloneTransferCharges(i.TransferCharges)
	i.DatedTransfer = cloneDatedTransfer(i.DatedTransfer)
	i.Segments = cloneBillingSegments(i.Segments)
	return i
}

func cloneExaminerInstances(src []ExaminerInstance) []ExaminerInstance {
	if len(src) == 0 {
		return nil
	}
	dst := make([]ExaminerInstance, len(src))
	for idx := range src {
		dst[idx] = cloneExaminerInstance(src[idx])
	}
	return dst
}

func clonePendingSpends(src []podRecord) []podRecord {
	if len(src) == 0 {
		return nil
	}
	dst := make([]podRecord, len(src))
	for idx := range src {
		cp := src[idx]
		cp.TransferCharges = cloneTransferCharges(cp.TransferCharges)
		cp.DatedTransfer = cloneDatedTransfer(cp.DatedTransfer)
		cp.Segments = cloneBillingSegments(cp.Segments)
		dst[idx] = cp
	}
	return dst
}

// ExaminerProvider abstracts Vast.ai examiner provisioning so tests can mock it cleanly.
type ExaminerProvider interface {
	ExaminerOffers(ctx context.Context, maxPrice float64) ([]ExaminerOffer, error)
	RentExaminer(ctx context.Context, offerID string, l ExaminerLaunch) (string, error)
	ListExaminers(ctx context.Context) ([]ExaminerInstance, error)
	EndExaminer(ctx context.Context, id string) error
}

// examinerOfferSearcher is an optional ExaminerProvider extension that accepts an upper bound on
// one-time cold-start transfer charges (maxTransfer < 0 means unlimited) so multi-tier searches
// fall through to slower affordable/free-ingress tiers when faster tiers exceed remaining daily budget.
type examinerOfferSearcher interface {
	ExaminerOffersWithTransferCap(ctx context.Context, maxPrice, maxTransfer float64) ([]ExaminerOffer, error)
}

type examinerTieredOfferSearcher interface {
	ExaminerOffersByTier(ctx context.Context, maxPrice, maxTransfer float64, startTier int, excludeIDs map[string]bool) ([]ExaminerOffer, int, error)
}

// examinerState is persisted to <home>/examiner.json (0600) so restarts never lose the random
// API key, pinned peer certificate, pre-rental reservation, unrecorded terminal spend charges,
// or leak an orphaned 5090 on Vast.ai.
type examinerState struct {
	InstanceID            string                       `json:"instance_id,omitempty"`
	PendingRent           bool                         `json:"pending_rent,omitempty"`
	ReservedLabel         string                       `json:"reserved_label,omitempty"`
	RoundID               string                       `json:"round_id,omitempty"`
	APIKey                string                       `json:"api_key,omitempty"`
	CertPEM               string                       `json:"cert_pem,omitempty"`
	Upstream              string                       `json:"upstream,omitempty"`
	Price                 float64                      `json:"price,omitempty"`
	DiskCost              float64                      `json:"disk_cost,omitempty"`
	DiskCostUnknown       bool                         `json:"disk_cost_unknown,omitempty"`
	TransferDollars       float64                      `json:"transfer_dollars,omitempty"`
	TransferEstimated     bool                         `json:"transfer_estimated,omitempty"`
	ObservedTransferCost  float64                      `json:"observed_transfer_cost,omitempty"`
	TransferObserved      bool                         `json:"transfer_observed,omitempty"`
	ObservedTransferDown  float64                      `json:"observed_transfer_down,omitempty"`
	TransferDownObserved  bool                         `json:"transfer_down_observed,omitempty"`
	TransferDownUnpriced  bool                         `json:"transfer_down_unpriced,omitempty"`
	ObservedTransferUp    float64                      `json:"observed_transfer_up,omitempty"`
	TransferUpObserved    bool                         `json:"transfer_up_observed,omitempty"`
	TransferUpUnpriced    bool                         `json:"transfer_up_unpriced,omitempty"`
	ObservedTransferTotal float64                      `json:"observed_transfer_total,omitempty"`
	TransferTotalObserved bool                         `json:"transfer_total_observed,omitempty"`
	TransferTotalUnpriced bool                         `json:"transfer_total_unpriced,omitempty"`
	TransferCharges       []transferCharge             `json:"transfer_charges,omitempty"`
	DatedTransfer         map[string]dayTransferCharge `json:"dated_transfer,omitempty"`
	Created               time.Time                    `json:"created,omitempty"`
	ObservedLiveAt        time.Time                    `json:"observed_live_at,omitempty"`
	Stopped               bool                         `json:"stopped,omitempty"`
	Offline               bool                         `json:"offline,omitempty"`
	Unconfirmed           bool                         `json:"unconfirmed,omitempty"`
	StoppedAt             time.Time                    `json:"stopped_at,omitzero"`
	StoppedSeen           time.Time                    `json:"stopped_seen,omitzero"`
	ResumeAt              time.Time                    `json:"resume_at,omitzero"`
	Segments              []billingSegment             `json:"segments,omitempty"`
	PendingSpends         []podRecord                  `json:"pending_spends,omitempty"`
	Unresolved            []ExaminerInstance           `json:"unresolved,omitempty"`
	BillingSupported      bool                         `json:"billing_supported,omitempty"`
}

func examinerBillingSupportedPath(home string) string {
	return filepath.Join(home, "examiner-billing-supported")
}

func hasExaminerBillingSupported(home string) bool {
	if home == "" {
		return false
	}
	_, err := os.Stat(examinerBillingSupportedPath(home))
	return err == nil
}

func markExaminerBillingSupported(home string) {
	if home == "" {
		return
	}
	_ = writeAtomic0600(home, "examiner-billing-supported.tmp-*", examinerBillingSupportedPath(home), []byte("1\n"))
}

// fleetLedgerHasVastBillingSupport reports whether fleet.json in home already records durable
// proof that Vast.ai's dated billing endpoint previously answered HTTP 200.
func fleetLedgerHasVastBillingSupport(home string) bool {
	if home == "" {
		return false
	}
	raw, err := os.ReadFile(filepath.Join(home, "fleet.json"))
	if err != nil {
		return false
	}
	var l ledger
	if err := json.Unmarshal(raw, &l); err != nil {
		return false
	}
	if l.BillingSupported["vast"] {
		return true
	}
	for ck, days := range l.DatedCharges {
		if strings.HasPrefix(ck, "vast:") && len(days) > 0 {
			return true
		}
	}
	for _, p := range l.Pods {
		if p != nil && p.market() == "vast" && len(p.DatedTransfer) > 0 {
			return true
		}
	}
	for _, p := range l.PendingSpends {
		if p != nil && p.market() == "vast" && len(p.DatedTransfer) > 0 {
			return true
		}
	}
	for ck, rts := range l.RetiredTransfers {
		if strings.HasPrefix(ck, "vast:") && rts != nil && len(rts.Dated) > 0 {
			return true
		}
	}
	for _, ex := range l.Examiners {
		if ex != nil && len(ex.DatedTransfer) > 0 {
			return true
		}
	}
	return false
}

// spentHasVastDatedTransfer reports whether spent.jsonl in home contains any Vast record with
// persisted provider-dated bandwidth charges, proving historical billing endpoint support.
func spentHasVastDatedTransfer(home string) bool {
	if home == "" {
		return false
	}
	sum, err := readSpentFile(filepath.Join(home, "spent.jsonl"))
	if err != nil || sum == nil {
		return false
	}
	for _, r := range sum.records {
		if r.market() == "vast" && len(r.DatedTransfer) > 0 {
			return true
		}
	}
	return false
}

// readFleetExaminers reads persisted owned examiner observations from fleet.json (best-effort)
// so Examiner.Reconcile and EnforceTimeout preserve offline/stopped interval starts and frozen
// terminal timestamps observed earlier by worker/status CLIs.
func readFleetExaminers(home string) map[string]*ExaminerInstance {
	if home == "" {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join(home, "fleet.json"))
	if err != nil {
		return nil
	}
	var l ledger
	if err := json.Unmarshal(raw, &l); err != nil || len(l.Examiners) == 0 {
		return nil
	}
	return l.Examiners
}

// readFleetExaminerLabel looks up a previously observed Vast instance ID for a reserved
// examiner label recorded in fleet.json (best-effort), so examiner snapshots and PendingRent
// reconciliation recognize contracts already discovered or retired by worker/status CLIs.
func readFleetExaminerLabel(home, label string) string {
	if home == "" || label == "" {
		return ""
	}
	raw, err := os.ReadFile(filepath.Join(home, "fleet.json"))
	if err != nil {
		return ""
	}
	var l ledger
	if err := json.Unmarshal(raw, &l); err != nil || len(l.ExaminerLabels) == 0 {
		return ""
	}
	return l.ExaminerLabels[label]
}

// mergeFleetExaminersIntoUnresolved folds persisted fleet.json examiner observations (such as
// offline/stopped interval starts or frozen terminal timestamps) into saved.Unresolved entries.
func mergeFleetExaminersIntoUnresolved(unresolved []ExaminerInstance, fleetEx map[string]*ExaminerInstance) []ExaminerInstance {
	if len(unresolved) == 0 || len(fleetEx) == 0 {
		return unresolved
	}
	out := make([]ExaminerInstance, len(unresolved))
	for i, u := range unresolved {
		if fex := fleetEx[u.ID]; fex != nil {
			u = mergeExaminerInstance(u, *fex)
		}
		out[i] = u
	}
	return out
}

// mergeFleetExaminerIntoSaved folds a persisted fleet.json observation for saved.InstanceID into
// saved (preserving earlier creation time, higher rates/transfer charges, and newer offline or
// stopped billing history). When fleet.json recorded a confirmed terminal observation at a frozen
// timestamp <= now, it returns the terminal ExaminerInstance and terminal=true so Examiner
// reconciliation can retire the contract at its exact terminal timestamp without inflating to now.
func mergeFleetExaminerIntoSaved(saved *examinerState, fex *ExaminerInstance, now time.Time) (termInst ExaminerInstance, terminal bool) {
	if saved == nil || saved.InstanceID == "" || fex == nil || fex.ID != saved.InstanceID {
		return ExaminerInstance{}, false
	}
	if !fex.Created.IsZero() && (saved.Created.IsZero() || fex.Created.Before(saved.Created)) {
		saved.Created = fex.Created
	}
	saved.Price, saved.DiskCost = examinerObservedRate(saved.Price, saved.DiskCost, *fex)
	fexTerm := (fex.State == "ended" || fex.State == "gone") && !fex.ObservedLiveAt.IsZero() && !fex.ObservedLiveAt.After(now)
	startForMerge := saved.Created
	if startForMerge.IsZero() {
		startForMerge = now
	}
	mergeAt := now
	if fexTerm {
		mergeAt = fex.ObservedLiveAt
	}
	est, estFlag, ts, _ := mergeExaminerTransfer(
		saved.TransferDollars, saved.TransferEstimated, saved.transferState(),
		fex.TransferDollars, fex.TransferEstimated, fex.transferState(),
		fex.State, startForMerge, mergeAt,
	)
	saved.TransferDollars = est
	saved.TransferEstimated = estFlag
	saved.setTransferState(ts)
	if fex.hasBillingHistory() && (!saved.hasBillingHistory() || !saved.latestBillingTime().After(fex.latestBillingTime())) {
		saved.Stopped = fex.Stopped
		saved.Offline = fex.Offline
		saved.Unconfirmed = fex.Unconfirmed
		saved.StoppedAt = fex.StoppedAt
		saved.StoppedSeen = fex.StoppedSeen
		saved.ResumeAt = fex.ResumeAt
		saved.Segments = cloneBillingSegments(fex.Segments)
		saved.ObservedLiveAt = fex.ObservedLiveAt
		if validRate(saved.DiskCost) || saved.Offline {
			saved.DiskCostUnknown = false
		} else {
			saved.DiskCostUnknown = fex.DiskCostUnknown
		}
	} else {
		if validRate(saved.DiskCost) || saved.Offline {
			saved.DiskCostUnknown = false
		} else if !saved.hasBillingHistory() && fex.DiskCostUnknown {
			saved.DiskCostUnknown = true
		}
		if !fexTerm && fex.ObservedLiveAt.After(saved.ObservedLiveAt) {
			saved.ObservedLiveAt = fex.ObservedLiveAt
		}
		if fex.Unconfirmed && !saved.latestBillingTime().After(fex.latestBillingTime()) {
			saved.Unconfirmed = true
		}
	}
	if !fexTerm {
		return ExaminerInstance{}, false
	}
	label := fex.Label
	if label == "" {
		label = saved.ReservedLabel
	}
	termInst = ExaminerInstance{
		ID:                saved.InstanceID,
		Label:             label,
		State:             "ended",
		Stopped:           saved.Stopped,
		Offline:           saved.Offline,
		Unconfirmed:       fex.Unconfirmed,
		Price:             saved.Price,
		DiskCost:          saved.DiskCost,
		DiskCostUnknown:   saved.DiskCostUnknown,
		TransferDollars:   saved.TransferDollars,
		TransferEstimated: saved.TransferEstimated || saved.TransferDollars > 0,
		Created:           saved.Created,
		ObservedLiveAt:    fex.ObservedLiveAt,
		StoppedAt:         saved.StoppedAt,
		StoppedSeen:       saved.StoppedSeen,
		ResumeAt:          saved.ResumeAt,
		Segments:          cloneBillingSegments(saved.Segments),
	}
	termInst.setTransferState(saved.transferState())
	return termInst, true
}

func (s examinerState) transferState() transferState {
	return transferState{
		Observed:      s.ObservedTransferCost,
		HasObserved:   s.TransferObserved,
		Down:          s.ObservedTransferDown,
		DownObserved:  s.TransferDownObserved,
		DownUnpriced:  s.TransferDownUnpriced,
		Up:            s.ObservedTransferUp,
		UpObserved:    s.TransferUpObserved,
		UpUnpriced:    s.TransferUpUnpriced,
		Total:         s.ObservedTransferTotal,
		TotalObserved: s.TransferTotalObserved,
		TotalUnpriced: s.TransferTotalUnpriced,
		Charges:       cloneTransferCharges(s.TransferCharges),
		Dated:         cloneDatedTransfer(s.DatedTransfer),
	}
}

func (s *examinerState) setTransferState(ts transferState) {
	s.ObservedTransferCost = ts.Observed
	s.TransferObserved = ts.HasObserved
	s.ObservedTransferDown = ts.Down
	s.TransferDownObserved = ts.DownObserved
	s.TransferDownUnpriced = ts.DownUnpriced
	s.ObservedTransferUp = ts.Up
	s.TransferUpObserved = ts.UpObserved
	s.TransferUpUnpriced = ts.UpUnpriced
	s.ObservedTransferTotal = ts.Total
	s.TransferTotalObserved = ts.TotalObserved
	s.TransferTotalUnpriced = ts.TotalUnpriced
	s.TransferCharges = cloneTransferCharges(ts.Charges)
	s.DatedTransfer = cloneDatedTransfer(ts.Dated)
}

func examinerBillingPod(
	price, diskCost float64,
	diskCostUnknown bool,
	created, alive time.Time,
	stopped, offline bool,
	stoppedAt, stoppedSeen, resumeAt time.Time,
	segments []billingSegment,
) podRecord {
	return podRecord{
		Cost:            price,
		DiskCost:        max(0, diskCost),
		DiskCostUnknown: diskCostUnknown,
		Start:           created,
		Alive:           alive,
		Stopped:         stopped,
		Offline:         offline,
		StoppedAt:       stoppedAt,
		StoppedSeen:     stoppedSeen,
		ResumeAt:        resumeAt,
		Segments:        cloneBillingSegments(segments),
	}
}

func (i ExaminerInstance) hasBillingHistory() bool {
	return len(i.Segments) > 0 || !i.StoppedAt.IsZero() || !i.StoppedSeen.IsZero() || !i.ResumeAt.IsZero()
}

func (i ExaminerInstance) latestBillingTime() time.Time {
	best := maxTime(maxTime(i.ObservedLiveAt, i.StoppedSeen), maxTime(i.StoppedAt, i.ResumeAt))
	if n := len(i.Segments); n > 0 && i.Segments[n-1].End.After(best) {
		best = i.Segments[n-1].End
	}
	return best
}

func (s examinerState) hasBillingHistory() bool {
	return len(s.Segments) > 0 || s.Stopped || s.Offline || !s.StoppedAt.IsZero() || !s.StoppedSeen.IsZero() || !s.ResumeAt.IsZero()
}

func (s examinerState) latestBillingTime() time.Time {
	best := maxTime(maxTime(s.ObservedLiveAt, s.StoppedSeen), maxTime(s.StoppedAt, s.ResumeAt))
	if n := len(s.Segments); n > 0 && s.Segments[n-1].End.After(best) {
		best = s.Segments[n-1].End
	}
	return best
}

func (i *ExaminerInstance) applyBillingPod(p podRecord) {
	i.DiskCost = max(0, p.DiskCost)
	i.DiskCostUnknown = p.DiskCostUnknown
	i.ObservedLiveAt = p.Alive
	i.Stopped = p.Stopped
	i.Offline = p.Offline
	i.StoppedAt = p.StoppedAt
	i.StoppedSeen = p.StoppedSeen
	i.ResumeAt = p.ResumeAt
	i.Segments = cloneBillingSegments(p.Segments)
}

func (s *examinerState) applyBillingPod(p podRecord) {
	s.DiskCost = max(0, p.DiskCost)
	s.DiskCostUnknown = p.DiskCostUnknown
	s.ObservedLiveAt = p.Alive
	s.Stopped = p.Stopped
	s.Offline = p.Offline
	s.StoppedAt = p.StoppedAt
	s.StoppedSeen = p.StoppedSeen
	s.ResumeAt = p.ResumeAt
	s.Segments = cloneBillingSegments(p.Segments)
}

// observeExaminerPoll merges historical billing segments from prior Unresolved / saved state
// into a fresh provider listing observation and advances running / stopped / offline billing
// segments through `now`.
func observeExaminerPoll(prev *ExaminerInstance, saved *examinerState, cur *ExaminerInstance, now time.Time) {
	observeExaminerPollAt(prev, saved, cur, now, time.Time{}, time.Time{})
}

func observeExaminerPollAt(prev *ExaminerInstance, saved *examinerState, cur *ExaminerInstance, now, providerStopAt, providerResumedAt time.Time) {
	if cur == nil {
		return
	}
	var pod podRecord
	switch {
	case prev != nil && saved != nil && saved.latestBillingTime().After(prev.latestBillingTime()):
		created := saved.Created
		if created.IsZero() {
			created = prev.Created
		}
		if created.IsZero() {
			created = cur.Created
		}
		pod = examinerBillingPod(
			higherValidRate(saved.Price, prev.Price), nonNegMax(saved.DiskCost, prev.DiskCost),
			saved.DiskCostUnknown && !validRate(nonNegMax(saved.DiskCost, prev.DiskCost)),
			created, saved.ObservedLiveAt, saved.Stopped, saved.Offline,
			saved.StoppedAt, saved.StoppedSeen, saved.ResumeAt, saved.Segments,
		)
	case prev != nil:
		created := prev.Created
		if created.IsZero() {
			created = cur.Created
		}
		if saved != nil && !saved.Created.IsZero() && (created.IsZero() || saved.Created.Before(created)) {
			created = saved.Created
		}
		basePrice := prev.Price
		baseDisk := prev.DiskCost
		if saved != nil {
			basePrice = higherValidRate(basePrice, saved.Price)
			baseDisk = nonNegMax(baseDisk, saved.DiskCost)
		}
		pod = examinerBillingPod(
			basePrice, baseDisk, prev.DiskCostUnknown && !validRate(baseDisk),
			created, prev.ObservedLiveAt, prev.Stopped, prev.Offline,
			prev.StoppedAt, prev.StoppedSeen, prev.ResumeAt, prev.Segments,
		)
	case saved != nil:
		created := saved.Created
		if created.IsZero() {
			created = cur.Created
		}
		pod = examinerBillingPod(
			saved.Price, saved.DiskCost, saved.DiskCostUnknown,
			created, saved.ObservedLiveAt, saved.Stopped, saved.Offline,
			saved.StoppedAt, saved.StoppedSeen, saved.ResumeAt, saved.Segments,
		)
	default:
		created := cur.Created
		if created.IsZero() {
			created = now
		}
		pod = examinerBillingPod(
			cur.Price, cur.DiskCost, cur.DiskCostUnknown,
			created, created, false, false,
			time.Time{}, time.Time{}, time.Time{}, nil,
		)
	}
	if pod.Start.IsZero() {
		pod.Start = cur.Created
		if pod.Start.IsZero() {
			pod.Start = now
		}
	}
	if cur.Created.IsZero() {
		cur.Created = pod.Start
	}
	curPrice, curDisk := examinerObservedRate(pod.Cost, pod.DiskCost, *cur)
	pod.Cost = curPrice
	pod.DiskCost = curDisk
	if validRate(pod.DiskCost) {
		pod.DiskCostUnknown = false
	} else if cur.State == "stopped" && !cur.Offline {
		// Preserve the provider adapter's distinction between explicitly free storage
		// (DiskCostUnknown=false, e.g. diskHour=0 / storage_total_cost=0) and unknown storage
		// pricing (DiskCostUnknown=true, conservatively billed at full rate until deleted).
		pod.DiskCostUnknown = cur.DiskCostUnknown
	} else if cur.Offline {
		pod.DiskCostUnknown = false
	}
	if cur.State == "gone" || cur.State == "ended" {
		// Provider explicitly confirmed terminal status: preserve prior confirmed stopped/offline
		// billing segments without retroactively marking running compute through now, and freeze
		// the first terminal confirmation timestamp.
		cur.Price = pod.Cost
		cur.DiskCost = pod.DiskCost
		cur.DiskCostUnknown = pod.DiskCostUnknown
		cur.Unconfirmed = false
		cur.Stopped = pod.Stopped
		cur.Offline = pod.Offline
		cur.StoppedAt = pod.StoppedAt
		cur.StoppedSeen = pod.StoppedSeen
		cur.ResumeAt = pod.ResumeAt
		cur.Segments = cloneBillingSegments(pod.Segments)
		if prev != nil && (prev.State == "gone" || prev.State == "ended") && !prev.ObservedLiveAt.IsZero() && !prev.ObservedLiveAt.After(now) {
			cur.ObservedLiveAt = prev.ObservedLiveAt
		} else if cur.ObservedLiveAt.IsZero() || cur.ObservedLiveAt.After(now) {
			cur.ObservedLiveAt = now
		}
		return
	}
	if cur.State == "stopped" {
		offline := cur.Offline || strings.EqualFold(strings.TrimSpace(cur.Status), "offline")
		pod.markStoppedStateAt(now, providerStopAt, offline)
	} else {
		pod.markLiveAt(now, providerResumedAt)
	}
	cur.Price = pod.Cost
	cur.Unconfirmed = false
	cur.applyBillingPod(pod)
}

func mergeExaminerTransfer(
	estA float64, estFlagA bool, tsA transferState,
	estB float64, estFlagB bool, tsB transferState,
	stateB string, start, now time.Time,
) (est float64, estFlag bool, ts transferState, changed bool) {
	est = nonNegMax(estA, estB)
	estFlag = estFlagA || estFlagB || est > 0
	ts = tsA.clone()
	if est > estA+1e-9 || (estFlag && !estFlagA) {
		changed = true
	}
	if ts.mergeState(tsB, estFlag, stateB, start, now) {
		changed = true
	}
	return est, estFlag, ts, changed
}

// mergeExaminerInstanceTransfer merges a live provider poll or already-tracked ExaminerInstance
// into an existing transferState: raw provider readings (len(inst.TransferCharges) == 0) apply via
// mergeReading so new unpriced flags on live polls are recorded directly, while already-tracked
// snapshots with persisted TransferCharges merge via mergeState.
func mergeExaminerInstanceTransfer(
	estA float64, estFlagA bool, tsA transferState,
	inst ExaminerInstance, start, now time.Time,
) (est float64, estFlag bool, ts transferState, changed bool) {
	est = nonNegMax(estA, inst.TransferDollars)
	estFlag = estFlagA || inst.TransferEstimated || est > 0
	ts = tsA.clone()
	if est > estA+1e-9 || (estFlag && !estFlagA) {
		changed = true
	}
	if len(inst.TransferCharges) == 0 && len(inst.DatedTransfer) == 0 {
		if ts.mergeReading(inst.transferReading(), estFlag, inst.State, start, now) {
			changed = true
		}
	} else if ts.mergeState(inst.transferState(), estFlag, inst.State, start, now) {
		changed = true
	}
	return est, estFlag, ts, changed
}

func mergeSavedTransferIntoInstance(saved examinerState, inst *ExaminerInstance, now time.Time) {
	start := inst.Created
	if start.IsZero() {
		start = saved.Created
	}
	est, estFlag, ts, _ := mergeExaminerInstanceTransfer(
		saved.TransferDollars, saved.TransferEstimated, saved.transferState(),
		*inst, start, now,
	)
	inst.TransferDollars = est
	inst.TransferEstimated = estFlag
	inst.setTransferState(ts)
}

// normalizeFreshExaminerTransfer records any newly observed provider transfer reading on a fresh,
// previously untracked examiner instance against now (while respecting the starting+$0 guard).
func normalizeFreshExaminerTransfer(inst *ExaminerInstance, now time.Time) {
	est := nonNegMax(inst.TransferDollars, 0)
	estFlag := inst.TransferEstimated || est > 0
	start := inst.Created
	if start.IsZero() {
		start = now
	}
	var ts transferState
	if len(inst.TransferCharges) == 0 && len(inst.DatedTransfer) == 0 {
		ts.mergeReading(inst.transferReading(), estFlag, inst.State, start, now)
	} else {
		ts.mergeState(inst.transferState(), estFlag, inst.State, start, now)
	}
	inst.TransferDollars = est
	inst.TransferEstimated = estFlag
	inst.setTransferState(ts)
}

func validRate(p float64) bool { return p > 0 && !math.IsNaN(p) && !math.IsInf(p, 0) }

func examinerStatePath(home string) string { return filepath.Join(home, "examiner.json") }
func examinerOwnerPath(home string) string { return filepath.Join(home, "examiner-owner") }

func examinerStateEmpty(st *examinerState) bool {
	return st == nil || (st.InstanceID == "" && !st.PendingRent && len(st.PendingSpends) == 0 && len(st.Unresolved) == 0)
}

func readExaminerStateErr(home string) (*examinerState, error) {
	if home == "" {
		return nil, nil
	}
	raw, err := os.ReadFile(examinerStatePath(home))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("reading examiner.json: %w", err)
	}
	var st examinerState
	if err := json.Unmarshal(raw, &st); err != nil {
		return nil, fmt.Errorf("decoding examiner.json: %w", err)
	}
	if examinerStateEmpty(&st) {
		return nil, nil
	}
	return &st, nil
}

func readExaminerState(home string) *examinerState {
	st, _ := readExaminerStateErr(home)
	return st
}

func writeAtomic0600(dir, pattern, dest string, data []byte) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	fh, err := os.CreateTemp(dir, pattern)
	if err != nil {
		return err
	}
	tmp := fh.Name()
	if err := fh.Chmod(0o600); err != nil {
		_ = fh.Close()
		_ = os.Remove(tmp)
		return err
	}
	if _, err := fh.Write(data); err != nil {
		_ = fh.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := fh.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, dest); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

func writeExaminerState(home string, st *examinerState) error {
	path := examinerStatePath(home)
	if examinerStateEmpty(st) {
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		return nil
	}
	raw, err := json.MarshalIndent(st, "", " ")
	if err != nil {
		return err
	}
	return writeAtomic0600(home, "examiner.json.tmp-*", path, raw)
}

func randomHex(nBytes int) (string, error) {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

func ensureExaminerOwner(home string, create bool) (string, error) {
	if home != "" {
		raw, err := os.ReadFile(examinerOwnerPath(home))
		if err == nil {
			if id := strings.TrimSpace(string(raw)); len(id) == 12 {
				if _, decErr := hex.DecodeString(id); decErr == nil {
					return id, nil
				}
			}
			return "", errors.New("decoding examiner-owner: invalid owner id")
		}
		if !errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("reading examiner-owner: %w", err)
		}
		if !create {
			return "", nil
		}
	}
	id, err := randomHex(6)
	if err != nil {
		return "", fmt.Errorf("generating examiner owner id: %w", err)
	}
	if home != "" && create {
		if err := writeAtomic0600(home, "examiner-owner.tmp-*", examinerOwnerPath(home), []byte(id+"\n")); err != nil {
			return "", fmt.Errorf("saving examiner-owner: %w", err)
		}
	}
	return id, nil
}

func loadOrCreateExaminerOwner(home string) string {
	id, _ := ensureExaminerOwner(home, true)
	return id
}

// examinerBelongsToOwner reports whether a provider instance label belongs strictly to this
// controller deployment so separate deployments sharing a Vast account never delete each other.
func examinerBelongsToOwner(label, ownerID string) bool {
	return ownerID != "" && strings.HasPrefix(label, examinerLabelPrefix+"-"+ownerID+"-")
}

func filterOwnedExaminers(insts []ExaminerInstance, ownerID, savedID, reservedLabel string, unresolved []ExaminerInstance) []ExaminerInstance {
	var out []ExaminerInstance
	for _, inst := range insts {
		_, inUnresolved := findUnresolved(unresolved, inst.ID)
		if examinerBelongsToOwner(inst.Label, ownerID) ||
			(savedID != "" && inst.ID == savedID) ||
			(reservedLabel != "" && inst.Label == reservedLabel) ||
			inUnresolved {
			out = append(out, inst)
		}
	}
	return out
}

// examinerLabelRound extracts the round ID from labels formatted as
// "stet-examiner-<owner>-<round>-<8hex>" or legacy "stet-examiner-<round>[-<8hex>]".
func examinerLabelRound(label, ownerID string) string {
	rest := ""
	if ownerID != "" {
		if r, ok := strings.CutPrefix(label, examinerLabelPrefix+"-"+ownerID+"-"); ok {
			rest = r
		}
	}
	if rest == "" {
		var ok bool
		rest, ok = strings.CutPrefix(label, examinerLabelPrefix+"-")
		if !ok || rest == "" {
			return ""
		}
	}
	if i := strings.LastIndex(rest, "-"); i > 0 && len(rest)-i-1 == 8 {
		if _, err := hex.DecodeString(rest[i+1:]); err == nil {
			return rest[:i]
		}
	}
	return rest
}

// generateExaminerCert creates a fresh per-instance ECDSA P-256 X.509 certificate for peer-verified
// TLS between stet-cloud and the ephemeral Vast.ai vLLM instance.
func generateExaminerCert(now time.Time, ttl time.Duration) (certPEM, keyPEM []byte, err error) {
	priv, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, nil, err
	}
	serialLimit := new(big.Int).Lsh(big.NewInt(1), 128)
	serial, err := rand.Int(rand.Reader, serialLimit)
	if err != nil {
		return nil, nil, err
	}
	validFor := max(ttl*2, 24*time.Hour)
	tmpl := &x509.Certificate{
		SerialNumber: serial,
		Subject:      pkix.Name{CommonName: examinerServerName},
		NotBefore:    now.Add(-5 * time.Minute),
		NotAfter:     now.Add(validFor),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames:     []string{examinerServerName},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &priv.PublicKey, priv)
	if err != nil {
		return nil, nil, err
	}
	keyDER, err := x509.MarshalPKCS8PrivateKey(priv)
	if err != nil {
		return nil, nil, err
	}
	certPEM = pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyPEM = pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER})
	return certPEM, keyPEM, nil
}

// examinerTLSConfig builds a strict TLS client configuration that verifies and pins the exact
// per-instance X.509 certificate before sending any credentials or exam material over the network.
func examinerTLSConfig(certPEM []byte, now func() time.Time) (*tls.Config, error) {
	block, _ := pem.Decode(certPEM)
	if block == nil || block.Type != "CERTIFICATE" {
		return nil, errors.New("missing or invalid examiner PEM certificate")
	}
	cert, err := x509.ParseCertificate(block.Bytes)
	if err != nil {
		return nil, fmt.Errorf("parsing examiner certificate: %w", err)
	}
	pool := x509.NewCertPool()
	pool.AddCert(cert)
	expectedDER := append([]byte(nil), block.Bytes...)
	return &tls.Config{
		MinVersion: tls.VersionTLS12,
		ServerName: examinerServerName,
		RootCAs:    pool,
		Time:       now,
		VerifyPeerCertificate: func(rawCerts [][]byte, _ [][]*x509.Certificate) error {
			if len(rawCerts) == 0 || !bytes.Equal(rawCerts[0], expectedDER) {
				return errors.New("examiner peer certificate does not match pinned instance certificate")
			}
			return nil
		},
	}, nil
}

// examinerAccrualEnd returns the conservative accrual end time for an examiner instance whose
// termination has not been independently timestamped by the provider. Because a slow image pull,
// broken startup, or controller outage can let a contract outlive created+timeout, we do not
// optimistically cap accrual at created+timeout before provider confirmation; accrual runs
// through max(now, observedLive) until termination is confirmed.
func examinerAccrualEnd(created, observedLive, now time.Time, _ time.Duration) time.Time {
	end := now
	if !observedLive.IsZero() && observedLive.After(end) {
		end = observedLive
	}
	if !created.IsZero() && end.Before(created) {
		end = created
	}
	return end
}

func boundedExaminerAccrual(price float64, created, observedLive, now, dayStart time.Time, timeout time.Duration) float64 {
	start := created
	if start.IsZero() || start.After(now) {
		start = now
	}
	end := examinerAccrualEnd(created, observedLive, now, timeout)
	rec := podRecord{Cost: price, Start: start, End: end}
	return rec.dollarsBetween(dayStart, end)
}

func higherValidRate(a, b float64) float64 {
	switch {
	case validRate(a) && validRate(b):
		return max(a, b)
	case validRate(a):
		return a
	case validRate(b):
		return b
	default:
		return 0
	}
}

func nonNegMax(a, b float64) float64 {
	best := 0.0
	if nonNegFinite(a) && a > best {
		best = a
	}
	if nonNegFinite(b) && b > best {
		best = b
	}
	return best
}

func examinerStopConfirmed(stopped, unconfirmed bool, stoppedSeen, at time.Time) bool {
	if !stopped || unconfirmed || stoppedSeen.IsZero() {
		return false
	}
	return !at.After(stoppedSeen.Add(examinerStopGrace))
}

func examinerSnapshotBilling(
	rate, diskCost float64,
	diskCostUnknown bool,
	transfer float64,
	created, obs time.Time,
	stopped, offline, unconfirmed bool,
	stoppedAt, stoppedSeen, resumeAt time.Time,
	segments []billingSegment,
	now, dayStart time.Time,
	timeout time.Duration,
) (hourly float64, computeAccrued float64) {
	start := created
	if start.IsZero() || start.After(now) {
		start = now
	}
	rc := examinerBillingPod(rate, diskCost, diskCostUnknown, start, obs, stopped, offline, stoppedAt, stoppedSeen, resumeAt, segments)
	if rc.Stopped {
		if !examinerStopConfirmed(rc.Stopped, unconfirmed, rc.StoppedSeen, now) {
			// Unconfirmed (listing outage, omission, or stale past examinerStopGrace): preserve
			// confirmed stopped/offline segment through StoppedSeen and conservatively bill the
			// unobserved tail at full rate.
			rc.markLiveAt(now, time.Time{})
			rc.End = examinerAccrualEnd(start, rc.Alive, now, timeout)
			return rate + transfer, rc.dollarsBetweenMode(dayStart, rc.End, false)
		}
		rc.End = now
		if rc.Offline {
			return 0, rc.dollarsBetweenMode(dayStart, rc.End, false)
		}
		return rc.stoppedSpendRate(), rc.dollarsBetweenMode(dayStart, rc.End, false)
	}
	rc.End = examinerAccrualEnd(start, rc.Alive, now, timeout)
	return rate + transfer, rc.dollarsBetweenMode(dayStart, rc.End, false)
}

func snapshotFromState(st examinerState, home string, now time.Time, timeout time.Duration, maxPrice float64) (live int, hourly float64, accrued float64) {
	return snapshotFromStateWithDatedResolved(st, home, now, timeout, maxPrice, nil, nil)
}

func snapshotFromStateWithDated(st examinerState, home string, now time.Time, timeout time.Duration, maxPrice float64, datedFor func(id string) map[string]dayTransferCharge) (live int, hourly float64, accrued float64) {
	return snapshotFromStateWithDatedResolved(st, home, now, timeout, maxPrice, datedFor, nil)
}

func snapshotFromStateWithDatedResolved(
	st examinerState,
	home string,
	now time.Time,
	timeout time.Duration,
	maxPrice float64,
	datedFor func(id string) map[string]dayTransferCharge,
	resolveLabel func(label string) string,
) (live int, hourly float64, accrued float64) {
	return snapshotFromStateWithDatedResolvedExtra(st, home, now, timeout, maxPrice, datedFor, resolveLabel, nil)
}

func snapshotFromStateWithDatedResolvedExtra(
	st examinerState,
	home string,
	now time.Time,
	timeout time.Duration,
	maxPrice float64,
	datedFor func(id string) map[string]dayTransferCharge,
	resolveLabel func(label string) string,
	extra []ExaminerInstance,
) (live int, hourly float64, accrued float64) {
	fallbackRate := maxPrice
	if !validRate(fallbackRate) {
		fallbackRate = 1.50
	}
	dayStart := startOfDay(now)
	extraByID := map[string]ExaminerInstance{}
	for _, ex := range extra {
		if ex.ID != "" {
			extraByID[ex.ID] = ex
		}
	}
	seenLive := map[string]bool{}
	if st.InstanceID != "" || st.PendingRent {
		effID := st.InstanceID
		if effID == "" && st.PendingRent && st.ReservedLabel != "" {
			if resolveLabel != nil {
				effID = resolveLabel(st.ReservedLabel)
			}
			if effID == "" {
				effID = readFleetExaminerLabel(home, st.ReservedLabel)
			}
		}
		if effID != "" && spentHasExaminer(home, effID) {
			seenLive[effID] = true
		} else {
			isTerminal := false
			var termEndAt time.Time
			obs := st.ObservedLiveAt
			created := st.Created
			rate := st.Price
			diskCost := st.DiskCost
			diskCostUnknown := st.DiskCostUnknown
			stopped := st.Stopped
			offline := st.Offline
			unconfirmed := st.Unconfirmed
			stoppedAt := st.StoppedAt
			stoppedSeen := st.StoppedSeen
			resumeAt := st.ResumeAt
			segments := st.Segments
			curHasHistory := st.hasBillingHistory()
			curLatest := st.latestBillingTime()
			transfer := nonNegMax(st.TransferDollars, 0)
			transferEst := st.TransferEstimated || transfer > 0
			ts := st.transferState()
			if effID != "" {
				seenLive[effID] = true
				if u, ok := findUnresolved(st.Unresolved, effID); ok {
					if u.State == "ended" || u.State == "gone" {
						isTerminal = true
						if !u.ObservedLiveAt.IsZero() && !u.ObservedLiveAt.After(now) {
							termEndAt = u.ObservedLiveAt
						}
					}
					if !u.Created.IsZero() && (created.IsZero() || u.Created.Before(created)) {
						created = u.Created
					}
					rate = higherValidRate(rate, u.Price)
					diskCost = nonNegMax(diskCost, u.DiskCost)
					if u.hasBillingHistory() && (!curHasHistory || !curLatest.After(u.latestBillingTime())) {
						obs = u.ObservedLiveAt
						stopped = u.Stopped
						offline = u.Offline
						unconfirmed = u.Unconfirmed || (unconfirmed && !u.latestBillingTime().After(curLatest))
						stoppedAt = u.StoppedAt
						stoppedSeen = u.StoppedSeen
						resumeAt = u.ResumeAt
						segments = u.Segments
						diskCostUnknown = u.DiskCostUnknown && !validRate(diskCost) && !offline
						curHasHistory = true
						curLatest = u.latestBillingTime()
					} else {
						if validRate(diskCost) || offline {
							diskCostUnknown = false
						} else if !curHasHistory && u.DiskCostUnknown {
							diskCostUnknown = true
						}
						if u.Unconfirmed && !curLatest.After(u.latestBillingTime()) {
							unconfirmed = true
						}
						if u.ObservedLiveAt.After(obs) {
							obs = u.ObservedLiveAt
						}
					}
					startForMerge := created
					if startForMerge.IsZero() {
						startForMerge = now
					}
					transfer, transferEst, ts, _ = mergeExaminerTransfer(
						transfer, transferEst, ts,
						u.TransferDollars, u.TransferEstimated, u.transferState(),
						u.State, startForMerge, now,
					)
				}
				if ex, ok := extraByID[effID]; ok {
					if !ex.Created.IsZero() && (created.IsZero() || ex.Created.Before(created)) {
						created = ex.Created
					}
					rate = higherValidRate(rate, ex.Price)
					diskCost = nonNegMax(diskCost, ex.DiskCost)
					if ex.State == "ended" || ex.State == "gone" {
						isTerminal = true
						if !ex.ObservedLiveAt.IsZero() && !ex.ObservedLiveAt.After(now) &&
							(termEndAt.IsZero() || ex.ObservedLiveAt.Before(termEndAt)) {
							termEndAt = ex.ObservedLiveAt
						}
						if ex.hasBillingHistory() && (!curHasHistory || !curLatest.After(ex.latestBillingTime())) {
							obs = ex.ObservedLiveAt
							stopped = ex.Stopped
							offline = ex.Offline
							unconfirmed = ex.Unconfirmed
							stoppedAt = ex.StoppedAt
							stoppedSeen = ex.StoppedSeen
							resumeAt = ex.ResumeAt
							segments = ex.Segments
							diskCostUnknown = ex.DiskCostUnknown && !validRate(diskCost) && !offline
							curHasHistory = true
							curLatest = ex.latestBillingTime()
						}
					} else if ex.hasBillingHistory() && (!curHasHistory || !curLatest.After(ex.latestBillingTime())) {
						obs = ex.ObservedLiveAt
						stopped = ex.Stopped
						offline = ex.Offline
						unconfirmed = ex.Unconfirmed
						stoppedAt = ex.StoppedAt
						stoppedSeen = ex.StoppedSeen
						resumeAt = ex.ResumeAt
						segments = ex.Segments
						diskCostUnknown = ex.DiskCostUnknown && !validRate(diskCost) && !offline
						if (ex.State == "running" || ex.State == "starting") && !ex.Unconfirmed {
							stopped = false
							offline = false
							unconfirmed = false
						}
						curHasHistory = true
						curLatest = ex.latestBillingTime()
					} else {
						if validRate(diskCost) || offline {
							diskCostUnknown = false
						} else if !curHasHistory && ex.DiskCostUnknown {
							diskCostUnknown = true
						}
						exLatest := ex.latestBillingTime()
						if (ex.State == "running" || ex.State == "starting") && !ex.Unconfirmed {
							if exLatest.IsZero() || !curLatest.After(exLatest) {
								if stopped {
									// Fresh live Vast listing shows the instance resumed running: close
									// any confirmed stopped/offline segment before resuming so confirmed
									// offline/storage time is preserved.
									resumeObs := ex.ObservedLiveAt
									if resumeObs.IsZero() {
										resumeObs = now
									}
									pod := examinerBillingPod(rate, diskCost, diskCostUnknown, created, obs, stopped, offline, stoppedAt, stoppedSeen, resumeAt, segments)
									pod.markLiveAt(resumeObs, time.Time{})
									stopped = pod.Stopped
									offline = pod.Offline
									unconfirmed = false
									stoppedAt = pod.StoppedAt
									stoppedSeen = pod.StoppedSeen
									resumeAt = pod.ResumeAt
									segments = pod.Segments
									obs = pod.Alive
									curHasHistory = true
									curLatest = resumeObs
								} else {
									unconfirmed = false
									if ex.ObservedLiveAt.After(obs) {
										obs = ex.ObservedLiveAt
									}
								}
							}
						} else if ex.Unconfirmed && (!curHasHistory || exLatest.IsZero() || !curLatest.After(exLatest)) {
							unconfirmed = true
						}
					}
					startForMerge := created
					if startForMerge.IsZero() {
						startForMerge = now
					}
					transfer, transferEst, ts, _ = mergeExaminerTransfer(
						transfer, transferEst, ts,
						ex.TransferDollars, ex.TransferEstimated, ex.transferState(),
						ex.State, startForMerge, now,
					)
				}
			}
			if !validRate(rate) {
				rate = fallbackRate
			}
			startForTransfer := created
			if startForTransfer.IsZero() {
				startForTransfer = now
			}
			if datedFor != nil && effID != "" {
				if days := datedFor(effID); len(days) > 0 {
					tsCopy := ts.clone()
					if tsCopy.mergeDatedCharges(days, startForTransfer, now) {
						ts = tsCopy
					}
				}
			}
			if isTerminal {
				endAt := termEndAt
				if endAt.IsZero() || endAt.After(now) {
					endAt = now
				}
				_, computeAcc := examinerSnapshotBilling(
					rate, diskCost, diskCostUnknown, transfer,
					created, endAt, stopped, offline, unconfirmed, stoppedAt, stoppedSeen, resumeAt, segments,
					endAt, dayStart, timeout,
				)
				accrued += computeAcc + ts.dollarsBetween(transfer, transferEst, startForTransfer, dayStart, now, true)
			} else {
				live++
				h, computeAcc := examinerSnapshotBilling(
					rate, diskCost, diskCostUnknown, transfer,
					created, obs, stopped, offline, unconfirmed, stoppedAt, stoppedSeen, resumeAt, segments,
					now, dayStart, timeout,
				)
				hourly += h
				accrued += computeAcc + ts.dollarsBetween(transfer, transferEst, startForTransfer, dayStart, now, false)
			}
		}
	}
	for _, u := range st.Unresolved {
		if u.ID == "" || seenLive[u.ID] {
			continue
		}
		seenLive[u.ID] = true
		if spentHasExaminer(home, u.ID) {
			continue
		}
		if ex, ok := extraByID[u.ID]; ok {
			u = mergeExaminerInstance(u, ex)
		}
		rate := u.Price
		if !validRate(rate) {
			rate = fallbackRate
		}
		transfer := nonNegMax(u.TransferDollars, 0)
		transferEst := u.TransferEstimated || transfer > 0
		ts := u.transferState()
		startForTransfer := u.Created
		if startForTransfer.IsZero() {
			startForTransfer = now
		}
		if datedFor != nil {
			if days := datedFor(u.ID); len(days) > 0 {
				tsCopy := ts.clone()
				if tsCopy.mergeDatedCharges(days, startForTransfer, now) {
					ts = tsCopy
				}
			}
		}
		if u.State == "ended" || u.State == "gone" {
			endAt := u.ObservedLiveAt
			if endAt.IsZero() || endAt.After(now) {
				endAt = now
			}
			_, computeAcc := examinerSnapshotBilling(
				rate, u.DiskCost, u.DiskCostUnknown, transfer,
				u.Created, endAt, u.Stopped, u.Offline, u.Unconfirmed, u.StoppedAt, u.StoppedSeen, u.ResumeAt, u.Segments,
				endAt, dayStart, timeout,
			)
			accrued += computeAcc + ts.dollarsBetween(transfer, transferEst, startForTransfer, dayStart, now, true)
			continue
		}
		live++
		h, computeAcc := examinerSnapshotBilling(
			rate, u.DiskCost, u.DiskCostUnknown, transfer,
			u.Created, u.ObservedLiveAt, u.Stopped, u.Offline, u.Unconfirmed, u.StoppedAt, u.StoppedSeen, u.ResumeAt, u.Segments,
			now, dayStart, timeout,
		)
		hourly += h
		accrued += computeAcc + ts.dollarsBetween(transfer, transferEst, startForTransfer, dayStart, now, false)
	}
	pendingSpendIDs := map[string]bool{}
	for _, p := range st.PendingSpends {
		if p.ID != "" {
			pendingSpendIDs[p.ID] = true
		}
	}
	for _, ex := range extra {
		if ex.ID == "" || seenLive[ex.ID] || pendingSpendIDs[ex.ID] {
			continue
		}
		seenLive[ex.ID] = true
		if spentHasExaminer(home, ex.ID) {
			continue
		}
		transfer := nonNegMax(ex.TransferDollars, 0)
		transferEst := ex.TransferEstimated || transfer > 0
		ts := ex.transferState()
		startForTransfer := ex.Created
		if startForTransfer.IsZero() {
			startForTransfer = now
		}
		if datedFor != nil {
			if days := datedFor(ex.ID); len(days) > 0 {
				tsCopy := ts.clone()
				if tsCopy.mergeDatedCharges(days, startForTransfer, now) {
					ts = tsCopy
				}
			}
		}
		isActive := ex.State != "ended" && ex.State != "gone" && (ex.State == "running" || ex.State == "starting" || ex.State == "unknown" || ex.Stopped)
		rate := ex.Price
		if !validRate(rate) || ex.PartialRate {
			rate = higherValidRate(rate, fallbackRate)
		}
		if !isActive {
			endAt := ex.ObservedLiveAt
			if endAt.IsZero() || endAt.After(now) {
				endAt = now
			}
			_, computeAcc := examinerSnapshotBilling(
				rate, ex.DiskCost, ex.DiskCostUnknown, transfer,
				ex.Created, endAt, ex.Stopped, ex.Offline, ex.Unconfirmed, ex.StoppedAt, ex.StoppedSeen, ex.ResumeAt, ex.Segments,
				endAt, dayStart, timeout,
			)
			accrued += computeAcc + ts.dollarsBetween(transfer, transferEst, startForTransfer, dayStart, now, true)
			continue
		}
		live++
		h, computeAcc := examinerSnapshotBilling(
			rate, ex.DiskCost, ex.DiskCostUnknown, transfer,
			ex.Created, ex.ObservedLiveAt, ex.Stopped, ex.Offline, ex.Unconfirmed, ex.StoppedAt, ex.StoppedSeen, ex.ResumeAt, ex.Segments,
			now, dayStart, timeout,
		)
		hourly += h
		accrued += computeAcc + ts.dollarsBetween(transfer, transferEst, startForTransfer, dayStart, now, false)
	}
	for _, p := range st.PendingSpends {
		if p.ID != "" && !seenLive[p.ID] && !spentHasExaminer(home, p.ID) {
			cp := p
			if !validRate(cp.Cost) {
				cp.Cost = fallbackRate
			}
			if cp.End.IsZero() {
				cp.End = now
			}
			windowEnd := now
			if cp.End.After(windowEnd) {
				windowEnd = cp.End
			}
			if datedFor != nil {
				if days := datedFor(cp.ID); len(days) > 0 {
					tsCopy := cp.transferState().clone()
					if tsCopy.mergeDatedCharges(days, cp.Start, now) {
						cp.setTransferState(tsCopy)
					}
				}
			}
			accrued += cp.dollarsBetween(dayStart, windowEnd)
		}
	}
	return live, hourly, accrued
}

func activeExaminerFromDisk(home string, now time.Time, timeout time.Duration, maxPrice float64) (live int, hourly float64, accrued float64, err error) {
	return activeExaminerFromDiskWithDatedResolvedExtra(home, now, timeout, maxPrice, nil, nil, nil)
}

func activeExaminerFromDiskWithDated(home string, now time.Time, timeout time.Duration, maxPrice float64, datedFor func(id string) map[string]dayTransferCharge) (live int, hourly float64, accrued float64, err error) {
	return activeExaminerFromDiskWithDatedResolvedExtra(home, now, timeout, maxPrice, datedFor, nil, nil)
}

func activeExaminerFromDiskWithDatedResolved(
	home string,
	now time.Time,
	timeout time.Duration,
	maxPrice float64,
	datedFor func(id string) map[string]dayTransferCharge,
	resolveLabel func(label string) string,
) (live int, hourly float64, accrued float64, err error) {
	return activeExaminerFromDiskWithDatedResolvedExtra(home, now, timeout, maxPrice, datedFor, resolveLabel, nil)
}

func activeExaminerFromDiskWithDatedResolvedExtra(
	home string,
	now time.Time,
	timeout time.Duration,
	maxPrice float64,
	datedFor func(id string) map[string]dayTransferCharge,
	resolveLabel func(label string) string,
	extra []ExaminerInstance,
) (live int, hourly float64, accrued float64, err error) {
	if _, oerr := ensureExaminerOwner(home, false); oerr != nil {
		return 0, 0, 0, oerr
	}
	st, err := readExaminerStateErr(home)
	if err != nil {
		return 0, 0, 0, err
	}
	var state examinerState
	if st != nil {
		state = *st
	} else if len(extra) == 0 {
		return 0, 0, 0, nil
	}
	live, hourly, accrued = snapshotFromStateWithDatedResolvedExtra(state, home, now, timeout, maxPrice, datedFor, resolveLabel, extra)
	return live, hourly, accrued, nil
}

// examinerDiskID identifies the active instance / pre-rental reservation last observed or written
// cleanly to examiner.json so dirty recovery can distinguish a peer controller's newer disk write
// from this controller's own stale pre-failure file.
type examinerDiskID struct {
	InstanceID    string
	PendingRent   bool
	ReservedLabel string
	APIKey        string
	CertPEM       string
}

func diskIDOf(st *examinerState) examinerDiskID {
	if st == nil {
		return examinerDiskID{}
	}
	return examinerDiskID{
		InstanceID:    st.InstanceID,
		PendingRent:   st.PendingRent,
		ReservedLabel: st.ReservedLabel,
		APIKey:        st.APIKey,
		CertPEM:       st.CertPEM,
	}
}

// Examiner manages the lifecycle of an ephemeral 1x RTX 5090 vLLM server and serves an
// authenticated local loopback reverse proxy for stet-examine.
type Examiner struct {
	cfg     ExaminerConfig
	home    string
	prov    ExaminerProvider
	now     func() time.Time
	say     func(string, ...any)
	dryRun  bool
	hfToken string
	onSpent func(podRecord) error

	fileMu            sync.Mutex
	recorded          map[string]bool
	mu                sync.RWMutex
	loaded            bool
	dirty             bool           // true when last saveState/persistState failed so in-memory state leads disk
	diskUnreadable    bool           // true when last readExaminerStateErr failed; blocks overwriting/removing examiner.json
	lastDisk          examinerDiskID // active identity on disk at last clean read or write
	owner             string
	state             examinerState
	ready             bool
	proxy             *httputil.ReverseProxy
	proxyTr           *http.Transport
	upstream          string
	lastProbeErr      string
	blockedHourlyNeed float64 // cheapest valid examiner offer price blocked only by --max-hourly on last Reconcile
	chargesSupported  atomic.Bool
}

func newExaminer(cfg ExaminerConfig, home string, prov ExaminerProvider, now func() time.Time, say func(string, ...any), dryRun bool) *Examiner {
	if cfg.Timeout <= 0 {
		cfg.Timeout = 45 * time.Minute
	}
	if cfg.MaxPrice <= 0 {
		cfg.MaxPrice = 1.50
	}
	if cfg.Image == "" {
		cfg.Image = defaultExaminerImage
	}
	if cfg.Model == "" {
		cfg.Model = defaultExaminerModel
	}
	if cfg.Revision == "" {
		cfg.Revision = defaultExaminerRevision
	}
	if now == nil {
		now = time.Now
	}
	if say == nil {
		say = func(string, ...any) {}
	}
	return &Examiner{
		cfg:     cfg,
		home:    home,
		prov:    prov,
		now:     now,
		say:     say,
		dryRun:  dryRun,
		hfToken: os.Getenv("HF_TOKEN"),
	}
}

// isLoopbackAddr requires --examiner-addr to bind to localhost/loopback only so the unauthenticated
// local proxy endpoint is never accidentally exposed on a public interface.
func isLoopbackAddr(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// Start binds the local loopback HTTP reverse proxy on cfg.Addr and returns the bound address
// and a shutdown function.
func (e *Examiner) Start(ctx context.Context) (net.Addr, func() error, error) {
	if !isLoopbackAddr(e.cfg.Addr) {
		return nil, nil, fmt.Errorf("--examiner-addr %q must be a loopback address (e.g. 127.0.0.1:8000)", e.cfg.Addr)
	}
	ln, err := net.Listen("tcp", e.cfg.Addr)
	if err != nil {
		return nil, nil, fmt.Errorf("listening on --examiner-addr %s: %w", e.cfg.Addr, err)
	}
	srv := &http.Server{Handler: e, ReadHeaderTimeout: 30 * time.Second}
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(sctx)
	}()
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			e.say("examiner proxy stopped: %v", err)
		}
	}()
	closeFn := func() error {
		sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return srv.Shutdown(sctx)
	}
	return ln.Addr(), closeFn, nil
}

// ServeHTTP proxies requests to the active ephemeral 5090 vLLM server once /v1/models is verified
// over peer-verified TLS, injecting Authorization: Bearer <apiKey>. While no examiner GPU is ready,
// it answers 503.
func (e *Examiner) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	e.mu.RLock()
	ready, proxy := e.ready, e.proxy
	e.mu.RUnlock()
	if !ready || proxy == nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":"ephemeral examiner GPU is starting or idle"}`))
		return
	}
	proxy.ServeHTTP(w, r)
}

func (e *Examiner) writeStateFile(st *examinerState) error {
	if e.home == "" || e.dryRun {
		return nil
	}
	e.fileMu.Lock()
	defer e.fileMu.Unlock()
	e.mu.RLock()
	unreadable := e.diskUnreadable
	e.mu.RUnlock()
	if unreadable {
		return errors.New("examiner.json unreadable; refusing to overwrite disk state")
	}
	err := writeExaminerState(e.home, st)
	if err == nil {
		e.mu.Lock()
		e.dirty = false
		e.lastDisk = diskIDOf(st)
		e.mu.Unlock()
	}
	return err
}

func (e *Examiner) saveState(st *examinerState) error {
	if e.home == "" || e.dryRun {
		return nil
	}
	e.fileMu.Lock()
	defer e.fileMu.Unlock()
	e.mu.RLock()
	unreadable := e.diskUnreadable
	e.mu.RUnlock()
	if unreadable {
		return errors.New("examiner.json unreadable; refusing to overwrite disk state")
	}
	err := writeExaminerState(e.home, st)
	e.mu.Lock()
	e.dirty = err != nil
	if err == nil {
		e.lastDisk = diskIDOf(st)
	}
	e.mu.Unlock()
	return err
}

func (e *Examiner) persistState(st *examinerState) error {
	if e.home == "" || e.dryRun {
		return nil
	}
	e.fileMu.Lock()
	defer e.fileMu.Unlock()
	e.mu.RLock()
	unreadable := e.diskUnreadable
	e.mu.RUnlock()
	if unreadable {
		return errors.New("examiner.json unreadable; refusing to overwrite disk state")
	}
	var err error
	written := st
	if st != nil && st.InstanceID != "" {
		e.mu.RLock()
		match := e.state.InstanceID == st.InstanceID && e.state.APIKey == st.APIKey && e.state.CertPEM == st.CertPEM
		pending := clonePendingSpends(e.state.PendingSpends)
		unresolved := cloneExaminerInstances(e.state.Unresolved)
		obs := e.state.ObservedLiveAt
		memPrice := e.state.Price
		memDisk := e.state.DiskCost
		memDiskUnknown := e.state.DiskCostUnknown
		memTransfer := e.state.TransferDollars
		memTransferEst := e.state.TransferEstimated
		memTS := e.state.transferState()
		memBilling := e.state
		memBilling.Segments = cloneBillingSegments(e.state.Segments)
		e.mu.RUnlock()
		if !match {
			return nil
		}
		cp := *st
		cp.PendingSpends = pending
		cp.Unresolved = unresolved
		cp.Price = higherValidRate(cp.Price, memPrice)
		cp.DiskCost = nonNegMax(cp.DiskCost, memDisk)
		est, estFlag, ts, _ := mergeExaminerTransfer(
			cp.TransferDollars, cp.TransferEstimated, cp.transferState(),
			memTransfer, memTransferEst, memTS,
			"", cp.Created, e.now(),
		)
		cp.TransferDollars = est
		cp.TransferEstimated = estFlag
		cp.setTransferState(ts)
		if memBilling.hasBillingHistory() && (!cp.hasBillingHistory() || memBilling.latestBillingTime().After(cp.latestBillingTime())) {
			cp.Stopped = memBilling.Stopped
			cp.Offline = memBilling.Offline
			cp.Unconfirmed = memBilling.Unconfirmed
			cp.StoppedAt = memBilling.StoppedAt
			cp.StoppedSeen = memBilling.StoppedSeen
			cp.ResumeAt = memBilling.ResumeAt
			cp.Segments = cloneBillingSegments(memBilling.Segments)
			cp.ObservedLiveAt = memBilling.ObservedLiveAt
			cp.DiskCostUnknown = memDiskUnknown && !validRate(cp.DiskCost) && !cp.Offline
		} else {
			if validRate(cp.DiskCost) || cp.Offline {
				cp.DiskCostUnknown = false
			} else if !cp.hasBillingHistory() && memDiskUnknown {
				cp.DiskCostUnknown = true
			}
			if memBilling.Unconfirmed && !cp.latestBillingTime().After(memBilling.latestBillingTime()) {
				cp.Unconfirmed = true
			}
			if obs.After(cp.ObservedLiveAt) {
				cp.ObservedLiveAt = obs
			}
		}
		written = &cp
		err = writeExaminerState(e.home, &cp)
	} else {
		err = writeExaminerState(e.home, st)
	}
	e.mu.Lock()
	e.dirty = err != nil
	if err == nil {
		e.lastDisk = diskIDOf(written)
	}
	e.mu.Unlock()
	return err
}

// setUpstream activates the local proxy ONLY if the active instance ID, API key, and pinned peer
// certificate still match what was probed, preventing a stale background ProbeIfBooting from
// reviving a destroyed VM or corrupting a replacement VM's state.
func (e *Examiner) setUpstream(expectedID, upstream, apiKey, certPEM string) (examinerState, bool, error) {
	u, err := url.Parse(upstream)
	if err != nil {
		return examinerState{}, false, err
	}
	if u.Scheme != "https" {
		return examinerState{}, false, fmt.Errorf("examiner upstream must use https, got %q", u.Scheme)
	}
	tlsCfg, err := examinerTLSConfig([]byte(certPEM), e.now)
	if err != nil {
		return examinerState{}, false, err
	}
	tr := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 30 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		TLSClientConfig:       tlsCfg,
		TLSHandshakeTimeout:   15 * time.Second,
		ResponseHeaderTimeout: 10 * time.Minute,
		IdleConnTimeout:       90 * time.Second,
	}
	rp := &httputil.ReverseProxy{
		Transport: tr,
		Director: func(req *http.Request) {
			req.URL.Scheme = "https"
			req.URL.Host = u.Host
			req.Host = u.Host
			req.Header.Set("Authorization", "Bearer "+apiKey)
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadGateway)
			_, _ = w.Write([]byte(`{"error":"ephemeral examiner upstream unavailable"}`))
		},
	}
	e.mu.Lock()
	if expectedID == "" || e.state.InstanceID != expectedID || e.state.APIKey != apiKey || e.state.CertPEM != certPEM {
		e.mu.Unlock()
		tr.CloseIdleConnections()
		return examinerState{}, false, nil
	}
	oldTr := e.proxyTr
	e.upstream = upstream
	e.proxy = rp
	e.proxyTr = tr
	e.ready = true
	e.state.Upstream = upstream
	st := e.state
	e.mu.Unlock()
	if oldTr != nil {
		oldTr.CloseIdleConnections()
	}
	return st, true, nil
}

func (e *Examiner) proxyOffline() {
	e.mu.Lock()
	oldTr := e.proxyTr
	e.ready = false
	e.proxy = nil
	e.proxyTr = nil
	e.upstream = ""
	e.lastProbeErr = ""
	e.mu.Unlock()
	if oldTr != nil {
		oldTr.CloseIdleConnections()
	}
}

func (e *Examiner) clearState() {
	e.mu.Lock()
	oldTr := e.proxyTr
	pending := clonePendingSpends(e.state.PendingSpends)
	unresolved := cloneExaminerInstances(e.state.Unresolved)
	e.state = examinerState{PendingSpends: pending, Unresolved: unresolved}
	e.ready = false
	e.proxy = nil
	e.proxyTr = nil
	e.upstream = ""
	e.lastProbeErr = ""
	st := e.cloneStateLocked()
	e.mu.Unlock()
	if oldTr != nil {
		oldTr.CloseIdleConnections()
	}
	_ = e.saveState(&st)
}

func (e *Examiner) fallbackHourlyRate() float64 {
	if validRate(e.cfg.MaxPrice) {
		return e.cfg.MaxPrice
	}
	return 1.50
}

// pendingRentActive reports whether an unresolved pre-rental reservation must remain held.
// Because Vast.ai create calls are not idempotent, an ambiguous create whose response was lost
// could still have produced a live paid contract that appears late; keep holding the slot and
// hourly charge until the provider confirms its outcome (instance appears and is adopted/ended,
// or create returned an explicit errRentRejected / errNoRoom).
func (e *Examiner) pendingRentActive(saved examinerState, _ time.Time) bool {
	return saved.PendingRent && saved.InstanceID == ""
}

func mergePendingSpends(a, b []podRecord) []podRecord {
	seen := map[string]bool{}
	var out []podRecord
	for _, list := range [][]podRecord{a, b} {
		for _, r := range list {
			if r.ID == "" || seen[r.ID] {
				continue
			}
			seen[r.ID] = true
			out = append(out, r)
		}
	}
	return out
}

func mergeUnresolvedLists(a, b []ExaminerInstance) []ExaminerInstance {
	byID := map[string]ExaminerInstance{}
	var order []string
	for _, list := range [][]ExaminerInstance{a, b} {
		for _, u := range list {
			if u.ID == "" {
				continue
			}
			if prev, ok := byID[u.ID]; ok {
				byID[u.ID] = mergeExaminerInstance(prev, u)
			} else {
				byID[u.ID] = u
				order = append(order, u.ID)
			}
		}
	}
	out := make([]ExaminerInstance, 0, len(order))
	for _, id := range order {
		out = append(out, byID[id])
	}
	return out
}

// reloadState reloads durable examiner.json under fileMu so multiple controllers sharing a fleet
// home (e.g. standalone `stet-cloud examiner` and `stet-cloud scale --follow` serialized by the
// fleet lock) always observe each other's rentals and teardowns instead of killing active VMs as
// strays. When a prior write failed (e.dirty), disk is inspected first so recovery NEVER clobbers
// or deletes an active examiner persisted by another controller.
func (e *Examiner) reloadState(tryFlush bool) error {
	e.fileMu.Lock()
	defer e.fileMu.Unlock()
	e.mu.Lock()
	var ownerErr error
	if e.owner == "" {
		if id, err := ensureExaminerOwner(e.home, !e.dryRun); err != nil {
			ownerErr = err
		} else {
			e.owner = id
		}
	}
	if e.home == "" {
		e.loaded = true
		e.mu.Unlock()
		return ownerErr
	}
	dirty := e.dirty
	wasUnreadable := e.diskUnreadable
	lastDisk := e.lastDisk
	memSt := e.cloneStateLocked()
	e.mu.Unlock()

	diskSt, stateErr := readExaminerStateErr(e.home)
	if stateErr != nil {
		e.mu.Lock()
		e.diskUnreadable = true
		e.mu.Unlock()
		if dirty && !tryFlush {
			return ownerErr
		}
		return stateErr
	}
	if dirty {
		curDiskID := diskIDOf(diskSt)
		if curDiskID != lastDisk {
			// A peer controller genuinely moved examiner.json since our last clean sync.
			// Adopt disk's active state and merge any unsaved PendingSpends/Unresolved obligations
			// rather than clobbering the peer's state.
			var merged examinerState
			if diskSt != nil {
				merged = *diskSt
			}
			merged.PendingSpends = mergePendingSpends(merged.PendingSpends, memSt.PendingSpends)
			merged.Unresolved = mergeUnresolvedLists(merged.Unresolved, memSt.Unresolved)
			var basePending []podRecord
			var baseUnresolved []ExaminerInstance
			if diskSt != nil {
				basePending = diskSt.PendingSpends
				baseUnresolved = diskSt.Unresolved
			}
			needWrite := len(merged.PendingSpends) != len(basePending) ||
				len(merged.Unresolved) != len(baseUnresolved)
			var werr error
			if tryFlush && needWrite && !e.dryRun {
				werr = writeExaminerState(e.home, &merged)
			}
			e.mu.Lock()
			e.loaded = true
			e.diskUnreadable = false
			e.lastDisk = curDiskID
			if !needWrite || (tryFlush && werr == nil) {
				e.dirty = false
				if tryFlush && werr == nil {
					e.lastDisk = diskIDOf(&merged)
				}
			}
			changed := e.state.InstanceID != merged.InstanceID ||
				e.state.APIKey != merged.APIKey ||
				e.state.CertPEM != merged.CertPEM
			e.state = merged
			var oldTr *http.Transport
			if changed {
				oldTr = e.proxyTr
				e.ready = false
				e.proxy = nil
				e.proxyTr = nil
				e.upstream = ""
				e.lastProbeErr = ""
			}
			e.mu.Unlock()
			if oldTr != nil {
				oldTr.CloseIdleConnections()
			}
			if werr != nil {
				return werr
			}
			return ownerErr
		}
		// Disk still holds our own stale pre-failure state (no peer moved it): NEVER resurrect
		// stale disk state into memory; keep memSt for ActiveSnapshot, and flush memSt on tryFlush.
		if !tryFlush {
			e.mu.Lock()
			e.diskUnreadable = false
			e.mu.Unlock()
			return ownerErr
		}
		merged := memSt
		if diskSt != nil {
			merged.PendingSpends = mergePendingSpends(memSt.PendingSpends, diskSt.PendingSpends)
			merged.Unresolved = mergeUnresolvedLists(memSt.Unresolved, diskSt.Unresolved)
			if memSt.InstanceID != "" &&
				memSt.InstanceID == diskSt.InstanceID &&
				memSt.APIKey == diskSt.APIKey &&
				memSt.CertPEM == diskSt.CertPEM {
				merged.Price = higherValidRate(merged.Price, diskSt.Price)
				merged.DiskCost = nonNegMax(merged.DiskCost, diskSt.DiskCost)
				est, estFlag, ts, _ := mergeExaminerTransfer(
					merged.TransferDollars, merged.TransferEstimated, merged.transferState(),
					diskSt.TransferDollars, diskSt.TransferEstimated, diskSt.transferState(),
					"", merged.Created, e.now(),
				)
				merged.TransferDollars = est
				merged.TransferEstimated = estFlag
				merged.setTransferState(ts)
				if diskSt.ObservedLiveAt.After(merged.ObservedLiveAt) {
					merged.ObservedLiveAt = diskSt.ObservedLiveAt
				}
			}
		}
		if err := writeExaminerState(e.home, &merged); err != nil {
			e.mu.Lock()
			e.diskUnreadable = false
			e.mu.Unlock()
			return err
		}
		e.mu.Lock()
		if e.state.InstanceID != "" &&
			e.state.InstanceID == merged.InstanceID &&
			e.state.APIKey == merged.APIKey &&
			e.state.CertPEM == merged.CertPEM {
			merged.Price = higherValidRate(merged.Price, e.state.Price)
			merged.DiskCost = nonNegMax(merged.DiskCost, e.state.DiskCost)
			est, estFlag, ts, _ := mergeExaminerTransfer(
				merged.TransferDollars, merged.TransferEstimated, merged.transferState(),
				e.state.TransferDollars, e.state.TransferEstimated, e.state.transferState(),
				"", merged.Created, e.now(),
			)
			merged.TransferDollars = est
			merged.TransferEstimated = estFlag
			merged.setTransferState(ts)
			if e.state.ObservedLiveAt.After(merged.ObservedLiveAt) {
				merged.ObservedLiveAt = e.state.ObservedLiveAt
			}
		}
		e.state = merged
		e.lastDisk = diskIDOf(&merged)
		e.dirty = false
		e.diskUnreadable = false
		e.loaded = true
		e.mu.Unlock()
		return ownerErr
	}
	var next examinerState
	if diskSt != nil {
		next = *diskSt
	}
	var werr error
	needFlushRecovered := false
	needRecoverWrite := false
	needRateWrite := false
	if wasUnreadable && (len(memSt.PendingSpends) > 0 || len(memSt.Unresolved) > 0) {
		var basePending []podRecord
		var baseUnresolved []ExaminerInstance
		if diskSt != nil {
			basePending = diskSt.PendingSpends
			baseUnresolved = diskSt.Unresolved
		}
		next.PendingSpends = mergePendingSpends(next.PendingSpends, memSt.PendingSpends)
		next.Unresolved = mergeUnresolvedLists(next.Unresolved, memSt.Unresolved)
		if len(next.PendingSpends) != len(basePending) || len(next.Unresolved) != len(baseUnresolved) {
			needRecoverWrite = true
		}
	}
	if diskSt != nil && memSt.InstanceID != "" &&
		memSt.InstanceID == diskSt.InstanceID &&
		memSt.APIKey == diskSt.APIKey &&
		memSt.CertPEM == diskSt.CertPEM {
		next.Price = higherValidRate(next.Price, memSt.Price)
		next.DiskCost = nonNegMax(next.DiskCost, memSt.DiskCost)
		est, estFlag, ts, trChanged := mergeExaminerTransfer(
			next.TransferDollars, next.TransferEstimated, next.transferState(),
			memSt.TransferDollars, memSt.TransferEstimated, memSt.transferState(),
			"", next.Created, e.now(),
		)
		next.TransferDollars = est
		next.TransferEstimated = estFlag
		next.setTransferState(ts)
		if memSt.ObservedLiveAt.After(next.ObservedLiveAt) {
			next.ObservedLiveAt = memSt.ObservedLiveAt
		}
		if next.Price > diskSt.Price+1e-9 || next.DiskCost > diskSt.DiskCost+1e-9 || trChanged {
			needRateWrite = true
		}
	}
	if (needRecoverWrite || needRateWrite) && !e.dryRun {
		if tryFlush {
			werr = writeExaminerState(e.home, &next)
			needFlushRecovered = werr != nil
		} else if needRecoverWrite {
			needFlushRecovered = true
		}
	}
	e.mu.Lock()
	e.loaded = true
	e.diskUnreadable = false
	if needFlushRecovered {
		e.dirty = true
		e.lastDisk = diskIDOf(diskSt)
	} else {
		e.lastDisk = diskIDOf(&next)
	}
	changed := e.state.InstanceID != next.InstanceID ||
		e.state.APIKey != next.APIKey ||
		e.state.CertPEM != next.CertPEM
	if !changed && e.state.InstanceID != "" && e.state.InstanceID == next.InstanceID {
		next.Price = higherValidRate(next.Price, e.state.Price)
		next.DiskCost = nonNegMax(next.DiskCost, e.state.DiskCost)
		est, estFlag, ts, _ := mergeExaminerTransfer(
			next.TransferDollars, next.TransferEstimated, next.transferState(),
			e.state.TransferDollars, e.state.TransferEstimated, e.state.transferState(),
			"", next.Created, e.now(),
		)
		next.TransferDollars = est
		next.TransferEstimated = estFlag
		next.setTransferState(ts)
		if e.state.hasBillingHistory() && (!next.hasBillingHistory() || e.state.latestBillingTime().After(next.latestBillingTime())) {
			next.Stopped = e.state.Stopped
			next.Offline = e.state.Offline
			next.Unconfirmed = e.state.Unconfirmed
			next.StoppedAt = e.state.StoppedAt
			next.StoppedSeen = e.state.StoppedSeen
			next.ResumeAt = e.state.ResumeAt
			next.Segments = cloneBillingSegments(e.state.Segments)
			next.ObservedLiveAt = e.state.ObservedLiveAt
			next.DiskCostUnknown = e.state.DiskCostUnknown && !validRate(next.DiskCost) && !next.Offline
		} else {
			if validRate(next.DiskCost) || next.Offline {
				next.DiskCostUnknown = false
			} else if !next.hasBillingHistory() && e.state.DiskCostUnknown {
				next.DiskCostUnknown = true
			}
			if e.state.Unconfirmed && !next.latestBillingTime().After(e.state.latestBillingTime()) {
				next.Unconfirmed = true
			}
			if e.state.ObservedLiveAt.After(next.ObservedLiveAt) {
				next.ObservedLiveAt = e.state.ObservedLiveAt
			}
		}
	}
	e.state = next
	var oldTr *http.Transport
	if changed {
		oldTr = e.proxyTr
		e.ready = false
		e.proxy = nil
		e.proxyTr = nil
		e.upstream = ""
		e.lastProbeErr = ""
	}
	e.mu.Unlock()
	if oldTr != nil {
		oldTr.CloseIdleConnections()
	}
	if werr != nil {
		return werr
	}
	return ownerErr
}

func (e *Examiner) ensureLoaded() error {
	return e.reloadState(false)
}

func (e *Examiner) ownerID() string {
	e.mu.RLock()
	if e.owner != "" {
		id := e.owner
		e.mu.RUnlock()
		return id
	}
	e.mu.RUnlock()
	e.fileMu.Lock()
	defer e.fileMu.Unlock()
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.owner == "" {
		if id, err := ensureExaminerOwner(e.home, !e.dryRun); err == nil {
			e.owner = id
		}
	}
	return e.owner
}

func (e *Examiner) cloneStateLocked() examinerState {
	st := e.state
	st.TransferCharges = cloneTransferCharges(e.state.TransferCharges)
	st.DatedTransfer = cloneDatedTransfer(e.state.DatedTransfer)
	st.Segments = cloneBillingSegments(e.state.Segments)
	st.PendingSpends = clonePendingSpends(e.state.PendingSpends)
	st.Unresolved = cloneExaminerInstances(e.state.Unresolved)
	return st
}

func (e *Examiner) setUnresolved(insts []ExaminerInstance) {
	e.mu.Lock()
	had := len(e.state.Unresolved) > 0
	prevByID := map[string]ExaminerInstance{}
	for _, p := range e.state.Unresolved {
		if p.ID != "" {
			prevByID[p.ID] = p
		}
	}
	merged := make([]ExaminerInstance, 0, len(insts))
	for _, cur := range insts {
		if prev, ok := prevByID[cur.ID]; ok {
			cur = mergeExaminerInstance(prev, cur)
		}
		merged = append(merged, cur)
	}
	e.state.Unresolved = merged
	shouldSave := e.loaded && (had || len(merged) > 0)
	st := e.cloneStateLocked()
	e.mu.Unlock()
	if shouldSave {
		if err := e.saveState(&st); err != nil {
			e.say("warning: could not persist unresolved examiner state in examiner.json: %v", err)
		}
	}
}

func examinerObservedRate(savedPrice, savedDisk float64, inst ExaminerInstance) (price, disk float64) {
	disk = max(0, savedDisk)
	origDisk := max(0, inst.DiskCost)
	if nonNegFinite(inst.DiskCost) && inst.DiskCost > disk {
		disk = inst.DiskCost
	}
	price = higherValidRate(savedPrice, inst.Price)
	if validRate(inst.BasePrice) {
		price = higherValidRate(price, inst.BasePrice+disk)
	} else if inst.PartialRate && validRate(inst.Price) {
		price = higherValidRate(price, inst.Price+max(0, disk-origDisk))
	}
	return price, disk
}

func mergeExaminerInstance(prev, cur ExaminerInstance) ExaminerInstance {
	if cur.Label == "" {
		cur.Label = prev.Label
	}
	if !prev.Created.IsZero() && (cur.Created.IsZero() || prev.Created.Before(cur.Created)) {
		cur.Created = prev.Created
	}
	cur.Price, cur.DiskCost = examinerObservedRate(prev.Price, prev.DiskCost, cur)
	if cur.RateConflict {
		cur.PartialRate = true
	} else if cur.PartialRate && !prev.PartialRate && validRate(prev.Price) {
		cur.PartialRate = false
	}
	prevTerm := (prev.State == "ended" || prev.State == "gone") && !prev.ObservedLiveAt.IsZero()
	curTerm := cur.State == "ended" || cur.State == "gone"
	curNewer := cur.hasBillingHistory() && (!prev.hasBillingHistory() || !prev.latestBillingTime().After(cur.latestBillingTime()))
	if validRate(cur.DiskCost) || cur.Offline {
		cur.DiskCostUnknown = false
	} else if !curNewer && !cur.DiskCostUnknown && prev.DiskCostUnknown {
		cur.DiskCostUnknown = true
	}
	at := cur.latestBillingTime()
	if at.IsZero() {
		at = prev.latestBillingTime()
	}
	if at.IsZero() {
		at = cur.Created
	}
	est, estFlag, ts, _ := mergeExaminerInstanceTransfer(
		prev.TransferDollars, prev.TransferEstimated, prev.transferState(),
		cur, cur.Created, at,
	)
	cur.TransferDollars = est
	cur.TransferEstimated = estFlag
	cur.setTransferState(ts)
	if prevTerm {
		// Once a contract has a confirmed terminal observation timestamp, preserve terminal state
		// and the earliest confirmed terminal end time instead of inflating on later polls or
		// reverting to a stale non-terminal snapshot.
		cur.State = "ended"
		cur.Unconfirmed = false
		if !curTerm || cur.ObservedLiveAt.IsZero() || prev.ObservedLiveAt.Before(cur.ObservedLiveAt) {
			cur.ObservedLiveAt = prev.ObservedLiveAt
			if prev.hasBillingHistory() {
				cur.Stopped = prev.Stopped
				cur.Offline = prev.Offline
				cur.StoppedAt = prev.StoppedAt
				cur.StoppedSeen = prev.StoppedSeen
				cur.ResumeAt = prev.ResumeAt
				cur.Segments = cloneBillingSegments(prev.Segments)
			}
		} else {
			cur.Segments = cloneBillingSegments(cur.Segments)
		}
		return cur
	}
	if curTerm {
		cur.State = "ended"
		cur.Unconfirmed = false
		if !cur.hasBillingHistory() && prev.hasBillingHistory() {
			cur.Stopped = prev.Stopped
			cur.Offline = prev.Offline
			cur.StoppedAt = prev.StoppedAt
			cur.StoppedSeen = prev.StoppedSeen
			cur.ResumeAt = prev.ResumeAt
			cur.Segments = cloneBillingSegments(prev.Segments)
		} else {
			cur.Segments = cloneBillingSegments(cur.Segments)
		}
		return cur
	}
	switch {
	case cur.hasBillingHistory() && (!prev.hasBillingHistory() || !prev.latestBillingTime().After(cur.latestBillingTime())):
		freshStatelessStop := len(cur.Segments) == 0 ||
			(len(cur.Segments) == 1 && !cur.Segments[0].Stopped && !cur.Created.IsZero() &&
				cur.Segments[0].Start.Equal(cur.Created) && cur.Segments[0].End.Equal(cur.StoppedAt))
		if prev.hasBillingHistory() && prev.Stopped && cur.Stopped && prev.Offline == cur.Offline &&
			freshStatelessStop && cur.ResumeAt.IsZero() && !prev.StoppedAt.IsZero() && cur.StoppedAt.After(prev.StoppedAt) {
			// Repeated stopped/offline observation constructed without prior segment history:
			// preserve the start of the open stopped/offline interval and prior segments while
			// advancing StoppedSeen to the latest confirmed observation.
			cur.StoppedAt = prev.StoppedAt
			if prev.StoppedSeen.After(cur.StoppedSeen) {
				cur.StoppedSeen = prev.StoppedSeen
			}
			cur.Segments = cloneBillingSegments(prev.Segments)
		} else {
			cur.Segments = cloneBillingSegments(cur.Segments)
		}
	case prev.hasBillingHistory() && !cur.hasBillingHistory() && !cur.Unconfirmed && cur.State != "" && !cur.ObservedLiveAt.IsZero() && !prev.latestBillingTime().After(cur.ObservedLiveAt):
		observeExaminerPoll(&prev, nil, &cur, cur.ObservedLiveAt)
	case prev.hasBillingHistory():
		cur.Stopped = prev.Stopped
		cur.Offline = prev.Offline
		if prev.latestBillingTime().After(cur.latestBillingTime()) {
			cur.Unconfirmed = prev.Unconfirmed
			if prev.State != "" {
				cur.State = prev.State
			}
		} else {
			cur.Unconfirmed = cur.Unconfirmed || prev.Unconfirmed
		}
		cur.StoppedAt = prev.StoppedAt
		cur.StoppedSeen = prev.StoppedSeen
		cur.ResumeAt = prev.ResumeAt
		cur.Segments = cloneBillingSegments(prev.Segments)
		cur.ObservedLiveAt = prev.ObservedLiveAt
	default:
		if prev.ObservedLiveAt.After(cur.ObservedLiveAt) {
			cur.ObservedLiveAt = prev.ObservedLiveAt
		}
	}
	return cur
}

// updateUnresolved refreshes persisted Unresolved after a partial pass (like EnforceTimeout) that
// only attempts teardown on expired instances: removes instances no longer listed or confirmed
// ended, and upserts any owned instances whose EndExaminer just failed.
func (e *Examiner) updateUnresolved(owned []ExaminerInstance, ended map[string]bool, failed []ExaminerInstance) {
	listed := map[string]ExaminerInstance{}
	for _, inst := range owned {
		listed[inst.ID] = inst
	}
	e.mu.Lock()
	had := len(e.state.Unresolved) > 0
	byID := map[string]ExaminerInstance{}
	for _, prev := range e.state.Unresolved {
		if ended[prev.ID] {
			continue
		}
		if cur, ok := listed[prev.ID]; ok {
			byID[prev.ID] = mergeExaminerInstance(prev, cur)
		}
	}
	for _, inst := range failed {
		if prev, ok := byID[inst.ID]; ok {
			byID[inst.ID] = mergeExaminerInstance(prev, inst)
		} else {
			byID[inst.ID] = inst
		}
	}
	next := make([]ExaminerInstance, 0, len(byID))
	for _, inst := range byID {
		next = append(next, inst)
	}
	e.state.Unresolved = next
	shouldSave := e.loaded && (had || len(next) > 0)
	st := e.cloneStateLocked()
	e.mu.Unlock()
	if shouldSave {
		if err := e.saveState(&st); err != nil {
			e.say("warning: could not persist unresolved examiner state in examiner.json: %v", err)
		}
	}
}

// ActiveSnapshot reports the live count, hourly price, and accrued spend today (UTC) of any
// active examiner, pre-rental reservation, or unresolved owned orphan managed by this controller
// (plus any terminal charges pending durable flush to spent.jsonl). Returns a non-nil error if
// examiner.json / examiner-owner cannot be read cleanly.
func (e *Examiner) StateSnapshot() (*examinerState, error) {
	if e == nil {
		return nil, nil
	}
	if err := e.ensureLoaded(); err != nil {
		return nil, err
	}
	e.mu.RLock()
	st := e.cloneStateLocked()
	e.mu.RUnlock()
	if examinerStateEmpty(&st) {
		return nil, nil
	}
	return &st, nil
}

func (e *Examiner) ActiveSnapshot(now time.Time) (live int, hourly float64, accrued float64, err error) {
	return e.ActiveSnapshotWithDatedResolved(now, nil, nil)
}

func (e *Examiner) ActiveSnapshotWithDated(now time.Time, datedFor func(id string) map[string]dayTransferCharge) (live int, hourly float64, accrued float64, err error) {
	return e.ActiveSnapshotWithDatedResolved(now, datedFor, nil)
}

func (e *Examiner) ActiveSnapshotWithDatedResolved(
	now time.Time,
	datedFor func(id string) map[string]dayTransferCharge,
	resolveLabel func(label string) string,
) (live int, hourly float64, accrued float64, err error) {
	return e.ActiveSnapshotWithDatedResolvedExtra(now, datedFor, resolveLabel, nil)
}

func (e *Examiner) ActiveSnapshotWithDatedResolvedExtra(
	now time.Time,
	datedFor func(id string) map[string]dayTransferCharge,
	resolveLabel func(label string) string,
	extra []ExaminerInstance,
) (live int, hourly float64, accrued float64, err error) {
	if e == nil {
		return 0, 0, 0, nil
	}
	if err := e.ensureLoaded(); err != nil {
		return 0, 0, 0, err
	}
	e.mu.RLock()
	st := e.cloneStateLocked()
	e.mu.RUnlock()
	live, hourly, accrued = snapshotFromStateWithDatedResolvedExtra(st, e.home, now, e.cfg.Timeout, e.cfg.MaxPrice, datedFor, resolveLabel, extra)
	return live, hourly, accrued, nil
}

func (e *Examiner) isBooting() bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.state.InstanceID != "" && !e.ready
}

// roundNeedingExam returns the ID of the first open round whose exam has not been posted yet.
func roundNeedingExam(w *Work) string {
	if w == nil {
		return ""
	}
	for _, r := range w.Rounds {
		if r.ExamAt == 0 {
			return r.ID
		}
	}
	return ""
}

func randomAPIKey() (string, error) { return randomHex(32) }

func (e *Examiner) noteProbeIssue(msg string) {
	if msg == "" {
		return
	}
	e.mu.Lock()
	changed := e.lastProbeErr != msg
	if changed {
		e.lastProbeErr = msg
	}
	e.mu.Unlock()
	if changed {
		e.say("examiner HTTPS probe issue: %s", msg)
	}
}

// probeModels verifies over peer-verified pinned TLS that the remote vLLM server responds 200 to
// GET /v1/models with Bearer auth and is serving the exact pinned model@revision.
func (e *Examiner) probeModels(ctx context.Context, upstream, apiKey, certPEM string) bool {
	u, err := url.Parse(upstream)
	if err != nil || u.Scheme != "https" {
		return false
	}
	tlsCfg, err := examinerTLSConfig([]byte(certPEM), e.now)
	if err != nil {
		e.noteProbeIssue(err.Error())
		return false
	}
	tr := &http.Transport{
		Proxy:               http.ProxyFromEnvironment,
		DialContext:         (&net.Dialer{Timeout: 10 * time.Second}).DialContext,
		TLSClientConfig:     tlsCfg,
		TLSHandshakeTimeout: 10 * time.Second,
	}
	defer tr.CloseIdleConnections()
	cl := &http.Client{Timeout: 10 * time.Second, Transport: tr}
	req, err := http.NewRequestWithContext(ctx, "GET", strings.TrimRight(upstream, "/")+"/v1/models", nil)
	if err != nil {
		return false
	}
	req.Header.Set("Authorization", "Bearer "+apiKey)
	resp, err := cl.Do(req)
	if err != nil {
		es := err.Error()
		if strings.Contains(es, "x509:") || strings.Contains(es, "tls:") || strings.Contains(es, "pinned instance certificate") {
			e.noteProbeIssue(es)
		}
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		e.noteProbeIssue(fmt.Sprintf("%s/v1/models returned HTTP %d", upstream, resp.StatusCode))
		return false
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return false
	}
	var out struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if json.Unmarshal(raw, &out) != nil {
		e.noteProbeIssue(fmt.Sprintf("%s/v1/models returned invalid JSON", upstream))
		return false
	}
	wantID := e.cfg.Model
	if e.cfg.Revision != "" {
		wantID = e.cfg.Model + "@" + e.cfg.Revision
	}
	for _, m := range out.Data {
		if m.ID == wantID {
			e.mu.Lock()
			e.lastProbeErr = ""
			e.mu.Unlock()
			return true
		}
	}
	e.noteProbeIssue(fmt.Sprintf("%s/v1/models missing expected model %q", upstream, wantID))
	return false
}

func (e *Examiner) setBlockedHourly(price float64) {
	if e == nil {
		return
	}
	if !validRate(price) {
		price = 0
	}
	e.mu.Lock()
	e.blockedHourlyNeed = price
	e.mu.Unlock()
}

func (e *Examiner) blockedHourly() float64 {
	if e == nil {
		return 0
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.blockedHourlyNeed
}

func cheapestValidExaminerOffer(offers []ExaminerOffer, maxPrice, maxTransfer float64) float64 {
	best := 0.0
	for _, off := range offers {
		if _, blocked := blockedRegion(off.Region); blocked {
			continue
		}
		if !validRate(off.Price) {
			continue
		}
		if maxTransfer >= 0 && nonNegMax(off.TransferDollars, 0) > maxTransfer+1e-9 {
			continue
		}
		eff := off.effectiveHourly()
		if maxPrice > 0 && eff > maxPrice+1e-9 {
			continue
		}
		if best == 0 || eff < best {
			best = eff
		}
	}
	return best
}

func spentHasExaminerErr(home, id string) (bool, error) {
	if home == "" || id == "" {
		return false, nil
	}
	sum, err := readSpentFile(filepath.Join(home, "spent.jsonl"))
	if err != nil {
		return false, err
	}
	return sum.byExaminerID[id], nil
}

func spentHasExaminer(home, id string) bool {
	has, err := spentHasExaminerErr(home, id)
	return err == nil && has
}

func (e *Examiner) recordSpend(rec podRecord) (bool, error) {
	if e.onSpent == nil || rec.ID == "" {
		return false, nil
	}
	e.fileMu.Lock()
	defer e.fileMu.Unlock()
	if e.recorded == nil {
		e.recorded = map[string]bool{}
	}
	if e.recorded[rec.ID] {
		return false, nil
	}
	has, err := spentHasExaminerErr(e.home, rec.ID)
	if err != nil {
		return false, err
	}
	if has {
		e.recorded[rec.ID] = true
		return false, nil
	}
	if err := e.onSpent(rec); err != nil {
		return false, err
	}
	e.recorded[rec.ID] = true
	return true, nil
}

func (e *Examiner) queuePendingSpend(rec podRecord) {
	if rec.ID == "" {
		return
	}
	e.mu.Lock()
	for i := range e.state.PendingSpends {
		if e.state.PendingSpends[i].ID == rec.ID {
			// Preserve the first recorded terminal End timestamp instead of inflating it on retries.
			e.mu.Unlock()
			return
		}
	}
	e.state.PendingSpends = append(e.state.PendingSpends, rec)
	st := e.cloneStateLocked()
	e.mu.Unlock()
	if err := e.saveState(&st); err != nil {
		e.say("warning: could not persist pending examiner spend in examiner.json: %v", err)
	}
}

func (e *Examiner) flushPendingSpends() error {
	_, err := e.flushPendingSpendsRecords()
	return err
}

func (e *Examiner) flushPendingSpendsRecords() ([]podRecord, error) {
	if e.onSpent == nil || e.dryRun {
		return nil, nil
	}
	e.mu.RLock()
	pending := append([]podRecord(nil), e.state.PendingSpends...)
	e.mu.RUnlock()
	if len(pending) == 0 {
		return nil, nil
	}
	var keep []podRecord
	var flushedRecs []podRecord
	var firstErr error
	for _, rec := range pending {
		if spentHasExaminer(e.home, rec.ID) {
			continue
		}
		if !validRate(rec.Cost) {
			rec.Cost = e.fallbackHourlyRate()
		}
		wrote, err := e.recordSpend(rec)
		if err != nil {
			keep = append(keep, rec)
			if firstErr == nil {
				firstErr = fmt.Errorf("recording examiner spend for %s: %w", rec.ID, err)
			}
			continue
		}
		if wrote {
			flushedRecs = append(flushedRecs, rec)
		}
	}
	if len(keep) == len(pending) {
		return flushedRecs, firstErr
	}
	flushed := map[string]bool{}
	for _, rec := range pending {
		flushed[rec.ID] = true
	}
	for _, rec := range keep {
		delete(flushed, rec.ID)
	}
	e.mu.Lock()
	var next []podRecord
	for _, rec := range e.state.PendingSpends {
		if !flushed[rec.ID] {
			next = append(next, rec)
		}
	}
	e.state.PendingSpends = next
	st := e.cloneStateLocked()
	e.mu.Unlock()
	if err := e.saveState(&st); err != nil && firstErr == nil {
		firstErr = err
	}
	return flushedRecs, firstErr
}

// ensureClosingTracked durably records an owned examiner instance's contract ID and accounting
// inputs into examiner.json's Unresolved list BEFORE DELETE so a crash during teardown or
// post-delete billing can never lose the contract's spend. When the closing instance is a
// materialized PendingRent reservation (InstanceID == "", PendingRent == true, matching
// ReservedLabel), it atomically promotes PendingRent -> InstanceID in the same saveState write so
// a crash right after DELETE never leaves both PendingRent and Unresolved on disk (preventing
// double-counting and permanent reservation deadlock on restart). Best-effort: never blocks DELETE.
func (e *Examiner) ensureClosingTracked(inst ExaminerInstance, saved *examinerState, matchesSaved, hadUnresolved bool, now time.Time, loadErr error) error {
	if e.dryRun || e.onSpent == nil || inst.ID == "" {
		return nil
	}
	promotePending := matchesSaved && saved != nil && saved.InstanceID == "" && saved.PendingRent && saved.ReservedLabel != "" && inst.Label == saved.ReservedLabel
	savedAlreadyTracked := false
	if saved != nil {
		if _, ok := findUnresolved(saved.Unresolved, inst.ID); ok {
			savedAlreadyTracked = true
		}
		if !savedAlreadyTracked {
			for _, p := range saved.PendingSpends {
				if p.ID == inst.ID {
					savedAlreadyTracked = true
					break
				}
			}
		}
	}
	if !promotePending && savedAlreadyTracked {
		return nil
	}
	instCopy := inst
	if matchesSaved && saved != nil {
		if instCopy.Created.IsZero() && !saved.Created.IsZero() {
			instCopy.Created = saved.Created
		}
		instCopy.Price, instCopy.DiskCost = examinerObservedRate(saved.Price, saved.DiskCost, instCopy)
		mergeSavedTransferIntoInstance(*saved, &instCopy, now)
	} else if !hadUnresolved {
		normalizeFreshExaminerTransfer(&instCopy, now)
	}
	e.mu.Lock()
	promoteLocked := matchesSaved && e.state.InstanceID == "" && e.state.PendingRent && e.state.ReservedLabel != "" && instCopy.Label == e.state.ReservedLabel
	inUnresolved := false
	for _, u := range e.state.Unresolved {
		if u.ID == instCopy.ID {
			inUnresolved = true
			break
		}
	}
	inPending := false
	for _, p := range e.state.PendingSpends {
		if p.ID == instCopy.ID {
			inPending = true
			break
		}
	}
	if !promoteLocked && (inUnresolved || inPending) {
		e.mu.Unlock()
		return nil
	}
	if promoteLocked {
		start := e.state.Created
		if start.IsZero() {
			start = instCopy.Created
		}
		e.state.InstanceID = instCopy.ID
		e.state.PendingRent = false
		e.state.ReservedLabel = ""
		if e.state.Created.IsZero() && !instCopy.Created.IsZero() {
			e.state.Created = instCopy.Created
		}
		e.state.Price, e.state.DiskCost = examinerObservedRate(e.state.Price, e.state.DiskCost, instCopy)
		eEst, eEstFlag, eTS, _ := mergeExaminerTransfer(
			e.state.TransferDollars, e.state.TransferEstimated, e.state.transferState(),
			instCopy.TransferDollars, instCopy.TransferEstimated, instCopy.transferState(),
			instCopy.State, start, now,
		)
		e.state.TransferDollars = eEst
		e.state.TransferEstimated = eEstFlag
		e.state.setTransferState(eTS)
	}
	if !inUnresolved && !inPending {
		e.state.Unresolved = append(e.state.Unresolved, instCopy)
	}
	st := e.cloneStateLocked()
	e.mu.Unlock()
	if saved != nil {
		if promoteLocked {
			saved.InstanceID = st.InstanceID
			saved.PendingRent = false
			saved.ReservedLabel = ""
			saved.Created = st.Created
			saved.Price = st.Price
			saved.DiskCost = st.DiskCost
			saved.TransferDollars = st.TransferDollars
			saved.TransferEstimated = st.TransferEstimated
			saved.setTransferState(st.transferState())
		}
		saved.Unresolved = cloneExaminerInstances(st.Unresolved)
	}
	if loadErr == nil {
		if err := e.saveState(&st); err != nil {
			e.say("warning: could not checkpoint closing examiner GPU (machine %s) before teardown: %v", inst.ID, err)
			return fmt.Errorf("checkpointing closing examiner GPU %s: %w", inst.ID, err)
		}
	}
	return nil
}

// recordClosingPending durably saves an acknowledged terminal examiner record (stamped with the
// exact DELETE-acknowledged end timestamp) into examiner.json's PendingSpends immediately after
// EndExaminer returns nil and BEFORE post-delete billing runs, while removing the contract from
// Unresolved and clearing active saved fields if matchesSaved is true. If examiner.json cannot be
// written (e.g. unwritable fleet directory) or was unreadable on load, falls back immediately to
// appending the acknowledged terminal record to the spend journal (spent.jsonl) BEFORE waiting on
// billing so a crash/interruption during billing never loses the contract ID or spend, while still
// surfacing the checkpoint failure error.
func (e *Examiner) recordClosingPending(saved *examinerState, rec podRecord, matchesSaved bool, loadErr error) (flushedToJournal bool, err error) {
	if e.dryRun {
		return false, nil
	}
	e.mu.Lock()
	var oldTr *http.Transport
	if e.onSpent != nil && rec.ID != "" && !spentHasExaminer(e.home, rec.ID) {
		dup := false
		for i := range e.state.PendingSpends {
			if e.state.PendingSpends[i].ID == rec.ID {
				dup = true
				break
			}
		}
		if !dup {
			e.state.PendingSpends = append(e.state.PendingSpends, rec)
		}
	}
	if rec.ID != "" && len(e.state.Unresolved) > 0 {
		kept := make([]ExaminerInstance, 0, len(e.state.Unresolved))
		for _, u := range e.state.Unresolved {
			if u.ID != rec.ID {
				kept = append(kept, u)
			}
		}
		e.state.Unresolved = kept
	}
	if matchesSaved {
		oldTr = e.proxyTr
		pending := clonePendingSpends(e.state.PendingSpends)
		unresolved := cloneExaminerInstances(e.state.Unresolved)
		e.state = examinerState{PendingSpends: pending, Unresolved: unresolved}
		e.ready = false
		e.proxy = nil
		e.proxyTr = nil
		e.upstream = ""
		e.lastProbeErr = ""
	}
	st := e.cloneStateLocked()
	e.mu.Unlock()
	if oldTr != nil {
		oldTr.CloseIdleConnections()
	}
	if saved != nil {
		if matchesSaved {
			*saved = examinerState{
				PendingSpends: clonePendingSpends(st.PendingSpends),
				Unresolved:    cloneExaminerInstances(st.Unresolved),
			}
		} else {
			saved.PendingSpends = clonePendingSpends(st.PendingSpends)
			saved.Unresolved = cloneExaminerInstances(st.Unresolved)
		}
	}
	var saveErr error
	if loadErr == nil {
		saveErr = e.saveState(&st)
	}
	if saveErr != nil || loadErr != nil {
		if e.onSpent != nil && rec.ID != "" {
			wrote, jerr := e.recordSpend(rec)
			if jerr == nil {
				flushedToJournal = wrote
				e.mu.Lock()
				var kept []podRecord
				for _, p := range e.state.PendingSpends {
					if p.ID != rec.ID {
						kept = append(kept, p)
					}
				}
				e.state.PendingSpends = kept
				e.mu.Unlock()
				if saved != nil {
					var sKept []podRecord
					for _, p := range saved.PendingSpends {
						if p.ID != rec.ID {
							sKept = append(sKept, p)
						}
					}
					saved.PendingSpends = sKept
				}
			} else if saveErr != nil {
				saveErr = fmt.Errorf("checkpointing ended examiner GPU %s (%v) and fallback spend journal write failed: %w", rec.ID, saveErr, jerr)
			} else {
				saveErr = fmt.Errorf("fallback spend journal write for ended examiner GPU %s failed: %w", rec.ID, jerr)
			}
		}
		if saveErr != nil {
			e.say("warning: could not checkpoint ended examiner GPU (machine %s): %v", rec.ID, saveErr)
			return flushedToJournal, fmt.Errorf("checkpointing ended examiner GPU %s: %w", rec.ID, saveErr)
		}
	}
	return flushedToJournal, nil
}

func (e *Examiner) recordEndedAt(id, label string, price float64, start, end time.Time, roundID, why string) error {
	_, err := e.recordEndedAtFull(id, label, price, 0, start, end, roundID, why)
	return err
}

func (e *Examiner) recordEndedAtDollars(id, label string, price float64, start, end time.Time, roundID, why string) (float64, error) {
	return e.recordEndedAtFull(id, label, price, 0, start, end, roundID, why)
}

func (e *Examiner) recordEndedAtFull(id, label string, price, transferDollars float64, start, end time.Time, roundID, why string) (float64, error) {
	return e.recordEndedWithTransfer(id, label, price, transferDollars, transferDollars > 0, transferState{}, start, end, roundID, why)
}

func (e *Examiner) recordEndedWithTransfer(id, label string, price, transferDollars float64, transferEst bool, ts transferState, start, end time.Time, roundID, why string) (float64, error) {
	return e.recordEndedWithBilling(id, label, price, 0, false, transferDollars, transferEst, ts, start, end, end, false, false, false, time.Time{}, time.Time{}, time.Time{}, nil, false, roundID, why)
}

func (e *Examiner) buildEndedRecord(
	id, label string,
	price, diskCost float64,
	diskCostUnknown bool,
	transferDollars float64,
	transferEst bool,
	ts transferState,
	start, alive, end time.Time,
	stopped, offline, unconfirmed bool,
	stoppedAt, stoppedSeen, resumeAt time.Time,
	segments []billingSegment,
	missing bool,
	roundID, why string,
) podRecord {
	if id == "" {
		return podRecord{}
	}
	if start.IsZero() || start.After(end) {
		start = end
	}
	if alive.IsZero() || alive.Before(start) {
		alive = start
	}
	if alive.After(end) {
		alive = end
	}
	if roundID == "" {
		roundID = examinerLabelRound(label, e.ownerID())
	}
	if !validRate(price) {
		// Never write a $0.00 spend record or deadlock future autoscaling when the provider omits
		// a stray instance's hourly rate: record conservatively at the configured max-price cap.
		price = e.fallbackHourlyRate()
		if why != "" {
			why += " (provider rate unavailable; estimated at max price)"
		} else {
			why = "provider rate unavailable; estimated at max price"
		}
	}
	fixed := nonNegMax(transferDollars, 0)
	rec := podRecord{
		ID: id, Market: "vast", Handle: examinerLabelPrefix, GPU: "RTX 5090",
		Cloud: "verified", Cost: price, DiskCost: max(0, diskCost), DiskCostUnknown: diskCostUnknown && !validRate(diskCost),
		FixedCost: fixed, FixedCostEstimated: transferEst || fixed > 0,
		Start: start, Alive: alive, Stopped: stopped, Offline: offline,
		StoppedAt: stoppedAt, StoppedSeen: stoppedSeen, ResumeAt: resumeAt,
		Segments: cloneBillingSegments(segments), End: end,
		For: "examiner", Round: roundID, Why: why,
	}
	if rec.Stopped {
		if missing || !examinerStopConfirmed(rec.Stopped, unconfirmed, rec.StoppedSeen, end) {
			rec.markLiveAt(end, time.Time{})
		} else {
			rec.markStoppedStateAt(end, time.Time{}, rec.Offline)
		}
	} else {
		rec.Alive = end
	}
	rec.End = end
	rec.setTransferState(ts.clone())
	return rec
}

func (e *Examiner) recordEndedWithBilling(
	id, label string,
	price, diskCost float64,
	diskCostUnknown bool,
	transferDollars float64,
	transferEst bool,
	ts transferState,
	start, alive, end time.Time,
	stopped, offline, unconfirmed bool,
	stoppedAt, stoppedSeen, resumeAt time.Time,
	segments []billingSegment,
	missing bool,
	roundID, why string,
) (float64, error) {
	if id == "" {
		return 0, nil
	}
	if !validRate(price) && e.onSpent != nil && spentHasExaminer(e.home, id) {
		return 0, nil
	}
	rec := e.buildEndedRecord(
		id, label, price, diskCost, diskCostUnknown,
		transferDollars, transferEst, ts, start, alive, end,
		stopped, offline, unconfirmed, stoppedAt, stoppedSeen, resumeAt, segments,
		missing, roundID, why,
	)
	now := e.now()
	windowEnd := now
	if end.After(windowEnd) {
		windowEnd = end
	}
	todayDollars := rec.dollarsBetween(startOfDay(now), windowEnd)
	if e.onSpent == nil {
		return todayDollars, nil
	}
	wrote, err := e.recordSpend(rec)
	if err != nil {
		e.queuePendingSpend(rec)
		return todayDollars, fmt.Errorf("recording examiner spend for %s: %w", id, err)
	}
	if !wrote {
		return 0, nil
	}
	return todayDollars, nil
}

func (e *Examiner) buildEndedFromInstance(inst ExaminerInstance, fallbackStart time.Time, fallbackPrice float64, endedAt time.Time, roundID, why string) podRecord {
	start := inst.Created
	if !fallbackStart.IsZero() && (start.IsZero() || start.After(fallbackStart)) {
		start = fallbackStart
	}
	price := higherValidRate(inst.Price, fallbackPrice)
	est := nonNegMax(inst.TransferDollars, 0)
	estFlag := inst.TransferEstimated || est > 0
	ts := inst.transferState()
	if inst.State == "starting" {
		ts.clearUnconfirmedZero(estFlag)
	}
	return e.buildEndedRecord(
		inst.ID, inst.Label, price, inst.DiskCost, inst.DiskCostUnknown,
		est, estFlag, ts, start, inst.ObservedLiveAt, endedAt,
		inst.Stopped, inst.Offline, inst.Unconfirmed, inst.StoppedAt, inst.StoppedSeen, inst.ResumeAt, inst.Segments,
		false, roundID, why,
	)
}

func (e *Examiner) buildEndedFromMissingSaved(saved examinerState, endedAt time.Time, why string) podRecord {
	if saved.InstanceID == "" {
		return podRecord{}
	}
	created := saved.Created
	obs := saved.ObservedLiveAt
	price := saved.Price
	diskCost := saved.DiskCost
	diskCostUnknown := saved.DiskCostUnknown
	stopped := saved.Stopped
	offline := saved.Offline
	stoppedAt := saved.StoppedAt
	stoppedSeen := saved.StoppedSeen
	resumeAt := saved.ResumeAt
	segments := saved.Segments
	transfer := nonNegMax(saved.TransferDollars, 0)
	transferEst := saved.TransferEstimated || transfer > 0
	ts := saved.transferState()
	if u, ok := findUnresolved(saved.Unresolved, saved.InstanceID); ok {
		if created.IsZero() && !u.Created.IsZero() {
			created = u.Created
		}
		price = higherValidRate(price, u.Price)
		diskCost = nonNegMax(diskCost, u.DiskCost)
		if u.hasBillingHistory() && (!saved.hasBillingHistory() || !saved.latestBillingTime().After(u.latestBillingTime())) {
			obs = u.ObservedLiveAt
			stopped = u.Stopped
			offline = u.Offline
			stoppedAt = u.StoppedAt
			stoppedSeen = u.StoppedSeen
			resumeAt = u.ResumeAt
			segments = u.Segments
			diskCostUnknown = u.DiskCostUnknown && !validRate(diskCost) && !offline
		} else {
			if validRate(diskCost) || offline {
				diskCostUnknown = false
			} else if !saved.hasBillingHistory() && u.DiskCostUnknown {
				diskCostUnknown = true
			}
			if u.ObservedLiveAt.After(obs) {
				obs = u.ObservedLiveAt
			}
		}
		transfer, transferEst, ts, _ = mergeExaminerTransfer(
			transfer, transferEst, ts,
			u.TransferDollars, u.TransferEstimated, u.transferState(),
			u.State, created, endedAt,
		)
	}
	ts.clearUnconfirmedZero(transferEst)
	start := created
	if start.IsZero() || start.After(endedAt) {
		start = endedAt
	}
	end := examinerAccrualEnd(created, obs, endedAt, e.cfg.Timeout)
	return e.buildEndedRecord(
		saved.InstanceID, saved.ReservedLabel, price, diskCost, diskCostUnknown,
		transfer, transferEst, ts, start, obs, end,
		stopped, offline, true, stoppedAt, stoppedSeen, resumeAt, segments,
		true, saved.RoundID, why,
	)
}

func (e *Examiner) buildEndedFromMissingInstance(inst ExaminerInstance, endedAt time.Time, why string) podRecord {
	if inst.ID == "" {
		return podRecord{}
	}
	start := inst.Created
	if start.IsZero() || start.After(endedAt) {
		start = endedAt
	}
	end := examinerAccrualEnd(inst.Created, inst.ObservedLiveAt, endedAt, e.cfg.Timeout)
	est := nonNegMax(inst.TransferDollars, 0)
	estFlag := inst.TransferEstimated || est > 0
	ts := inst.transferState()
	ts.clearUnconfirmedZero(estFlag)
	return e.buildEndedRecord(
		inst.ID, inst.Label, inst.Price, inst.DiskCost, inst.DiskCostUnknown,
		est, estFlag, ts, start, inst.ObservedLiveAt, end,
		inst.Stopped, inst.Offline, true, inst.StoppedAt, inst.StoppedSeen, inst.ResumeAt, inst.Segments,
		true, "", why,
	)
}

func (e *Examiner) recordEnded(inst ExaminerInstance, fallbackStart time.Time, fallbackPrice float64, roundID, why string) error {
	_, err := e.recordEndedDollars(inst, fallbackStart, fallbackPrice, roundID, why)
	return err
}

func (e *Examiner) recordEndedDollars(inst ExaminerInstance, fallbackStart time.Time, fallbackPrice float64, roundID, why string) (float64, error) {
	now := e.now()
	start := inst.Created
	if !fallbackStart.IsZero() && (start.IsZero() || start.After(fallbackStart)) {
		start = fallbackStart
	}
	price := higherValidRate(inst.Price, fallbackPrice)
	est := nonNegMax(inst.TransferDollars, 0)
	estFlag := inst.TransferEstimated || est > 0
	ts := inst.transferState()
	if inst.State == "starting" {
		ts.clearUnconfirmedZero(estFlag)
	}
	return e.recordEndedWithBilling(
		inst.ID, inst.Label, price, inst.DiskCost, inst.DiskCostUnknown,
		est, estFlag, ts, start, inst.ObservedLiveAt, now,
		inst.Stopped, inst.Offline, inst.Unconfirmed, inst.StoppedAt, inst.StoppedSeen, inst.ResumeAt, inst.Segments,
		false, roundID, why,
	)
}

// recordMissingSaved records a bounded, idempotent terminal spend charge for a saved examiner
// instance that vanished from the provider (e.g. terminated by its container-side TTL watchdog
// or ended during a controller outage) so accrued spend never vanishes from daily budget totals.
func (e *Examiner) recordMissingSaved(saved examinerState, why string) error {
	_, err := e.recordMissingSavedDollars(saved, why)
	return err
}

func (e *Examiner) recordMissingSavedDollars(saved examinerState, why string) (float64, error) {
	if saved.InstanceID == "" || e.dryRun {
		return 0, nil
	}
	now := e.now()
	created := saved.Created
	obs := saved.ObservedLiveAt
	price := saved.Price
	diskCost := saved.DiskCost
	diskCostUnknown := saved.DiskCostUnknown
	stopped := saved.Stopped
	offline := saved.Offline
	stoppedAt := saved.StoppedAt
	stoppedSeen := saved.StoppedSeen
	resumeAt := saved.ResumeAt
	segments := saved.Segments
	transfer := nonNegMax(saved.TransferDollars, 0)
	transferEst := saved.TransferEstimated || transfer > 0
	ts := saved.transferState()
	if u, ok := findUnresolved(saved.Unresolved, saved.InstanceID); ok {
		if created.IsZero() && !u.Created.IsZero() {
			created = u.Created
		}
		price = higherValidRate(price, u.Price)
		diskCost = nonNegMax(diskCost, u.DiskCost)
		if u.hasBillingHistory() && (!saved.hasBillingHistory() || !saved.latestBillingTime().After(u.latestBillingTime())) {
			obs = u.ObservedLiveAt
			stopped = u.Stopped
			offline = u.Offline
			stoppedAt = u.StoppedAt
			stoppedSeen = u.StoppedSeen
			resumeAt = u.ResumeAt
			segments = u.Segments
			diskCostUnknown = u.DiskCostUnknown && !validRate(diskCost) && !offline
		} else {
			if validRate(diskCost) || offline {
				diskCostUnknown = false
			} else if !saved.hasBillingHistory() && u.DiskCostUnknown {
				diskCostUnknown = true
			}
			if u.ObservedLiveAt.After(obs) {
				obs = u.ObservedLiveAt
			}
		}
		transfer, transferEst, ts, _ = mergeExaminerTransfer(
			transfer, transferEst, ts,
			u.TransferDollars, u.TransferEstimated, u.transferState(),
			u.State, created, now,
		)
	}
	ts.clearUnconfirmedZero(transferEst)
	start := created
	if start.IsZero() || start.After(now) {
		start = now
	}
	end := examinerAccrualEnd(created, obs, now, e.cfg.Timeout)
	return e.recordEndedWithBilling(
		saved.InstanceID, saved.ReservedLabel, price, diskCost, diskCostUnknown,
		transfer, transferEst, ts, start, obs, end,
		stopped, offline, true, stoppedAt, stoppedSeen, resumeAt, segments,
		true, saved.RoundID, why,
	)
}

// recordMissingInstance records a bounded, idempotent terminal spend charge for a tracked
// examiner instance (saved or previously unresolved orphan) that vanished from the provider so
// its accrued daily spend never disappears from budget totals.
func (e *Examiner) recordMissingInstance(inst ExaminerInstance, why string) error {
	_, err := e.recordMissingInstanceDollars(inst, why)
	return err
}

func (e *Examiner) recordMissingInstanceDollars(inst ExaminerInstance, why string) (float64, error) {
	if inst.ID == "" || e.dryRun {
		return 0, nil
	}
	now := e.now()
	start := inst.Created
	if start.IsZero() || start.After(now) {
		start = now
	}
	end := examinerAccrualEnd(inst.Created, inst.ObservedLiveAt, now, e.cfg.Timeout)
	est := nonNegMax(inst.TransferDollars, 0)
	estFlag := inst.TransferEstimated || est > 0
	ts := inst.transferState()
	ts.clearUnconfirmedZero(estFlag)
	return e.recordEndedWithBilling(
		inst.ID, inst.Label, inst.Price, inst.DiskCost, inst.DiskCostUnknown,
		est, estFlag, ts, start, inst.ObservedLiveAt, end,
		inst.Stopped, inst.Offline, true, inst.StoppedAt, inst.StoppedSeen, inst.ResumeAt, inst.Segments,
		true, "", why,
	)
}

func findUnresolved(prev []ExaminerInstance, id string) (ExaminerInstance, bool) {
	for _, u := range prev {
		if u.ID != "" && u.ID == id {
			return u, true
		}
	}
	return ExaminerInstance{}, false
}

func savedOrphanInstance(saved examinerState, prev []ExaminerInstance) ExaminerInstance {
	obs := saved.ObservedLiveAt
	if u, ok := findUnresolved(prev, saved.InstanceID); ok {
		if u.Created.IsZero() {
			u.Created = saved.Created
		}
		u.Price, u.DiskCost = examinerObservedRate(saved.Price, saved.DiskCost, u)
		if saved.hasBillingHistory() && (!u.hasBillingHistory() || saved.latestBillingTime().After(u.latestBillingTime())) {
			u.Stopped = saved.Stopped
			u.Offline = saved.Offline
			u.StoppedAt = saved.StoppedAt
			u.StoppedSeen = saved.StoppedSeen
			u.ResumeAt = saved.ResumeAt
			u.Segments = cloneBillingSegments(saved.Segments)
			u.ObservedLiveAt = saved.ObservedLiveAt
			u.DiskCostUnknown = saved.DiskCostUnknown && !validRate(u.DiskCost) && !u.Offline
		} else {
			if validRate(u.DiskCost) || u.Offline {
				u.DiskCostUnknown = false
			} else if !u.hasBillingHistory() && saved.DiskCostUnknown {
				u.DiskCostUnknown = true
			}
			if obs.After(u.ObservedLiveAt) {
				u.ObservedLiveAt = obs
			}
		}
		at := u.latestBillingTime()
		if at.IsZero() {
			at = u.Created
		}
		est, estFlag, ts, _ := mergeExaminerTransfer(
			u.TransferDollars, u.TransferEstimated, u.transferState(),
			saved.TransferDollars, saved.TransferEstimated, saved.transferState(),
			"", u.Created, at,
		)
		u.TransferDollars = est
		u.TransferEstimated = estFlag
		u.setTransferState(ts)
		u.Unconfirmed = true
		return u
	}
	state := "unknown"
	if saved.Stopped {
		state = "stopped"
	}
	inst := ExaminerInstance{
		ID:                saved.InstanceID,
		Label:             saved.ReservedLabel,
		State:             state,
		Stopped:           saved.Stopped,
		Offline:           saved.Offline,
		Unconfirmed:       true,
		Price:             saved.Price,
		DiskCost:          saved.DiskCost,
		DiskCostUnknown:   saved.DiskCostUnknown,
		TransferDollars:   saved.TransferDollars,
		TransferEstimated: saved.TransferEstimated || saved.TransferDollars > 0,
		Created:           saved.Created,
		ObservedLiveAt:    obs,
		StoppedAt:         saved.StoppedAt,
		StoppedSeen:       saved.StoppedSeen,
		ResumeAt:          saved.ResumeAt,
		Segments:          cloneBillingSegments(saved.Segments),
	}
	inst.setTransferState(saved.transferState())
	return inst
}

func (e *Examiner) noteSavedBilling(saved *examinerState, inst ExaminerInstance) bool {
	if saved == nil {
		return false
	}
	oldStopped := saved.Stopped
	oldOffline := saved.Offline
	oldUnconfirmed := saved.Unconfirmed
	oldStoppedAt := saved.StoppedAt
	oldStoppedSeen := saved.StoppedSeen
	oldResumeAt := saved.ResumeAt
	oldSegments := cloneBillingSegments(saved.Segments)
	oldDiskCost := saved.DiskCost
	oldDiskUnknown := saved.DiskCostUnknown
	if inst.hasBillingHistory() && (!saved.hasBillingHistory() || !saved.latestBillingTime().After(inst.latestBillingTime())) {
		saved.Stopped = inst.Stopped
		saved.Offline = inst.Offline
		saved.Unconfirmed = inst.Unconfirmed
		saved.StoppedAt = inst.StoppedAt
		saved.StoppedSeen = inst.StoppedSeen
		saved.ResumeAt = inst.ResumeAt
		saved.Segments = cloneBillingSegments(inst.Segments)
		saved.ObservedLiveAt = inst.ObservedLiveAt
		if validRate(inst.DiskCost) {
			saved.DiskCost = nonNegMax(saved.DiskCost, inst.DiskCost)
			saved.DiskCostUnknown = false
		} else if inst.Stopped && !inst.Offline {
			saved.DiskCostUnknown = inst.DiskCostUnknown
		} else if inst.Offline {
			saved.DiskCostUnknown = false
		} else if inst.DiskCostUnknown {
			saved.DiskCostUnknown = true
		}
	} else if !inst.Stopped && inst.ObservedLiveAt.After(saved.ObservedLiveAt) {
		saved.ObservedLiveAt = inst.ObservedLiveAt
		saved.Unconfirmed = inst.Unconfirmed
	}
	changed := saved.Stopped != oldStopped ||
		saved.Offline != oldOffline ||
		saved.Unconfirmed != oldUnconfirmed ||
		!saved.StoppedAt.Equal(oldStoppedAt) ||
		!saved.StoppedSeen.Equal(oldStoppedSeen) ||
		!saved.ResumeAt.Equal(oldResumeAt) ||
		!billingSegmentsEqual(saved.Segments, oldSegments) ||
		math.Abs(saved.DiskCost-oldDiskCost) > 1e-9 ||
		saved.DiskCostUnknown != oldDiskUnknown
	e.mu.Lock()
	if e.state.InstanceID == saved.InstanceID && saved.InstanceID != "" {
		eOldStopped := e.state.Stopped
		eOldOffline := e.state.Offline
		eOldUnconfirmed := e.state.Unconfirmed
		eOldStoppedAt := e.state.StoppedAt
		eOldStoppedSeen := e.state.StoppedSeen
		eOldResumeAt := e.state.ResumeAt
		eOldSegments := cloneBillingSegments(e.state.Segments)
		eOldDiskCost := e.state.DiskCost
		eOldDiskUnknown := e.state.DiskCostUnknown
		if saved.hasBillingHistory() && (!e.state.hasBillingHistory() || !e.state.latestBillingTime().After(saved.latestBillingTime())) {
			e.state.Stopped = saved.Stopped
			e.state.Offline = saved.Offline
			e.state.Unconfirmed = saved.Unconfirmed
			e.state.StoppedAt = saved.StoppedAt
			e.state.StoppedSeen = saved.StoppedSeen
			e.state.ResumeAt = saved.ResumeAt
			e.state.Segments = cloneBillingSegments(saved.Segments)
			e.state.ObservedLiveAt = saved.ObservedLiveAt
			if validRate(saved.DiskCost) {
				e.state.DiskCost = nonNegMax(e.state.DiskCost, saved.DiskCost)
				e.state.DiskCostUnknown = false
			} else if saved.Stopped && !saved.Offline {
				e.state.DiskCostUnknown = saved.DiskCostUnknown
			} else if saved.Offline {
				e.state.DiskCostUnknown = false
			} else if saved.DiskCostUnknown {
				e.state.DiskCostUnknown = true
			}
		} else if !saved.Stopped && saved.ObservedLiveAt.After(e.state.ObservedLiveAt) {
			e.state.ObservedLiveAt = saved.ObservedLiveAt
			e.state.Unconfirmed = saved.Unconfirmed
		}
		if e.state.Stopped != eOldStopped ||
			e.state.Offline != eOldOffline ||
			e.state.Unconfirmed != eOldUnconfirmed ||
			!e.state.StoppedAt.Equal(eOldStoppedAt) ||
			!e.state.StoppedSeen.Equal(eOldStoppedSeen) ||
			!e.state.ResumeAt.Equal(eOldResumeAt) ||
			!billingSegmentsEqual(e.state.Segments, eOldSegments) ||
			math.Abs(e.state.DiskCost-eOldDiskCost) > 1e-9 ||
			e.state.DiskCostUnknown != eOldDiskUnknown {
			changed = true
		}
	}
	e.mu.Unlock()
	return changed
}

// syncSavedOmission propagates fleet.json-hydrated billing state (and marks Unconfirmed=true
// whenever the contract was stopped/offline before a listing omission or outage) from local
// saved into in-memory e.state and examiner.json so ActiveSnapshot and restarts stay consistent.
func (e *Examiner) syncSavedOmission(saved *examinerState, logDeferred bool) {
	if saved == nil || saved.InstanceID == "" || logDeferred || e.dryRun {
		return
	}
	if saved.Stopped && !saved.Unconfirmed {
		saved.Unconfirmed = true
	}
	inst := ExaminerInstance{
		ID:                saved.InstanceID,
		Label:             saved.ReservedLabel,
		Price:             saved.Price,
		DiskCost:          saved.DiskCost,
		DiskCostUnknown:   saved.DiskCostUnknown,
		TransferDollars:   saved.TransferDollars,
		TransferEstimated: saved.TransferEstimated || saved.TransferDollars > 0,
		Created:           saved.Created,
		ObservedLiveAt:    saved.ObservedLiveAt,
		Stopped:           saved.Stopped,
		Offline:           saved.Offline,
		Unconfirmed:       saved.Unconfirmed,
		StoppedAt:         saved.StoppedAt,
		StoppedSeen:       saved.StoppedSeen,
		ResumeAt:          saved.ResumeAt,
		Segments:          cloneBillingSegments(saved.Segments),
	}
	inst.setTransferState(saved.transferState())
	billingChanged := e.noteSavedBilling(saved, inst)
	priceChanged := e.noteSavedPrice(saved, inst)
	if billingChanged || priceChanged {
		_ = e.persistState(saved)
	}
}

func (e *Examiner) noteSavedObservedLive(saved *examinerState, now time.Time) {
	if now.After(saved.ObservedLiveAt) {
		saved.ObservedLiveAt = now
	}
	e.mu.Lock()
	if e.state.InstanceID == saved.InstanceID && now.After(e.state.ObservedLiveAt) {
		e.state.ObservedLiveAt = now
	}
	e.mu.Unlock()
}

// noteSavedPrice raises saved.Price and e.state.Price whenever the provider reports a higher
// valid hourly rate (or higher base compute rate plus known disk storage cost) for the same
// instance, never lowering a conservative reserved/known rate. Reports whether persisted fields
// changed.
func (e *Examiner) noteSavedPrice(saved *examinerState, inst ExaminerInstance) bool {
	now := e.now()
	price, disk := examinerObservedRate(saved.Price, saved.DiskCost, inst)
	start := saved.Created
	if start.IsZero() {
		start = inst.Created
	}
	transfer, transferEst, ts, trChanged := mergeExaminerInstanceTransfer(
		saved.TransferDollars, saved.TransferEstimated, saved.transferState(),
		inst, start, now,
	)
	changed := false
	if validRate(price) && (!validRate(saved.Price) || price > saved.Price+1e-9) {
		saved.Price = price
		changed = true
	}
	if nonNegFinite(disk) && disk > saved.DiskCost+1e-9 {
		saved.DiskCost = disk
		changed = true
	}
	if trChanged {
		saved.TransferDollars = transfer
		saved.TransferEstimated = transferEst
		saved.setTransferState(ts)
		changed = true
	}
	e.mu.Lock()
	if e.state.InstanceID == saved.InstanceID {
		ePrice, eDisk := examinerObservedRate(e.state.Price, e.state.DiskCost, inst)
		ePrice = higherValidRate(ePrice, saved.Price)
		if saved.DiskCost > eDisk {
			eDisk = saved.DiskCost
		}
		eTransfer, eTransferEst, eTS, eTrChanged1 := mergeExaminerInstanceTransfer(
			e.state.TransferDollars, e.state.TransferEstimated, e.state.transferState(),
			inst, start, now,
		)
		eTransfer, eTransferEst, eTS, eTrChanged2 := mergeExaminerTransfer(
			eTransfer, eTransferEst, eTS,
			saved.TransferDollars, saved.TransferEstimated, saved.transferState(),
			"", start, now,
		)
		eTrChanged := eTrChanged1 || eTrChanged2
		if validRate(ePrice) && (!validRate(e.state.Price) || ePrice > e.state.Price+1e-9) {
			e.state.Price = ePrice
			changed = true
		}
		if nonNegFinite(eDisk) && eDisk > e.state.DiskCost+1e-9 {
			e.state.DiskCost = eDisk
			changed = true
		}
		if eTrChanged {
			e.state.TransferDollars = eTransfer
			e.state.TransferEstimated = eTransferEst
			e.state.setTransferState(eTS)
			changed = true
		}
	}
	e.mu.Unlock()
	return changed
}

// teardownKnownDueOnListErr attempts direct EndExaminer teardown on known due instance IDs
// (tracked saved.InstanceID and Unresolved orphans) even while provider listing is failing, so a
// listing outage never disables timeout or idle cleanup (including containers still pulling their
// image before their in-container watchdog starts).
func (e *Examiner) teardownKnownDueOnListErr(ctx context.Context, saved examinerState, allDue bool, now time.Time) {
	fleetEx := readFleetExaminers(e.home)
	saved.Unresolved = mergeFleetExaminersIntoUnresolved(saved.Unresolved, fleetEx)
	savedTermInst, savedFleetTerm := mergeFleetExaminerIntoSaved(&saved, fleetEx[saved.InstanceID], now)
	_, savedWasUnresolved := findUnresolved(saved.Unresolved, saved.InstanceID)
	savedDue := saved.InstanceID != "" &&
		(allDue || savedWasUnresolved || saved.Created.IsZero() || now.Sub(saved.Created) > e.cfg.Timeout || saved.APIKey == "" || saved.CertPEM == "")
	if e.dryRun {
		if savedDue && !savedFleetTerm {
			e.say("would end known due examiner GPU (machine %s) during listing outage", saved.InstanceID)
		}
		for _, u := range saved.Unresolved {
			if u.ID != "" && u.ID != saved.InstanceID && u.State != "ended" && u.State != "gone" {
				e.say("would end known unresolved examiner GPU (machine %s) during listing outage", u.ID)
			}
		}
		return
	}
	endedIDs := map[string]bool{}
	var keepUnresolved []ExaminerInstance
	changedUnresolved := false
	for _, u := range saved.Unresolved {
		if u.ID == "" || u.ID == saved.InstanceID {
			continue
		}
		if alreadyRetired, rerr := spentHasExaminerErr(e.home, u.ID); rerr == nil && alreadyRetired {
			endedIDs[u.ID] = true
			changedUnresolved = true
			continue
		}
		if (u.State == "ended" || u.State == "gone") && !u.ObservedLiveAt.IsZero() && !u.ObservedLiveAt.After(now) {
			rec := e.buildEndedFromInstance(u, u.Created, u.Price, u.ObservedLiveAt, "", "provider confirmed examiner destroyed")
			if e.onSpent != nil {
				if _, rerr := e.recordSpend(rec); rerr != nil {
					e.queuePendingSpend(rec)
				}
			}
			endedIDs[u.ID] = true
			changedUnresolved = true
			continue
		}
		if err := e.prov.EndExaminer(ctx, u.ID); err != nil {
			if !u.Unconfirmed {
				u.Unconfirmed = true
				changedUnresolved = true
			}
			keepUnresolved = append(keepUnresolved, u)
			e.say("could not end known unresolved examiner GPU (machine %s) during listing outage: %v", u.ID, err)
			continue
		}
		endedIDs[u.ID] = true
		changedUnresolved = true
		e.say("ended known unresolved examiner GPU (machine %s) during listing outage", u.ID)
		_ = e.recordMissingInstance(u, "unresolved examiner ended during provider listing outage")
	}
	if saved.InstanceID != "" {
		if alreadyRetired, rerr := spentHasExaminerErr(e.home, saved.InstanceID); rerr == nil && alreadyRetired {
			endedIDs[saved.InstanceID] = true
			changedUnresolved = true
			e.clearState()
		} else if savedFleetTerm {
			rec := e.buildEndedFromInstance(savedTermInst, saved.Created, saved.Price, savedTermInst.ObservedLiveAt, saved.RoundID, "provider confirmed examiner destroyed")
			_, _ = e.recordClosingPending(&saved, rec, true, nil)
			_ = e.flushPendingSpends()
			endedIDs[saved.InstanceID] = true
			changedUnresolved = true
		} else if savedDue {
			if err := e.prov.EndExaminer(ctx, saved.InstanceID); err != nil {
				e.proxyOffline()
				e.mu.Lock()
				if e.state.InstanceID == saved.InstanceID {
					e.state.Unconfirmed = true
				}
				e.mu.Unlock()
				keepUnresolved = append(keepUnresolved, savedOrphanInstance(saved, saved.Unresolved))
				changedUnresolved = true
				e.say("could not end known due examiner GPU (machine %s) during listing outage: %v", saved.InstanceID, err)
			} else {
				endedIDs[saved.InstanceID] = true
				changedUnresolved = true
				why := "examiner ended during provider listing outage"
				if !allDue && !saved.Created.IsZero() && now.Sub(saved.Created) > e.cfg.Timeout {
					why = "timed-out examiner ended during provider listing outage"
				}
				e.say("ended known examiner GPU (machine %s) during listing outage", saved.InstanceID)
				_ = e.recordMissingSaved(saved, why)
				e.clearState()
			}
		} else {
			e.syncSavedOmission(&saved, false)
		}
	}
	if changedUnresolved || len(endedIDs) > 0 {
		e.setUnresolved(keepUnresolved)
	}
}

// confirmMissingUnresolved checks previously unresolved orphans that are absent from the latest
// provider listing. Never drops an orphan or bills terminal spend on omission alone: calls
// EndExaminer so termination is confirmed (200/204/404 -> nil) before recording bounded spend,
// and retains the orphan in Unresolved if EndExaminer fails.
func (e *Examiner) confirmMissingUnresolved(ctx context.Context, prevUnresolved, listed []ExaminerInstance, skipID, why string) (still []ExaminerInstance, ended map[string]bool, endedToday float64, endErr, spendErr error) {
	if len(prevUnresolved) == 0 || e.dryRun {
		return nil, nil, 0, nil, nil
	}
	listedIDs := make(map[string]bool, len(listed))
	for _, inst := range listed {
		listedIDs[inst.ID] = true
	}
	ended = map[string]bool{}
	for _, prev := range prevUnresolved {
		if prev.ID == "" || prev.ID == skipID || listedIDs[prev.ID] {
			continue
		}
		if alreadyRetired, rerr := spentHasExaminerErr(e.home, prev.ID); rerr == nil && alreadyRetired {
			ended[prev.ID] = true
			continue
		}
		now := e.now()
		if (prev.State == "ended" || prev.State == "gone") && !prev.ObservedLiveAt.IsZero() && !prev.ObservedLiveAt.After(now) {
			ended[prev.ID] = true
			rec := e.buildEndedFromInstance(prev, prev.Created, prev.Price, prev.ObservedLiveAt, "", "provider confirmed examiner destroyed")
			windowEnd := now
			if rec.End.After(windowEnd) {
				windowEnd = rec.End
			}
			d := rec.dollarsBetween(startOfDay(now), windowEnd)
			if e.onSpent != nil {
				wrote, rerr := e.recordSpend(rec)
				if rerr != nil {
					e.queuePendingSpend(rec)
					if spendErr == nil {
						spendErr = fmt.Errorf("recording examiner spend for %s: %w", prev.ID, rerr)
					}
				} else if !wrote {
					d = 0
				}
			}
			endedToday += d
			continue
		}
		if err := e.prov.EndExaminer(ctx, prev.ID); err != nil {
			prev.Unconfirmed = true
			still = append(still, prev)
			e.say("could not confirm termination of missing examiner GPU (machine %s): %v", prev.ID, err)
			if endErr == nil {
				endErr = fmt.Errorf("confirming termination of missing examiner GPU %s: %w", prev.ID, err)
			}
			continue
		}
		ended[prev.ID] = true
		d, rerr := e.recordMissingInstanceDollars(prev, why)
		endedToday += d
		if rerr != nil && spendErr == nil {
			spendErr = rerr
		}
	}
	return still, ended, endedToday, endErr, spendErr
}

// EnforceTimeout checks owned examiner instances against the hard --examiner-timeout TTL and
// destroys any expired instance WITHOUT querying the Stet server, so Stet outages can never
// disable timeout enforcement.
func (e *Examiner) EnforceTimeout(ctx context.Context) error {
	if e == nil || e.prov == nil {
		return nil
	}
	loadErr := e.reloadState(true)
	firstErr := e.flushPendingSpends()
	if firstErr == nil && loadErr != nil {
		firstErr = loadErr
	}
	e.mu.RLock()
	owner := e.owner
	saved := e.cloneStateLocked()
	e.mu.RUnlock()
	if owner == "" && saved.InstanceID == "" && saved.ReservedLabel == "" && len(saved.Unresolved) == 0 {
		return firstErr
	}
	insts, err := e.prov.ListExaminers(ctx)
	if err != nil {
		e.teardownKnownDueOnListErr(ctx, saved, false, e.now())
		return fmt.Errorf("listing examiner instances for timeout check: %w", err)
	}
	owned := filterOwnedExaminers(insts, owner, saved.InstanceID, saved.ReservedLabel, saved.Unresolved)
	fleetExaminers := readFleetExaminers(e.home)
	now := e.now()
	saved.Unresolved = mergeFleetExaminersIntoUnresolved(saved.Unresolved, fleetExaminers)
	mergeFleetExaminerIntoSaved(&saved, fleetExaminers[saved.InstanceID], now)
	matchedReserved := false
	for i := range owned {
		var prevPtr *ExaminerInstance
		if prev, ok := findUnresolved(saved.Unresolved, owned[i].ID); ok {
			prevCopy := prev
			prevPtr = &prevCopy
		}
		if fex := fleetExaminers[owned[i].ID]; fex != nil {
			if prevPtr == nil {
				cp := cloneExaminerInstance(*fex)
				prevPtr = &cp
			} else {
				merged := mergeExaminerInstance(*prevPtr, *fex)
				prevPtr = &merged
			}
		}
		var savedPtr *examinerState
		if saved.InstanceID != "" && owned[i].ID == saved.InstanceID {
			savedPtr = &saved
		} else if !matchedReserved && saved.ReservedLabel != "" && owned[i].Label == saved.ReservedLabel {
			matchedReserved = true
			savedPtr = &saved
		}
		observeExaminerPoll(prevPtr, savedPtr, &owned[i], now)
		if prevPtr != nil {
			owned[i] = mergeExaminerInstance(*prevPtr, owned[i])
		} else if savedPtr == nil {
			normalizeFreshExaminerTransfer(&owned[i], now)
		}
	}
	if err := e.enforceOwnedTimeouts(ctx, owned, saved, now, false, fleetExaminers); err != nil && firstErr == nil {
		firstErr = err
	}
	return firstErr
}

// enforceOwnedTimeouts ends only owned examiner instances that have independently exceeded
// --examiner-timeout (plus missing unresolved orphans and missing timed-out saved contracts),
// leaving unexpired live instances untouched. Shared by EnforceTimeout and Reconcile's degraded
// state-unavailable path so both enforce identical proxy teardown, missing-orphan confirmation,
// and spend recording without ever clobbering an unreadable examiner.json on disk.
func (e *Examiner) enforceOwnedTimeouts(ctx context.Context, owned []ExaminerInstance, saved examinerState, now time.Time, logDeferred bool, fleetExaminers map[string]*ExaminerInstance) error {
	var firstErr error
	foundSaved := false
	endedIDs := map[string]bool{}
	saved.Unresolved = mergeFleetExaminersIntoUnresolved(saved.Unresolved, fleetExaminers)
	savedTermInst, savedFleetTerm := mergeFleetExaminerIntoSaved(&saved, fleetExaminers[saved.InstanceID], now)
	hadUnresolved := make(map[string]bool, len(saved.Unresolved))
	for _, u := range saved.Unresolved {
		hadUnresolved[u.ID] = true
	}
	var failedEnds []ExaminerInstance
	for _, inst := range owned {
		matchesSaved := (saved.InstanceID != "" && inst.ID == saved.InstanceID) ||
			(saved.ReservedLabel != "" && inst.Label == saved.ReservedLabel)
		if inst.State == "gone" || inst.State == "ended" {
			// Provider already confirmed this instance destroyed: retire/freeze its spend
			// immediately without requiring EndExaminer or waiting for --examiner-timeout.
			if inst.ID == saved.InstanceID {
				foundSaved = true
			}
			if e.dryRun {
				continue
			}
			endedAt := inst.ObservedLiveAt
			if endedAt.IsZero() || endedAt.After(now) {
				endedAt = now
			}
			var fallbackStart time.Time
			fallbackPrice := 0.0
			rid := ""
			if matchesSaved {
				fallbackStart = saved.Created
				fallbackPrice, _ = examinerObservedRate(saved.Price, saved.DiskCost, inst)
				mergeSavedTransferIntoInstance(saved, &inst, endedAt)
				rid = saved.RoundID
			} else if !hadUnresolved[inst.ID] {
				normalizeFreshExaminerTransfer(&inst, endedAt)
			}
			rec := e.buildEndedFromInstance(inst, fallbackStart, fallbackPrice, endedAt, rid, "provider confirmed examiner destroyed")
			if logDeferred {
				if _, rerr := e.recordSpend(rec); rerr != nil && firstErr == nil {
					firstErr = fmt.Errorf("recording destroyed examiner spend for %s: %w", inst.ID, rerr)
				}
			} else {
				if _, cerr := e.recordClosingPending(&saved, rec, matchesSaved, nil); cerr != nil && firstErr == nil {
					firstErr = cerr
				}
			}
			endedIDs[inst.ID] = true
			continue
		}
		if inst.ID == saved.InstanceID {
			foundSaved = true
			billingChanged := e.noteSavedBilling(&saved, inst)
			priceChanged := e.noteSavedPrice(&saved, inst)
			if (billingChanged || priceChanged) && !logDeferred && !e.dryRun {
				if perr := e.persistState(&saved); perr != nil && firstErr == nil {
					firstErr = fmt.Errorf("saving updated examiner.json state: %w", perr)
				}
			}
		}
		var created time.Time
		fallbackPrice := 0.0
		rid := ""
		if matchesSaved {
			created = saved.Created
			fallbackPrice, _ = examinerObservedRate(saved.Price, saved.DiskCost, inst)
			rid = saved.RoundID
		}
		if created.IsZero() {
			created = inst.Created
		}
		if created.IsZero() || now.Sub(created) <= e.cfg.Timeout {
			if logDeferred {
				e.say("examiner state unavailable; deferring stray check for live examiner GPU (machine %s) until examiner.json is readable", inst.ID)
			}
			continue
		}
		if e.dryRun {
			e.say("would end timed-out examiner GPU (machine %s): exceeded --examiner-timeout (%s)", inst.ID, e.cfg.Timeout)
			continue
		}
		if !logDeferred {
			if cerr := e.ensureClosingTracked(inst, &saved, matchesSaved, hadUnresolved[inst.ID], now, nil); cerr != nil && firstErr == nil {
				firstErr = cerr
			}
		}
		if err := e.prov.EndExaminer(ctx, inst.ID); err != nil {
			e.promoteReservedInstance(&saved, inst)
			if inst.ID == saved.InstanceID {
				foundSaved = true
				e.noteSavedBilling(&saved, inst)
			}
			if inst.Created.IsZero() && !created.IsZero() {
				inst.Created = created
			}
			fallbackDisk := 0.0
			if matchesSaved {
				fallbackDisk = saved.DiskCost
				mergeSavedTransferIntoInstance(saved, &inst, now)
			} else if !hadUnresolved[inst.ID] {
				normalizeFreshExaminerTransfer(&inst, now)
			}
			inst.Price, inst.DiskCost = examinerObservedRate(fallbackPrice, fallbackDisk, inst)
			e.proxyOffline()
			failedEnds = append(failedEnds, inst)
			e.say("could not end timed-out examiner GPU (machine %s): %v", inst.ID, err)
			if firstErr == nil {
				firstErr = fmt.Errorf("ending timed-out examiner GPU %s: %w", inst.ID, err)
			}
			continue
		}
		endedIDs[inst.ID] = true
		if matchesSaved {
			mergeSavedTransferIntoInstance(saved, &inst, now)
		} else if !hadUnresolved[inst.ID] {
			normalizeFreshExaminerTransfer(&inst, now)
		}
		e.say("ended examiner GPU (machine %s): exceeded --examiner-timeout (%s)", inst.ID, e.cfg.Timeout)
		if rerr := e.recordEnded(inst, created, fallbackPrice, rid, "exceeded examiner timeout"); rerr != nil && firstErr == nil {
			firstErr = rerr
		}
		if matchesSaved {
			e.clearState()
			saved.InstanceID, saved.PendingRent, saved.ReservedLabel = "", false, ""
		}
	}
	_, savedWasUnresolved := findUnresolved(saved.Unresolved, saved.InstanceID)
	savedNeedsEnd := !foundSaved && saved.InstanceID != "" &&
		(savedWasUnresolved || saved.Created.IsZero() || now.Sub(saved.Created) > e.cfg.Timeout)
	if !e.dryRun {
		stillUnresolved, confirmedEnded, _, uEndErr, uSpendErr := e.confirmMissingUnresolved(ctx, saved.Unresolved, owned, saved.InstanceID, "unresolved examiner orphan confirmed ended during timeout check")
		for id := range confirmedEnded {
			endedIDs[id] = true
		}
		failedEnds = append(failedEnds, stillUnresolved...)
		if uEndErr != nil && firstErr == nil {
			firstErr = uEndErr
		}
		if uSpendErr != nil && firstErr == nil {
			firstErr = uSpendErr
		}
		if !foundSaved && saved.InstanceID != "" {
			if alreadyRetired, rerr := spentHasExaminerErr(e.home, saved.InstanceID); rerr == nil && alreadyRetired {
				endedIDs[saved.InstanceID] = true
				if !logDeferred {
					e.clearState()
				}
			} else if savedFleetTerm {
				endedIDs[saved.InstanceID] = true
				rec := e.buildEndedFromInstance(savedTermInst, saved.Created, saved.Price, savedTermInst.ObservedLiveAt, saved.RoundID, "provider confirmed examiner destroyed")
				if logDeferred {
					if _, rerr := e.recordSpend(rec); rerr != nil && firstErr == nil {
						firstErr = fmt.Errorf("recording destroyed examiner spend for %s: %w", saved.InstanceID, rerr)
					}
				} else {
					if _, cerr := e.recordClosingPending(&saved, rec, true, nil); cerr != nil && firstErr == nil {
						firstErr = cerr
					}
				}
			} else if savedNeedsEnd {
				if err := e.prov.EndExaminer(ctx, saved.InstanceID); err != nil {
					e.proxyOffline()
					failedEnds = append(failedEnds, savedOrphanInstance(saved, saved.Unresolved))
					e.say("could not end missing timed-out examiner GPU (machine %s): %v", saved.InstanceID, err)
					if firstErr == nil {
						firstErr = fmt.Errorf("ending missing timed-out examiner GPU %s: %w", saved.InstanceID, err)
					}
				} else {
					endedIDs[saved.InstanceID] = true
					e.say("ended missing timed-out examiner GPU (machine %s): exceeded --examiner-timeout (%s)", saved.InstanceID, e.cfg.Timeout)
					if rerr := e.recordMissingSaved(saved, "timed-out examiner confirmed ended after omission from provider listing"); rerr != nil && firstErr == nil {
						firstErr = rerr
					}
					if !logDeferred {
						e.clearState()
					}
				}
			} else {
				e.syncSavedOmission(&saved, logDeferred)
			}
		}
		if !logDeferred {
			if ferr := e.flushPendingSpends(); ferr != nil && firstErr == nil {
				firstErr = ferr
			}
		}
		e.updateUnresolved(owned, endedIDs, failedEnds)
	} else if savedNeedsEnd && !savedFleetTerm {
		e.say("would end missing timed-out examiner GPU (machine %s): exceeded --examiner-timeout (%s)", saved.InstanceID, e.cfg.Timeout)
	}
	return firstErr
}

// promoteReservedInstance binds a materialized PendingRent instance to saved.InstanceID and
// e.state when it is adopted or when teardown fails on it, so snapshotFromState deduplicates it
// against Unresolved (exact 1x slot/hourly/accrued count) and later disappearance bills it once
// and clears state cleanly without leaving PendingRent set.
func (e *Examiner) promoteReservedInstance(saved *examinerState, inst ExaminerInstance) {
	if saved.InstanceID != "" || !saved.PendingRent || saved.ReservedLabel == "" || inst.Label != saved.ReservedLabel {
		return
	}
	now := e.now()
	start := saved.Created
	if start.IsZero() {
		start = inst.Created
	}
	saved.InstanceID = inst.ID
	saved.PendingRent = false
	saved.ReservedLabel = ""
	saved.Price, saved.DiskCost = examinerObservedRate(saved.Price, saved.DiskCost, inst)
	est, estFlag, ts, _ := mergeExaminerTransfer(
		saved.TransferDollars, saved.TransferEstimated, saved.transferState(),
		inst.TransferDollars, inst.TransferEstimated, inst.transferState(),
		inst.State, start, now,
	)
	saved.TransferDollars = est
	saved.TransferEstimated = estFlag
	saved.setTransferState(ts)
	e.mu.Lock()
	e.state.InstanceID = saved.InstanceID
	e.state.PendingRent = false
	e.state.ReservedLabel = ""
	e.state.Price = higherValidRate(e.state.Price, saved.Price)
	e.state.DiskCost = nonNegMax(e.state.DiskCost, saved.DiskCost)
	eEst, eEstFlag, eTS, _ := mergeExaminerTransfer(
		e.state.TransferDollars, e.state.TransferEstimated, e.state.transferState(),
		saved.TransferDollars, saved.TransferEstimated, saved.transferState(),
		"", start, now,
	)
	e.state.TransferDollars = eEst
	e.state.TransferEstimated = eEstFlag
	e.state.setTransferState(eTS)
	e.mu.Unlock()
}

// syncDatedCharges reconciles provider-reported dated bandwidth charges (e.g. Vast.ai
// GET /api/v0/charges) exclusively onto owned examiner contracts (active saved instance, listed
// or just-ended owned instances, Unresolved orphans, and PendingSpends). Unrelated account
// contracts are ignored. Reports whether persisted state changed and any billing query error.
func (e *Examiner) syncDatedCharges(ctx context.Context, saved *examinerState, insts []ExaminerInstance, now time.Time) (bool, error) {
	tcLookup, ok := e.prov.(transferChargesLookup)
	if !ok {
		return false, nil
	}
	from := startOfDay(now)
	minLookback := from.AddDate(0, 0, -7)
	considerStart := func(t time.Time) {
		if !t.IsZero() {
			if sd := startOfDay(t); sd.Before(from) {
				from = sd
			}
		}
	}
	if saved != nil {
		considerStart(saved.Created)
		for _, u := range saved.Unresolved {
			considerStart(u.Created)
		}
		for _, p := range saved.PendingSpends {
			considerStart(p.Start)
		}
	}
	for _, inst := range insts {
		considerStart(inst.Created)
	}
	if from.Before(minLookback) {
		from = minLookback
	}
	todayKey := startOfDay(now).Format("2006-01-02")
	var byContract map[string]map[string]dayTransferCharge
	var err error
	supportPersisted := false
	if tcDetailed, ok := e.prov.(transferChargesDetailedLookup); ok {
		if hasExaminerBillingSupported(e.home) || fleetLedgerHasVastBillingSupport(e.home) || spentHasVastDatedTransfer(e.home) {
			e.chargesSupported.Store(true)
		}
		if cs, ok := e.prov.(interface{ ChargesSupported() bool }); ok && cs.ChargesSupported() {
			e.chargesSupported.Store(true)
		}
		if saved != nil {
			if saved.BillingSupported || len(saved.DatedTransfer) > 0 {
				e.chargesSupported.Store(true)
			}
			for _, u := range saved.Unresolved {
				if len(u.DatedTransfer) > 0 {
					e.chargesSupported.Store(true)
					break
				}
			}
			for _, p := range saved.PendingSpends {
				if len(p.DatedTransfer) > 0 {
					e.chargesSupported.Store(true)
					break
				}
			}
		}
		if e.chargesSupported.Load() {
			if !e.dryRun && !hasExaminerBillingSupported(e.home) {
				markExaminerBillingSupported(e.home)
			}
			if cs, ok := e.prov.(interface{ MarkChargesSupported() }); ok {
				cs.MarkChargesSupported()
			}
		}
		res, derr := tcDetailed.TransferChargesDetailed(ctx, from, now)
		byContract = res.ByContract
		if !res.Unsupported && (res.Supported || len(res.CompleteDays) > 0 || len(res.ByContract) > 0) {
			e.chargesSupported.Store(true)
			if !e.dryRun {
				markExaminerBillingSupported(e.home)
			}
			if saved != nil && !saved.BillingSupported {
				saved.BillingSupported = true
				supportPersisted = true
			}
		}
		if res.Unsupported && e.chargesSupported.Load() {
			err = errors.New("provider billing endpoint returned unsupported after previously working")
		} else if !res.Unsupported && !res.CompleteDays[todayKey] {
			err = res.DayErrors[todayKey]
			if err == nil {
				err = derr
			}
		}
	} else {
		byContract, err = tcLookup.TransferCharges(ctx, from, now)
		if err == nil {
			e.chargesSupported.Store(true)
			if !e.dryRun {
				markExaminerBillingSupported(e.home)
			}
			if saved != nil && !saved.BillingSupported {
				saved.BillingSupported = true
				supportPersisted = true
			}
		}
	}
	if supportPersisted && !e.dryRun {
		e.mu.Lock()
		e.state.BillingSupported = true
		e.mu.Unlock()
	}
	if len(byContract) == 0 {
		return supportPersisted && saved != nil && (saved.InstanceID != "" || saved.PendingRent || len(saved.Unresolved) > 0 || len(saved.PendingSpends) > 0), err
	}
	stateChanged := supportPersisted && saved != nil && (saved.InstanceID != "" || saved.PendingRent || len(saved.Unresolved) > 0 || len(saved.PendingSpends) > 0)
	for i := range insts {
		if days := byContract[insts[i].ID]; len(days) > 0 {
			ts := insts[i].transferState().clone()
			if ts.mergeDatedCharges(days, insts[i].Created, now) {
				insts[i].setTransferState(ts)
			}
		}
	}
	if saved != nil && saved.InstanceID != "" {
		if days := byContract[saved.InstanceID]; len(days) > 0 {
			ts := saved.transferState().clone()
			if ts.mergeDatedCharges(days, saved.Created, now) {
				saved.setTransferState(ts)
				stateChanged = true
			}
		}
	}
	if saved != nil {
		for i := range saved.Unresolved {
			if days := byContract[saved.Unresolved[i].ID]; len(days) > 0 {
				ts := saved.Unresolved[i].transferState().clone()
				if ts.mergeDatedCharges(days, saved.Unresolved[i].Created, now) {
					saved.Unresolved[i].setTransferState(ts)
					stateChanged = true
				}
			}
		}
		for i := range saved.PendingSpends {
			if days := byContract[saved.PendingSpends[i].ID]; len(days) > 0 {
				ts := saved.PendingSpends[i].transferState().clone()
				if ts.mergeDatedCharges(days, saved.PendingSpends[i].Start, now) {
					saved.PendingSpends[i].setTransferState(ts)
					stateChanged = true
				}
			}
		}
	}
	if stateChanged && saved != nil && !e.dryRun {
		e.mu.Lock()
		if e.state.InstanceID != "" && e.state.InstanceID == saved.InstanceID {
			if days := byContract[e.state.InstanceID]; len(days) > 0 {
				ts := e.state.transferState().clone()
				if ts.mergeDatedCharges(days, e.state.Created, now) {
					e.state.setTransferState(ts)
				}
			}
		}
		for i := range e.state.Unresolved {
			if days := byContract[e.state.Unresolved[i].ID]; len(days) > 0 {
				ts := e.state.Unresolved[i].transferState().clone()
				if ts.mergeDatedCharges(days, e.state.Unresolved[i].Created, now) {
					e.state.Unresolved[i].setTransferState(ts)
				}
			}
		}
		for i := range e.state.PendingSpends {
			if days := byContract[e.state.PendingSpends[i].ID]; len(days) > 0 {
				ts := e.state.PendingSpends[i].transferState().clone()
				if ts.mergeDatedCharges(days, e.state.PendingSpends[i].Start, now) {
					e.state.PendingSpends[i].setTransferState(ts)
				}
			}
		}
		e.mu.Unlock()
	}
	return stateChanged, err
}

// Reconcile brings the ephemeral 1x RTX 5090 examiner in line with /admin/work:
//   - Scopes all discovery, adoption, and teardown strictly to this deployment's owner ID.
//   - When no open round needs an exam, destroys every owned examiner instance at once.
//   - When an open round has ExamAt == 0, ensures at most one owned live RTX 5090 is running with
//     a known per-instance API key and pinned TLS certificate, enforces hard --examiner-timeout,
//     refuses to rent a replacement until any live owned orphan is confirmed destroyed, persists a
//     durable pre-rental reservation in examiner.json before renting, respects fleet --max /
//     --max-hourly / --daily-budget, and activates the local reverse proxy only once
//     https://<ip>:<port>/v1/models passes peer-verified TLS.
func (e *Examiner) Reconcile(ctx context.Context, w *Work, budget ExaminerBudget) error {
	if e == nil || e.prov == nil {
		return nil
	}
	e.setBlockedHourly(0)
	loadErr := e.reloadState(true)
	var spendErr error
	needRound := roundNeedingExam(w)
	e.mu.RLock()
	owner := e.owner
	saved := e.cloneStateLocked()
	wasReady := e.ready
	wasUpstream := e.upstream
	e.mu.RUnlock()
	preNow := e.now()
	_, _, preAccrued := snapshotFromState(saved, e.home, preNow, e.cfg.Timeout, e.cfg.MaxPrice)
	prevUnresolved := append([]ExaminerInstance(nil), saved.Unresolved...)
	listReqStart := e.now()
	rawInsts, err := e.prov.ListExaminers(ctx)
	if err != nil {
		e.teardownKnownDueOnListErr(ctx, saved, needRound == "", e.now())
		return fmt.Errorf("listing examiner instances: %w", err)
	}
	insts := filterOwnedExaminers(rawInsts, owner, saved.InstanceID, saved.ReservedLabel, saved.Unresolved)
	fleetExaminers := readFleetExaminers(e.home)
	now := e.now()
	listedAt := listReqStart
	prevUnresolved = mergeFleetExaminersIntoUnresolved(prevUnresolved, fleetExaminers)
	saved.Unresolved = cloneExaminerInstances(prevUnresolved)
	savedTermInst, savedFleetTerm := mergeFleetExaminerIntoSaved(&saved, fleetExaminers[saved.InstanceID], now)
	listedIDs := make(map[string]bool, len(insts))
	hadUnresolved := make(map[string]bool, len(prevUnresolved))
	for _, u := range prevUnresolved {
		hadUnresolved[u.ID] = true
	}
	matchedReserved := false
	for i := range insts {
		var prevPtr *ExaminerInstance
		if prev, ok := findUnresolved(prevUnresolved, insts[i].ID); ok {
			prevCopy := prev
			prevPtr = &prevCopy
		}
		if fex := fleetExaminers[insts[i].ID]; fex != nil {
			if prevPtr == nil {
				cp := cloneExaminerInstance(*fex)
				prevPtr = &cp
			} else {
				merged := mergeExaminerInstance(*prevPtr, *fex)
				prevPtr = &merged
			}
		}
		var savedPtr *examinerState
		if saved.InstanceID != "" && insts[i].ID == saved.InstanceID {
			savedPtr = &saved
		} else if !matchedReserved && saved.ReservedLabel != "" && insts[i].Label == saved.ReservedLabel {
			matchedReserved = true
			savedPtr = &saved
		}
		observeExaminerPoll(prevPtr, savedPtr, &insts[i], now)
		if prevPtr != nil {
			insts[i] = mergeExaminerInstance(*prevPtr, insts[i])
		} else if savedPtr == nil {
			normalizeFreshExaminerTransfer(&insts[i], now)
		}
		listedIDs[insts[i].ID] = true
	}
	type endedRecord struct {
		rec              podRecord
		endedAt          time.Time
		flushedToJournal bool
	}
	confirmMissingUnresolvedDeletes := func(prevU, listed []ExaminerInstance, skipID, why string) (still []ExaminerInstance, ended []endedRecord, endedReserved bool, endErr error, ckptErr error) {
		if len(prevU) == 0 || e.dryRun {
			return nil, nil, false, nil, nil
		}
		lIDs := make(map[string]bool, len(listed))
		for _, inst := range listed {
			lIDs[inst.ID] = true
		}
		for _, prev := range prevU {
			if prev.ID == "" || prev.ID == skipID || lIDs[prev.ID] {
				continue
			}
			if alreadyRetired, rerr := spentHasExaminerErr(e.home, prev.ID); rerr == nil && alreadyRetired {
				if saved.InstanceID == "" && saved.PendingRent && saved.ReservedLabel != "" && prev.Label == saved.ReservedLabel {
					endedReserved = true
					wasReady, wasUpstream = false, ""
				}
				continue
			}
			if (prev.State == "ended" || prev.State == "gone") && !prev.ObservedLiveAt.IsZero() && !prev.ObservedLiveAt.After(now) {
				endedAt := prev.ObservedLiveAt
				matchesReserved := saved.InstanceID == "" && saved.PendingRent && saved.ReservedLabel != "" && prev.Label == saved.ReservedLabel
				var fallbackStart time.Time
				fallbackPrice := 0.0
				rid := ""
				if matchesReserved {
					fallbackStart = saved.Created
					fallbackPrice, _ = examinerObservedRate(saved.Price, saved.DiskCost, prev)
					mergeSavedTransferIntoInstance(saved, &prev, endedAt)
					rid = saved.RoundID
					endedReserved = true
				}
				rec := e.buildEndedFromInstance(prev, fallbackStart, fallbackPrice, endedAt, rid, "provider confirmed examiner destroyed")
				flushed, cerr := e.recordClosingPending(&saved, rec, matchesReserved, loadErr)
				if cerr != nil && ckptErr == nil {
					ckptErr = cerr
				}
				if matchesReserved {
					wasReady, wasUpstream = false, ""
				}
				ended = append(ended, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
				continue
			}
			if err := e.prov.EndExaminer(ctx, prev.ID); err != nil {
				prev.Unconfirmed = true
				still = append(still, prev)
				e.say("could not confirm termination of missing examiner GPU (machine %s): %v", prev.ID, err)
				if endErr == nil {
					endErr = fmt.Errorf("confirming termination of missing examiner GPU %s: %w", prev.ID, err)
				}
				continue
			}
			endedAt := e.now()
			matchesReserved := saved.InstanceID == "" && saved.PendingRent && saved.ReservedLabel != "" && prev.Label == saved.ReservedLabel
			if matchesReserved {
				if prev.Created.IsZero() && !saved.Created.IsZero() {
					prev.Created = saved.Created
				}
				prev.Price, prev.DiskCost = examinerObservedRate(saved.Price, saved.DiskCost, prev)
				mergeSavedTransferIntoInstance(saved, &prev, endedAt)
				endedReserved = true
			}
			rec := e.buildEndedFromMissingInstance(prev, endedAt, why)
			if matchesReserved && rec.Round == "" {
				rec.Round = saved.RoundID
			}
			flushed, cerr := e.recordClosingPending(&saved, rec, matchesReserved, loadErr)
			if cerr != nil && ckptErr == nil {
				ckptErr = cerr
			}
			if matchesReserved {
				wasReady, wasUpstream = false, ""
			}
			ended = append(ended, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
		}
		return still, ended, endedReserved, endErr, ckptErr
	}
	retireMappedPendingRent := func() (ended []endedRecord, retired bool, ckptErr error) {
		if saved.InstanceID != "" || !saved.PendingRent || saved.ReservedLabel == "" {
			return nil, false, nil
		}
		mappedID := readFleetExaminerLabel(e.home, saved.ReservedLabel)
		if mappedID == "" || listedIDs[mappedID] {
			return nil, false, nil
		}
		if alreadyRetired, rerr := spentHasExaminerErr(e.home, mappedID); rerr == nil && alreadyRetired {
			e.clearState()
			saved.InstanceID, saved.PendingRent, saved.ReservedLabel = "", false, ""
			wasReady, wasUpstream = false, ""
			return nil, true, nil
		}
		if fex := fleetExaminers[mappedID]; fex != nil && (fex.State == "ended" || fex.State == "gone") && !fex.ObservedLiveAt.IsZero() && !fex.ObservedLiveAt.After(now) {
			termInst := cloneExaminerInstance(*fex)
			endedAt := termInst.ObservedLiveAt
			fallbackPrice, _ := examinerObservedRate(saved.Price, saved.DiskCost, termInst)
			mergeSavedTransferIntoInstance(saved, &termInst, endedAt)
			rec := e.buildEndedFromInstance(termInst, saved.Created, fallbackPrice, endedAt, saved.RoundID, "provider confirmed examiner destroyed")
			flushed, cerr := e.recordClosingPending(&saved, rec, true, loadErr)
			wasReady, wasUpstream = false, ""
			return []endedRecord{{rec: rec, endedAt: endedAt, flushedToJournal: flushed}}, true, cerr
		}
		return nil, false, nil
	}
	reconcilePostTeardownBilling := func(ended []endedRecord, failed []ExaminerInstance, activeInst *ExaminerInstance) (stateChanged bool, syncErr error, billingNow time.Time) {
		billingNow = e.now()
		syncList := make([]ExaminerInstance, 0, len(ended)+len(failed)+1)
		endedIdx := make([]int, len(ended))
		for i := range ended {
			if (e.onSpent != nil && !ended[i].flushedToJournal) || ended[i].rec.ID == "" {
				// When e.onSpent != nil and not already flushed to spent.jsonl, ended[i].rec is
				// durably in saved.PendingSpends and e.state.PendingSpends, so syncDatedCharges
				// updates it directly.
				endedIdx[i] = -1
				continue
			}
			endedIdx[i] = len(syncList)
			instCopy := ExaminerInstance{
				ID:                ended[i].rec.ID,
				Created:           ended[i].rec.Start,
				TransferDollars:   ended[i].rec.FixedCost,
				TransferEstimated: ended[i].rec.FixedCostEstimated,
			}
			instCopy.setTransferState(ended[i].rec.transferState())
			syncList = append(syncList, instCopy)
		}
		failedBase := len(syncList)
		syncList = append(syncList, failed...)
		activeIdx := -1
		if activeInst != nil {
			activeIdx = len(syncList)
			syncList = append(syncList, *activeInst)
		}
		stateChanged, syncErr = e.syncDatedCharges(ctx, &saved, syncList, billingNow)
		for i := range ended {
			if idx := endedIdx[i]; idx >= 0 {
				ended[i].rec.setTransferState(syncList[idx].transferState())
			}
		}
		for i := range failed {
			failed[i] = syncList[failedBase+i]
		}
		if activeIdx >= 0 && activeInst != nil {
			*activeInst = syncList[activeIdx]
		}
		return stateChanged, syncErr, billingNow
	}

	// Case 1: no open round needs an exam -> tear down every owned examiner instance FIRST,
	// persisting each contract before/after DELETE with its exact DELETE-acknowledged end time
	// before reconciling dated billing, so neither a stalled billing endpoint nor a crash during
	// billing can delay DELETE or lose spend.
	if needRound == "" {
		var firstEndErr error
		var failedEnds []ExaminerInstance
		var endedQueue []endedRecord
		endedSaved := false
		for _, inst := range insts {
			matchesSaved := (saved.InstanceID != "" && inst.ID == saved.InstanceID) ||
				(saved.ReservedLabel != "" && inst.Label == saved.ReservedLabel)
			if inst.State == "gone" || inst.State == "ended" {
				if e.dryRun {
					continue
				}
				endedAt := inst.ObservedLiveAt
				if endedAt.IsZero() || endedAt.After(now) {
					endedAt = now
				}
				var fallbackStart time.Time
				fallbackPrice := 0.0
				rid := ""
				if matchesSaved {
					fallbackStart = saved.Created
					fallbackPrice, _ = examinerObservedRate(saved.Price, saved.DiskCost, inst)
					mergeSavedTransferIntoInstance(saved, &inst, endedAt)
					rid = saved.RoundID
					endedSaved = true
				} else if !hadUnresolved[inst.ID] {
					normalizeFreshExaminerTransfer(&inst, endedAt)
				}
				rec := e.buildEndedFromInstance(inst, fallbackStart, fallbackPrice, endedAt, rid, "provider confirmed examiner destroyed")
				flushed, cerr := e.recordClosingPending(&saved, rec, matchesSaved, loadErr)
				if cerr != nil && spendErr == nil {
					spendErr = cerr
				}
				if matchesSaved {
					wasReady, wasUpstream = false, ""
				}
				endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
				continue
			}
			if e.dryRun {
				e.say("would end examiner GPU (machine %s): no open round needs an exam", inst.ID)
				continue
			}
			if cerr := e.ensureClosingTracked(inst, &saved, matchesSaved, hadUnresolved[inst.ID], now, loadErr); cerr != nil && spendErr == nil {
				spendErr = cerr
			}
			if err := e.prov.EndExaminer(ctx, inst.ID); err != nil {
				e.promoteReservedInstance(&saved, inst)
				if inst.ID == saved.InstanceID {
					e.noteSavedBilling(&saved, inst)
					e.noteSavedPrice(&saved, inst)
					if inst.Created.IsZero() && !saved.Created.IsZero() {
						inst.Created = saved.Created
					}
					inst.Price, inst.DiskCost = examinerObservedRate(saved.Price, saved.DiskCost, inst)
					mergeSavedTransferIntoInstance(saved, &inst, now)
				} else if !hadUnresolved[inst.ID] {
					normalizeFreshExaminerTransfer(&inst, now)
				}
				failedEnds = append(failedEnds, inst)
				e.say("could not end examiner GPU (machine %s): %v", inst.ID, err)
				if firstEndErr == nil {
					firstEndErr = fmt.Errorf("ending examiner GPU %s: %w", inst.ID, err)
				}
				continue
			}
			endedAt := e.now()
			var fallbackStart time.Time
			fallbackPrice := 0.0
			rid := ""
			if matchesSaved {
				fallbackStart = saved.Created
				fallbackPrice, _ = examinerObservedRate(saved.Price, saved.DiskCost, inst)
				mergeSavedTransferIntoInstance(saved, &inst, endedAt)
				rid = saved.RoundID
				endedSaved = true
			} else if !hadUnresolved[inst.ID] {
				normalizeFreshExaminerTransfer(&inst, endedAt)
			}
			start := inst.Created
			if start.IsZero() {
				start = fallbackStart
			}
			dur := endedAt.Sub(start).Round(time.Second)
			if start.IsZero() || dur < 0 {
				dur = 0
			}
			e.say("ended examiner GPU (machine %s, up %s): exam posted", inst.ID, dur)
			rec := e.buildEndedFromInstance(inst, fallbackStart, fallbackPrice, endedAt, rid, "exam posted")
			flushed, cerr := e.recordClosingPending(&saved, rec, matchesSaved, loadErr)
			if cerr != nil && spendErr == nil {
				spendErr = cerr
			}
			if matchesSaved {
				wasReady, wasUpstream = false, ""
			}
			endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
		}
		if e.dryRun {
			if saved.InstanceID != "" && !listedIDs[saved.InstanceID] && !savedFleetTerm && !spentHasExaminer(e.home, saved.InstanceID) {
				e.say("would end missing examiner GPU (machine %s): no open round needs an exam", saved.InstanceID)
			}
			return loadErr
		}
		stillUnresolved, endedMissing, uEndedSaved, uEndErr, uCkptErr := confirmMissingUnresolvedDeletes(prevUnresolved, insts, saved.InstanceID, "unresolved examiner orphan confirmed ended during idle cleanup")
		if uEndedSaved {
			endedSaved = true
		}
		if uCkptErr != nil && spendErr == nil {
			spendErr = uCkptErr
		}
		failedEnds = append(failedEnds, stillUnresolved...)
		endedQueue = append(endedQueue, endedMissing...)
		if uEndErr != nil && firstEndErr == nil {
			firstEndErr = uEndErr
		}
		if saved.InstanceID != "" && !endedSaved && !listedIDs[saved.InstanceID] {
			if alreadyRetired, rerr := spentHasExaminerErr(e.home, saved.InstanceID); rerr == nil && alreadyRetired {
				e.clearState()
				saved.InstanceID, saved.PendingRent, saved.ReservedLabel = "", false, ""
				wasReady, wasUpstream = false, ""
				endedSaved = true
			} else if savedFleetTerm {
				endedAt := savedTermInst.ObservedLiveAt
				rec := e.buildEndedFromInstance(savedTermInst, saved.Created, saved.Price, endedAt, saved.RoundID, "provider confirmed examiner destroyed")
				flushed, cerr := e.recordClosingPending(&saved, rec, true, loadErr)
				if cerr != nil && spendErr == nil {
					spendErr = cerr
				}
				wasReady, wasUpstream = false, ""
				endedSaved = true
				endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
			} else if err := e.prov.EndExaminer(ctx, saved.InstanceID); err != nil {
				failedEnds = append(failedEnds, savedOrphanInstance(saved, prevUnresolved))
				e.say("could not end missing examiner GPU (machine %s): %v", saved.InstanceID, err)
				if firstEndErr == nil {
					firstEndErr = fmt.Errorf("ending missing examiner GPU %s: %w", saved.InstanceID, err)
				}
			} else {
				endedAt := e.now()
				rec := e.buildEndedFromMissingSaved(saved, endedAt, "examiner confirmed ended during idle cleanup")
				flushed, cerr := e.recordClosingPending(&saved, rec, true, loadErr)
				if cerr != nil && spendErr == nil {
					spendErr = cerr
				}
				wasReady, wasUpstream = false, ""
				endedSaved = true
				endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
			}
		}
		if !endedSaved {
			endedPending, retiredPending, pCkptErr := retireMappedPendingRent()
			if retiredPending {
				endedSaved = true
			}
			if pCkptErr != nil && spendErr == nil {
				spendErr = pCkptErr
			}
			endedQueue = append(endedQueue, endedPending...)
		}
		// Reconcile dated billing AFTER all DELETE calls and durable PendingSpends checkpoints.
		if len(endedQueue) > 0 || len(failedEnds) > 0 || saved.InstanceID != "" || len(saved.PendingSpends) > 0 {
			if stateChanged, _, _ := reconcilePostTeardownBilling(endedQueue, failedEnds, nil); stateChanged && loadErr == nil {
				e.mu.RLock()
				stCopy := e.cloneStateLocked()
				e.mu.RUnlock()
				if serr := e.saveState(&stCopy); serr != nil && spendErr == nil {
					spendErr = fmt.Errorf("saving reconciled examiner dated transfer charges: %w", serr)
				}
			}
		}
		if _, ferr := e.flushPendingSpendsRecords(); ferr != nil && spendErr == nil {
			spendErr = ferr
		}
		e.setUnresolved(failedEnds)
		if firstEndErr != nil {
			e.proxyOffline()
			return firstEndErr
		}
		if saved.InstanceID == "" && !endedSaved && e.pendingRentActive(saved, now) {
			e.proxyOffline()
			if spendErr != nil {
				return spendErr
			}
			return loadErr
		}
		if saved.InstanceID != "" || saved.PendingRent || wasReady {
			e.clearState()
		}
		if spendErr != nil {
			return spendErr
		}
		return loadErr
	}

	// Case 2: needRound needs an exam.
	// If examiner.json could not be read or flushed cleanly (loadErr != nil), defer any
	// identity-dependent stray deletion until durable state is readable so a restarted or
	// degraded controller never destroys the active round's examiner; independently established
	// timeout expiry, missing-orphan confirmation, and proxy teardown still proceed.
	if loadErr != nil {
		if timeoutErr := e.enforceOwnedTimeouts(ctx, insts, saved, now, true, fleetExaminers); timeoutErr != nil {
			_ = e.flushPendingSpends()
			return timeoutErr
		}
		_ = e.flushPendingSpends()
		e.say("not renting examiner GPU for %s: examiner state unavailable (%v)", needRound, loadErr)
		return loadErr
	}

	// Find if our known owned instance is alive, has a pinned cert + key, and is within TTL;
	// destroy any stopped, expired, duplicate, or orphaned owned instances FIRST (before dated
	// billing sync) so stalled billing endpoints never delay DELETE. Never rent a replacement
	// while any live owned orphan fails deletion.
	var active *ExaminerInstance
	var strayEndErr error
	var failedEnds []ExaminerInstance
	var endedQueue []endedRecord
	endedSaved := false
	endedToday := 0.0
	dryRunTimedOut := false
	for i := range insts {
		inst := insts[i]
		if examinerStateUsable(inst.State) &&
			saved.InstanceID == "" &&
			saved.PendingRent &&
			saved.ReservedLabel != "" &&
			inst.Label == saved.ReservedLabel &&
			saved.APIKey != "" &&
			saved.CertPEM != "" &&
			active == nil {
			e.promoteReservedInstance(&saved, inst)
			e.noteSavedBilling(&saved, inst)
			if err := e.persistState(&saved); err != nil && spendErr == nil {
				spendErr = fmt.Errorf("saving adopted examiner.json: %w", err)
			}
		}
		keep := examinerStateUsable(inst.State) &&
			saved.InstanceID != "" &&
			inst.ID == saved.InstanceID &&
			saved.APIKey != "" &&
			saved.CertPEM != "" &&
			active == nil
		if keep {
			billingChanged := e.noteSavedBilling(&saved, inst)
			priceChanged := e.noteSavedPrice(&saved, inst)
			if (billingChanged || priceChanged) && !e.dryRun {
				if err := e.persistState(&saved); err != nil && spendErr == nil {
					spendErr = fmt.Errorf("saving updated examiner.json state: %w", err)
				}
			}
			created := saved.Created
			if created.IsZero() {
				created = inst.Created
			}
			if !created.IsZero() && now.Sub(created) > e.cfg.Timeout {
				if e.dryRun {
					dryRunTimedOut = true
					e.say("would end timed-out examiner GPU (machine %s): exceeded --examiner-timeout (%s)", inst.ID, e.cfg.Timeout)
					continue
				}
				if cerr := e.ensureClosingTracked(inst, &saved, true, hadUnresolved[inst.ID], now, loadErr); cerr != nil && spendErr == nil {
					spendErr = cerr
				}
				if err := e.prov.EndExaminer(ctx, inst.ID); err != nil {
					if inst.Created.IsZero() {
						inst.Created = created
					}
					inst.Price, inst.DiskCost = examinerObservedRate(saved.Price, saved.DiskCost, inst)
					mergeSavedTransferIntoInstance(saved, &inst, now)
					e.noteSavedBilling(&saved, inst)
					e.proxyOffline()
					failedEnds = append(failedEnds, inst)
					e.say("could not end timed-out examiner GPU (machine %s): %v", inst.ID, err)
					if strayEndErr == nil {
						strayEndErr = fmt.Errorf("ending timed-out examiner GPU %s: %w", inst.ID, err)
					}
					continue
				}
				endedAt := e.now()
				mergeSavedTransferIntoInstance(saved, &inst, endedAt)
				e.say("ended examiner GPU (machine %s): exceeded --examiner-timeout (%s)", inst.ID, e.cfg.Timeout)
				rec := e.buildEndedFromInstance(inst, saved.Created, saved.Price, endedAt, saved.RoundID, "exceeded examiner timeout")
				flushed, cerr := e.recordClosingPending(&saved, rec, true, loadErr)
				if cerr != nil && spendErr == nil {
					spendErr = cerr
				}
				wasReady, wasUpstream = false, ""
				endedSaved = true
				endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
				continue
			}
		}
		if keep {
			active = &insts[i]
			continue
		}
		matchesSaved := (saved.InstanceID != "" && inst.ID == saved.InstanceID) ||
			(saved.ReservedLabel != "" && inst.Label == saved.ReservedLabel)
		if inst.State == "gone" || inst.State == "ended" {
			// Provider already confirmed this instance destroyed: retire its spend immediately
			// without calling EndExaminer or placing it in Unresolved (which would block new creates).
			if e.dryRun {
				continue
			}
			endedAt := inst.ObservedLiveAt
			if endedAt.IsZero() || endedAt.After(now) {
				endedAt = now
			}
			var fallbackStart time.Time
			fallbackPrice := 0.0
			rid := ""
			if matchesSaved {
				fallbackStart = saved.Created
				fallbackPrice, _ = examinerObservedRate(saved.Price, saved.DiskCost, inst)
				mergeSavedTransferIntoInstance(saved, &inst, endedAt)
				rid = saved.RoundID
				endedSaved = true
			} else if !hadUnresolved[inst.ID] {
				normalizeFreshExaminerTransfer(&inst, endedAt)
			}
			rec := e.buildEndedFromInstance(inst, fallbackStart, fallbackPrice, endedAt, rid, "provider confirmed examiner destroyed")
			flushed, cerr := e.recordClosingPending(&saved, rec, matchesSaved, loadErr)
			if cerr != nil && spendErr == nil {
				spendErr = cerr
			}
			if matchesSaved {
				wasReady, wasUpstream = false, ""
			}
			endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
			continue
		}
		if e.dryRun {
			e.say("would end stray examiner GPU (machine %s, state %s)", inst.ID, inst.State)
			continue
		}
		if cerr := e.ensureClosingTracked(inst, &saved, matchesSaved, hadUnresolved[inst.ID], now, loadErr); cerr != nil && spendErr == nil {
			spendErr = cerr
		}
		if err := e.prov.EndExaminer(ctx, inst.ID); err != nil {
			e.promoteReservedInstance(&saved, inst)
			if inst.ID == saved.InstanceID {
				e.noteSavedBilling(&saved, inst)
				e.noteSavedPrice(&saved, inst)
				if inst.Created.IsZero() && !saved.Created.IsZero() {
					inst.Created = saved.Created
				}
				inst.Price, inst.DiskCost = examinerObservedRate(saved.Price, saved.DiskCost, inst)
				mergeSavedTransferIntoInstance(saved, &inst, now)
			} else if !hadUnresolved[inst.ID] {
				normalizeFreshExaminerTransfer(&inst, now)
			}
			failedEnds = append(failedEnds, inst)
			e.say("could not end stray examiner GPU (machine %s): %v", inst.ID, err)
			if strayEndErr == nil {
				strayEndErr = fmt.Errorf("ending stray examiner GPU %s: %w", inst.ID, err)
			}
			continue
		}
		endedAt := e.now()
		var fallbackStart time.Time
		fallbackPrice := 0.0
		rid := ""
		if matchesSaved {
			fallbackStart = saved.Created
			fallbackPrice, _ = examinerObservedRate(saved.Price, saved.DiskCost, inst)
			mergeSavedTransferIntoInstance(saved, &inst, endedAt)
			rid = saved.RoundID
			endedSaved = true
		} else if !hadUnresolved[inst.ID] {
			normalizeFreshExaminerTransfer(&inst, endedAt)
		}
		e.say("ended stray examiner GPU (machine %s, state %s)", inst.ID, inst.State)
		rec := e.buildEndedFromInstance(inst, fallbackStart, fallbackPrice, endedAt, rid, "stray or orphaned examiner instance")
		flushed, cerr := e.recordClosingPending(&saved, rec, matchesSaved, loadErr)
		if cerr != nil && spendErr == nil {
			spendErr = cerr
		}
		if matchesSaved {
			wasReady, wasUpstream = false, ""
		}
		endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
	}
	missingSavedHeld := false
	if !e.dryRun {
		stillUnresolved, endedMissing, uEndedSaved, uEndErr, uCkptErr := confirmMissingUnresolvedDeletes(prevUnresolved, insts, saved.InstanceID, "unresolved examiner orphan confirmed ended during reconciliation")
		if uEndedSaved {
			endedSaved = true
		}
		if uCkptErr != nil && spendErr == nil {
			spendErr = uCkptErr
		}
		failedEnds = append(failedEnds, stillUnresolved...)
		endedQueue = append(endedQueue, endedMissing...)
		if uEndErr != nil && strayEndErr == nil {
			strayEndErr = uEndErr
		}
		if saved.InstanceID != "" && !endedSaved && !listedIDs[saved.InstanceID] {
			// If spent.jsonl already holds a durable terminal record for saved.InstanceID (e.g.
			// after an unwritable-dir fallback or crash between journal append and state clear),
			// clear the stale examiner.json immediately instead of stalling for --examiner-timeout.
			if alreadyRetired, rerr := spentHasExaminerErr(e.home, saved.InstanceID); rerr == nil && alreadyRetired {
				e.clearState()
				saved.InstanceID, saved.PendingRent, saved.ReservedLabel = "", false, ""
				wasReady, wasUpstream = false, ""
				endedSaved = true
			} else if savedFleetTerm {
				endedAt := savedTermInst.ObservedLiveAt
				rec := e.buildEndedFromInstance(savedTermInst, saved.Created, saved.Price, endedAt, saved.RoundID, "provider confirmed examiner destroyed")
				flushed, cerr := e.recordClosingPending(&saved, rec, true, loadErr)
				if cerr != nil && spendErr == nil {
					spendErr = cerr
				}
				wasReady, wasUpstream = false, ""
				endedSaved = true
				endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
			} else {
				// Never clear a healthy acknowledged contract or record terminal spend on a single
				// missing provider listing (eventual consistency or delayed label visibility).
				// However, if the instance was already condemned (Unresolved from a prior failed
				// teardown), lacks credentials to adopt, has a zero creation time, or has exceeded TTL,
				// confirm termination via EndExaminer now instead of stalling synthesis.
				_, wasUnresolved := findUnresolved(prevUnresolved, saved.InstanceID)
				timedOut := saved.Created.IsZero() || now.Sub(saved.Created) > e.cfg.Timeout
				unadoptable := saved.APIKey == "" || saved.CertPEM == ""
				if timedOut || wasUnresolved || unadoptable {
					if err := e.prov.EndExaminer(ctx, saved.InstanceID); err != nil {
						failedEnds = append(failedEnds, savedOrphanInstance(saved, prevUnresolved))
						e.say("could not end missing examiner GPU (machine %s): %v", saved.InstanceID, err)
						if strayEndErr == nil {
							strayEndErr = fmt.Errorf("ending missing examiner GPU %s: %w", saved.InstanceID, err)
						}
					} else {
						endedAt := e.now()
						why := "examiner confirmed ended after omission from provider listing"
						if timedOut {
							e.say("ended missing timed-out examiner GPU (machine %s): exceeded --examiner-timeout (%s)", saved.InstanceID, e.cfg.Timeout)
							why = "timed-out examiner confirmed ended after omission from provider listing"
						} else {
							e.say("ended missing examiner GPU (machine %s): confirmed terminated", saved.InstanceID)
						}
						rec := e.buildEndedFromMissingSaved(saved, endedAt, why)
						flushed, cerr := e.recordClosingPending(&saved, rec, true, loadErr)
						if cerr != nil && spendErr == nil {
							spendErr = cerr
						}
						wasReady, wasUpstream = false, ""
						endedSaved = true
						endedQueue = append(endedQueue, endedRecord{rec: rec, endedAt: endedAt, flushedToJournal: flushed})
					}
				} else {
					missingSavedHeld = true
					e.syncSavedOmission(&saved, loadErr != nil)
					e.say("examiner GPU %s omitted from provider listing; keeping reservation until it reappears or terminates", saved.InstanceID)
				}
			}
		}
		if !endedSaved {
			endedPending, retiredPending, pCkptErr := retireMappedPendingRent()
			if retiredPending {
				endedSaved = true
			}
			if pCkptErr != nil && spendErr == nil {
				spendErr = pCkptErr
			}
			endedQueue = append(endedQueue, endedPending...)
		}
	}

	// In standalone mode (without Fleet's CurrentSpentToday callback), also include recently
	// retired examiner contracts from spent.jsonl in dated-billing reconciliation so delayed
	// invoices (or early journal flushes under unwritable-dir fallback) are accounted for.
	var retiredStandalone []endedRecord
	var retiredPreTransfer []float64
	if budget.CurrentSpentToday == nil && e.home != "" {
		sum, serr := readSpentFile(filepath.Join(e.home, "spent.jsonl"))
		if serr != nil {
			if spendErr == nil {
				spendErr = fmt.Errorf("reading spend log: %w", serr)
			}
		} else if sum != nil {
			recentCutoff := startOfDay(now).AddDate(0, 0, -1)
			inQueue := map[string]bool{}
			for _, er := range endedQueue {
				if er.rec.ID != "" {
					inQueue[er.rec.ID] = true
				}
			}
			for _, p := range saved.PendingSpends {
				if p.ID != "" {
					inQueue[p.ID] = true
				}
			}
			for _, rec := range sum.records {
				if rec.Market != "vast" || rec.For != "examiner" || rec.ID == "" || inQueue[rec.ID] {
					continue
				}
				if rec.End.IsZero() || !rec.End.Before(recentCutoff) || (!rec.Start.IsZero() && !rec.Start.Before(recentCutoff)) {
					inQueue[rec.ID] = true
					wEnd := now
					if rec.End.After(wEnd) {
						wEnd = rec.End
					}
					retiredPreTransfer = append(retiredPreTransfer, rec.transferState().dollarsBetween(rec.FixedCost, rec.FixedCostEstimated, rec.Start, startOfDay(now), wEnd, true))
					retiredStandalone = append(retiredStandalone, endedRecord{rec: rec, endedAt: rec.End, flushedToJournal: true})
				}
			}
		}
	}

	// Reconcile dated billing AFTER all Case 2 teardowns and durable PendingSpends checkpoints.
	var chargesSyncedAt time.Time
	var chargesSyncErr error
	billingNow := e.now()
	hasExaminerBillingTarget := len(endedQueue) > 0 || len(retiredStandalone) > 0 || len(failedEnds) > 0 || active != nil || saved.InstanceID != "" || len(saved.Unresolved) > 0 || len(saved.PendingSpends) > 0
	if hasExaminerBillingTarget {
		combinedEnded := append(append([]endedRecord(nil), endedQueue...), retiredStandalone...)
		stateChanged, serr, bNow := reconcilePostTeardownBilling(combinedEnded, failedEnds, active)
		copy(endedQueue, combinedEnded[:len(endedQueue)])
		copy(retiredStandalone, combinedEnded[len(endedQueue):])
		billingNow = bNow
		chargesSyncErr = serr
		if chargesSyncErr == nil {
			chargesSyncedAt = billingNow
		}
		if stateChanged && !e.dryRun && loadErr == nil {
			e.mu.RLock()
			stCopy := e.cloneStateLocked()
			e.mu.RUnlock()
			if serr := e.saveState(&stCopy); serr != nil && spendErr == nil {
				spendErr = fmt.Errorf("saving reconciled examiner dated transfer charges: %w", serr)
			}
		}
	} else {
		chargesSyncedAt = billingNow
	}
	type endedTransferTrack struct {
		inst      ExaminerInstance
		fixed     float64
		fixedEst  bool
		start     time.Time
		baseToday float64
	}
	var endedTracks []endedTransferTrack
	if !e.dryRun {
		var archivedRecs []podRecord
		if e.onSpent != nil {
			flushedRecs, ferr := e.flushPendingSpendsRecords()
			if ferr != nil && spendErr == nil {
				spendErr = ferr
			}
			archivedRecs = flushedRecs
			seenArchived := map[string]bool{}
			for _, rec := range archivedRecs {
				if rec.ID != "" {
					seenArchived[rec.ID] = true
				}
			}
			for _, er := range endedQueue {
				if er.flushedToJournal && er.rec.ID != "" && !seenArchived[er.rec.ID] {
					seenArchived[er.rec.ID] = true
					archivedRecs = append(archivedRecs, er.rec)
				}
			}
		} else {
			for _, er := range endedQueue {
				if er.rec.ID != "" {
					archivedRecs = append(archivedRecs, er.rec)
				}
			}
		}
		for _, rec := range archivedRecs {
			windowEnd := billingNow
			if rec.End.After(windowEnd) {
				windowEnd = rec.End
			}
			endedToday += rec.dollarsBetween(startOfDay(billingNow), windowEnd)
			instCopy := ExaminerInstance{
				ID:                rec.ID,
				Created:           rec.Start,
				TransferDollars:   rec.FixedCost,
				TransferEstimated: rec.FixedCostEstimated,
			}
			instCopy.setTransferState(rec.transferState())
			endedTracks = append(endedTracks, endedTransferTrack{
				inst:      instCopy,
				fixed:     rec.FixedCost,
				fixedEst:  rec.FixedCostEstimated,
				start:     rec.Start,
				baseToday: rec.transferState().dollarsBetween(rec.FixedCost, rec.FixedCostEstimated, rec.Start, startOfDay(billingNow), windowEnd, true),
			})
		}
		e.setUnresolved(failedEnds)
	} else if dryRunTimedOut || (saved.InstanceID != "" && !listedIDs[saved.InstanceID]) {
		return nil
	}
	for i, er := range retiredStandalone {
		instCopy := ExaminerInstance{
			ID:                er.rec.ID,
			Created:           er.rec.Start,
			TransferDollars:   er.rec.FixedCost,
			TransferEstimated: er.rec.FixedCostEstimated,
		}
		instCopy.setTransferState(er.rec.transferState())
		endedTracks = append(endedTracks, endedTransferTrack{
			inst:      instCopy,
			fixed:     er.rec.FixedCost,
			fixedEst:  er.rec.FixedCostEstimated,
			start:     er.rec.Start,
			baseToday: retiredPreTransfer[i],
		})
	}

	if active != nil {
		if examinerStateUsable(active.State) && active.PublicIP != "" && active.HostPort != "" {
			upstream := "https://" + net.JoinHostPort(active.PublicIP, active.HostPort)
			if !wasReady || wasUpstream != upstream {
				if e.probeModels(ctx, upstream, saved.APIKey, saved.CertPEM) {
					if st, ok, err := e.setUpstream(saved.InstanceID, upstream, saved.APIKey, saved.CertPEM); err == nil && ok {
						_ = e.persistState(&st)
						boot := now.Sub(saved.Created).Round(time.Second)
						if saved.Created.IsZero() || boot < 0 {
							boot = 0
						}
						e.say("examiner GPU ready in %s (%s -> %s, %s, TLS pinned)", boot, e.cfg.Addr, upstream, e.cfg.Model)
					}
				}
			}
		}
		if strayEndErr != nil {
			return strayEndErr
		}
		if spendErr != nil {
			return spendErr
		}
		return nil
	}

	// Do NOT rent a replacement while an owned orphan could not be confirmed destroyed.
	if strayEndErr != nil {
		e.proxyOffline()
		return strayEndErr
	}

	// Keep an acknowledged contract omitted from a stale listing intact (credentials, slot,
	// hourly charge) without renting a replacement or recording terminal spend.
	if missingSavedHeld {
		if spendErr != nil {
			return spendErr
		}
		return nil
	}

	// Preserve an unresolved pre-rental reservation across stale provider listings until the
	// provider confirms its outcome (the delayed instance appears and is adopted or ended), so a
	// lost create confirmation can never trigger a second paid rental exceeding --max/--max-hourly.
	if saved.InstanceID == "" && saved.PendingRent && !endedSaved {
		elapsed := time.Duration(0)
		if !saved.Created.IsZero() && now.After(saved.Created) {
			elapsed = now.Sub(saved.Created).Round(time.Second)
		}
		if e.cfg.Timeout > 0 && elapsed > e.cfg.Timeout {
			e.say("examiner GPU reservation %s remains unresolved after %s (past --examiner-timeout %s); holding slot and budget until provider confirms outcome (run `stet-cloud examiner resolve` after verifying on Vast.ai)", saved.ReservedLabel, elapsed, e.cfg.Timeout)
		} else {
			e.say("waiting for pending examiner GPU reservation %s to appear (%s elapsed)", saved.ReservedLabel, elapsed)
		}
		if spendErr != nil {
			return spendErr
		}
		return nil
	} else if saved.InstanceID != "" || wasReady {
		e.clearState()
	}

	if !e.dryRun && owner == "" {
		return errors.New("examiner owner id unavailable")
	}

	if spendErr != nil {
		e.say("not renting examiner GPU for %s: spend log unavailable (%v)", needRound, spendErr)
		return spendErr
	}

	if budget.AccountingErr != nil {
		e.say("not renting examiner GPU for %s: fleet accounting unavailable (%v)", needRound, budget.AccountingErr)
		return budget.AccountingErr
	}
	if budget.MaxWorkers <= 0 {
		e.say("not renting examiner GPU for %s: %d machines already live and --max is %d; waiting for a slot", needRound, budget.LiveWorkers, budget.MaxWorkers)
		return nil
	}
	justEndedIDs := map[string]bool{}
	for _, er := range endedQueue {
		if er.rec.ID != "" {
			justEndedIDs[er.rec.ID] = true
		}
	}
	lastExLive := 0
	lastExHourly := 0.0
	refreshAdmission := func(at time.Time) (ExaminerAdmissionSnapshot, error) {
		if budget.RefreshAdmission != nil {
			snap, err := budget.RefreshAdmission()
			if err != nil {
				e.say("not renting examiner GPU for %s: fleet accounting unavailable (%v)", needRound, err)
				return ExaminerAdmissionSnapshot{}, err
			}
			return snap, nil
		}
		if budget.CurrentSpentToday != nil {
			freshSpent, err := budget.CurrentSpentToday()
			if err != nil {
				e.say("not renting examiner GPU for %s: fleet accounting unavailable (%v)", needRound, err)
				return ExaminerAdmissionSnapshot{}, err
			}
			return ExaminerAdmissionSnapshot{
				LiveWorkers:   budget.LiveWorkers,
				HourlyWorkers: budget.HourlyNow,
				SpentToday:    freshSpent,
			}, nil
		}
		for pass := 0; pass < 2; pass++ {
			at = e.now()
			if listedAt.IsZero() || at.Sub(listedAt) >= billingStaleAfter || !startOfDay(at).Equal(startOfDay(listedAt)) {
				listReqStart := e.now()
				freshRaw, lerr := e.prov.ListExaminers(ctx)
				if lerr != nil {
					e.say("not renting examiner GPU for %s: listing examiner instances before rent failed (%v)", needRound, lerr)
					return ExaminerAdmissionSnapshot{}, fmt.Errorf("listing examiner instances before rent: %w", lerr)
				}
				listedAt = listReqStart
				lastExLive = 0
				lastExHourly = 0
				for _, ex := range filterOwnedExaminers(freshRaw, owner, saved.InstanceID, saved.ReservedLabel, saved.Unresolved) {
					if ex.State == "gone" || ex.State == "ended" || justEndedIDs[ex.ID] || spentHasExaminer(e.home, ex.ID) {
						continue
					}
					lastExLive++
					if validRate(ex.Price) {
						lastExHourly += ex.Price
					} else {
						lastExHourly += e.fallbackHourlyRate()
					}
				}
			}
			at = e.now()
			if chargesSyncedAt.IsZero() || at.Sub(chargesSyncedAt) >= billingStaleAfter || !startOfDay(at).Equal(startOfDay(chargesSyncedAt)) {
				billReqStart := e.now()
				retryInsts := make([]ExaminerInstance, len(endedTracks))
				for i := range endedTracks {
					retryInsts[i] = endedTracks[i].inst
				}
				sc, serr := e.syncDatedCharges(ctx, &saved, retryInsts, billReqStart)
				chargesSyncErr = serr
				for i := range endedTracks {
					endedTracks[i].inst = retryInsts[i]
				}
				if serr == nil {
					chargesSyncedAt = billReqStart
					if sc && !e.dryRun && loadErr == nil {
						e.mu.RLock()
						stCopy := e.cloneStateLocked()
						e.mu.RUnlock()
						_ = e.saveState(&stCopy)
					}
				}
			}
			at = e.now()
			listExpired := listedAt.IsZero() || at.Sub(listedAt) >= billingStaleAfter || !startOfDay(at).Equal(startOfDay(listedAt))
			billExpired := chargesSyncedAt.IsZero() || at.Sub(chargesSyncedAt) >= billingStaleAfter || !startOfDay(at).Equal(startOfDay(chargesSyncedAt))
			if !listExpired && (!billExpired || chargesSyncErr != nil) {
				break
			}
			if pass == 1 && listExpired {
				return ExaminerAdmissionSnapshot{}, &billingCoverageError{Market: "vast", Inventory: true, Err: errors.New("Vast.ai examiner listing snapshot expired before admission")}
			}
		}
		at = e.now()
		e.mu.RLock()
		curSt := e.cloneStateLocked()
		e.mu.RUnlock()
		_, _, postAccrued := snapshotFromState(curSt, e.home, at, e.cfg.Timeout, e.cfg.MaxPrice)
		extraEnded := 0.0
		for _, trk := range endedTracks {
			curTransfer := trk.inst.transferState().dollarsBetween(trk.fixed, trk.fixedEst, trk.start, startOfDay(at), at, true)
			if curTransfer > trk.baseToday+1e-9 {
				extraEnded += curTransfer - trk.baseToday
			}
		}
		tot := max(0, budget.SpentToday-preAccrued) + endedToday + extraEnded + postAccrued
		if budget.DailyBudget > 0 && tot < budget.DailyBudget && (chargesSyncedAt.IsZero() || at.Sub(chargesSyncedAt) >= billingStaleAfter || !startOfDay(at).Equal(startOfDay(chargesSyncedAt))) {
			if curSt.InstanceID != "" || len(curSt.Unresolved) > 0 || len(curSt.PendingSpends) > 0 || len(endedQueue) > 0 || len(endedTracks) > 0 {
				berr := chargesSyncErr
				if berr == nil {
					berr = errors.New("Vast.ai billing snapshot expired before admission")
				}
				return ExaminerAdmissionSnapshot{}, &billingCoverageError{Market: "vast", Err: berr}
			}
		}
		return ExaminerAdmissionSnapshot{
			LiveWorkers:    budget.LiveWorkers,
			HourlyWorkers:  budget.HourlyNow,
			ExaminerLive:   lastExLive,
			ExaminerHourly: lastExHourly,
			SpentToday:     tot,
		}, nil
	}
	initSnap, err := refreshAdmission(e.now())
	if err != nil {
		return err
	}
	budget.LiveWorkers = initSnap.LiveWorkers
	budget.HourlyNow = initSnap.HourlyWorkers
	if initSnap.ExaminerLive > 0 {
		e.say("not renting examiner GPU for %s: owned examiner already active (%d live)", needRound, initSnap.ExaminerLive)
		return nil
	}
	spentToday := initSnap.SpentToday
	if budget.DailyBudget > 0 && spentToday >= budget.DailyBudget {
		e.say("not renting examiner GPU for %s: about $%.2f spent today, and the daily budget is $%.2f", needRound, spentToday, budget.DailyBudget)
		return nil
	}
	transferCapFor := func(spent float64) float64 {
		if budget.DailyBudget <= 0 {
			return -1
		}
		return max(0, budget.DailyBudget-spent)
	}
	ts, canTierSearch := e.prov.(examinerTieredOfferSearcher)
	_, canCapTransfer := e.prov.(examinerOfferSearcher)
	searchOffers := func(maxPrice, maxTransfer float64) ([]ExaminerOffer, error) {
		if canTierSearch {
			offs, _, err := ts.ExaminerOffersByTier(ctx, maxPrice, maxTransfer, 0, nil)
			return offs, err
		}
		if s, ok := e.prov.(examinerOfferSearcher); ok {
			return s.ExaminerOffersWithTransferCap(ctx, maxPrice, maxTransfer)
		}
		return e.prov.ExaminerOffers(ctx, maxPrice)
	}
	minFeasibleHourly := func(maxPrice, maxTransfer float64, excludeIDs map[string]bool) float64 {
		if canTierSearch {
			best := 0.0
			start := 0
			for {
				offs, tier, perr := ts.ExaminerOffersByTier(ctx, maxPrice, maxTransfer, start, excludeIDs)
				if perr != nil {
					return 0
				}
				if len(offs) == 0 {
					break
				}
				if cand := cheapestValidExaminerOffer(offs, maxPrice, maxTransfer); cand > 0 && (best == 0 || cand < best) {
					best = cand
				}
				if tier < start {
					break
				}
				start = tier + 1
			}
			return best
		}
		probe, perr := searchOffers(maxPrice, maxTransfer)
		if perr != nil {
			return 0
		}
		if len(excludeIDs) > 0 {
			filtered := make([]ExaminerOffer, 0, len(probe))
			for _, off := range probe {
				if !excludeIDs[off.ID] {
					filtered = append(filtered, off)
				}
			}
			probe = filtered
		}
		return cheapestValidExaminerOffer(probe, maxPrice, maxTransfer)
	}
	maxTransfer := transferCapFor(spentToday)
	maxBudget := budget.MaxHourly
	if e.cfg.MaxPrice > 0 && e.cfg.MaxPrice < maxBudget {
		maxBudget = e.cfg.MaxPrice
	}
	if budget.LiveWorkers >= budget.MaxWorkers {
		e.say("not renting examiner GPU for %s: %d machines already live and --max is %d; waiting for a slot", needRound, budget.LiveWorkers, budget.MaxWorkers)
		if budget.MaxHourly > 0 && maxBudget > 0 {
			e.setBlockedHourly(minFeasibleHourly(maxBudget, maxTransfer, nil))
		}
		return nil
	}
	headroom := budget.MaxHourly - budget.HourlyNow
	if budget.MaxHourly <= 0 || headroom <= 1e-9 {
		e.say("not renting examiner GPU for %s: live hourly spend $%.2f/h leaves no room under --max-hourly $%.2f/h", needRound, budget.HourlyNow, budget.MaxHourly)
		if budget.MaxHourly > 0 && maxBudget > 0 {
			e.setBlockedHourly(minFeasibleHourly(maxBudget, maxTransfer, nil))
		}
		return nil
	}
	effMaxPrice := e.cfg.MaxPrice
	if effMaxPrice <= 0 || headroom < effMaxPrice {
		effMaxPrice = headroom
	}

	filterFitting := func(raw []ExaminerOffer) []ExaminerOffer {
		var out []ExaminerOffer
		for _, off := range raw {
			if _, blocked := blockedRegion(off.Region); blocked {
				continue
			}
			if !validRate(off.Price) {
				continue
			}
			eff := off.effectiveHourly()
			if budget.HourlyNow+eff <= budget.MaxHourly+1e-9 && (e.cfg.MaxPrice <= 0 || eff <= e.cfg.MaxPrice+1e-9) {
				out = append(out, off)
			}
		}
		sort.SliceStable(out, func(i, j int) bool {
			ei, ej := out[i].effectiveHourly(), out[j].effectiveHourly()
			if ei != ej {
				return ei < ej
			}
			return out[i].Price < out[j].Price
		})
		return out
	}

	var offers []ExaminerOffer
	curTier := 0
	if canTierSearch {
		offers, curTier, err = ts.ExaminerOffersByTier(ctx, effMaxPrice, maxTransfer, 0, nil)
	} else {
		offers, err = searchOffers(effMaxPrice, maxTransfer)
	}
	if err != nil {
		return fmt.Errorf("searching Vast.ai RTX 5090 offers for examiner: %w", err)
	}
	if len(offers) == 0 {
		if effMaxPrice < maxBudget-1e-9 {
			if need := minFeasibleHourly(maxBudget, maxTransfer, nil); need > 0 {
				e.setBlockedHourly(need)
				e.say("not renting examiner GPU for %s: cheapest 1x RTX 5090 ($%.2f/h) plus $%.2f/h live exceeds --max-hourly $%.2f/h",
					needRound, need, budget.HourlyNow, budget.MaxHourly)
				return nil
			}
		}
		e.say("Vast.ai has no 1x RTX 5090 free for %s examiner under $%.2f/h (headroom $%.2f/h); retrying on next tick", needRound, effMaxPrice, headroom)
		return nil
	}
	fitting := filterFitting(offers)
	allUnfit := offers
	if len(fitting) == 0 && canTierSearch {
		for {
			more, nextTier, merr := ts.ExaminerOffersByTier(ctx, effMaxPrice, maxTransfer, curTier+1, nil)
			if merr != nil {
				return fmt.Errorf("searching Vast.ai RTX 5090 offers for examiner: %w", merr)
			}
			if len(more) == 0 || nextTier <= curTier {
				break
			}
			curTier = nextTier
			allUnfit = append(allUnfit, more...)
			if nextFit := filterFitting(more); len(nextFit) > 0 {
				fitting = nextFit
				break
			}
		}
	}
	if len(fitting) == 0 {
		need := cheapestValidExaminerOffer(allUnfit, maxBudget, maxTransfer)
		if effMaxPrice < maxBudget-1e-9 {
			if cand := minFeasibleHourly(maxBudget, maxTransfer, nil); cand > 0 && (need == 0 || cand < need) {
				need = cand
			}
		}
		e.setBlockedHourly(need)
		if need > 0 {
			e.say("not renting examiner GPU for %s: cheapest 1x RTX 5090 ($%.2f/h) plus $%.2f/h live exceeds --max-hourly $%.2f/h",
				needRound, need, budget.HourlyNow, budget.MaxHourly)
		} else if validRate(allUnfit[0].Price) {
			e.say("not renting examiner GPU for %s: cheapest 1x RTX 5090 ($%.2f/h) plus $%.2f/h live exceeds --max-hourly $%.2f/h",
				needRound, allUnfit[0].effectiveHourly(), budget.HourlyNow, budget.MaxHourly)
		} else {
			e.say("not renting examiner GPU for %s: no valid priced 1x RTX 5090 offers fit under --max-hourly $%.2f/h",
				needRound, budget.MaxHourly)
		}
		return nil
	}
	if e.dryRun {
		snapNow, serr := refreshAdmission(e.now())
		if serr != nil {
			return serr
		}
		budget.LiveWorkers = snapNow.LiveWorkers
		budget.HourlyNow = snapNow.HourlyWorkers
		if snapNow.ExaminerLive > 0 {
			e.say("not renting examiner GPU for %s: owned examiner already active (%d live)", needRound, snapNow.ExaminerLive)
			return nil
		}
		if budget.MaxWorkers > 0 && snapNow.LiveWorkers+snapNow.ExaminerLive >= budget.MaxWorkers {
			e.say("not renting examiner GPU for %s: %d machines already live and --max is %d; waiting for a slot", needRound, snapNow.LiveWorkers+snapNow.ExaminerLive, budget.MaxWorkers)
			return nil
		}
		spentNow := snapNow.SpentToday
		if budget.DailyBudget > 0 && spentNow >= budget.DailyBudget {
			e.say("not renting examiner GPU for %s: about $%.2f spent today, and the daily budget is $%.2f", needRound, spentNow, budget.DailyBudget)
			return nil
		}
		findDryRun := func(list []ExaminerOffer) (ExaminerOffer, bool) {
			for _, off := range list {
				if budget.MaxHourly > 0 && budget.HourlyNow+snapNow.ExaminerHourly+off.effectiveHourly() > budget.MaxHourly+1e-9 {
					continue
				}
				transfer := nonNegMax(off.TransferDollars, 0)
				if budget.DailyBudget > 0 && transfer > 0 && spentNow+transfer > budget.DailyBudget+1e-9 {
					continue
				}
				return off, true
			}
			return ExaminerOffer{}, false
		}
		chosen, ok := findDryRun(fitting)
		if !ok && canTierSearch && budget.DailyBudget > 0 {
			for !ok {
				tighter := transferCapFor(spentNow)
				more, nextTier, merr := ts.ExaminerOffersByTier(ctx, effMaxPrice, tighter, curTier+1, nil)
				if merr != nil {
					return fmt.Errorf("searching Vast.ai RTX 5090 offers for examiner: %w", merr)
				}
				if len(more) == 0 || nextTier <= curTier {
					break
				}
				curTier = nextTier
				snapNow, serr = refreshAdmission(e.now())
				if serr != nil {
					return serr
				}
				budget.LiveWorkers = snapNow.LiveWorkers
				budget.HourlyNow = snapNow.HourlyWorkers
				if snapNow.ExaminerLive > 0 {
					e.say("not renting examiner GPU for %s: owned examiner already active (%d live)", needRound, snapNow.ExaminerLive)
					return nil
				}
				if budget.MaxWorkers > 0 && snapNow.LiveWorkers+snapNow.ExaminerLive >= budget.MaxWorkers {
					e.say("not renting examiner GPU for %s: %d machines already live and --max is %d; waiting for a slot", needRound, snapNow.LiveWorkers+snapNow.ExaminerLive, budget.MaxWorkers)
					return nil
				}
				spentNow = snapNow.SpentToday
				if spentNow >= budget.DailyBudget {
					e.say("not renting examiner GPU for %s: about $%.2f spent today, and the daily budget is $%.2f", needRound, spentNow, budget.DailyBudget)
					return nil
				}
				chosen, ok = findDryRun(filterFitting(more))
			}
		} else if !ok && canCapTransfer && budget.DailyBudget > 0 {
			if tighter := transferCapFor(spentNow); tighter < maxTransfer-1e-9 {
				more, merr := searchOffers(effMaxPrice, tighter)
				if merr != nil {
					return fmt.Errorf("searching Vast.ai RTX 5090 offers for examiner: %w", merr)
				}
				snapNow, serr = refreshAdmission(e.now())
				if serr != nil {
					return serr
				}
				budget.LiveWorkers = snapNow.LiveWorkers
				budget.HourlyNow = snapNow.HourlyWorkers
				if snapNow.ExaminerLive > 0 {
					e.say("not renting examiner GPU for %s: owned examiner already active (%d live)", needRound, snapNow.ExaminerLive)
					return nil
				}
				if budget.MaxWorkers > 0 && snapNow.LiveWorkers+snapNow.ExaminerLive >= budget.MaxWorkers {
					e.say("not renting examiner GPU for %s: %d machines already live and --max is %d; waiting for a slot", needRound, snapNow.LiveWorkers+snapNow.ExaminerLive, budget.MaxWorkers)
					return nil
				}
				spentNow = snapNow.SpentToday
				if spentNow >= budget.DailyBudget {
					e.say("not renting examiner GPU for %s: about $%.2f spent today, and the daily budget is $%.2f", needRound, spentNow, budget.DailyBudget)
					return nil
				}
				chosen, ok = findDryRun(filterFitting(more))
			}
		}
		if ok {
			transfer := nonNegMax(chosen.TransferDollars, 0)
			if transfer > 0 {
				e.say("would rent examiner GPU on Vast.ai for %s: %s at $%.2f/h + $%.2f transfer (offer %s)", needRound, chosen.Card, chosen.Price, transfer, chosen.ID)
			} else {
				e.say("would rent examiner GPU on Vast.ai for %s: %s at $%.2f/h (offer %s)", needRound, chosen.Card, chosen.Price, chosen.ID)
			}
			return nil
		}
		e.say("not renting examiner GPU for %s: cold-start download charge would pass --daily-budget $%.2f (about $%.2f spent today)", needRound, budget.DailyBudget, spentNow)
		return nil
	}
	apiKey, err := randomAPIKey()
	if err != nil {
		return err
	}
	label := examinerLabelPrefix + "-" + owner + "-" + needRound + "-" + apiKey[:8]
	ttlSeconds := max(60, int(e.cfg.Timeout.Seconds()))
	tried := 0
	skippedTransferDaily := 0
	triedIDs := map[string]bool{}
	transferRequeried := false
	for {
		noRoomThisPass := 0
		skippedThisPass := 0
		for _, off := range fitting {
			if triedIDs[off.ID] {
				continue
			}
			attemptNow := e.now()
			snapNow, serr := refreshAdmission(attemptNow)
			if serr != nil {
				return serr
			}
			budget.LiveWorkers = snapNow.LiveWorkers
			budget.HourlyNow = snapNow.HourlyWorkers
			if snapNow.ExaminerLive > 0 {
				e.say("not renting examiner GPU for %s: owned examiner already active (%d live)", needRound, snapNow.ExaminerLive)
				return nil
			}
			if budget.MaxWorkers > 0 && snapNow.LiveWorkers+snapNow.ExaminerLive >= budget.MaxWorkers {
				e.say("not renting examiner GPU for %s: %d machines already live and --max is %d; waiting for a slot", needRound, snapNow.LiveWorkers+snapNow.ExaminerLive, budget.MaxWorkers)
				return nil
			}
			if budget.MaxHourly > 0 && snapNow.HourlyWorkers+snapNow.ExaminerHourly+off.effectiveHourly() > budget.MaxHourly+1e-9 {
				skippedThisPass++
				continue
			}
			spentNow := snapNow.SpentToday
			if budget.DailyBudget > 0 && spentNow >= budget.DailyBudget {
				e.say("not renting examiner GPU for %s: about $%.2f spent today, and the daily budget is $%.2f", needRound, spentNow, budget.DailyBudget)
				return nil
			}
			transfer := nonNegMax(off.TransferDollars, 0)
			if budget.DailyBudget > 0 && transfer > 0 && spentNow+transfer > budget.DailyBudget+1e-9 {
				skippedTransferDaily++
				skippedThisPass++
				continue
			}
			certPEM, keyPEM, err := generateExaminerCert(attemptNow, e.cfg.Timeout)
			if err != nil {
				return fmt.Errorf("generating examiner TLS certificate: %w", err)
			}
			expireAt := attemptNow.Add(time.Duration(ttlSeconds) * time.Second).Unix()
			triedIDs[off.ID] = true
			tried++
			e.mu.RLock()
			pendingCopy := append([]podRecord(nil), e.state.PendingSpends...)
			e.mu.RUnlock()
			reserved := examinerState{
				PendingRent:       true,
				ReservedLabel:     label,
				RoundID:           needRound,
				APIKey:            apiKey,
				CertPEM:           string(certPEM),
				Price:             off.Price,
				DiskCost:          off.DiskCost,
				TransferDollars:   transfer,
				TransferEstimated: transfer > 0,
				Created:           attemptNow,
				PendingSpends:     pendingCopy,
				BillingSupported:  e.chargesSupported.Load(),
			}
			if err := e.writeStateFile(&reserved); err != nil {
				return fmt.Errorf("saving pre-rental examiner.json: %w", err)
			}
			e.mu.Lock()
			oldTr := e.proxyTr
			reserved.PendingSpends = append([]podRecord(nil), e.state.PendingSpends...)
			e.state = reserved
			e.ready = false
			e.proxy = nil
			e.proxyTr = nil
			e.upstream = ""
			e.mu.Unlock()
			if oldTr != nil {
				oldTr.CloseIdleConnections()
			}
			id, rerr := e.prov.RentExaminer(ctx, off.ID, ExaminerLaunch{
				Label:      label,
				Image:      e.cfg.Image,
				Model:      e.cfg.Model,
				Revision:   e.cfg.Revision,
				APIKey:     apiKey,
				CertPEM:    certPEM,
				KeyPEM:     keyPEM,
				TTLSeconds: ttlSeconds,
				ExpireAt:   expireAt,
				HFToken:    e.hfToken,
				DiskGB:     examinerDiskGB,
			})
			if errors.Is(rerr, errNoRoom) {
				// Offer was definitively unavailable; clear the failed reservation immediately so
				// subsequent offer attempts do not count a phantom PendingRent against daily spend.
				e.clearState()
				noRoomThisPass++
				continue
			}
			if errors.Is(rerr, errRentRejected) || errors.Is(rerr, errRentNotSent) {
				// Provider explicitly refused to create an instance (4xx / explicit success=false) OR
				// transport proved the create request never reached the provider (e.g. dial
				// ECONNREFUSED); clear the reservation immediately so future examiners are not blocked.
				e.clearState()
				return fmt.Errorf("renting examiner GPU on Vast.ai: %w", rerr)
			}
			if rerr != nil {
				// Keep PendingRent intact on ambiguous/transient errors (e.g. network timeout or 5xx
				// where Vast may still have created the VM): separate CLI processes continue seeing
				// the reserved slot, and subsequent Reconcile polls hold the reservation across stale
				// listings until the provider confirms its outcome (the VM appears and is adopted/ended).
				return fmt.Errorf("renting examiner GPU on Vast.ai: %w", rerr)
			}
			st := examinerState{
				InstanceID:        id,
				RoundID:           needRound,
				APIKey:            apiKey,
				CertPEM:           string(certPEM),
				Price:             off.Price,
				DiskCost:          off.DiskCost,
				TransferDollars:   transfer,
				TransferEstimated: transfer > 0,
				Created:           attemptNow,
				BillingSupported:  e.chargesSupported.Load(),
			}
			e.mu.Lock()
			st.PendingSpends = clonePendingSpends(e.state.PendingSpends)
			st.Unresolved = cloneExaminerInstances(e.state.Unresolved)
			e.state = st
			e.mu.Unlock()
			if err := e.persistState(&st); err != nil {
				e.say("could not save examiner.json after renting %s (%v); unwinding rental", id, err)
				if endErr := e.prov.EndExaminer(ctx, id); endErr == nil {
					_ = e.recordEnded(ExaminerInstance{ID: id, Label: label, Price: off.Price, TransferDollars: transfer, TransferEstimated: transfer > 0, Created: attemptNow}, attemptNow, off.Price, needRound, "unwound after examiner.json save failure")
					e.clearState()
					return fmt.Errorf("saving examiner.json after renting %s (unwound rental): %w", id, err)
				} else {
					e.setUnresolved([]ExaminerInstance{{ID: id, Label: label, State: "starting", Price: off.Price, DiskCost: off.DiskCost, TransferDollars: transfer, TransferEstimated: transfer > 0, Created: attemptNow, ObservedLiveAt: attemptNow}})
					return fmt.Errorf("saving examiner.json after renting %s (unwind failed: %v): %w", id, endErr, err)
				}
			}
			if transfer > 0 {
				e.say("rented examiner GPU on Vast.ai for %s: %s, $%.2f/h + $%.2f transfer (machine %s); warming %s (TLS pinned, TTL %s)", needRound, off.Card, off.Price, transfer, id, e.cfg.Model, e.cfg.Timeout)
			} else {
				e.say("rented examiner GPU on Vast.ai for %s: %s, $%.2f/h (machine %s); warming %s (TLS pinned, TTL %s)", needRound, off.Card, off.Price, id, e.cfg.Model, e.cfg.Timeout)
			}
			return nil
		}
		if canTierSearch && (noRoomThisPass > 0 || skippedThisPass > 0) {
			// Every offer in the current bandwidth tier was definitively unavailable (errNoRoom)
			// or exceeded remaining daily transfer budget: advance to slower bandwidth tiers
			// (500 -> 200 Mbps) while skipping offer IDs already tried in this pass.
			freshSnap, serr := refreshAdmission(e.now())
			if serr != nil {
				return serr
			}
			budget.LiveWorkers = freshSnap.LiveWorkers
			budget.HourlyNow = freshSnap.HourlyWorkers
			if freshSnap.ExaminerLive > 0 {
				e.say("not renting examiner GPU for %s: owned examiner already active (%d live)", needRound, freshSnap.ExaminerLive)
				return nil
			}
			if budget.MaxWorkers > 0 && freshSnap.LiveWorkers+freshSnap.ExaminerLive >= budget.MaxWorkers {
				e.say("not renting examiner GPU for %s: %d machines already live and --max is %d; waiting for a slot", needRound, freshSnap.LiveWorkers+freshSnap.ExaminerLive, budget.MaxWorkers)
				return nil
			}
			freshSpent := freshSnap.SpentToday
			if budget.DailyBudget > 0 && freshSpent >= budget.DailyBudget {
				e.say("not renting examiner GPU for %s: about $%.2f spent today, and the daily budget is $%.2f", needRound, freshSpent, budget.DailyBudget)
				return nil
			}
			maxTransfer = transferCapFor(freshSpent)
			advanced := false
			for {
				more, nextTier, merr := ts.ExaminerOffersByTier(ctx, effMaxPrice, maxTransfer, curTier+1, triedIDs)
				if merr != nil {
					return fmt.Errorf("searching Vast.ai RTX 5090 offers for examiner: %w", merr)
				}
				if len(more) == 0 || nextTier <= curTier {
					break
				}
				curTier = nextTier
				if nextFitting := filterFitting(more); len(nextFitting) > 0 {
					fitting = nextFitting
					advanced = true
					break
				}
			}
			if advanced {
				continue
			}
		} else if !transferRequeried && canCapTransfer && skippedThisPass > 0 && budget.DailyBudget > 0 {
			// Non-tiered provider fallback: if spend accrued during the search/retries shrank the
			// remaining daily budget and eliminated offers on transfer cost, re-query once tighter.
			transferRequeried = true
			freshSnap, serr := refreshAdmission(e.now())
			if serr != nil {
				return serr
			}
			budget.LiveWorkers = freshSnap.LiveWorkers
			budget.HourlyNow = freshSnap.HourlyWorkers
			if freshSnap.ExaminerLive > 0 {
				e.say("not renting examiner GPU for %s: owned examiner already active (%d live)", needRound, freshSnap.ExaminerLive)
				return nil
			}
			if budget.MaxWorkers > 0 && freshSnap.LiveWorkers+freshSnap.ExaminerLive >= budget.MaxWorkers {
				e.say("not renting examiner GPU for %s: %d machines already live and --max is %d; waiting for a slot", needRound, freshSnap.LiveWorkers+freshSnap.ExaminerLive, budget.MaxWorkers)
				return nil
			}
			freshSpent := freshSnap.SpentToday
			if freshSpent < budget.DailyBudget {
				if tighter := transferCapFor(freshSpent); tighter < maxTransfer-1e-9 {
					maxTransfer = tighter
					more, merr := searchOffers(effMaxPrice, maxTransfer)
					if merr != nil {
						return fmt.Errorf("searching Vast.ai RTX 5090 offers for examiner: %w", merr)
					}
					if nextFitting := filterFitting(more); len(nextFitting) > 0 {
						fitting = nextFitting
						continue
					}
				}
			}
		}
		break
	}
	e.clearState()
	if tried == 0 && skippedTransferDaily > 0 {
		e.say("not renting examiner GPU for %s: %d available RTX 5090 offer(s) had cold-start download charges exceeding remaining --daily-budget $%.2f", needRound, skippedTransferDaily, budget.DailyBudget)
		return nil
	}
	if tried > 0 && effMaxPrice < maxBudget-1e-9 && maxBudget > 0 {
		// Stale cheap offer(s) under current headroom stocked out (errNoRoom), and no other offer
		// fit under effMaxPrice. Probe maxBudget excluding triedIDs so tick() can reclaim idle
		// workers when a live offer exists under --max-hourly.
		freshSnap, serr := refreshAdmission(e.now())
		if serr != nil {
			return serr
		}
		budget.LiveWorkers = freshSnap.LiveWorkers
		budget.HourlyNow = freshSnap.HourlyWorkers
		if freshSnap.ExaminerLive > 0 {
			e.say("not renting examiner GPU for %s: owned examiner already active (%d live)", needRound, freshSnap.ExaminerLive)
			return nil
		}
		freshSpent := freshSnap.SpentToday
		if budget.DailyBudget > 0 && freshSpent >= budget.DailyBudget {
			e.say("not renting examiner GPU for %s: about $%.2f spent today, and the daily budget is $%.2f", needRound, freshSpent, budget.DailyBudget)
			return nil
		}
		probeTransfer := transferCapFor(freshSpent)
		if need := minFeasibleHourly(maxBudget, probeTransfer, triedIDs); need > 0 {
			e.setBlockedHourly(need)
			e.say("not renting examiner GPU for %s: %d offer(s) under headroom were unavailable and cheapest remaining 1x RTX 5090 ($%.2f/h) plus $%.2f/h live exceeds --max-hourly $%.2f/h",
				needRound, tried, need, budget.HourlyNow, budget.MaxHourly)
			return nil
		}
	}
	e.say("none of the %d RTX 5090 offers tried for %s examiner were available; retrying on next tick", tried, needRound)
	return nil
}

func (e *Examiner) diskMatchesSaved(saved examinerState) (ok bool, changed bool) {
	if e.home == "" || e.dryRun {
		return true, false
	}
	e.fileMu.Lock()
	defer e.fileMu.Unlock()
	e.mu.RLock()
	dirty := e.dirty
	e.mu.RUnlock()
	if dirty {
		return true, false
	}
	diskSt, err := readExaminerStateErr(e.home)
	if err != nil {
		return false, false
	}
	if diskSt == nil || diskSt.InstanceID != saved.InstanceID || diskSt.APIKey != saved.APIKey || diskSt.CertPEM != saved.CertPEM {
		return false, true
	}
	return true, false
}

// ProbeIfBooting polls Vast + https://<ip>:<port>/v1/models (over pinned TLS) once when an
// examiner GPU is currently booting so the local proxy turns ready seconds after vLLM loads.
// Strictly read-only on examiner.json so a stale background probe can never clobber another
// controller's durable state.
func (e *Examiner) ProbeIfBooting(ctx context.Context) {
	if e == nil || e.prov == nil || !e.isBooting() {
		return
	}
	owner := e.ownerID()
	e.mu.RLock()
	saved := e.state
	ready := e.ready
	e.mu.RUnlock()
	if ready || saved.InstanceID == "" || saved.APIKey == "" || saved.CertPEM == "" {
		return
	}
	if ok, changed := e.diskMatchesSaved(saved); !ok {
		if changed {
			e.proxyOffline()
		}
		return
	}
	rawInsts, err := e.prov.ListExaminers(ctx)
	if err != nil {
		return
	}
	for _, inst := range filterOwnedExaminers(rawInsts, owner, saved.InstanceID, saved.ReservedLabel, saved.Unresolved) {
		if inst.ID == saved.InstanceID && examinerStateUsable(inst.State) {
			e.noteSavedPrice(&saved, inst)
		}
		if inst.ID == saved.InstanceID && examinerStateUsable(inst.State) && inst.PublicIP != "" && inst.HostPort != "" {
			upstream := "https://" + net.JoinHostPort(inst.PublicIP, inst.HostPort)
			if e.probeModels(ctx, upstream, saved.APIKey, saved.CertPEM) {
				if ok, changed := e.diskMatchesSaved(saved); !ok {
					if changed {
						e.proxyOffline()
					}
					return
				}
				if _, ok, err := e.setUpstream(saved.InstanceID, upstream, saved.APIKey, saved.CertPEM); err == nil && ok {
					boot := e.now().Sub(saved.Created).Round(time.Second)
					if saved.Created.IsZero() || boot < 0 {
						boot = 0
					}
					e.say("examiner GPU ready in %s (%s -> %s, %s, TLS pinned)", boot, e.cfg.Addr, upstream, e.cfg.Model)
				}
			}
			return
		}
	}
}

func appendExaminerSpend(path string, rec podRecord) error {
	_, err := appendSpendRecord(path, rec, false)
	return err
}

// resolvePendingExaminer verifies an unresolved PendingRent reservation in examiner.json
// against the provider: if a matching instance is listed it is adopted into InstanceID (or
// terminated and billed when end is true). If the provider lists zero matching instances, the
// reservation is kept intact unless the operator explicitly verified absence and passed
// clearLabel matching st.ReservedLabel (preserving PendingSpends and Unresolved).
func resolvePendingExaminer(
	ctx context.Context,
	home string,
	prov ExaminerProvider,
	nowFn func() time.Time,
	say func(string, ...any),
	dryRun bool,
	end bool,
	clearLabel string,
	onSpent func(podRecord) error,
) error {
	if nowFn == nil {
		nowFn = time.Now
	}
	if say == nil {
		say = func(string, ...any) {}
	}
	clearLabel = strings.TrimSpace(clearLabel)
	st, err := readExaminerStateErr(home)
	if err != nil {
		return err
	}
	hasPending := st != nil && st.PendingRent && st.InstanceID == ""
	hasUnresolved := st != nil && len(st.Unresolved) > 0
	if !hasPending && !hasUnresolved {
		if clearLabel != "" {
			return fmt.Errorf("no pending examiner reservation matching --clear %q", clearLabel)
		}
		say("no pending examiner rental reservation to resolve")
		return nil
	}
	now := nowFn()
	fleetEx := readFleetExaminers(home)
	clearActiveInstance := func(target *examinerState) {
		target.InstanceID = ""
		target.PendingRent = false
		target.ReservedLabel = ""
		target.RoundID = ""
		target.APIKey = ""
		target.CertPEM = ""
		target.Upstream = ""
		target.Price = 0
		target.DiskCost = 0
		target.DiskCostUnknown = false
		target.TransferDollars = 0
		target.TransferEstimated = false
		target.setTransferState(transferState{})
		target.Created = time.Time{}
		target.ObservedLiveAt = time.Time{}
		target.Stopped = false
		target.Offline = false
		target.Unconfirmed = false
		target.StoppedAt = time.Time{}
		target.StoppedSeen = time.Time{}
		target.ResumeAt = time.Time{}
		target.Segments = nil
	}
	refreshUnresolved := func(u *ExaminerInstance, listedByID map[string]ExaminerInstance, listOK bool) {
		if fex := fleetEx[u.ID]; fex != nil {
			*u = mergeExaminerInstance(*u, *fex)
		}
		var savedPtr *examinerState
		if u.ID == st.InstanceID {
			savedPtr = st
			if st.hasBillingHistory() && (!u.hasBillingHistory() || st.latestBillingTime().After(u.latestBillingTime())) {
				u.DiskCost = nonNegMax(u.DiskCost, st.DiskCost)
				u.Stopped = st.Stopped
				u.Offline = st.Offline
				u.DiskCostUnknown = st.DiskCostUnknown && !validRate(u.DiskCost) && !u.Offline
				u.Unconfirmed = u.Unconfirmed || st.Unconfirmed
				u.StoppedAt = st.StoppedAt
				u.StoppedSeen = st.StoppedSeen
				u.ResumeAt = st.ResumeAt
				u.Segments = cloneBillingSegments(st.Segments)
				u.ObservedLiveAt = st.ObservedLiveAt
			}
		}
		if listOK {
			if fresh, ok := listedByID[u.ID]; ok {
				prevCopy := *u
				observeExaminerPoll(&prevCopy, savedPtr, &fresh, now)
				*u = mergeExaminerInstance(prevCopy, fresh)
				return
			}
		}
		if u.State != "ended" && u.State != "gone" {
			u.Unconfirmed = true
		}
	}
	endUnresolved := func(u *ExaminerInstance, roundID, why string, next *examinerState) (ended bool, endErr, spendErr error) {
		if alreadyRetired, rerr := spentHasExaminerErr(home, u.ID); rerr == nil && alreadyRetired {
			say("unresolved examiner GPU (machine %s) already retired in spend log", u.ID)
			return true, nil, nil
		}
		frozenTerm := (u.State == "ended" || u.State == "gone") && !u.ObservedLiveAt.IsZero() && !u.ObservedLiveAt.After(now)
		endAt := now
		if frozenTerm {
			endAt = u.ObservedLiveAt
		} else if err := prov.EndExaminer(ctx, u.ID); err != nil {
			if !u.Stopped {
				u.ObservedLiveAt = now
			}
			return false, fmt.Errorf("ending unresolved examiner GPU %s: %w", u.ID, err), nil
		}
		price := u.Price
		diskCost := u.DiskCost
		start := u.Created
		if start.IsZero() {
			start = st.Created
		}
		if start.IsZero() || start.After(endAt) {
			start = endAt
		}
		transfer := nonNegMax(u.TransferDollars, 0)
		transferEst := u.TransferEstimated || transfer > 0
		ts := u.transferState()
		if u.ID == st.InstanceID || st.PendingRent || !validRate(price) {
			price, diskCost = examinerObservedRate(st.Price, st.DiskCost, *u)
		}
		if u.ID == st.InstanceID || st.PendingRent {
			transfer, transferEst, ts, _ = mergeExaminerTransfer(
				st.TransferDollars, st.TransferEstimated, st.transferState(),
				transfer, transferEst, ts,
				u.State, start, endAt,
			)
		} else if u.State == "starting" {
			ts.clearUnconfirmedZero(transferEst)
		}
		if !validRate(price) {
			price = 1.50
		}
		alive := u.ObservedLiveAt
		if alive.IsZero() || alive.Before(start) {
			alive = start
		}
		rec := podRecord{
			ID: u.ID, Market: "vast", Handle: "examiner", GPU: "RTX 5090",
			Cost: price, DiskCost: max(0, diskCost), DiskCostUnknown: u.DiskCostUnknown && !validRate(diskCost) && !u.Offline,
			FixedCost: transfer, FixedCostEstimated: transferEst || transfer > 0, Start: start, Alive: alive,
			Stopped: u.Stopped, Offline: u.Offline, StoppedAt: u.StoppedAt, StoppedSeen: u.StoppedSeen,
			ResumeAt: u.ResumeAt, Segments: cloneBillingSegments(u.Segments), End: endAt,
			For: "examiner", Round: roundID, Why: why,
		}
		if rec.Stopped {
			if !examinerStopConfirmed(rec.Stopped, u.Unconfirmed, rec.StoppedSeen, endAt) {
				rec.markLiveAt(endAt, time.Time{})
			} else {
				rec.markStoppedStateAt(endAt, time.Time{}, rec.Offline)
			}
		} else {
			rec.Alive = endAt
		}
		rec.End = endAt
		rec.setTransferState(ts)
		if onSpent != nil && !spentHasExaminer(home, u.ID) {
			if serr := onSpent(rec); serr != nil {
				next.PendingSpends = mergePendingSpends(next.PendingSpends, []podRecord{rec})
				spendErr = fmt.Errorf("recording ended examiner spend: %w", serr)
			}
		}
		if frozenTerm {
			say("retired destroyed unresolved examiner GPU (machine %s)", u.ID)
		} else {
			say("ended unresolved examiner GPU (machine %s)", u.ID)
		}
		return true, nil, spendErr
	}
	if !hasPending {
		if clearLabel != "" {
			return fmt.Errorf("no pending examiner reservation matching --clear %q", clearLabel)
		}
		if !end {
			e := fmt.Errorf("examiner.json has %d unresolved examiner instance(s) awaiting termination; run `stet-cloud examiner resolve --end` to retry", len(st.Unresolved))
			say("%v", e)
			return e
		}
		if dryRun {
			for _, u := range st.Unresolved {
				say("would retry ending unresolved examiner GPU (machine %s)", u.ID)
			}
			return nil
		}
		listedByID := map[string]ExaminerInstance{}
		listOK := false
		if rawList, lerr := prov.ListExaminers(ctx); lerr == nil {
			listOK = true
			for _, inst := range rawList {
				if inst.ID != "" {
					listedByID[inst.ID] = inst
				}
			}
		}
		next := *st
		next.Unresolved = nil
		var firstEndErr, spendErr error
		for i := range st.Unresolved {
			u := st.Unresolved[i]
			if u.ID == "" {
				continue
			}
			refreshUnresolved(&u, listedByID, listOK)
			ok, eErr, sErr := endUnresolved(&u, st.RoundID, "resolved unresolved examiner teardown (--end)", &next)
			if !ok {
				next.Unresolved = append(next.Unresolved, u)
				if firstEndErr == nil {
					firstEndErr = eErr
				}
			} else if next.InstanceID != "" && u.ID == next.InstanceID {
				clearActiveInstance(&next)
			}
			if sErr != nil && spendErr == nil {
				spendErr = sErr
			}
		}
		if werr := writeExaminerState(home, &next); werr != nil {
			return fmt.Errorf("updating examiner.json after resolving unresolved instances: %w", werr)
		}
		if firstEndErr != nil {
			return firstEndErr
		}
		return spendErr
	}
	rawInsts, err := prov.ListExaminers(ctx)
	if err != nil {
		return fmt.Errorf("listing examiner instances on provider: %w", err)
	}
	listedByID := make(map[string]ExaminerInstance, len(rawInsts))
	var matches []ExaminerInstance
	for i := range rawInsts {
		if rawInsts[i].ID != "" {
			listedByID[rawInsts[i].ID] = rawInsts[i]
		}
		if st.ReservedLabel != "" && rawInsts[i].Label == st.ReservedLabel {
			matches = append(matches, rawInsts[i])
		}
	}
	retirePendingMatch := func(match ExaminerInstance, why string, next *examinerState) error {
		endAt := now
		if (match.State == "ended" || match.State == "gone") && !match.ObservedLiveAt.IsZero() && !match.ObservedLiveAt.After(now) {
			endAt = match.ObservedLiveAt
		}
		price, diskCost := examinerObservedRate(st.Price, st.DiskCost, match)
		start := match.Created
		if start.IsZero() {
			start = st.Created
		}
		if start.IsZero() || start.After(endAt) {
			start = endAt
		}
		transfer, transferEst, ts, _ := mergeExaminerTransfer(
			st.TransferDollars, st.TransferEstimated, st.transferState(),
			match.TransferDollars, match.TransferEstimated, match.transferState(),
			match.State, start, endAt,
		)
		alive := match.ObservedLiveAt
		if alive.IsZero() || alive.Before(start) {
			alive = start
		}
		rec := podRecord{
			ID: match.ID, Market: "vast", Handle: "examiner", GPU: "RTX 5090",
			Cost: price, DiskCost: max(0, diskCost), DiskCostUnknown: match.DiskCostUnknown && !validRate(diskCost) && !match.Offline,
			FixedCost: transfer, FixedCostEstimated: transferEst || transfer > 0, Start: start, Alive: alive,
			Stopped: match.Stopped, Offline: match.Offline, StoppedAt: match.StoppedAt, StoppedSeen: match.StoppedSeen,
			ResumeAt: match.ResumeAt, Segments: cloneBillingSegments(match.Segments), End: endAt,
			For: "examiner", Round: st.RoundID, Why: why,
		}
		if rec.Stopped {
			if !examinerStopConfirmed(rec.Stopped, match.Unconfirmed, rec.StoppedSeen, endAt) {
				rec.markLiveAt(endAt, time.Time{})
			} else {
				rec.markStoppedStateAt(endAt, time.Time{}, rec.Offline)
			}
		} else {
			rec.Alive = endAt
		}
		rec.End = endAt
		rec.setTransferState(ts)
		if onSpent != nil && !spentHasExaminer(home, match.ID) {
			if serr := onSpent(rec); serr != nil {
				next.PendingSpends = mergePendingSpends(next.PendingSpends, []podRecord{rec})
				return fmt.Errorf("recording ended examiner spend: %w", serr)
			}
		}
		return nil
	}
	if len(matches) > 0 {
		if clearLabel != "" {
			return fmt.Errorf("refusing --clear %q: Vast.ai lists %d matching examiner instance(s) (first: %s); run `stet-cloud examiner resolve` to adopt or `--end` to terminate", clearLabel, len(matches), matches[0].ID)
		}
		if end {
			if dryRun {
				for _, m := range matches {
					say("would end examiner GPU (machine %s) for reservation %s", m.ID, st.ReservedLabel)
				}
				for _, u := range st.Unresolved {
					say("would retry ending unresolved examiner GPU (machine %s)", u.ID)
				}
				return nil
			}
			next := examinerState{
				PendingSpends: append([]podRecord(nil), st.PendingSpends...),
			}
			var firstEndErr, spendErr error
			var failedEnds []ExaminerInstance
			handledIDs := map[string]bool{}
			for _, match := range matches {
				handledIDs[match.ID] = true
				var prevPtr *ExaminerInstance
				if prev, ok := findUnresolved(st.Unresolved, match.ID); ok {
					prevCopy := prev
					prevPtr = &prevCopy
				}
				if fex := fleetEx[match.ID]; fex != nil {
					if prevPtr == nil {
						cp := cloneExaminerInstance(*fex)
						prevPtr = &cp
					} else {
						merged := mergeExaminerInstance(*prevPtr, *fex)
						prevPtr = &merged
					}
				}
				observeExaminerPoll(prevPtr, st, &match, now)
				if prevPtr != nil {
					match = mergeExaminerInstance(*prevPtr, match)
				}
				frozenTerm := (match.State == "ended" || match.State == "gone") && !match.ObservedLiveAt.IsZero() && !match.ObservedLiveAt.After(now)
				if !frozenTerm {
					if err := prov.EndExaminer(ctx, match.ID); err != nil {
						u := match
						if u.Created.IsZero() {
							u.Created = st.Created
						}
						u.Price, u.DiskCost = examinerObservedRate(st.Price, st.DiskCost, u)
						mergeSavedTransferIntoInstance(*st, &u, now)
						failedEnds = append(failedEnds, u)
						if firstEndErr == nil {
							firstEndErr = fmt.Errorf("ending examiner GPU %s for reservation: %w", match.ID, err)
						}
						continue
					}
				}
				if serr := retirePendingMatch(match, "resolved pending examiner reservation (--end)", &next); serr != nil && spendErr == nil {
					spendErr = serr
				}
				say("ended examiner GPU (machine %s) for reservation %s", match.ID, st.ReservedLabel)
			}
			for i := range st.Unresolved {
				u := st.Unresolved[i]
				if u.ID == "" || handledIDs[u.ID] {
					continue
				}
				refreshUnresolved(&u, listedByID, true)
				ok, eErr, sErr := endUnresolved(&u, st.RoundID, "resolved unresolved examiner teardown (--end)", &next)
				if !ok {
					failedEnds = append(failedEnds, u)
					if firstEndErr == nil {
						firstEndErr = eErr
					}
				}
				if sErr != nil && spendErr == nil {
					spendErr = sErr
				}
			}
			if len(failedEnds) > 0 {
				// Persist failed teardowns strictly in Unresolved (with InstanceID/APIKey/CertPEM
				// cleared) so snapshotFromState continues accounting for slot/rate/spend AND both
				// `examiner resolve --end` retries and Reconcile unconditionally retry EndExaminer.
				next.Unresolved = mergeUnresolvedLists(next.Unresolved, failedEnds)
			}
			if werr := writeExaminerState(home, &next); werr != nil {
				return fmt.Errorf("updating examiner.json after resolving %s: %w", st.ReservedLabel, werr)
			}
			if firstEndErr != nil {
				return firstEndErr
			}
			return spendErr
		}
		// Adopt mode: prefer a usable (running/starting) match first, then any non-terminal match
		// over a destroyed/ended duplicate; any remaining duplicates are ended on next Reconcile.
		match := matches[0]
		foundUsable := false
		for _, cand := range matches {
			if examinerStateUsable(cand.State) {
				match = cand
				foundUsable = true
				break
			}
		}
		if !foundUsable {
			for _, cand := range matches {
				if cand.State != "ended" && cand.State != "gone" {
					match = cand
					break
				}
			}
		}
		var prevPtr *ExaminerInstance
		if prev, ok := findUnresolved(st.Unresolved, match.ID); ok {
			prevCopy := prev
			prevPtr = &prevCopy
		}
		if fex := fleetEx[match.ID]; fex != nil {
			if prevPtr == nil {
				cp := cloneExaminerInstance(*fex)
				prevPtr = &cp
			} else {
				merged := mergeExaminerInstance(*prevPtr, *fex)
				prevPtr = &merged
			}
		}
		observeExaminerPoll(prevPtr, st, &match, now)
		if prevPtr != nil {
			match = mergeExaminerInstance(*prevPtr, match)
		}
		if match.State == "ended" || match.State == "gone" {
			if dryRun {
				say("would retire destroyed examiner GPU (machine %s) for reservation %s", match.ID, st.ReservedLabel)
				return nil
			}
			label := st.ReservedLabel
			next := examinerState{
				PendingSpends: append([]podRecord(nil), st.PendingSpends...),
			}
			for _, u := range st.Unresolved {
				if u.ID != "" && u.ID != match.ID {
					next.Unresolved = append(next.Unresolved, u)
				}
			}
			spendErr := retirePendingMatch(match, "provider confirmed pending examiner destroyed", &next)
			if werr := writeExaminerState(home, &next); werr != nil {
				return fmt.Errorf("updating examiner.json after retiring %s: %w", label, werr)
			}
			say("retired destroyed examiner GPU (machine %s) for reservation %s", match.ID, label)
			return spendErr
		}
		if dryRun {
			say("would adopt examiner GPU (machine %s, state %s) for reservation %s", match.ID, match.State, st.ReservedLabel)
			return nil
		}
		label := st.ReservedLabel
		st.InstanceID = match.ID
		st.PendingRent = false
		st.ReservedLabel = ""
		st.Price, st.DiskCost = examinerObservedRate(st.Price, st.DiskCost, match)
		start := st.Created
		if start.IsZero() {
			start = match.Created
		}
		est, estFlag, ts, _ := mergeExaminerTransfer(
			st.TransferDollars, st.TransferEstimated, st.transferState(),
			match.TransferDollars, match.TransferEstimated, match.transferState(),
			match.State, start, now,
		)
		st.TransferDollars = est
		st.TransferEstimated = estFlag
		st.setTransferState(ts)
		st.Stopped = match.Stopped
		st.Offline = match.Offline
		st.Unconfirmed = false
		st.StoppedAt = match.StoppedAt
		st.StoppedSeen = match.StoppedSeen
		st.ResumeAt = match.ResumeAt
		st.Segments = cloneBillingSegments(match.Segments)
		st.DiskCostUnknown = match.DiskCostUnknown && !validRate(st.DiskCost)
		st.ObservedLiveAt = match.ObservedLiveAt
		if err := writeExaminerState(home, st); err != nil {
			return fmt.Errorf("saving adopted examiner.json: %w", err)
		}
		say("confirmed examiner GPU (machine %s, state %s) for reservation %s: adopted into examiner.json", match.ID, match.State, label)
		return nil
	}
	if clearLabel != "" && clearLabel != st.ReservedLabel {
		return fmt.Errorf("--clear %q does not match pending examiner reservation %q; keeping reservation", clearLabel, st.ReservedLabel)
	}
	// Check whether worker/status CLI already mapped st.ReservedLabel -> ID in fleet.json and
	// retired it to spent.jsonl (or froze its terminal observation in l.Examiners): reconcile
	// cleanly instead of deadlocking or discarding terminal spend under --clear.
	if mappedID := readFleetExaminerLabel(home, st.ReservedLabel); mappedID != "" {
		alreadyRetired, rerr := spentHasExaminerErr(home, mappedID)
		fex := fleetEx[mappedID]
		frozenTerm := fex != nil && (fex.State == "ended" || fex.State == "gone") && !fex.ObservedLiveAt.IsZero() && !fex.ObservedLiveAt.After(now)
		if (rerr == nil && alreadyRetired) || frozenTerm {
			if dryRun {
				if frozenTerm && !(rerr == nil && alreadyRetired) {
					say("would retire destroyed examiner GPU (machine %s) for reservation %s", mappedID, st.ReservedLabel)
				} else {
					say("would clear already-retired pending examiner reservation %s (machine %s)", st.ReservedLabel, mappedID)
				}
				if end {
					for _, u := range st.Unresolved {
						if u.ID != "" && u.ID != mappedID {
							say("would retry ending unresolved examiner GPU (machine %s)", u.ID)
						}
					}
				}
				return nil
			}
			label := st.ReservedLabel
			next := examinerState{
				PendingSpends: append([]podRecord(nil), st.PendingSpends...),
			}
			var firstEndErr, spendErr error
			if frozenTerm && !(rerr == nil && alreadyRetired) {
				termInst := cloneExaminerInstance(*fex)
				if u, ok := findUnresolved(st.Unresolved, mappedID); ok {
					termInst = mergeExaminerInstance(u, termInst)
				}
				if serr := retirePendingMatch(termInst, "provider confirmed pending examiner destroyed", &next); serr != nil {
					spendErr = serr
				}
			}
			if end {
				for i := range st.Unresolved {
					u := st.Unresolved[i]
					if u.ID == "" || u.ID == mappedID {
						continue
					}
					refreshUnresolved(&u, listedByID, true)
					ok, eErr, sErr := endUnresolved(&u, st.RoundID, "resolved unresolved examiner teardown (--end)", &next)
					if !ok {
						next.Unresolved = append(next.Unresolved, u)
						if firstEndErr == nil {
							firstEndErr = eErr
						}
					}
					if sErr != nil && spendErr == nil {
						spendErr = sErr
					}
				}
			} else {
				for _, u := range st.Unresolved {
					if u.ID != "" && u.ID != mappedID {
						next.Unresolved = append(next.Unresolved, u)
					}
				}
			}
			if werr := writeExaminerState(home, &next); werr != nil {
				return fmt.Errorf("updating examiner.json after clearing retired reservation %s: %w", label, werr)
			}
			if frozenTerm && !(rerr == nil && alreadyRetired) {
				say("retired destroyed examiner GPU (machine %s) for reservation %s", mappedID, label)
			} else {
				say("cleared pending examiner reservation %s (machine %s already retired in spend log)", label, mappedID)
			}
			if firstEndErr != nil {
				return firstEndErr
			}
			return spendErr
		}
	}
	if clearLabel == "" {
		next := *st
		var firstEndErr, spendErr error
		if end && len(st.Unresolved) > 0 {
			if dryRun {
				for _, u := range st.Unresolved {
					say("would retry ending unresolved examiner GPU (machine %s)", u.ID)
				}
			} else {
				next.Unresolved = nil
				for i := range st.Unresolved {
					u := st.Unresolved[i]
					if u.ID == "" {
						continue
					}
					refreshUnresolved(&u, listedByID, true)
					ok, eErr, sErr := endUnresolved(&u, st.RoundID, "resolved unresolved examiner teardown (--end)", &next)
					if !ok {
						next.Unresolved = append(next.Unresolved, u)
						if firstEndErr == nil {
							firstEndErr = eErr
						}
					}
					if sErr != nil && spendErr == nil {
						spendErr = sErr
					}
				}
				if werr := writeExaminerState(home, &next); werr != nil {
					return fmt.Errorf("updating examiner.json after retrying unresolved teardowns: %w", werr)
				}
			}
		}
		e := fmt.Errorf("pending examiner reservation %s is not listed on Vast.ai yet; keeping reservation (verify on Vast.ai and re-run `stet-cloud examiner resolve --clear %s` only if confirmed absent)", st.ReservedLabel, st.ReservedLabel)
		say("%v", e)
		if firstEndErr != nil {
			return firstEndErr
		}
		if spendErr != nil {
			return spendErr
		}
		return e
	}
	if clearLabel != st.ReservedLabel {
		return fmt.Errorf("--clear %q does not match pending examiner reservation %q; keeping reservation", clearLabel, st.ReservedLabel)
	}
	if dryRun {
		say("would clear verified pending examiner reservation %s (not listed on Vast.ai)", st.ReservedLabel)
		if end {
			for _, u := range st.Unresolved {
				say("would retry ending unresolved examiner GPU (machine %s)", u.ID)
			}
		}
		return nil
	}
	label := st.ReservedLabel
	next := examinerState{
		PendingSpends: append([]podRecord(nil), st.PendingSpends...),
	}
	var firstEndErr, spendErr error
	if end {
		for i := range st.Unresolved {
			u := st.Unresolved[i]
			if u.ID == "" {
				continue
			}
			refreshUnresolved(&u, listedByID, true)
			ok, eErr, sErr := endUnresolved(&u, st.RoundID, "resolved unresolved examiner teardown (--end)", &next)
			if !ok {
				next.Unresolved = append(next.Unresolved, u)
				if firstEndErr == nil {
					firstEndErr = eErr
				}
			}
			if sErr != nil && spendErr == nil {
				spendErr = sErr
			}
		}
	} else {
		next.Unresolved = append([]ExaminerInstance(nil), st.Unresolved...)
	}
	if err := writeExaminerState(home, &next); err != nil {
		return fmt.Errorf("clearing pending examiner reservation %s: %w", label, err)
	}
	say("cleared pending examiner reservation %s via --clear (not listed on Vast.ai; no spend recorded)", label)
	if firstEndErr != nil {
		return firstEndErr
	}
	return spendErr
}

// startExaminer initializes and starts the Fleet's automated ephemeral examiner if --examiner-addr
// is configured and a Vast.ai key is present.
func (f *Fleet) startExaminer(ctx context.Context) (func() error, error) {
	if f.o.Examiner.Addr == "" {
		return func() error { return nil }, nil
	}
	if err := f.refresh(); err != nil {
		return nil, err
	}
	vm, ok := f.market("vast").(*vastMarket)
	if !ok || vm == nil {
		return nil, fmt.Errorf("--examiner-addr requires VAST_API_KEY in %s (or environment)", f.o.Credentials)
	}
	ex := newExaminer(f.o.Examiner, f.o.Home, vm, f.now, f.say, f.o.DryRun)
	if creds, err := readCredentials(f.o.Credentials); err == nil && creds["HF_TOKEN"] != "" && ex.hfToken == "" {
		ex.hfToken = creds["HF_TOKEN"]
	}
	ex.onSpent = func(rec podRecord) error {
		if err := appendExaminerSpend(f.spentLog(), rec); err != nil {
			return err
		}
		f.pruneUnflushedExaminer(rec.ID)
		return nil
	}
	addr, stopProxy, err := ex.Start(ctx)
	if err != nil {
		return nil, err
	}
	f.examiner = ex
	f.say("ephemeral examiner proxy listening on http://%s (1x RTX 5090 up to $%.2f/h, timeout %s, pinned TLS upstream)", addr.String(), ex.cfg.MaxPrice, ex.cfg.Timeout)
	go func() {
		t := time.NewTicker(10 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				ex.ProbeIfBooting(ctx)
			}
		}
	}()
	return stopProxy, nil
}
