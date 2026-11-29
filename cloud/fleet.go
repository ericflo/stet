package main

import (
	"bytes"
	"context"
	"crypto/rand"
	_ "embed"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
)

//go:embed worker.sh
var workerScript string

type offerKey struct {
	long, curators bool
}

// Fleet is the pool of keys, the machines rented with them, and what has been spent.
type Fleet struct {
	o *Options
	// The markets a key is found for, and why the others are off: read again at each look, so
	// that a key added later counts without a restart (market.go). fixed: given, as in the tests.
	markets  []Market
	off      map[string]string
	keysSeen map[string]string // each market's settings when its client was made
	fixed    bool
	arming   *Arming
	// Why each market's offers could not be had, the last time every market was asked.
	offerErrs map[string]error
	// The offers asked for in this tick, kept for it alone: a tick asks once per role.
	tickOffers map[offerKey][]Offer
	// What was last said of each market whose offers could not be had, said again only
	// once it changes.
	offerSaid map[string]string
	// What was last seen of each machine rented, to note what changes (seen.go).
	seen map[string]seenRental
	// The tail of the log of each machine near the end of its grace, to see whether it is still
	// getting there (seen.go), and those said to be.
	lastLog  map[string]string
	slowSaid map[string]bool
	logGrew  map[string]time.Duration
	// The record of the look under way, and when the markets' accounts and offers were last
	// kept, and the rounds open at the last look (history.go).
	cur        *lookRecord
	balancesAt time.Time
	offersAt   time.Time
	openRounds map[string]bool
	// The day whose files before it were last compressed.
	compressedDay string
	// probe: tools/cage_check.py, gzipped and base64'd, for a machine rented by stet-cloud
	// probe: it takes no work, and says whether the sandbox holds (probe.go).
	probe string
	st    *Stet
	op    *Key // the organisers' own key, for asking what is waiting
	out   io.Writer
	now   func() time.Time
	keys  []*Key // the pool, by handle
	// What was last said of graders waiting for their time, said again only once it changes.
	waitSaid string
	// What has been seen machines take (calibrate.go): read once, kept when it changes, and
	// the grades of settled rounds counted at most every ten minutes.
	cal      *Calibration
	calDirty bool
	calAt    time.Time
	calErr   string
	// Pods seen before they first asked for work, so that how long they took is seen too.
	starting map[string]bool
	// Whether a machine rented now trains once for its first grade of a round, no round open at
	// the last look wanting its baseline measured (baselinesWanted): it then trains only the
	// student.
	onePass bool
	// lease is the server's job lease from /admin/work (defaults to defaultLease when absent).
	lease time.Duration
	// examiner manages the optional ephemeral 1x RTX 5090 vLLM server and local auth proxy
	// when --examiner-addr is configured (examiner.go).
	examiner *Examiner
	// datedCharges caches per-market, per-contract, per-UTC-day bandwidth charges reconciled from
	// provider billing endpoints (e.g. Vast /api/v0/charges) so both active and recently retired
	// owned contracts reflect delayed bandwidth billing without rewriting spent.jsonl.
	datedCharges map[string]map[string]map[string]dayTransferCharge
	// chargesSyncedAt records the last SUCCESSFUL today-complete dated-billing coverage timestamp
	// per market (distinct from failed reads and historical-day-only failures) so failed reads are
	// retried before paid creates without letting a historical 429/404 block today's admission.
	chargesSyncedAt        map[string]time.Time
	chargesErr             map[string]error
	chargesSyncedContracts map[string]map[string]bool
	chargesSupported       map[string]bool
	// examinerLabelIDs caches exact Vast.ai examiner label -> contract ID mappings observed in
	// provider listings (mirrored durably in ledger.ExaminerLabels) so materialized PendingRent
	// reservations (InstanceID == "") retain their contract ID and Vast /api/v0/charges invoices
	// across subsequent listing omissions and restarts.
	examinerLabelIDs map[string]string
	// listedExaminers holds Vast.ai examiner instances observed in the latest listing that belong
	// to this deployment (by owner prefix, saved InstanceID, or active ReservedLabel) so worker
	// CLI admission counts every owned examiner's slot, rate, and dated billing charges.
	listedExaminers     map[string]ExaminerInstance
	vastRentalsAnswered bool
	vastRentalsSyncedAt time.Time
	rentalsSyncedAt     map[string]time.Time
	rentalsFetchedAt    map[string]time.Time
	lastMarketRentals   map[string][]Rental
	ledgerDirty         bool
	ledgerMu            sync.Mutex
	unflushedLedger     *ledger
	// sayMu serializes writes to f.out and concurrent appends/transitions on f.cur.Said from
	// background examiner probe/proxy goroutines.
	sayMu sync.Mutex
}

// datedChargesResult holds per-contract, per-UTC-day bandwidth charges returned by a provider
// billing query alongside per-day completeness so a historical day failure (e.g. 404 or 429 on
// yesterday) never erases today's successful response or falsely blocks today's admission.
type datedChargesResult struct {
	ByContract   map[string]map[string]dayTransferCharge
	CompleteDays map[string]bool
	DayErrors    map[string]error
	Unsupported  bool
	Supported    bool // true when the provider answered with at least one valid HTTP 200 envelope
}

type transferChargesDetailedLookup interface {
	TransferChargesDetailed(ctx context.Context, from, to time.Time) (datedChargesResult, error)
}

type rentalLookupOnce interface {
	LookupOnce(ctx context.Context, id string) (*Rental, bool, error)
}

func marketUsesDatedBilling(market string) bool {
	return market == "vast"
}

// billingCoverageError reports that today's provider billing charges (or stale rental inventory)
// could not be confirmed for a market, so a paid create must defer.
type billingCoverageError struct {
	Market    string
	Inventory bool
	Err       error
}

func (e *billingCoverageError) Error() string {
	what := "billing charges for today are unavailable"
	if e.Inventory {
		what = "instance listing is unavailable"
	}
	if e.Err != nil {
		return fmt.Sprintf("%s %s (%v)", marketTitle(e.Market), what, e.Err)
	}
	return fmt.Sprintf("%s %s", marketTitle(e.Market), what)
}

func (e *billingCoverageError) Unwrap() error { return e.Err }

// billingStaleAfter is the maximum age of a dated-billing snapshot before a paid create
// re-queries provider billing (e.g. after a slow offer search) when --daily-budget is set.
const billingStaleAfter = 30 * time.Second

// --- the pool of keys ---------------------------------------------------------------------------

func (f *Fleet) keyDir() string { return filepath.Join(f.o.Home, "workers") }

func (f *Fleet) loadKeys() error {
	paths, err := filepath.Glob(filepath.Join(f.keyDir(), "*.json"))
	if err != nil {
		return err
	}
	var keys []*Key
	for _, p := range paths {
		k, err := loadKey(p)
		if err != nil {
			return err
		}
		if k.Handle == "" {
			k.Handle = strings.TrimSuffix(filepath.Base(p), ".json")
		}
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i].Handle < keys[j].Handle })
	f.keys = keys
	return nil
}

var handleRe = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{1,22}[a-z0-9]$`)

// addKeys makes n more keys, named prefix-01, prefix-02 and on from the last one there is.
func (f *Fleet) addKeys(n int, prefix string) ([]*Key, error) {
	have := map[string]bool{}
	for _, k := range f.keys {
		have[k.Handle] = true
	}
	var made []*Key
	for i := 1; len(made) < n; i++ {
		handle := fmt.Sprintf("%s-%02d", prefix, i)
		if have[handle] {
			continue
		}
		if !handleRe.MatchString(handle) || strings.Contains(handle, "--") {
			return made, fmt.Errorf("%q is not a handle the server takes: 3-24 lowercase letters, digits and single hyphens", handle)
		}
		k, err := newKey(handle)
		if err != nil {
			return made, err
		}
		if err := k.save(filepath.Join(f.keyDir(), handle+".json")); err != nil {
			return made, err
		}
		made = append(made, k)
		f.keys = append(f.keys, k)
	}
	sort.Slice(f.keys, func(i, j int) bool { return f.keys[i].Handle < f.keys[j].Handle })
	return made, nil
}

// rename gives a key a new handle, the same prefix and a random end, before it has an
// account or a pod by the old one.
func (f *Fleet) rename(k *Key) error {
	prefix := k.Handle
	if i := strings.LastIndex(prefix, "-"); i > 0 {
		prefix = prefix[:i]
	}
	have := map[string]bool{}
	for _, other := range f.keys {
		have[other.Handle] = true
	}
	const letters = "abcdefghijklmnopqrstuvwxyz0123456789"
	for {
		b := make([]byte, 4)
		if _, err := rand.Read(b); err != nil {
			return err
		}
		for i := range b {
			b[i] = letters[int(b[i])%len(letters)]
		}
		handle := prefix + "-" + string(b)
		if have[handle] || !handleRe.MatchString(handle) {
			continue
		}
		old := filepath.Join(f.keyDir(), k.Handle+".json")
		k.Handle = handle
		if err := k.save(filepath.Join(f.keyDir(), handle+".json")); err != nil {
			return err
		}
		return os.Remove(old)
	}
}

// lock keeps two of these from renting at once on one pool: two would each see the same
// free keys, and rent two pods for one key. It is held for one look and what follows it,
// so `down` can be run while `scale --follow` is, and waits for its turn.
func (f *Fleet) lock(wait time.Duration) (func(), error) {
	if err := os.MkdirAll(f.o.Home, 0o700); err != nil {
		return nil, err
	}
	fh, err := os.OpenFile(filepath.Join(f.o.Home, "lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	deadline := time.Now().Add(wait)
	for syscall.Flock(int(fh.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) != nil {
		if time.Now().After(deadline) {
			fh.Close()
			return nil, errors.New("another stet-cloud (or stet-runpod) is at work on this pool (" + f.o.Home + ") and has not finished; try again")
		}
		time.Sleep(250 * time.Millisecond)
	}
	return func() { fh.Close() }, nil
}

// --- what is rented, and what it costs ----------------------------------------------------------
//
// The markets forget a machine once it is ended, and say little of what it cost. So what was
// rented is written down here: each machine while it lives (fleet.json), and each one once it
// is gone (spent.jsonl), with the hours it ran and what it cost an hour. A machine that ended
// itself while nothing was watching is taken to have run until a little after it was last
// seen. These are estimates; each market's billing page is the account.

type podRecord struct {
	ID     string `json:"id"`
	Market string `json:"market,omitempty"` // "": runpod, as stet-runpod kept them
	Grades int    `json:"grades,omitempty"` // how many grades it was rented to take before an exam (0: one)
	// Tracked: whether it asked for work is kept (Asked), for how often its kind starts.
	Tracked bool `json:"tracked,omitempty"`
	Asked   bool `json:"asked,omitempty"`
	// Gone: the market stopped listing it, or stopped it, without the fleet ending it.
	Gone bool `json:"gone,omitempty"`
	// Stopped: confirmed stopped by provider by-ID lookup while omitted from listing, kept in
	// fleet.json until m.End(ctx, id) confirms destruction (e.g. to stop Vast disk billing).
	Stopped bool `json:"stopped,omitempty"`
	// Offline: confirmed offline by provider (e.g. Vast actual_status=offline), exempt from both
	// compute and storage charges while confirmed offline; unobserved gaps still accrue conservatively.
	Offline bool `json:"offline,omitempty"`
	// Terminating: operator or resolve --end requested teardown of this exact contract ID, but
	// provider deletion failed transiently; persisted until deletion or confirmed absence so
	// retrying `workers resolve --end` and `scale` ticks keep terminating it even while the
	// fleet wants workers.
	Terminating bool `json:"terminating,omitempty"`
	// Why it ended, as the fleet said it, and the cause when it failed (seen.go).
	Why   string `json:"why,omitempty"`
	Cause string `json:"cause,omitempty"`
	// The host it is on and its CPU, where its market says; whether it was rented to run
	// curators; and, if the server would not hand it any, why (curators.go).
	Host     string `json:"host,omitempty"`
	CPU      string `json:"cpu,omitempty"`
	Curators bool   `json:"curators,omitempty"`
	Refused  string `json:"refused,omitempty"`
	// What it was rented for (curators, early grades, grades, bigger students), the round, and
	// when it was expected to report its last grade (history.go).
	For                   string                       `json:"for,omitempty"`
	Round                 string                       `json:"round,omitempty"`
	Report                time.Time                    `json:"report,omitzero"`
	Handle                string                       `json:"handle"`
	GPU                   string                       `json:"gpu"`
	Replicas              int                          `json:"replicas,omitempty"` // active replica count for grouped providers (e.g. Salad); <=1 means 1
	Cloud                 string                       `json:"cloud"`
	PendingID             string                       `json:"pending_id,omitempty"` // original pendingRent.ID when adopted/ended from l.Pending
	Cost                  float64                      `json:"cost"`
	SpendRate             float64                      `json:"spend_rate,omitempty"`
	HasSpendRate          bool                         `json:"has_spend_rate,omitempty"`
	DiskCost              float64                      `json:"disk_cost,omitempty"`
	DiskCostUnknown       bool                         `json:"disk_cost_unknown,omitempty"`
	TransferCost          float64                      `json:"transfer_cost,omitempty"`
	FixedCost             float64                      `json:"fixed_cost,omitempty"`              // exact fixed order fee (Clore) or role-based cold-start transfer estimate (Vast) incurred at Start
	FixedCostEstimated    bool                         `json:"fixed_cost_estimated,omitempty"`    // true when FixedCost is a pre-launch transfer estimate rather than an exact provider fee
	ObservedTransferCost  float64                      `json:"observed_transfer_cost,omitempty"`  // effective cumulative provider-reported observed transfer spend
	TransferObserved      bool                         `json:"transfer_observed,omitempty"`       // true when the provider reported observed transfer usage for this contract
	ObservedTransferDown  float64                      `json:"observed_transfer_down,omitempty"`  // cumulative observed download transfer spend when reported
	TransferDownObserved  bool                         `json:"transfer_down_observed,omitempty"`  // true when the provider reported download transfer usage
	TransferDownUnpriced  bool                         `json:"transfer_down_unpriced,omitempty"`  // true when the provider reported positive/invalid download usage without a usable rate
	ObservedTransferUp    float64                      `json:"observed_transfer_up,omitempty"`    // cumulative observed upload transfer spend when reported
	TransferUpObserved    bool                         `json:"transfer_up_observed,omitempty"`    // true when the provider reported upload transfer usage
	TransferUpUnpriced    bool                         `json:"transfer_up_unpriced,omitempty"`    // true when the provider reported positive/invalid upload usage without a usable rate
	ObservedTransferTotal float64                      `json:"observed_transfer_total,omitempty"` // explicit combined provider transfer_cost when reported
	TransferTotalObserved bool                         `json:"transfer_total_observed,omitempty"` // true when the provider reported explicit combined transfer_cost
	TransferTotalUnpriced bool                         `json:"transfer_total_unpriced,omitempty"` // true when the provider reported a malformed/non-finite transfer_cost or sum overflow
	TransferCharges       []transferCharge             `json:"transfer_charges,omitempty"`        // incremental observed transfer charges attributed to the UTC day they were accounted for
	DatedTransfer         map[string]dayTransferCharge `json:"dated_transfer,omitempty"`          // per-UTC-day ("2006-01-02") provider-billed transfer reconciled from billing endpoints
	PartialCost           bool                         `json:"partial_cost,omitempty"`
	Start                 time.Time                    `json:"start"`
	Alive                 time.Time                    `json:"alive"`                 // last seen running
	StoppedAt             time.Time                    `json:"stopped_at,omitzero"`   // when current stopped interval began (disk billing continues until ResumeAt/End)
	StoppedSeen           time.Time                    `json:"stopped_seen,omitzero"` // last confirmed stopped observation (bounds confirmed storage across downtime)
	ResumeAt              time.Time                    `json:"resume_at,omitzero"`    // when current running interval began after prior Segments
	End                   time.Time                    `json:"end,omitzero"`
	Segments              []billingSegment             `json:"segments,omitempty"` // completed prior billing intervals preserved across stop/resume
}

// transferCharge records one incremental increase in cumulative observed transfer spend against the
// timestamp at which it was accounted for so multi-day workers attribute new-day transfer to the
// UTC day that incurred it rather than backdating it onto Start. Dir optionally tags directional
// charges ("down" or "up") and Dated distinguishes invoice-dated billing lines (true, authoritative
// UTC day) from cumulative listing-counter observations (false, re-attributable to an earlier UTC
// day when the invoice later establishes the actual date).
type transferCharge struct {
	At     time.Time `json:"at"`
	Amount float64   `json:"amount"`
	Dir    string    `json:"dir,omitempty"`
	Dated  bool      `json:"dated,omitempty"`
}

// transferReading is one provider snapshot of cumulative observed transfer usage (per-direction
// and/or explicit combined total).
type transferReading struct {
	Effective     float64
	Observed      bool
	Down          float64
	DownObserved  bool
	DownUnpriced  bool
	Up            float64
	UpObserved    bool
	UpUnpriced    bool
	Total         float64
	TotalObserved bool
	TotalUnpriced bool
}

// transferState is the shared cumulative + timestamped observed-transfer accounting state used by
// both worker podRecords and ephemeral Examiner instances.
type transferState struct {
	Observed      float64
	HasObserved   bool
	Down          float64
	DownObserved  bool
	DownUnpriced  bool
	Up            float64
	UpObserved    bool
	UpUnpriced    bool
	Total         float64
	TotalObserved bool
	TotalUnpriced bool
	Charges       []transferCharge
	Dated         map[string]dayTransferCharge
	Start         time.Time `json:"start,omitempty"`
	End           time.Time `json:"end,omitempty"`
	RecordedAt    time.Time `json:"recorded_at,omitempty"`
}

func (s transferState) recentForBilling(recentCutoff time.Time) bool {
	if !s.RecordedAt.IsZero() && !s.RecordedAt.Before(recentCutoff) {
		return true
	}
	if !s.End.IsZero() && !s.End.Before(recentCutoff) {
		return true
	}
	if !s.Start.IsZero() && !s.Start.Before(recentCutoff) {
		return true
	}
	return s.RecordedAt.IsZero() && s.End.IsZero() && s.Start.IsZero()
}

func (s transferState) incomplete() bool {
	return s.DownUnpriced || s.UpUnpriced || s.TotalUnpriced
}

func cloneTransferCharges(src []transferCharge) []transferCharge {
	if len(src) == 0 {
		return nil
	}
	dst := make([]transferCharge, len(src))
	copy(dst, src)
	return dst
}

func cloneDatedTransfer(src map[string]dayTransferCharge) map[string]dayTransferCharge {
	if len(src) == 0 {
		return nil
	}
	dst := make(map[string]dayTransferCharge, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func cloneBillingSegments(src []billingSegment) []billingSegment {
	if len(src) == 0 {
		return nil
	}
	dst := make([]billingSegment, len(src))
	copy(dst, src)
	return dst
}

func (s transferState) clone() transferState {
	s.Charges = cloneTransferCharges(s.Charges)
	s.Dated = cloneDatedTransfer(s.Dated)
	return s
}

func (s transferState) effectiveObserved() float64 {
	eff := 0.0
	if nonNegFinite(s.Observed) {
		eff = s.Observed
	}
	dir := 0.0
	if s.DownObserved && nonNegFinite(s.Down) {
		dir += s.Down
	}
	if s.UpObserved && nonNegFinite(s.Up) {
		dir += s.Up
	}
	if (s.DownObserved || s.UpObserved) && dir > eff {
		eff = dir
	}
	if s.TotalObserved && nonNegFinite(s.Total) && s.Total > eff {
		eff = s.Total
	}
	return eff
}

func (s transferState) chargesSum() float64 {
	sum := 0.0
	for _, tc := range s.Charges {
		if validRate(tc.Amount) {
			sum += tc.Amount
		}
	}
	return sum
}

func transferChargeTime(start, now time.Time) time.Time {
	if now.IsZero() {
		return start
	}
	if !start.IsZero() && start.Before(now) && now.Equal(startOfDay(now)) {
		// A reading polled at exact 00:00:00 UTC for a contract started on an earlier UTC day
		// reflects usage accumulated before midnight (0s of the new day have elapsed).
		return now.Add(-time.Nanosecond)
	}
	if !start.IsZero() && now.Before(start) {
		return start
	}
	return now
}

func (s *transferState) appendCharge(at time.Time, delta float64) {
	s.appendDirCharge(at, delta, "")
}

func (s *transferState) appendDirCharge(at time.Time, delta float64, dir string) {
	s.appendTaggedCharge(at, delta, dir, false)
}

func (s *transferState) appendDatedCharge(at time.Time, delta float64, dir string) {
	s.appendTaggedCharge(at, delta, dir, true)
}

func (s *transferState) appendTaggedCharge(at time.Time, delta float64, dir string, dated bool) {
	if !validRate(delta) || delta <= 1e-9 {
		return
	}
	for i := len(s.Charges) - 1; i >= 0; i-- {
		if s.Charges[i].At.Equal(at) && s.Charges[i].Dir == dir && s.Charges[i].Dated == dated {
			s.Charges[i].Amount += delta
			return
		}
	}
	s.Charges = append(s.Charges, transferCharge{At: at, Amount: delta, Dir: dir, Dated: dated})
}

func (s transferState) chargesSumByDir() (down, up float64) {
	for _, tc := range s.Charges {
		if !validRate(tc.Amount) {
			continue
		}
		switch tc.Dir {
		case "down":
			down += tc.Amount
		case "up":
			up += tc.Amount
		}
	}
	return down, up
}

// reconcileLegacyDatedCharges repairs pre-upgrade transferState ledgers against s.Dated in two
// passes:
//  1. Promotes existing same-day undated transfer_charges entries matching s.Dated[dayKey] to
//     Dated=true (upgrading edaaa08 ledgers before transferCharge.Dated existed).
//  2. Rebuilds any authoritative per-day amount present in s.Dated[dayKey] that is missing from
//     Dated=true transfer_charges entries (repairing ledgers previously processed by 31016d2 where
//     today's dated entry was absorbed onto yesterday while s.Dated retained both days and
//     s.Observed retained the lifetime total), preserving the exact lifetime total.
func (s *transferState) reconcileLegacyDatedCharges(start, now time.Time) bool {
	if len(s.Dated) == 0 {
		return false
	}
	keys := make([]string, 0, len(s.Dated))
	for k := range s.Dated {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	changed := false
	datedSumFor := func(day time.Time, dir string) float64 {
		sum := 0.0
		for _, tc := range s.Charges {
			if tc.Dated && tc.Dir == dir && validRate(tc.Amount) && !tc.At.IsZero() && startOfDay(tc.At).Equal(day) {
				sum += tc.Amount
			}
		}
		return sum
	}
	// Pass 1: promote all existing same-day undated entries matching s.Dated before any day
	// attempts cross-day absorption or rebuild.
	promoteDir := func(day time.Time, dir string, target float64) {
		if !validRate(target) || len(s.Charges) == 0 {
			return
		}
		need := max(0, target-datedSumFor(day, dir))
		if need <= 1e-9 {
			return
		}
		promotePass := func(matchDir string) {
			if need <= 1e-9 {
				return
			}
			var idxs []int
			for i, tc := range s.Charges {
				if tc.Dated || tc.Dir != matchDir || !validRate(tc.Amount) || tc.At.IsZero() || !startOfDay(tc.At).Equal(day) {
					continue
				}
				idxs = append(idxs, i)
			}
			if len(idxs) > 1 {
				sort.SliceStable(idxs, func(a, b int) bool {
					ta, tb := s.Charges[idxs[a]].At, s.Charges[idxs[b]].At
					ea, eb := ta.Equal(day), tb.Equal(day)
					if ea != eb {
						return ea
					}
					return ta.Before(tb)
				})
			}
			var add []transferCharge
			for _, i := range idxs {
				if need <= 1e-9 {
					break
				}
				tc := &s.Charges[i]
				take := min(need, tc.Amount)
				if take <= 1e-9 {
					continue
				}
				if tc.Amount-take <= 1e-9 {
					tc.Dated = true
					tc.Dir = dir
				} else {
					tc.Amount -= take
					add = append(add, transferCharge{At: tc.At, Amount: take, Dir: dir, Dated: true})
				}
				need -= take
				changed = true
			}
			for _, tc := range add {
				s.appendDatedCharge(tc.At, tc.Amount, tc.Dir)
			}
		}
		promotePass(dir)
		promotePass("")
	}
	for _, dayKey := range keys {
		d := s.Dated[dayKey]
		if !validRate(d.Down) && !validRate(d.Up) {
			continue
		}
		day, err := time.Parse("2006-01-02", dayKey)
		if err != nil {
			continue
		}
		day = day.UTC()
		promoteDir(day, "down", d.Down)
		promoteDir(day, "up", d.Up)
	}
	// Pass 2: rebuild any authoritative per-day amount still missing from Dated=true entries
	// (e.g. a ledger processed by 31016d2 that kept both days in s.Dated and lifetime Observed
	// while dropping a day's entry from transfer_charges). Draw from THIS direction's unallocated
	// balance (or genuinely unattributed Total/Observed balance) FIRST — never from the opposite
	// direction's unallocated balance — so repairing an older missing invoice never erases an
	// independent later-day cumulative increase or invents phantom cross-direction spend.
	rebuilt := false
	effObs := s.effectiveObserved()
	totalUnalloc := max(0, effObs-s.chargesSum())
	sumDownInit, sumUpInit := s.chargesSumByDir()
	remDownCap, remUpCap := 0.0, 0.0
	dirSum := 0.0
	if s.DownObserved && nonNegFinite(s.Down) {
		remDownCap = max(0, s.Down-sumDownInit)
		dirSum += s.Down
	}
	if s.UpObserved && nonNegFinite(s.Up) {
		remUpCap = max(0, s.Up-sumUpInit)
		dirSum += s.Up
	}
	remSharedCap := max(0, effObs-dirSum)
	consumeUnalloc := func(dir string, need float64) float64 {
		if need <= 1e-9 || totalUnalloc <= 1e-9 {
			return 0
		}
		taken := 0.0
		if dir == "down" && remDownCap > 1e-9 {
			t := min(need, min(remDownCap, totalUnalloc))
			remDownCap -= t
			totalUnalloc -= t
			need -= t
			taken += t
		} else if dir == "up" && remUpCap > 1e-9 {
			t := min(need, min(remUpCap, totalUnalloc))
			remUpCap -= t
			totalUnalloc -= t
			need -= t
			taken += t
		}
		if need > 1e-9 && remSharedCap > 1e-9 && totalUnalloc > 1e-9 {
			t := min(need, min(remSharedCap, totalUnalloc))
			remSharedCap -= t
			totalUnalloc -= t
			need -= t
			taken += t
		}
		return taken
	}
	rebuildDir := func(day time.Time, dir string, target float64) {
		if !validRate(target) {
			return
		}
		need := max(0, target-datedSumFor(day, dir))
		if need <= 1e-9 {
			return
		}
		remNeed := max(0, need-consumeUnalloc(dir, need))
		if remNeed > 1e-9 {
			// Only absorb remaining later-day undated charges if this direction's unallocated
			// balance did not already cover the missing authoritative day invoice.
			s.absorbUndated(day, dir, remNeed)
		}
		chargeAt := day
		if !start.IsZero() && startOfDay(start).Equal(day) && start.After(chargeAt) {
			chargeAt = start.UTC()
		}
		if !now.IsZero() && startOfDay(now).Equal(day) && chargeAt.After(now) {
			chargeAt = now.UTC()
		}
		s.appendDatedCharge(chargeAt, need, dir)
		rebuilt = true
		changed = true
	}
	for _, dayKey := range keys {
		d := s.Dated[dayKey]
		if !validRate(d.Down) && !validRate(d.Up) {
			continue
		}
		day, err := time.Parse("2006-01-02", dayKey)
		if err != nil {
			continue
		}
		day = day.UTC()
		rebuildDir(day, "down", d.Down)
		rebuildDir(day, "up", d.Up)
	}
	if rebuilt {
		datedDown, datedUp := 0.0, 0.0
		for _, dv := range s.Dated {
			if nonNegFinite(dv.Down) {
				datedDown += dv.Down
			}
			if nonNegFinite(dv.Up) {
				datedUp += dv.Up
			}
		}
		sumDown, sumUp := s.chargesSumByDir()
		s.HasObserved = true
		if datedDown > 0 {
			nextDown := max(s.Down, max(datedDown, sumDown))
			if !s.DownObserved || nextDown > s.Down+1e-9 {
				s.DownObserved = true
				s.Down = nextDown
			}
			s.DownUnpriced = false
		}
		if datedUp > 0 {
			nextUp := max(s.Up, max(datedUp, sumUp))
			if !s.UpObserved || nextUp > s.Up+1e-9 {
				s.UpObserved = true
				s.Up = nextUp
			}
			s.UpUnpriced = false
		}
		if eff := max(s.effectiveObserved(), s.chargesSum()); eff > s.Observed+1e-9 {
			s.Observed = eff
		}
	}
	return changed
}

func (s *transferState) promoteLegacyDatedCharges() bool {
	return s.reconcileLegacyDatedCharges(time.Time{}, time.Time{})
}

// absorbUndated removes up to `need` dollars from undated (cumulative-counter) Charges whose
// observation day is on or after `day` (causality: a counter polled on `day` or later can include
// transfer incurred on `day`, whereas a counter polled before `day` cannot). Consumes same-day
// matching-direction entries first, then later-day matching-direction entries earliest-first, then
// same-day untyped entries, then later-day untyped entries earliest-first.
func (s *transferState) absorbUndated(day time.Time, dir string, need float64) (absDir, absUntyped float64) {
	return s.absorbUndatedFiltered(day, dir, need, false, false)
}

func (s *transferState) absorbUndatedFiltered(day time.Time, dir string, need float64, sameDayOnly, afterDayOnly bool) (absDir, absUntyped float64) {
	if need <= 1e-9 || len(s.Charges) == 0 {
		return 0, 0
	}
	takePass := func(matchDir string, sameDay bool) float64 {
		if need <= 1e-9 {
			return 0
		}
		var idxs []int
		for i, tc := range s.Charges {
			if tc.Dated || !validRate(tc.Amount) || tc.At.IsZero() || tc.Dir != matchDir {
				continue
			}
			tcDay := startOfDay(tc.At)
			if sameDay {
				if !tcDay.Equal(day) {
					continue
				}
			} else if !tcDay.After(day) {
				continue
			}
			idxs = append(idxs, i)
		}
		if len(idxs) > 1 {
			sort.SliceStable(idxs, func(a, b int) bool {
				return s.Charges[idxs[a]].At.Before(s.Charges[idxs[b]].At)
			})
		}
		taken := 0.0
		for _, i := range idxs {
			if need <= 1e-9 {
				break
			}
			amt := s.Charges[i].Amount
			if amt <= 1e-9 {
				continue
			}
			take := min(need, amt)
			s.Charges[i].Amount -= take
			need -= take
			taken += take
		}
		return taken
	}
	if !afterDayOnly {
		absDir += takePass(dir, true)
	}
	if !sameDayOnly {
		absDir += takePass(dir, false)
	}
	if !afterDayOnly {
		absUntyped += takePass("", true)
	}
	if !sameDayOnly {
		absUntyped += takePass("", false)
	}
	if absDir > 1e-9 || absUntyped > 1e-9 {
		kept := s.Charges[:0]
		for _, tc := range s.Charges {
			if validRate(tc.Amount) && tc.Amount > 1e-9 {
				kept = append(kept, tc)
			}
		}
		if len(kept) == 0 {
			s.Charges = nil
		} else {
			s.Charges = kept
		}
	}
	return absDir, absUntyped
}

// mergeDatedCharges reconciles per-UTC-day provider bandwidth charges (e.g. Vast GET /api/v0/charges)
// idempotently into transferState. Zero/empty inputs are ignored so pending actuals never erase a
// pre-launch FixedCost estimate. When the invoice establishes the UTC date of a charge, overlapping
// undated cumulative-counter charges observed on or after that day are moved onto the invoice day
// (preserving causality and preventing cross-midnight double-counting across repeated polls).
func (s *transferState) mergeDatedCharges(days map[string]dayTransferCharge, start, now time.Time) bool {
	changed := s.reconcileLegacyDatedCharges(start, now)
	if len(days) == 0 {
		return changed
	}
	keys := make([]string, 0, len(days))
	for k := range days {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, dayKey := range keys {
		d := days[dayKey]
		inDown, inUp := 0.0, 0.0
		if nonNegFinite(d.Down) {
			inDown = d.Down
		}
		if nonNegFinite(d.Up) {
			inUp = d.Up
		}
		if inDown <= 1e-9 && inUp <= 1e-9 {
			continue
		}
		day, err := time.Parse("2006-01-02", dayKey)
		if err != nil {
			continue
		}
		day = day.UTC()
		prevDay := s.Dated[dayKey]
		newDay := dayTransferCharge{
			Down: max(prevDay.Down, inDown),
			Up:   max(prevDay.Up, inUp),
		}
		deltaDown := max(0, newDay.Down-prevDay.Down)
		deltaUp := max(0, newDay.Up-prevDay.Up)
		if deltaDown <= 1e-9 && deltaUp <= 1e-9 {
			continue
		}
		prevEff := s.effectiveObserved()
		prevLegacyTotal := max(0, prevEff-s.chargesSum())
		prevSumDown, prevSumUp := s.chargesSumByDir()
		prevDownCap, prevUpCap := 0.0, 0.0
		prevDirSum := 0.0
		if s.DownObserved && nonNegFinite(s.Down) {
			prevDownCap = max(0, s.Down-prevSumDown)
			prevDirSum += s.Down
		}
		if s.UpObserved && nonNegFinite(s.Up) {
			prevUpCap = max(0, s.Up-prevSumUp)
			prevDirSum += s.Up
		}
		prevSharedCap := max(0, prevEff-prevDirSum)
		debitPrevUntyped := func(dir string, amt float64) {
			if amt <= 1e-9 {
				return
			}
			if dir == "down" && prevDownCap > 1e-9 {
				t := min(amt, prevDownCap)
				prevDownCap -= t
				amt -= t
			} else if dir == "up" && prevUpCap > 1e-9 {
				t := min(amt, prevUpCap)
				prevUpCap -= t
				amt -= t
			}
			if amt > 1e-9 && prevSharedCap > 1e-9 {
				prevSharedCap = max(0, prevSharedCap-amt)
			}
		}
		consumePrevLegacy := func(dir string, need float64) float64 {
			if need <= 1e-9 || prevLegacyTotal <= 1e-9 {
				return 0
			}
			taken := 0.0
			if dir == "down" && prevDownCap > 1e-9 {
				t := min(need, min(prevDownCap, prevLegacyTotal))
				prevDownCap -= t
				prevLegacyTotal -= t
				need -= t
				taken += t
			} else if dir == "up" && prevUpCap > 1e-9 {
				t := min(need, min(prevUpCap, prevLegacyTotal))
				prevUpCap -= t
				prevLegacyTotal -= t
				need -= t
				taken += t
			}
			if need > 1e-9 && prevSharedCap > 1e-9 && prevLegacyTotal > 1e-9 {
				t := min(need, min(prevSharedCap, prevLegacyTotal))
				prevSharedCap -= t
				prevLegacyTotal -= t
				need -= t
				taken += t
			}
			return taken
		}

		if s.Dated == nil {
			s.Dated = map[string]dayTransferCharge{}
		}
		s.Dated[dayKey] = newDay
		changed = true

		chargeAt := day
		if !start.IsZero() && startOfDay(start).Equal(day) && start.After(chargeAt) {
			chargeAt = start.UTC()
		}
		if !now.IsZero() && startOfDay(now).Equal(day) && chargeAt.After(now) {
			chargeAt = now.UTC()
		}
		legacyEligible := start.IsZero() || !day.Before(startOfDay(start))

		remDown := 0.0
		if deltaDown > 1e-9 {
			absSameDir, absSameUntyped := s.absorbUndatedFiltered(day, "down", deltaDown, true, false)
			debitPrevUntyped("down", absSameUntyped)
			remDown = max(0, deltaDown-absSameDir-absSameUntyped)
			if remDown > 1e-9 && legacyEligible {
				remDown = max(0, remDown-consumePrevLegacy("down", remDown))
			}
			if remDown > 1e-9 {
				absLaterDir, absLaterUntyped := s.absorbUndatedFiltered(day, "down", remDown, false, true)
				remDown = max(0, remDown-absLaterDir-absLaterUntyped)
			}
			s.appendDatedCharge(chargeAt, deltaDown, "down")
		}
		remUp := 0.0
		if deltaUp > 1e-9 {
			absSameDir, absSameUntyped := s.absorbUndatedFiltered(day, "up", deltaUp, true, false)
			debitPrevUntyped("up", absSameUntyped)
			remUp = max(0, deltaUp-absSameDir-absSameUntyped)
			if remUp > 1e-9 && legacyEligible {
				remUp = max(0, remUp-consumePrevLegacy("up", remUp))
			}
			if remUp > 1e-9 {
				absLaterDir, absLaterUntyped := s.absorbUndatedFiltered(day, "up", remUp, false, true)
				remUp = max(0, remUp-absLaterDir-absLaterUntyped)
			}
			s.appendDatedCharge(chargeAt, deltaUp, "up")
		}

		datedDown, datedUp := 0.0, 0.0
		for _, dv := range s.Dated {
			if nonNegFinite(dv.Down) {
				datedDown += dv.Down
			}
			if nonNegFinite(dv.Up) {
				datedUp += dv.Up
			}
		}
		sumDown, sumUp := s.chargesSumByDir()
		s.HasObserved = true
		if newDay.Down > 0 {
			nextDown := max(s.Down+remDown, max(datedDown, sumDown))
			if !s.DownObserved || nextDown > s.Down+1e-9 {
				s.DownObserved = true
				s.Down = nextDown
			}
			s.DownUnpriced = false
		}
		if newDay.Up > 0 {
			nextUp := max(s.Up+remUp, max(datedUp, sumUp))
			if !s.UpObserved || nextUp > s.Up+1e-9 {
				s.UpObserved = true
				s.Up = nextUp
			}
			s.UpUnpriced = false
		}
		newEff := max(s.effectiveObserved(), s.chargesSum())
		if newEff > s.Observed+1e-9 {
			s.Observed = newEff
		}
		if s.TotalUnpriced && s.DownObserved && s.UpObserved && !s.DownUnpriced && !s.UpUnpriced && s.Down+s.Up >= newEff-1e-9 {
			s.TotalUnpriced = false
		}
	}
	return changed
}

func (s *transferState) mergeReading(tr transferReading, fixedEstimated bool, state string, start, now time.Time) bool {
	if !tr.Observed && !tr.DownUnpriced && !tr.UpUnpriced && !tr.TotalUnpriced {
		return false
	}
	prevEff := s.effectiveObserved()
	changed := false
	trComplete := !tr.DownUnpriced && !tr.UpUnpriced && !tr.TotalUnpriced
	if tr.TotalObserved && nonNegFinite(tr.Total) && trComplete {
		if tr.Total > prevEff+1e-9 && (s.DownUnpriced || s.UpUnpriced || s.TotalUnpriced) {
			s.DownUnpriced = false
			s.UpUnpriced = false
			s.TotalUnpriced = false
			changed = true
		}
	} else {
		if tr.TotalUnpriced && !s.TotalUnpriced {
			s.TotalUnpriced = true
			changed = true
		}
		if tr.DownUnpriced {
			if !s.DownUnpriced {
				s.DownUnpriced = true
				changed = true
			}
		} else if tr.DownObserved && nonNegFinite(tr.Down) {
			if s.DownUnpriced && tr.Down > s.Down+1e-9 {
				s.DownUnpriced = false
				changed = true
			}
		}
		if tr.UpUnpriced {
			if !s.UpUnpriced {
				s.UpUnpriced = true
				changed = true
			}
		} else if tr.UpObserved && nonNegFinite(tr.Up) {
			if s.UpUnpriced && tr.Up > s.Up+1e-9 {
				s.UpUnpriced = false
				changed = true
			}
		}
		if s.TotalUnpriced && !tr.TotalUnpriced &&
			!tr.DownUnpriced && !tr.UpUnpriced &&
			tr.DownObserved && nonNegFinite(tr.Down) && tr.Down >= s.Down-1e-9 &&
			tr.UpObserved && nonNegFinite(tr.Up) && tr.Up >= s.Up-1e-9 &&
			tr.Down+tr.Up > prevEff+1e-9 {
			s.TotalUnpriced = false
			changed = true
		}
	}
	if !tr.Observed {
		return changed
	}
	effIn := tr.Effective
	if !nonNegFinite(effIn) {
		return changed
	}
	if fixedEstimated && effIn == 0 && state == "starting" {
		return changed
	}
	prevDown, prevUp := s.Down, s.Up
	if !s.HasObserved {
		s.HasObserved = true
		changed = true
	}
	if tr.DownObserved && nonNegFinite(tr.Down) {
		if !s.DownObserved || tr.Down > s.Down+1e-9 {
			s.DownObserved = true
			if tr.Down > s.Down {
				s.Down = tr.Down
			}
			changed = true
		}
	}
	if tr.UpObserved && nonNegFinite(tr.Up) {
		if !s.UpObserved || tr.Up > s.Up+1e-9 {
			s.UpObserved = true
			if tr.Up > s.Up {
				s.Up = tr.Up
			}
			changed = true
		}
	}
	if tr.TotalObserved && nonNegFinite(tr.Total) {
		if !s.TotalObserved || tr.Total > s.Total+1e-9 {
			s.TotalObserved = true
			if tr.Total > s.Total {
				s.Total = tr.Total
			}
			changed = true
		}
	}
	if !tr.DownObserved && !tr.UpObserved && !tr.TotalObserved && effIn > s.Observed+1e-9 {
		s.Observed = effIn
		changed = true
	}
	newEff := s.effectiveObserved()
	if newEff > s.Observed+1e-9 {
		s.Observed = newEff
		changed = true
	}
	if delta := newEff - prevEff; delta > 1e-9 {
		at := transferChargeTime(start, now)
		dDown := max(0, s.Down-prevDown)
		dUp := max(0, s.Up-prevUp)
		switch {
		case dDown > 1e-9 && dUp <= 1e-9 && math.Abs(dDown-delta) <= 1e-9:
			s.appendDirCharge(at, delta, "down")
		case dUp > 1e-9 && dDown <= 1e-9 && math.Abs(dUp-delta) <= 1e-9:
			s.appendDirCharge(at, delta, "up")
		case dDown > 1e-9 && dUp > 1e-9 && math.Abs((dDown+dUp)-delta) <= 1e-9:
			s.appendDirCharge(at, dDown, "down")
			s.appendDirCharge(at, dUp, "up")
		default:
			s.appendDirCharge(at, delta, "")
		}
		changed = true
	}
	return changed
}

func combineTransferCharges(a, b []transferCharge) []transferCharge {
	out := make([]transferCharge, 0, len(a)+len(b))
	for _, tc := range a {
		if validRate(tc.Amount) && tc.Amount > 1e-9 {
			out = append(out, tc)
		}
	}
	for _, tc := range b {
		if validRate(tc.Amount) && tc.Amount > 1e-9 {
			out = append(out, tc)
		}
	}
	sort.SliceStable(out, func(i, j int) bool {
		if !out[i].At.Equal(out[j].At) {
			return out[i].At.Before(out[j].At)
		}
		if out[i].Dir != out[j].Dir {
			return out[i].Dir < out[j].Dir
		}
		return !out[i].Dated && out[j].Dated
	})
	var merged []transferCharge
	for _, tc := range out {
		if n := len(merged); n > 0 && merged[n-1].At.Equal(tc.At) && merged[n-1].Dir == tc.Dir && merged[n-1].Dated == tc.Dated {
			merged[n-1].Amount += tc.Amount
		} else {
			merged = append(merged, tc)
		}
	}
	return merged
}

func (s *transferState) mergeState(other transferState, fixedEstimated bool, state string, start, now time.Time) bool {
	otherEff := other.effectiveObserved()
	hasValue := other.HasObserved || len(other.Charges) > 0 || len(other.Dated) > 0 || other.DownObserved || other.UpObserved || other.TotalObserved
	if !hasValue && !other.DownUnpriced && !other.UpUnpriced && !other.TotalUnpriced {
		return false
	}
	prevEff := s.effectiveObserved()
	changed := false
	sCovered := s.TotalObserved && !s.incomplete() && s.Total > otherEff+1e-9 && (!other.TotalObserved || s.Total > other.Total+1e-9)
	otherCovered := other.TotalObserved && nonNegFinite(other.Total) && !other.incomplete() && other.Total > prevEff+1e-9 && (!s.TotalObserved || other.Total > s.Total+1e-9)
	if otherCovered {
		if s.DownUnpriced || s.UpUnpriced || s.TotalUnpriced {
			s.DownUnpriced = false
			s.UpUnpriced = false
			s.TotalUnpriced = false
			changed = true
		}
	} else if !sCovered {
		if other.TotalUnpriced {
			sBothDirs := s.DownObserved && s.UpObserved && !s.incomplete() &&
				s.Down >= other.Down-1e-9 && s.Up >= other.Up-1e-9 && prevEff > otherEff+1e-9 &&
				(!other.DownObserved || !other.UpObserved || s.Down > other.Down+1e-9 || s.Up > other.Up+1e-9)
			if !s.TotalUnpriced && !sBothDirs {
				s.TotalUnpriced = true
				changed = true
			}
		} else if s.TotalUnpriced && !other.incomplete() &&
			other.DownObserved && nonNegFinite(other.Down) && other.Down >= s.Down-1e-9 &&
			other.UpObserved && nonNegFinite(other.Up) && other.Up >= s.Up-1e-9 &&
			other.Down+other.Up > prevEff+1e-9 &&
			(!s.DownObserved || !s.UpObserved || other.Down > s.Down+1e-9 || other.Up > s.Up+1e-9) {
			s.TotalUnpriced = false
			changed = true
		}
		if other.DownUnpriced {
			if !s.DownUnpriced && !(s.DownObserved && !s.DownUnpriced && s.Down > other.Down+1e-9) {
				s.DownUnpriced = true
				changed = true
			}
		} else if other.DownObserved && nonNegFinite(other.Down) && other.Down > s.Down+1e-9 {
			if s.DownUnpriced {
				s.DownUnpriced = false
				changed = true
			}
		}
		if other.UpUnpriced {
			if !s.UpUnpriced && !(s.UpObserved && !s.UpUnpriced && s.Up > other.Up+1e-9) {
				s.UpUnpriced = true
				changed = true
			}
		} else if other.UpObserved && nonNegFinite(other.Up) && other.Up > s.Up+1e-9 {
			if s.UpUnpriced {
				s.UpUnpriced = false
				changed = true
			}
		}
	}
	if !hasValue {
		return changed
	}
	if fixedEstimated && otherEff == 0 && len(other.Charges) == 0 && len(other.Dated) == 0 && state == "starting" {
		return changed
	}
	if s.reconcileLegacyDatedCharges(start, now) {
		changed = true
	}
	other.reconcileLegacyDatedCharges(start, now)
	prevEff = s.effectiveObserved()
	otherEff = other.effectiveObserved()
	prevDown, prevUp, prevTotal := s.Down, s.Up, s.Total
	prevDownObs, prevUpObs, prevTotalObs := s.DownObserved, s.UpObserved, s.TotalObserved
	prevChargesSum := s.chargesSum()
	prevDownOnly := s.DownObserved && !s.UpObserved && !s.TotalObserved
	prevUpOnly := s.UpObserved && !s.DownObserved && !s.TotalObserved
	otherSum := other.chargesSum()
	otherDownOnly := other.DownObserved && !other.UpObserved && !other.TotalObserved
	otherUpOnly := other.UpObserved && !other.DownObserved && !other.TotalObserved
	var otherUndated []transferCharge
	otherUndatedSum := 0.0
	for _, tc := range other.Charges {
		if !tc.Dated && validRate(tc.Amount) && tc.Amount > 1e-9 {
			otherUndated = append(otherUndated, tc)
			otherUndatedSum += tc.Amount
		}
	}
	if !s.HasObserved {
		s.HasObserved = true
		changed = true
	}
	if other.DownObserved && nonNegFinite(other.Down) {
		if !s.DownObserved || other.Down > s.Down+1e-9 {
			s.DownObserved = true
			if other.Down > s.Down {
				s.Down = other.Down
			}
			changed = true
		}
	}
	if other.UpObserved && nonNegFinite(other.Up) {
		if !s.UpObserved || other.Up > s.Up+1e-9 {
			s.UpObserved = true
			if other.Up > s.Up {
				s.Up = other.Up
			}
			changed = true
		}
	}
	if other.TotalObserved && nonNegFinite(other.Total) {
		if !s.TotalObserved || other.Total > s.Total+1e-9 {
			s.TotalObserved = true
			if other.Total > s.Total {
				s.Total = other.Total
			}
			changed = true
		}
	}
	if nonNegFinite(other.Observed) && other.Observed > s.Observed+1e-9 {
		s.Observed = other.Observed
		changed = true
	}
	newEff := s.effectiveObserved()
	if newEff > s.Observed+1e-9 {
		s.Observed = newEff
		changed = true
	}
	disjointDir := (prevDownOnly && otherUpOnly) || (prevUpOnly && otherDownOnly)
	prevLegacy := max(0, prevEff-prevChargesSum)
	otherLegacy := max(0, otherEff-otherSum)
	covered := max(prevEff, prevChargesSum)
	prevDated := cloneDatedTransfer(s.Dated)
	replacedCharges := false
	mergedOtherDated := false
	mergeOtherDatedClean := func() {
		if len(other.Dated) == 0 {
			return
		}
		mergedOtherDated = true
		// Temporarily restore pre-merge scalar counters so mergeDatedCharges accounts for
		// other.Dated against s's prior state without double-adding already-merged other.Down/Up
		// (even under clock skew where a dated day precedes start).
		curDown, curUp, curTotal, curObs := s.Down, s.Up, s.Total, s.Observed
		curDownObs, curUpObs, curTotalObs := s.DownObserved, s.UpObserved, s.TotalObserved
		s.Down, s.Up, s.Total, s.Observed = prevDown, prevUp, prevTotal, prevEff
		s.DownObserved, s.UpObserved, s.TotalObserved = prevDownObs, prevUpObs, prevTotalObs
		if s.mergeDatedCharges(other.Dated, start, now) {
			changed = true
		}
		if curDownObs {
			s.DownObserved = true
		}
		if curUpObs {
			s.UpObserved = true
		}
		if curTotalObs {
			s.TotalObserved = true
		}
		if curDown > s.Down {
			s.Down = curDown
		}
		if curUp > s.Up {
			s.Up = curUp
		}
		if curTotal > s.Total {
			s.Total = curTotal
		}
		if curObs > s.Observed {
			s.Observed = curObs
		}
		if eff := max(s.effectiveObserved(), s.chargesSum()); eff > s.Observed {
			s.Observed = eff
		}
	}
	switch {
	case disjointDir && len(other.Charges) > 0 && prevChargesSum+otherSum <= newEff+1e-9:
		mergeOtherDatedClean()
		if len(otherUndated) > 0 {
			s.Charges = combineTransferCharges(s.Charges, otherUndated)
			changed = true
		}
		covered = max(max(prevEff, otherEff), min(newEff, prevChargesSum+otherSum+prevLegacy+otherLegacy))
	case len(s.Charges) > 0 && len(other.Charges) > 0 && otherSum > 0 &&
		(otherEff <= prevLegacy+1e-9 || prevEff <= otherLegacy+1e-9) &&
		prevChargesSum+otherSum <= newEff+1e-9:
		mergeOtherDatedClean()
		if len(otherUndated) > 0 && s.chargesSum()+otherUndatedSum <= newEff+1e-9 {
			s.Charges = combineTransferCharges(s.Charges, otherUndated)
			changed = true
		}
		covered = max(max(prevEff, otherEff), s.chargesSum())
	case (otherSum > prevChargesSum+1e-9 && otherEff >= prevEff-1e-9) ||
		(len(s.Charges) == 0 && len(other.Charges) > 0 && otherEff >= prevEff-1e-9):
		s.Charges = cloneTransferCharges(other.Charges)
		s.Dated = cloneDatedTransfer(other.Dated)
		replacedCharges = true
		covered = max(max(prevEff, otherEff), otherSum)
		changed = true
	}
	// Only append a new timestamped delta for genuine cumulative increases not already covered
	// by either side's persisted Charges or pre-existing legacy Observed baseline.
	if delta := newEff - covered; delta > 1e-9 {
		s.appendCharge(transferChargeTime(start, now), delta)
		changed = true
	}
	if replacedCharges {
		if s.mergeDatedCharges(prevDated, start, now) {
			changed = true
		}
	} else if !mergedOtherDated && len(other.Dated) > 0 {
		if s.mergeDatedCharges(other.Dated, start, now) {
			changed = true
		}
	}
	return changed
}

func (s *transferState) clearUnconfirmedZero(fixedEstimated bool) {
	if fixedEstimated && s.HasObserved && s.effectiveObserved() == 0 && len(s.Charges) == 0 {
		s.HasObserved = false
		s.DownObserved = false
		s.UpObserved = false
		s.TotalObserved = false
	}
}

func (s transferState) dollarsBetween(fixed float64, fixedEstimated bool, start, from, to time.Time, retired bool) float64 {
	if len(s.Dated) > 0 {
		// Repair pre-upgrade or intermediate-release ledgers (e.g. edaaa08 or 31016d2) where
		// s.Dated holds an authoritative day charge missing from s.Charges even before any poll.
		needsRepair := false
		for dayKey, dv := range s.Dated {
			if !validRate(dv.Down) && !validRate(dv.Up) {
				continue
			}
			day, err := time.Parse("2006-01-02", dayKey)
			if err != nil {
				continue
			}
			day = day.UTC()
			var gotDown, gotUp float64
			for _, tc := range s.Charges {
				if tc.Dated && validRate(tc.Amount) && !tc.At.IsZero() && startOfDay(tc.At).Equal(day) {
					switch tc.Dir {
					case "down":
						gotDown += tc.Amount
					case "up":
						gotUp += tc.Amount
					}
				}
			}
			if (validRate(dv.Down) && dv.Down > gotDown+1e-9) || (validRate(dv.Up) && dv.Up > gotUp+1e-9) {
				needsRepair = true
				break
			}
		}
		if needsRepair {
			cp := s.clone()
			cp.reconcileLegacyDatedCharges(start, to)
			s = cp
		}
	}
	fixedVal := 0.0
	if validRate(fixed) {
		fixedVal = fixed
	}
	startInWindow := !start.IsZero() && !start.Before(from) && !start.After(to)
	effObs := s.effectiveObserved()
	sumCharges := 0.0
	windowCharges := 0.0
	for _, tc := range s.Charges {
		if !validRate(tc.Amount) {
			continue
		}
		sumCharges += tc.Amount
		if !tc.At.IsZero() && !tc.At.Before(from) && !tc.At.After(to) {
			windowCharges += tc.Amount
		}
	}
	legacyDelta := 0.0
	if s.HasObserved && effObs > sumCharges+1e-9 {
		legacyDelta = effObs - sumCharges
	}
	totalObs := sumCharges + legacyDelta

	if !fixedEstimated {
		total := 0.0
		if startInWindow {
			total += fixedVal
		}
		if s.HasObserved || len(s.Charges) > 0 {
			total += windowCharges
			if startInWindow {
				total += legacyDelta
			}
		}
		return total
	}
	if !s.HasObserved && len(s.Charges) == 0 {
		if startInWindow {
			return fixedVal
		}
		return 0
	}
	total := windowCharges
	if startInWindow {
		total += legacyDelta
		if (!retired || s.incomplete()) && fixedVal > totalObs {
			total += fixedVal - totalObs
		}
	}
	return total
}

func rentalTransferReading(p *Rental) transferReading {
	if p == nil {
		return transferReading{}
	}
	tr := transferReading{
		Effective:     max(0, p.ObservedTransferCost),
		Observed:      p.TransferObserved,
		Down:          max(0, p.ObservedTransferDown),
		DownObserved:  p.TransferDownObserved,
		DownUnpriced:  p.TransferDownUnpriced,
		Up:            max(0, p.ObservedTransferUp),
		UpObserved:    p.TransferUpObserved,
		UpUnpriced:    p.TransferUpUnpriced,
		Total:         max(0, p.ObservedTransferTotal),
		TotalObserved: p.TransferTotalObserved,
		TotalUnpriced: p.TransferTotalUnpriced,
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

func (r podRecord) transferState() transferState {
	return transferState{
		Observed:      r.ObservedTransferCost,
		HasObserved:   r.TransferObserved,
		Down:          r.ObservedTransferDown,
		DownObserved:  r.TransferDownObserved,
		DownUnpriced:  r.TransferDownUnpriced,
		Up:            r.ObservedTransferUp,
		UpObserved:    r.TransferUpObserved,
		UpUnpriced:    r.TransferUpUnpriced,
		Total:         r.ObservedTransferTotal,
		TotalObserved: r.TransferTotalObserved,
		TotalUnpriced: r.TransferTotalUnpriced,
		Charges:       r.TransferCharges,
		Dated:         r.DatedTransfer,
	}
}

func (r *podRecord) setTransferState(ts transferState) {
	r.ObservedTransferCost = ts.Observed
	r.TransferObserved = ts.HasObserved
	r.ObservedTransferDown = ts.Down
	r.TransferDownObserved = ts.DownObserved
	r.TransferDownUnpriced = ts.DownUnpriced
	r.ObservedTransferUp = ts.Up
	r.TransferUpObserved = ts.UpObserved
	r.TransferUpUnpriced = ts.UpUnpriced
	r.ObservedTransferTotal = ts.Total
	r.TransferTotalObserved = ts.TotalObserved
	r.TransferTotalUnpriced = ts.TotalUnpriced
	r.TransferCharges = ts.Charges
	r.DatedTransfer = ts.Dated
}

// billingSegment is one completed, immutable billing interval for a worker contract so stop/resume
// transitions never reprice earlier hours across controller restarts or UTC day boundaries.
type billingSegment struct {
	Start       time.Time `json:"start"`
	End         time.Time `json:"end"`
	Rate        float64   `json:"rate"`
	Stopped     bool      `json:"stopped,omitempty"`
	Offline     bool      `json:"offline,omitempty"`
	RateUnknown bool      `json:"rate_unknown,omitempty"`
	ZeroBilled  bool      `json:"zero_billed,omitempty"`
}

func (r podRecord) closedRunningSegment(start, end time.Time) billingSegment {
	rate := r.runningSpendRate()
	return billingSegment{
		Start:      start,
		End:        end,
		Rate:       rate,
		Stopped:    false,
		ZeroBilled: r.HasSpendRate && rate <= 0,
	}
}

func (r *podRecord) market() string {
	if r.Market == "" {
		return "runpod"
	}
	return r.Market
}

// unknownStoppedFallbackRate is the conservative hourly storage rate applied in daily spend when a
// stopped contract with an attached disk never reported a storage rate (DiskCostUnknown=true) and
// also has no known positive running rate.
const unknownStoppedFallbackRate = 0.50

// runningSpendRate returns the ongoing hourly compute+disk rate used for daily spend accrual.
// When FixedCost or ObservedTransferCost already accounts for a one-time startup charge (e.g. Vast
// cold-start download or Clore order creation fee) whose amortized equivalent TransferCost is
// folded into Cost for hourly cap comparisons, subtract TransferCost so daily spend bills one-time
// startup/transfer charges once at Start plus actual ongoing hourly compute+disk without double-counting.
func (r podRecord) runningSpendRate() float64 {
	if r.HasSpendRate {
		if nonNegFinite(r.SpendRate) {
			return r.SpendRate
		}
		return 0
	}
	if !validRate(r.Cost) {
		return 0
	}
	if (validRate(r.FixedCost) || r.TransferObserved || len(r.TransferCharges) > 0) && validRate(r.TransferCost) {
		return max(0, r.Cost-r.TransferCost)
	}
	return r.Cost
}

// stoppedHourlyRate is the reported ongoing hourly rate billed while the worker is stopped with an
// attached disk (e.g. Vast.ai storage billing before the instance is destroyed). Returns 0 when
// storage is free or unknown (callers check DiskCostUnknown separately for live unknown-rate gates).
func (r podRecord) stoppedHourlyRate() float64 {
	if validRate(r.DiskCost) {
		return r.DiskCost
	}
	return 0
}

// stoppedSpendRate returns the hourly rate used for daily spend over a stopped interval: the
// reported DiskCost when known, 0 when storage is confirmed free (!DiskCostUnknown), or a
// conservative estimate when DiskCostUnknown is true (the worker's known running rate, or
// unknownStoppedFallbackRate when neither storage nor compute rate was ever reported) so deleting
// an unknown-rate stopped worker stops future billing without erasing already-incurred hours.
func (r podRecord) stoppedSpendRate() float64 {
	if validRate(r.DiskCost) {
		return r.DiskCost
	}
	if !r.DiskCostUnknown {
		return 0
	}
	if rate := r.runningSpendRate(); validRate(rate) {
		return rate
	}
	return unknownStoppedFallbackRate
}

func (r podRecord) currentRunStart() time.Time {
	if !r.ResumeAt.IsZero() {
		return r.ResumeAt
	}
	if n := len(r.Segments); n > 0 {
		return r.Segments[n-1].End
	}
	return r.Start
}

func (r podRecord) currentStopStart(now time.Time) time.Time {
	if !r.StoppedAt.IsZero() {
		return r.StoppedAt
	}
	if !r.Alive.IsZero() {
		return r.Alive
	}
	if rs := r.currentRunStart(); !rs.IsZero() {
		return rs
	}
	return now
}

// resolveStopTime picks when a running -> stopped or running -> ended transition takes effect: a
// trustworthy provider timestamp bounded within [minAt, now] when reported, or else now so a
// delayed observation never retroactively refunds unconfirmed compute time.
func resolveStopTime(minAt, now, providerAt time.Time) time.Time {
	if !providerAt.IsZero() && !providerAt.After(now) && (minAt.IsZero() || !providerAt.Before(minAt)) {
		return providerAt
	}
	return now
}

// markStopped records that GPU compute has stopped without a provider stop timestamp, preserving
// the current offline status when advancing an already-stopped/offline interval.
func (r *podRecord) markStopped(now time.Time) {
	r.markStoppedStateAt(now, time.Time{}, r.Offline)
}

// markStoppedAt records that GPU compute has stopped (billing attached storage), closing any
// completed running interval into Segments and setting StoppedAt to where storage billing takes over.
func (r *podRecord) markStoppedAt(now, providerStopAt time.Time) {
	r.markStoppedStateAt(now, providerStopAt, false)
}

// markStoppedStateAt records that GPU compute has stopped, distinguishing confirmed offline
// intervals (offline=true, e.g. Vast actual_status=offline, exempt from compute and storage charges)
// from ordinary stopped intervals (offline=false, billing attached storage). Repeated observations
// in the same state advance StoppedSeen so confirmed offline/storage intervals survive restarts,
// while unobserved transitions to/from unreachable or resumed states bill conservatively.
func (r *podRecord) markStoppedStateAt(now, providerStopAt time.Time, offline bool) {
	if r.Stopped {
		if r.Offline == offline {
			if r.StoppedAt.IsZero() {
				r.StoppedAt = r.currentStopStart(now)
			}
			if r.StoppedSeen.IsZero() || now.After(r.StoppedSeen) {
				r.StoppedSeen = now
			}
			if !r.StoppedAt.IsZero() && r.StoppedSeen.Before(r.StoppedAt) {
				r.StoppedSeen = r.StoppedAt
			}
			return
		}
		stopStart := r.currentStopStart(now)
		if stopStart.After(now) {
			stopStart = now
		}
		if len(r.Segments) == 0 && !r.Start.IsZero() && stopStart.After(r.Start) {
			r.Segments = append(r.Segments, r.closedRunningSegment(r.Start, stopStart))
		}
		if !r.Offline && offline {
			// Stopped -> Offline: bill attached storage conservatively through the first confirmed
			// offline observation (now), then start a zero-cost offline interval at now.
			if !stopStart.IsZero() && now.After(stopStart) {
				r.Segments = append(r.Segments, billingSegment{
					Start: stopStart, End: now, Rate: r.stoppedHourlyRate(), Stopped: true, Offline: false,
					RateUnknown: r.DiskCostUnknown && !validRate(r.DiskCost),
				})
			}
			r.Offline = true
			r.StoppedAt = now
			r.StoppedSeen = now
			return
		}
		// Offline -> Stopped: preserve the confirmed offline interval [stopStart, lastOffline] at
		// $0/h and conservatively begin stopped storage billing at lastOffline.
		lastOffline := r.StoppedSeen
		if lastOffline.IsZero() || lastOffline.Before(stopStart) {
			lastOffline = stopStart
		}
		if lastOffline.After(now) {
			lastOffline = now
		}
		if !stopStart.IsZero() && lastOffline.After(stopStart) {
			r.Segments = append(r.Segments, billingSegment{
				Start: stopStart, End: lastOffline, Rate: 0, Stopped: true, Offline: true,
			})
		}
		r.Offline = false
		r.StoppedAt = lastOffline
		r.StoppedSeen = now
		if r.StoppedSeen.Before(r.StoppedAt) {
			r.StoppedSeen = r.StoppedAt
		}
		return
	}
	rs := r.currentRunStart()
	minStop := rs
	if !r.Alive.IsZero() && (minStop.IsZero() || r.Alive.After(minStop)) {
		minStop = r.Alive
	}
	stopAt := resolveStopTime(minStop, now, providerStopAt)
	if stopAt.After(now) {
		stopAt = now
	}
	if !rs.IsZero() && stopAt.Before(rs) {
		stopAt = rs
	}
	if !rs.IsZero() && stopAt.After(rs) {
		r.Segments = append(r.Segments, r.closedRunningSegment(rs, stopAt))
	}
	r.Stopped = true
	r.Offline = offline
	r.StoppedAt = stopAt
	r.StoppedSeen = now
	if r.StoppedSeen.Before(stopAt) {
		r.StoppedSeen = stopAt
	}
	r.ResumeAt = time.Time{}
}

// markLive records that the worker is currently running without a provider resume timestamp.
func (r *podRecord) markLive(now time.Time) {
	r.markLiveAt(now, time.Time{})
}

// markLiveAt records that the worker is currently running, closing any prior stopped/offline
// interval into Segments so resuming a stopped/offline contract preserves confirmed offline/storage
// time while conservatively budgeting any unobserved downtime after the last confirmed observation
// (StoppedSeen) at the compute rate unless a trustworthy providerResumedAt in [StoppedSeen, now] is supplied.
func (r *podRecord) markLiveAt(now, providerResumedAt time.Time) {
	if r.Stopped {
		stopStart := r.currentStopStart(now)
		if stopStart.After(now) {
			stopStart = now
		}
		// Backfill the initial pre-stop compute interval for legacy records persisted before
		// Segments existed (or newly adopted stopped records that later resume).
		if len(r.Segments) == 0 && !r.Start.IsZero() && stopStart.After(r.Start) {
			r.Segments = append(r.Segments, r.closedRunningSegment(r.Start, stopStart))
		}
		lastStopped := r.StoppedSeen
		if lastStopped.IsZero() || lastStopped.Before(stopStart) {
			lastStopped = stopStart
		}
		if lastStopped.After(now) {
			lastStopped = now
		}
		resumeAt := lastStopped
		if !providerResumedAt.IsZero() && !providerResumedAt.Before(lastStopped) && !providerResumedAt.After(now) {
			resumeAt = providerResumedAt
		}
		if !stopStart.IsZero() && resumeAt.After(stopStart) {
			seg := billingSegment{Start: stopStart, End: resumeAt, Stopped: true, Offline: r.Offline}
			if !r.Offline {
				seg.Rate = r.stoppedHourlyRate()
				seg.RateUnknown = r.DiskCostUnknown && !validRate(r.DiskCost)
			}
			r.Segments = append(r.Segments, seg)
		}
		r.Stopped = false
		r.Offline = false
		r.StoppedAt = time.Time{}
		r.StoppedSeen = time.Time{}
		r.ResumeAt = resumeAt
	}
	if now.After(r.Alive) || r.Alive.IsZero() {
		r.Alive = now
	}
}

func (r podRecord) dollarsBetween(from, to time.Time) float64 {
	return r.dollarsBetweenMode(from, to, !r.End.IsZero())
}

func (r podRecord) dollarsBetweenMode(from, to time.Time, retired bool) float64 {
	end := r.End
	if end.IsZero() {
		end = r.Alive
	}
	total := r.transferState().dollarsBetween(r.FixedCost, r.FixedCostEstimated, r.Start, from, to, retired)
	runRate := r.runningSpendRate()
	stopRate := r.stoppedSpendRate()
	tailStopRate := stopRate
	if r.Offline {
		tailStopRate = 0
	}
	effRunRate := runRate
	if !validRate(effRunRate) && stopRate > 0 {
		effRunRate = stopRate
	}
	if len(r.Segments) > 0 {
		for _, seg := range r.Segments {
			if seg.Offline || seg.ZeroBilled {
				continue
			}
			segEnd := seg.End
			if !end.IsZero() && segEnd.After(end) {
				segEnd = end
			}
			rate := seg.Rate
			if !validRate(rate) {
				if seg.Stopped {
					if seg.RateUnknown {
						if validRate(r.DiskCost) {
							rate = r.DiskCost
						} else if validRate(runRate) {
							rate = runRate
						} else {
							rate = unknownStoppedFallbackRate
						}
					}
				} else if validRate(effRunRate) {
					rate = effRunRate
				}
			}
			if validRate(rate) {
				if a, b := maxTime(seg.Start, from), minTime(segEnd, to); b.After(a) {
					total += b.Sub(a).Hours() * rate
				}
			}
		}
		if r.Stopped {
			tailStart := r.StoppedAt
			if tailStart.IsZero() {
				tailStart = r.Segments[len(r.Segments)-1].End
			}
			if tailStopRate > 0 && !tailStart.IsZero() && end.After(tailStart) {
				if a, b := maxTime(tailStart, from), minTime(end, to); b.After(a) {
					total += b.Sub(a).Hours() * tailStopRate
				}
			}
		} else {
			tailStart := r.currentRunStart()
			if validRate(effRunRate) && !tailStart.IsZero() && end.After(tailStart) {
				if a, b := maxTime(tailStart, from), minTime(end, to); b.After(a) {
					total += b.Sub(a).Hours() * effRunRate
				}
			}
		}
		return total
	}
	if r.Stopped {
		gpuEnd := r.StoppedAt
		if gpuEnd.IsZero() {
			gpuEnd = r.Alive
			if gpuEnd.IsZero() {
				gpuEnd = r.Start
			}
		}
		if !end.IsZero() && gpuEnd.After(end) {
			gpuEnd = end
		}
		if validRate(effRunRate) {
			if a, b := maxTime(r.Start, from), minTime(gpuEnd, to); b.After(a) {
				total += b.Sub(a).Hours() * effRunRate
			}
		}
		if tailStopRate > 0 && !gpuEnd.IsZero() && end.After(gpuEnd) {
			if a, b := maxTime(gpuEnd, from), minTime(end, to); b.After(a) {
				total += b.Sub(a).Hours() * tailStopRate
			}
		}
		return total
	}
	a, b := maxTime(r.Start, from), minTime(end, to)
	if !b.After(a) || !validRate(effRunRate) {
		return total
	}
	return total + b.Sub(a).Hours()*effRunRate
}

func maxTime(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}

func minTime(a, b time.Time) time.Time {
	if a.Before(b) {
		return a
	}
	return b
}

// pendingRent records a worker creation attempt persisted BEFORE calling m.Rent so that an
// ambiguous outcome (incomplete 2xx without contract ID, HTTP 5xx, timeout, or crash) reserves
// its slot, handle, and hourly rate durably until the contract is adopted from provider listings
// or explicitly resolved via `stet-cloud workers resolve`.
type pendingRent struct {
	ID                 string    `json:"id"`
	Market             string    `json:"market"`
	Handle             string    `json:"handle"`
	OfferID            string    `json:"offer_id,omitempty"`
	GPU                string    `json:"gpu"`
	Cloud              string    `json:"cloud,omitempty"`
	Cost               float64   `json:"cost"`
	DiskCost           float64   `json:"disk_cost,omitempty"`
	TransferCost       float64   `json:"transfer_cost,omitempty"`
	FixedCost          float64   `json:"fixed_cost,omitempty"`
	FixedCostEstimated bool      `json:"fixed_cost_estimated,omitempty"`
	Created            time.Time `json:"created"`
	Grades             int       `json:"grades,omitempty"`
	Host               string    `json:"host,omitempty"`
	CPU                string    `json:"cpu,omitempty"`
	Curators           bool      `json:"curators,omitempty"`
	For                string    `json:"for,omitempty"`
	Round              string    `json:"round,omitempty"`
	Report             time.Time `json:"report,omitzero"`
	Error              string    `json:"error,omitempty"`
	KnownIDs           []string  `json:"known_ids,omitempty"`
	CandidateIDs       []string  `json:"candidate_ids,omitempty"`
}

func addPendingCandidate(pr *pendingRent, cid string) bool {
	if pr == nil || cid == "" || slices.Contains(pr.CandidateIDs, cid) {
		return false
	}
	pr.CandidateIDs = append(pr.CandidateIDs, cid)
	sort.Strings(pr.CandidateIDs)
	return true
}

func (pr *pendingRent) dollarsBetween(from, to time.Time) float64 {
	if pr == nil || (!validRate(pr.Cost) && !validRate(pr.FixedCost)) {
		return 0
	}
	r := podRecord{Cost: pr.Cost, TransferCost: pr.TransferCost, FixedCost: pr.FixedCost, FixedCostEstimated: pr.FixedCostEstimated, Start: pr.Created, End: to}
	return r.dollarsBetween(from, to)
}

type ledger struct {
	Pods             map[string]*podRecord                   `json:"pods"`
	Pending          map[string]*pendingRent                 `json:"pending,omitempty"`
	PendingSpends    map[string]*podRecord                   `json:"pending_spends,omitempty"`    // terminal worker records awaiting spent.jsonl append (keyed by ledgerKey(market, id))
	RetiredTransfers map[string]*transferState               `json:"retired_transfers,omitempty"` // ledgerKey(market, id) -> late provider-reported transfer evidence & recent candidate contracts
	OrphanTemplates  map[string][]string                     `json:"orphan_templates,omitempty"`  // market -> prepared one-time template IDs whose DELETE failed and must be retried
	DatedCharges     map[string]map[string]dayTransferCharge `json:"dated_charges,omitempty"`     // ledgerKey(market, id) -> YYYY-MM-DD -> provider-dated bandwidth charges for owned contracts
	BillingSupported map[string]bool                         `json:"billing_supported,omitempty"` // markets whose dated billing endpoint previously answered 200
	ExaminerLabels   map[string]string                       `json:"examiner_labels,omitempty"`   // exact Vast.ai reserved examiner label -> contract ID persisted across listing omissions & restarts
	Examiners        map[string]*ExaminerInstance            `json:"examiners,omitempty"`         // owned Vast.ai examiner instances observed outside examiner.json, verified via Lookup before dropping
}

func addOrphanTemplate(l *ledger, market, tid string) bool {
	if l == nil || market == "" || tid == "" {
		return false
	}
	if l.OrphanTemplates == nil {
		l.OrphanTemplates = map[string][]string{}
	}
	if slices.Contains(l.OrphanTemplates[market], tid) {
		return false
	}
	l.OrphanTemplates[market] = append(l.OrphanTemplates[market], tid)
	sort.Strings(l.OrphanTemplates[market])
	return true
}

func removeOrphanTemplate(l *ledger, market, tid string) bool {
	if l == nil || market == "" || tid == "" || len(l.OrphanTemplates[market]) == 0 {
		return false
	}
	kept := l.OrphanTemplates[market][:0]
	removed := false
	for _, id := range l.OrphanTemplates[market] {
		if id == tid {
			removed = true
			continue
		}
		kept = append(kept, id)
	}
	if !removed {
		return false
	}
	if len(kept) == 0 {
		delete(l.OrphanTemplates, market)
	} else {
		l.OrphanTemplates[market] = kept
	}
	return true
}

func (f *Fleet) retryOrphanTemplates(ctx context.Context, l *ledger) bool {
	if l == nil || len(l.OrphanTemplates) == 0 || f.o.DryRun {
		return false
	}
	markets := make([]string, 0, len(l.OrphanTemplates))
	for mName := range l.OrphanTemplates {
		markets = append(markets, mName)
	}
	sort.Strings(markets)
	changed := false
	for _, mName := range markets {
		m := f.market(mName)
		if m == nil {
			continue
		}
		cleaner, ok := m.(interface {
			CleanupPreparedRent(context.Context, Launch) error
		})
		if !ok {
			continue
		}
		tids := append([]string(nil), l.OrphanTemplates[mName]...)
		for _, tid := range tids {
			if tid == "" {
				continue
			}
			cleanCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
			cerr := cleaner.CleanupPreparedRent(cleanCtx, Launch{TemplateID: tid})
			cancel()
			if cerr == nil {
				if removeOrphanTemplate(l, mName, tid) {
					f.pruneUnflushedOrphanTemplate(mName, tid)
					changed = true
				}
			}
		}
	}
	return changed
}

func clonePodRecord(r *podRecord) *podRecord {
	if r == nil {
		return nil
	}
	cp := *r
	cp.TransferCharges = cloneTransferCharges(r.TransferCharges)
	cp.DatedTransfer = cloneDatedTransfer(r.DatedTransfer)
	cp.Segments = cloneBillingSegments(r.Segments)
	return &cp
}

func podLatestBillingTime(r *podRecord) time.Time {
	if r == nil {
		return time.Time{}
	}
	best := r.Alive
	for _, t := range []time.Time{r.StoppedAt, r.StoppedSeen, r.ResumeAt, r.End} {
		if t.After(best) {
			best = t
		}
	}
	for _, seg := range r.Segments {
		if seg.End.After(best) {
			best = seg.End
		}
	}
	return best
}

// mergePodRecordMonotonic folds higher-water-mark rates, transfer charges, replica counts, and
// newer billing segments from src into dst so a failed fleet.json write followed by a reload or
// write of an older snapshot can never drop previously observed spend.
func mergePodRecordMonotonic(dst, src *podRecord, now time.Time) {
	if dst == nil || src == nil {
		return
	}
	srcLatest := podLatestBillingTime(src)
	dstLatest := podLatestBillingTime(dst)
	srcNewer := !srcLatest.IsZero() && (dstLatest.IsZero() || srcLatest.After(dstLatest) || (srcLatest.Equal(dstLatest) && len(src.Segments) > len(dst.Segments)))
	dstNewer := !dstLatest.IsZero() && (srcLatest.IsZero() || dstLatest.After(srcLatest) || (dstLatest.Equal(srcLatest) && len(dst.Segments) > len(src.Segments)))
	if !src.Start.IsZero() && (dst.Start.IsZero() || src.Start.Before(dst.Start)) {
		dst.Start = src.Start
	}
	if dst.Host == "" && src.Host != "" {
		dst.Host = src.Host
	}
	if dst.GPU == "" && src.GPU != "" {
		dst.GPU = src.GPU
	}
	if dst.PendingID == "" && src.PendingID != "" {
		dst.PendingID = src.PendingID
	}
	if src.Asked {
		dst.Asked = true
	}
	if dst.Refused == "" && src.Refused != "" {
		dst.Refused = src.Refused
	}
	srcReplicas := max(1, src.Replicas)
	dstReplicas := max(1, dst.Replicas)
	isSalad := dst.market() == "salad" || src.market() == "salad"
	switch {
	case isSalad && srcNewer:
		// Resizable Salad groups record closed prior-rate segments before changing replica count or
		// confirmed class pricing, so a strictly newer Salad snapshot owns the current replica count,
		// active prospective/billable rates, and partial-rate status.
		dst.Replicas = src.Replicas
		if validRate(src.Cost) {
			dst.Cost = src.Cost
			dst.PartialCost = src.PartialCost
		} else {
			if validRate(dst.Cost) && srcReplicas != dstReplicas {
				dst.Cost = dst.Cost * float64(srcReplicas) / float64(dstReplicas)
				dst.PartialCost = true
			}
			if src.PartialCost {
				dst.PartialCost = true
			}
		}
		dst.HasSpendRate = src.HasSpendRate
		if src.HasSpendRate {
			dst.SpendRate = max(0, src.SpendRate)
		} else {
			dst.SpendRate = 0
		}
	case isSalad && dstNewer:
		// dst already has a strictly newer Salad timeline (e.g. scaled down with closed prior-rate
		// segments or newly flagged PartialCost); do not overwrite its current replicas/rate/partial flag.
	default:
		replicasRaised := srcReplicas > dstReplicas
		if src.Replicas > dst.Replicas {
			dst.Replicas = src.Replicas
		}
		costRaised := false
		if validRate(src.Cost) {
			if !validRate(dst.Cost) || src.Cost > dst.Cost+1e-9 {
				dst.Cost = src.Cost
				costRaised = true
			}
			if !src.PartialCost && src.Cost >= dst.Cost-1e-9 && srcReplicas >= dstReplicas && (!dstNewer || costRaised || replicasRaised) {
				if !isSalad || !dst.PartialCost || srcNewer {
					dst.PartialCost = false
				}
			}
		}
		if src.PartialCost && (costRaised || replicasRaised || (!dstNewer && isSalad)) {
			dst.PartialCost = true
		}
	}
	if nonNegFinite(src.DiskCost) && src.DiskCost > dst.DiskCost+1e-9 {
		dst.DiskCost = src.DiskCost
		dst.DiskCostUnknown = false
	} else if !validRate(dst.DiskCost) && !dst.Offline && src.DiskCostUnknown && (dstLatest.IsZero() || !dstLatest.After(srcLatest)) {
		dst.DiskCostUnknown = true
	}
	if nonNegFinite(src.TransferCost) && src.TransferCost > dst.TransferCost+1e-9 {
		dst.TransferCost = src.TransferCost
	}
	if nonNegFinite(src.FixedCost) && src.FixedCost > dst.FixedCost+1e-9 {
		dst.FixedCost = src.FixedCost
		dst.FixedCostEstimated = src.FixedCostEstimated
	} else if src.FixedCostEstimated {
		dst.FixedCostEstimated = true
	}
	if src.Terminating {
		dst.Terminating = true
	}
	ts := dst.transferState()
	state := "running"
	if src.Stopped {
		state = "stopped"
	}
	if ts.mergeState(src.transferState(), dst.FixedCostEstimated, state, dst.Start, now) {
		dst.setTransferState(ts)
	}
	if srcNewer {
		dst.Alive = src.Alive
		dst.Stopped = src.Stopped
		dst.Offline = src.Offline
		dst.StoppedAt = src.StoppedAt
		dst.StoppedSeen = src.StoppedSeen
		dst.ResumeAt = src.ResumeAt
		dst.Segments = cloneBillingSegments(src.Segments)
		dst.DiskCostUnknown = !validRate(dst.DiskCost) && !dst.Offline && src.DiskCostUnknown
	}
}

// mergePendingSpendRecord folds terminal billing data into a pending-spend record while preserving
// the earliest confirmed terminal end time and its frozen terminal lifecycle (Alive, Stopped,
// Offline, Segments, and Salad Replicas/Cost) so stale/post-End Pods records never overwrite
// confirmed stop intervals or inflate spend.
func mergePendingSpendRecord(dst, src *podRecord, now time.Time) {
	if dst == nil || src == nil {
		return
	}
	// If src carries a strictly earlier confirmed End time (or dst has no End yet), adopt src's
	// frozen terminal lifecycle as the base while keeping monotonic billing metadata from dst.
	if !src.End.IsZero() && (dst.End.IsZero() || src.End.Before(dst.End)) {
		older := clonePodRecord(dst)
		*dst = *clonePodRecord(src)
		src = older
	}
	if !src.Start.IsZero() && (dst.Start.IsZero() || src.Start.Before(dst.Start)) {
		dst.Start = src.Start
	}
	if dst.Host == "" && src.Host != "" {
		dst.Host = src.Host
	}
	if dst.GPU == "" && src.GPU != "" {
		dst.GPU = src.GPU
	}
	if dst.PendingID == "" && src.PendingID != "" {
		dst.PendingID = src.PendingID
	}
	if src.Asked {
		dst.Asked = true
	}
	if dst.Refused == "" && src.Refused != "" {
		dst.Refused = src.Refused
	}
	if src.Gone {
		dst.Gone = true
	}
	if src.Terminating {
		dst.Terminating = true
	}
	if dst.Why == "" && src.Why != "" {
		dst.Why = src.Why
	}
	if dst.Cause == "" && src.Cause != "" {
		dst.Cause = src.Cause
	}
	if (!validRate(dst.Cost) || dst.PartialCost) && validRate(src.Cost) {
		if !validRate(dst.Cost) || src.Cost > dst.Cost+1e-9 {
			dst.Cost = src.Cost
		}
		if !src.PartialCost && src.Cost >= dst.Cost-1e-9 {
			dst.PartialCost = false
		}
	}
	if nonNegFinite(src.DiskCost) && src.DiskCost > dst.DiskCost+1e-9 {
		dst.DiskCost = src.DiskCost
		dst.DiskCostUnknown = false
	}
	if nonNegFinite(src.TransferCost) && src.TransferCost > dst.TransferCost+1e-9 {
		dst.TransferCost = src.TransferCost
	}
	if nonNegFinite(src.FixedCost) && src.FixedCost > dst.FixedCost+1e-9 {
		dst.FixedCost = src.FixedCost
		dst.FixedCostEstimated = src.FixedCostEstimated
	} else if src.FixedCostEstimated {
		dst.FixedCostEstimated = true
	}
	ts := dst.transferState()
	state := "running"
	if dst.Stopped {
		state = "stopped"
	}
	attrAt := now
	if !dst.End.IsZero() && attrAt.After(dst.End) {
		attrAt = dst.End
	}
	if ts.mergeState(src.transferState(), dst.FixedCostEstimated, state, dst.Start, attrAt) {
		dst.setTransferState(ts)
	}
}

func mergeUnflushedLedger(dst, src *ledger, spentSum *spentSummary, allowInsert bool, now time.Time) {
	if dst == nil || src == nil {
		return
	}
	if dst.Pods == nil {
		dst.Pods = map[string]*podRecord{}
	}
	for key, sp := range src.PendingSpends {
		if sp == nil {
			continue
		}
		if spentSum != nil && (spentSum.hasContract(sp.market(), sp.ID) || (sp.PendingID != "" && spentSum.byPendingID[sp.PendingID])) {
			delete(dst.Pods, key)
			if dst.PendingSpends != nil {
				delete(dst.PendingSpends, key)
			}
			if sp.PendingID != "" {
				delete(dst.Pending, sp.PendingID)
			}
			continue
		}
		if dst.PendingSpends == nil {
			dst.PendingSpends = map[string]*podRecord{}
		}
		if cur := dst.PendingSpends[key]; cur != nil {
			mergePendingSpendRecord(cur, sp, now)
			delete(dst.Pods, key)
			if sp.PendingID != "" {
				delete(dst.Pending, sp.PendingID)
			}
		} else if allowInsert {
			dst.PendingSpends[key] = clonePodRecord(sp)
			delete(dst.Pods, key)
			if sp.PendingID != "" {
				delete(dst.Pending, sp.PendingID)
			}
		}
	}
	for key, sp := range src.Pods {
		if sp == nil {
			continue
		}
		if spentSum != nil && (spentSum.hasContract(sp.market(), sp.ID) || (sp.PendingID != "" && spentSum.byPendingID[sp.PendingID])) {
			if sp.PendingID != "" {
				delete(dst.Pending, sp.PendingID)
			}
			continue
		}
		if ps := dst.PendingSpends[key]; ps != nil {
			mergePendingSpendRecord(ps, sp, now)
			if sp.PendingID != "" {
				delete(dst.Pending, sp.PendingID)
			}
			continue
		}
		if dp := dst.Pods[key]; dp != nil {
			mergePodRecordMonotonic(dp, sp, now)
			if sp.PendingID != "" {
				delete(dst.Pending, sp.PendingID)
			}
		} else if allowInsert {
			dst.Pods[key] = clonePodRecord(sp)
			if sp.PendingID != "" {
				delete(dst.Pending, sp.PendingID)
			}
		}
	}
	for id, pr := range src.Pending {
		if pr == nil || len(pr.CandidateIDs) == 0 {
			continue
		}
		if cur := dst.Pending[id]; cur != nil {
			for _, cid := range pr.CandidateIDs {
				addPendingCandidate(cur, cid)
			}
		}
	}
	for ck, rts := range src.RetiredTransfers {
		if rts == nil {
			continue
		}
		if dst.RetiredTransfers == nil {
			dst.RetiredTransfers = map[string]*transferState{}
		}
		if cur := dst.RetiredTransfers[ck]; cur != nil {
			cp := cur.clone()
			if !rts.Start.IsZero() && (cp.Start.IsZero() || rts.Start.Before(cp.Start)) {
				cp.Start = rts.Start
			}
			if !rts.End.IsZero() && (cp.End.IsZero() || rts.End.Before(cp.End)) {
				cp.End = rts.End
			}
			if !rts.RecordedAt.IsZero() && rts.RecordedAt.After(cp.RecordedAt) {
				cp.RecordedAt = rts.RecordedAt
			}
			attrAt := now
			if !cp.End.IsZero() && attrAt.After(cp.End) {
				attrAt = cp.End
			}
			cp.mergeState(*rts, false, "gone", cp.Start, attrAt)
			dst.RetiredTransfers[ck] = &cp
		} else {
			cp := rts.clone()
			dst.RetiredTransfers[ck] = &cp
		}
	}
	for mName, tids := range src.OrphanTemplates {
		for _, tid := range tids {
			addOrphanTemplate(dst, mName, tid)
		}
	}
	for market, ok := range src.BillingSupported {
		if !ok || market == "" {
			continue
		}
		if dst.BillingSupported == nil {
			dst.BillingSupported = map[string]bool{}
		}
		dst.BillingSupported[market] = true
	}
	for ck, days := range src.DatedCharges {
		if len(days) == 0 {
			continue
		}
		if dst.DatedCharges == nil {
			dst.DatedCharges = map[string]map[string]dayTransferCharge{}
		}
		if dst.DatedCharges[ck] == nil {
			dst.DatedCharges[ck] = map[string]dayTransferCharge{}
		}
		for dk, dv := range days {
			cur := dst.DatedCharges[ck][dk]
			if nonNegFinite(dv.Down) && dv.Down > cur.Down {
				cur.Down = dv.Down
			}
			if nonNegFinite(dv.Up) && dv.Up > cur.Up {
				cur.Up = dv.Up
			}
			dst.DatedCharges[ck][dk] = cur
		}
	}
	for lbl, id := range src.ExaminerLabels {
		if lbl == "" || id == "" {
			continue
		}
		if dst.ExaminerLabels == nil {
			dst.ExaminerLabels = map[string]string{}
		}
		if dst.ExaminerLabels[lbl] == "" {
			dst.ExaminerLabels[lbl] = id
		}
	}
	for id, ex := range src.Examiners {
		if id == "" || ex == nil {
			continue
		}
		if spentSum != nil && (spentSum.hasContract("vast", id) || spentSum.byExaminerID[id]) {
			continue
		}
		if dst.Examiners == nil {
			dst.Examiners = map[string]*ExaminerInstance{}
		}
		if cur := dst.Examiners[id]; cur != nil {
			merged := mergeExaminerInstance(*cur, *ex)
			dst.Examiners[id] = &merged
		} else if allowInsert {
			cp := cloneExaminerInstance(*ex)
			dst.Examiners[id] = &cp
		}
	}
}

func keepAbsentUnflushed(unflushed, written *ledger) *ledger {
	if unflushed == nil {
		return nil
	}
	var rem *ledger
	ensure := func() {
		if rem == nil {
			rem = &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}
		}
	}
	for key, sp := range unflushed.PendingSpends {
		if sp == nil || (written != nil && written.PendingSpends[key] != nil) {
			continue
		}
		ensure()
		if rem.PendingSpends == nil {
			rem.PendingSpends = map[string]*podRecord{}
		}
		rem.PendingSpends[key] = clonePodRecord(sp)
	}
	for key, sp := range unflushed.Pods {
		if sp == nil || (written != nil && (written.Pods[key] != nil || written.PendingSpends[key] != nil)) {
			continue
		}
		ensure()
		rem.Pods[key] = clonePodRecord(sp)
	}
	for ck, rts := range unflushed.RetiredTransfers {
		if rts == nil || (written != nil && written.RetiredTransfers[ck] != nil) {
			continue
		}
		ensure()
		if rem.RetiredTransfers == nil {
			rem.RetiredTransfers = map[string]*transferState{}
		}
		cp := rts.clone()
		rem.RetiredTransfers[ck] = &cp
	}
	for mName, tids := range unflushed.OrphanTemplates {
		for _, tid := range tids {
			if tid == "" || (written != nil && slices.Contains(written.OrphanTemplates[mName], tid)) {
				continue
			}
			ensure()
			addOrphanTemplate(rem, mName, tid)
		}
	}
	for id, ex := range unflushed.Examiners {
		if id == "" || ex == nil || (written != nil && written.Examiners[id] != nil) {
			continue
		}
		ensure()
		if rem.Examiners == nil {
			rem.Examiners = map[string]*ExaminerInstance{}
		}
		cp := cloneExaminerInstance(*ex)
		rem.Examiners[id] = &cp
	}
	return rem
}

func (f *Fleet) isLedgerDirty() bool {
	f.ledgerMu.Lock()
	defer f.ledgerMu.Unlock()
	return f.ledgerDirty
}

func (f *Fleet) markLedgerDirty() {
	f.ledgerMu.Lock()
	f.ledgerDirty = true
	f.ledgerMu.Unlock()
}

func (f *Fleet) pruneUnflushedPod(key, pendingID string) {
	f.ledgerMu.Lock()
	defer f.ledgerMu.Unlock()
	if f.unflushedLedger == nil {
		return
	}
	if key != "" {
		delete(f.unflushedLedger.Pods, key)
	}
	if pendingID != "" {
		delete(f.unflushedLedger.Pending, pendingID)
	}
}

func (f *Fleet) pruneUnflushedPendingSpend(key, pendingID string) {
	f.ledgerMu.Lock()
	defer f.ledgerMu.Unlock()
	if f.unflushedLedger == nil {
		return
	}
	if key != "" {
		delete(f.unflushedLedger.Pods, key)
		delete(f.unflushedLedger.PendingSpends, key)
	}
	if pendingID != "" {
		delete(f.unflushedLedger.Pending, pendingID)
	}
}

func (f *Fleet) pruneUnflushedExaminer(id string) {
	if id == "" {
		return
	}
	f.ledgerMu.Lock()
	defer f.ledgerMu.Unlock()
	if f.unflushedLedger == nil {
		return
	}
	delete(f.unflushedLedger.Examiners, id)
}

func (f *Fleet) pruneUnflushedOrphanTemplate(market, id string) {
	if market == "" || id == "" {
		return
	}
	f.ledgerMu.Lock()
	defer f.ledgerMu.Unlock()
	if f.unflushedLedger == nil {
		return
	}
	removeOrphanTemplate(f.unflushedLedger, market, id)
}

func (f *Fleet) retainFailedLedger(l *ledger) {
	if l == nil {
		return
	}
	spentSum, _ := f.readSpentSummary()
	now := f.now()
	f.ledgerMu.Lock()
	defer f.ledgerMu.Unlock()
	f.ledgerDirty = true
	if f.unflushedLedger == nil {
		f.unflushedLedger = &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}
	}
	mergeUnflushedLedger(f.unflushedLedger, l, spentSum, true, now)
	for id, pr := range l.Pending {
		if pr == nil || len(pr.CandidateIDs) == 0 {
			continue
		}
		if spentSum != nil && spentSum.byPendingID[id] {
			continue
		}
		if f.unflushedLedger.Pending == nil {
			f.unflushedLedger.Pending = map[string]*pendingRent{}
		}
		cur := f.unflushedLedger.Pending[id]
		if cur == nil {
			cur = &pendingRent{ID: id, Market: pr.Market}
			f.unflushedLedger.Pending[id] = cur
		}
		for _, cid := range pr.CandidateIDs {
			addPendingCandidate(cur, cid)
		}
	}
}

func (f *Fleet) readLedger() (*ledger, error) {
	l := &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}
	raw, err := os.ReadFile(filepath.Join(f.o.Home, "fleet.json"))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if err == nil {
		if err := json.Unmarshal(raw, l); err != nil {
			return nil, fmt.Errorf("fleet.json: %w", err)
		}
	}
	if l.Pods == nil {
		l.Pods = map[string]*podRecord{}
	}
	if l.Pending == nil {
		l.Pending = map[string]*pendingRent{}
	}
	f.ledgerMu.Lock()
	hasUnflushed := f.unflushedLedger != nil
	f.ledgerMu.Unlock()
	if hasUnflushed {
		spentSum, serr := f.readSpentSummary()
		allowInsert := serr == nil && spentSum != nil
		now := f.now()
		f.ledgerMu.Lock()
		if f.unflushedLedger != nil {
			mergeUnflushedLedger(l, f.unflushedLedger, spentSum, allowInsert, now)
			f.ledgerDirty = true
		}
		f.ledgerMu.Unlock()
	}
	return l, nil
}

func (f *Fleet) writeLedger(l *ledger) error {
	var unverified *ledger
	f.ledgerMu.Lock()
	hasUnflushed := f.unflushedLedger != nil
	f.ledgerMu.Unlock()
	if hasUnflushed {
		spentSum, serr := f.readSpentSummary()
		allowInsert := serr == nil && spentSum != nil
		now := f.now()
		f.ledgerMu.Lock()
		if f.unflushedLedger != nil {
			mergeUnflushedLedger(l, f.unflushedLedger, spentSum, allowInsert, now)
			if !allowInsert {
				unverified = keepAbsentUnflushed(f.unflushedLedger, l)
			}
		}
		f.ledgerMu.Unlock()
	}
	raw, err := json.MarshalIndent(l, "", " ")
	if err != nil {
		f.retainFailedLedger(l)
		return err
	}
	path := filepath.Join(f.o.Home, "fleet.json")
	if err := os.WriteFile(path+".tmp", raw, 0o600); err != nil {
		f.retainFailedLedger(l)
		return err
	}
	if err := os.Rename(path+".tmp", path); err != nil {
		f.retainFailedLedger(l)
		return err
	}
	f.ledgerMu.Lock()
	if unverified != nil {
		if f.unflushedLedger == nil {
			unverified = nil
		} else {
			for key := range unverified.Pods {
				if f.unflushedLedger.Pods[key] == nil {
					delete(unverified.Pods, key)
				}
			}
			for key := range unverified.PendingSpends {
				if f.unflushedLedger.PendingSpends[key] == nil {
					delete(unverified.PendingSpends, key)
				}
			}
			for id := range unverified.Examiners {
				if f.unflushedLedger.Examiners[id] == nil {
					delete(unverified.Examiners, id)
				}
			}
			for ck := range unverified.RetiredTransfers {
				if f.unflushedLedger.RetiredTransfers[ck] == nil {
					delete(unverified.RetiredTransfers, ck)
				}
			}
			for mName, tids := range unverified.OrphanTemplates {
				for _, tid := range append([]string(nil), tids...) {
					if !slices.Contains(f.unflushedLedger.OrphanTemplates[mName], tid) {
						removeOrphanTemplate(unverified, mName, tid)
					}
				}
			}
			if len(unverified.Pods) == 0 && len(unverified.PendingSpends) == 0 && len(unverified.Examiners) == 0 && len(unverified.RetiredTransfers) == 0 && len(unverified.OrphanTemplates) == 0 {
				unverified = nil
			}
		}
	}
	f.unflushedLedger = unverified
	f.ledgerDirty = unverified != nil
	f.ledgerMu.Unlock()
	return nil
}

func (f *Fleet) spentLog() string { return filepath.Join(f.o.Home, "spent.jsonl") }

// owner is the handle of the worker key a machine was rented with: the name the market keeps
// for it, or where it keeps none (Clore), the record's.
func owner(l *ledger, r *Rental) string {
	if r.Name != "" {
		return r.Name
	}
	if rec := l.Pods[ledgerKey(r.Market, r.ID)]; rec != nil {
		return rec.Handle
	}
	return ""
}

// matchPendingRentals returns pointers into rentals that match an unresolved pendingRent
// (same market, not already tracked in l.Pods or already retired in spentSum, not in pr.KnownIDs,
// and matching provider identity/handle), ordered live-first, then stopped, then gone/expired,
// and newest-first within each state.
// For Clore (which carries no worker handle on orders), an explicit server ID match (si ==
// pr.OfferID/pr.Host) is required so recovery on a shared account never adopts or cancels
// somebody else's order on a different server.
func matchPendingRentals(pr *pendingRent, l *ledger, spentSum *spentSummary, rentals []Rental) []*Rental {
	known := make(map[string]bool, len(pr.KnownIDs))
	for _, id := range pr.KnownIDs {
		known[id] = true
	}
	var matches []*Rental
	for i := range rentals {
		p := &rentals[i]
		if p.Market != pr.Market || p.ID == "" || known[p.ID] {
			continue
		}
		isTerminal := p.State == "gone" || p.State == "ended"
		if !p.live() && p.State != "stopped" && !isTerminal {
			continue
		}
		if l.Pods[ledgerKey(p.Market, p.ID)] != nil {
			continue
		}
		if spentSum != nil && spentSum.hasContract(p.Market, p.ID) {
			continue
		}
		if pr.Market == "clore" {
			wantServer := pr.OfferID
			if wantServer == "" {
				wantServer = pr.Host
			}
			if wantServer == "" || p.Host == "" || p.Host != wantServer {
				continue
			}
			if isTerminal && (p.Created.IsZero() || pr.Created.IsZero()) {
				continue
			}
			if !p.Created.IsZero() && !pr.Created.IsZero() && p.Created.Before(pr.Created.Add(-2*time.Minute)) {
				continue
			}
			matches = append(matches, p)
			continue
		}
		if p.Name == pr.Handle {
			if isTerminal {
				// Require a credible post-reservation creation timestamp before attributing an
				// already-gone non-Clore contract (e.g. a pre-existing DELETING pod).
				if p.Created.IsZero() || pr.Created.IsZero() || p.Created.Before(pr.Created.Add(-2*time.Minute)) {
					continue
				}
			}
			matches = append(matches, p)
		}
	}
	stateRank := func(r *Rental) int {
		if r.State == "running" || r.State == "starting" {
			return 3
		}
		if r.State == "unknown" {
			return 2
		}
		if r.State == "stopped" {
			return 1
		}
		return 0
	}
	sort.SliceStable(matches, func(i, j int) bool {
		ri, rj := stateRank(matches[i]), stateRank(matches[j])
		if ri != rj {
			return ri > rj
		}
		if !matches[i].Created.Equal(matches[j].Created) {
			return matches[i].Created.After(matches[j].Created)
		}
		return matches[i].ID > matches[j].ID
	})
	return matches
}

// resolvePendingMatches computes candidate matches for every pending reservation in pkeys plus
// the distinct worker handles claiming each candidate contract, so callers leave genuinely
// ambiguous matches (multiple contracts for one reservation, or multiple handles competing for
// the same contract) pending rather than guessing or canceling unrelated contracts.
func resolvePendingMatches(l *ledger, spentSum *spentSummary, rentalsByMarket map[string][]Rental, pkeys []string) (map[string][]*Rental, map[string]map[string]bool) {
	matchesByID := make(map[string][]*Rental, len(pkeys))
	claimants := map[string]map[string]bool{}
	for _, id := range pkeys {
		pr := l.Pending[id]
		if pr == nil {
			continue
		}
		rs, ok := rentalsByMarket[pr.Market]
		if !ok {
			continue
		}
		ms := matchPendingRentals(pr, l, spentSum, rs)
		matchesByID[id] = ms
		for _, p := range ms {
			key := ledgerKey(p.Market, p.ID)
			if claimants[key] == nil {
				claimants[key] = map[string]bool{}
			}
			claimants[key][pr.Handle] = true
		}
	}
	return matchesByID, claimants
}

func rentalIDList(rs []*Rental) string {
	ids := make([]string, 0, len(rs))
	for _, r := range rs {
		if r != nil && r.ID != "" {
			ids = append(ids, r.ID)
		}
	}
	return strings.Join(ids, ", ")
}

// applyOfferRateToRental merges a newly created Rental's provider rate with the Offer it was
// rented from, ensuring a base-only/partial, lower, or zero initial listing never erases known
// storage, transfer, or order-fee components.
func applyOfferRateToRental(o Offer, r *Rental) {
	if r == nil {
		return
	}
	origDisk := max(0, r.DiskCost)
	disk := origDisk
	if nonNegFinite(o.DiskCost) && o.DiskCost > disk {
		disk = o.DiskCost
	}
	r.DiskCost = disk
	if validRate(r.DiskCost) {
		r.DiskCostUnknown = false
	}
	origTransfer := max(0, r.TransferCost)
	transfer := origTransfer
	if nonNegFinite(o.TransferCost) && o.TransferCost > transfer {
		transfer = o.TransferCost
	}
	r.TransferCost = transfer
	if nonNegFinite(o.FixedCost) && o.FixedCost > r.FixedCost {
		r.FixedCost = o.FixedCost
		r.FixedCostEstimated = o.FixedCostEstimated
	} else if o.FixedCostEstimated && r.FixedCost > 0 {
		r.FixedCostEstimated = true
	}
	missingDisk := max(0, disk-origDisk)
	missingTransfer := max(0, transfer-origTransfer)
	switch {
	case validRate(r.Price) && !r.PartialRate:
		eff := r.Price + missingTransfer
		if validRate(r.BasePrice) && r.BasePrice+disk+transfer > eff {
			eff = r.BasePrice + disk + transfer
		}
		if validRate(o.Price) && o.Price > eff {
			eff = o.Price
		}
		r.Price = eff
	case validRate(r.Price) && r.PartialRate:
		reconstructed := r.Price + missingDisk + missingTransfer
		if validRate(o.Price) {
			r.Price = max(o.Price, reconstructed)
			r.PartialRate = false
		} else {
			r.Price = reconstructed
		}
	default:
		if validRate(o.Price) {
			r.Price = o.Price
			r.PartialRate = false
		} else {
			r.Price = 0
		}
	}
}

// reconcileRentalRate merges a provider-reported Rental rate with a persisted podRecord,
// preserving known storage/transfer/all-in cost components whenever the provider returns a
// partial (base-only), lower (e.g. stopped disk-only or compute-only), or zero rate.
func reconcileRentalRate(r *podRecord, p *Rental) {
	reconcileRentalRateAt(r, p, time.Time{})
}

// reconcileRentalRateAt merges provider-reported rate and transfer observations onto r and p,
// returning true whenever any persisted field on r changed (so callers persist updated counters
// and rates to fleet.json).
func reconcileRentalRateAt(r *podRecord, p *Rental, now time.Time) bool {
	if p == nil {
		return false
	}
	if r == nil {
		if !validRate(p.Price) {
			p.Price = 0
		}
		return false
	}
	changed := false
	origDisk := max(0, p.DiskCost)
	if nonNegFinite(p.DiskCost) && p.DiskCost > r.DiskCost+1e-9 {
		r.DiskCost = p.DiskCost
		changed = true
	}
	p.DiskCost = r.DiskCost
	prevDiskUnknown := r.DiskCostUnknown
	if validRate(r.DiskCost) {
		r.DiskCostUnknown = false
		p.DiskCostUnknown = false
	} else if p.State == "stopped" && !p.Offline {
		r.DiskCostUnknown = p.DiskCostUnknown
	} else if r.DiskCostUnknown && !p.Offline {
		p.DiskCostUnknown = true
	}
	if r.DiskCostUnknown != prevDiskUnknown {
		changed = true
	}
	missingDisk := max(0, r.DiskCost-origDisk)
	origTransfer := max(0, p.TransferCost)
	if nonNegFinite(p.TransferCost) && p.TransferCost > r.TransferCost+1e-9 {
		r.TransferCost = p.TransferCost
		changed = true
	}
	p.TransferCost = r.TransferCost
	if nonNegFinite(p.FixedCost) && p.FixedCost > r.FixedCost+1e-9 {
		r.FixedCost = p.FixedCost
		r.FixedCostEstimated = p.FixedCostEstimated
		changed = true
	}
	p.FixedCost = r.FixedCost
	if r.FixedCostEstimated {
		p.FixedCostEstimated = true
	}
	ts := r.transferState()
	if ts.mergeReading(rentalTransferReading(p), r.FixedCostEstimated, p.State, r.Start, now) {
		r.setTransferState(ts)
		changed = true
	}
	p.TransferDownUnpriced = r.TransferDownUnpriced
	p.TransferUpUnpriced = r.TransferUpUnpriced
	p.TransferTotalUnpriced = r.TransferTotalUnpriced
	if r.TransferObserved {
		p.TransferObserved = true
		p.ObservedTransferCost = r.ObservedTransferCost
		p.ObservedTransferDown = r.ObservedTransferDown
		p.TransferDownObserved = r.TransferDownObserved
		p.ObservedTransferUp = r.ObservedTransferUp
		p.TransferUpObserved = r.TransferUpObserved
		p.ObservedTransferTotal = r.ObservedTransferTotal
		p.TransferTotalObserved = r.TransferTotalObserved
	}
	missingTransfer := max(0, r.TransferCost-origTransfer)
	prevReplicas := r.Replicas
	oldEffReplicas := max(1, r.Replicas)
	newEffReplicas := max(1, p.Replicas)
	prevCost, prevPartial := r.Cost, r.PartialCost
	prevSpendRate, prevHasSpendRate := r.runningSpendRate(), r.HasSpendRate
	closeRunningSegment := func() {
		if !validRate(prevSpendRate) && !(prevHasSpendRate && prevSpendRate == 0) {
			return
		}
		seg := billingSegment{
			Rate:       prevSpendRate,
			Stopped:    false,
			ZeroBilled: prevHasSpendRate && prevSpendRate <= 0,
		}
		if r.Stopped {
			if len(r.Segments) == 0 && !r.Start.IsZero() {
				stopStart := r.currentStopStart(now)
				if stopStart.After(now) {
					stopStart = now
				}
				if stopStart.After(r.Start) {
					seg.Start, seg.End = r.Start, stopStart
					r.Segments = append(r.Segments, seg)
					changed = true
				}
			}
			return
		}
		rs := r.currentRunStart()
		if !rs.IsZero() && now.After(rs) {
			seg.Start, seg.End = rs, now
			r.Segments = append(r.Segments, seg)
			r.ResumeAt = now
			changed = true
		}
	}
	if p.live() {
		wantReplicas := 0
		if p.Replicas > 1 {
			wantReplicas = p.Replicas
		}
		r.Replicas = wantReplicas
	}
	if r.Replicas != prevReplicas {
		changed = true
	}
	switch {
	case validRate(p.Price) && !p.PartialRate:
		eff := p.Price + missingTransfer
		if validRate(p.BasePrice) && p.BasePrice+r.DiskCost+r.TransferCost > eff {
			eff = p.BasePrice + r.DiskCost + r.TransferCost
		}
		if p.Market == "salad" && p.live() {
			// Resizable Salad groups close the prior running interval at the old billable rate
			// when replica count or confirmed class pricing changes, then apply the new aggregate
			// rate going forward (including after scale-down).
			if (validRate(r.Cost) || (r.HasSpendRate && r.SpendRate == 0)) && (newEffReplicas != oldEffReplicas || (!r.PartialCost && math.Abs(eff-r.Cost) > 1e-9) || (r.PartialCost && eff < r.Cost-1e-9)) {
				closeRunningSegment()
			}
			r.Cost = eff
			r.PartialCost = false
			p.Price = eff
			p.PartialRate = false
		} else {
			if validRate(r.Cost) && r.Cost > eff {
				eff = r.Cost
			}
			r.Cost = eff
			if p.State != "stopped" {
				r.PartialCost = false
			}
			p.Price = eff
			p.PartialRate = r.PartialCost
		}
	case validRate(p.Price) && p.PartialRate:
		reconstructed := p.Price + missingDisk + missingTransfer
		// On Vast, a previously known full dph_total covers an omitted-dph_total fallback for the
		// same machine — UNLESS the current listing contained contradictory pricing representations
		// (p.RateConflict), which must stay PartialRate=true until a consistent poll arrives.
		// On Salad, PartialRate means an eligible GPU class has no known price, so a previously
		// known price for other classes must NOT clear PartialRate.
		if p.Market != "salad" && !p.RateConflict && !r.PartialCost && validRate(r.Cost) && newEffReplicas <= oldEffReplicas && reconstructed <= r.Cost+1e-9 {
			eff := max(r.Cost, reconstructed)
			r.Cost = eff
			p.Price = eff
			p.PartialRate = false
		} else {
			if p.Market == "salad" && p.live() && (validRate(r.Cost) || (r.HasSpendRate && r.SpendRate == 0)) && (newEffReplicas != oldEffReplicas || !r.PartialCost) {
				closeRunningSegment()
			}
			eff := reconstructed
			if validRate(r.Cost) {
				scaledPrev := r.Cost
				if p.live() && newEffReplicas > oldEffReplicas {
					scaledPrev = r.Cost * float64(newEffReplicas) / float64(oldEffReplicas)
				} else if p.Market == "salad" && p.live() && newEffReplicas < oldEffReplicas {
					scaledPrev = r.Cost * float64(newEffReplicas) / float64(oldEffReplicas)
				}
				if scaledPrev > eff {
					eff = scaledPrev
				}
			}
			r.Cost = eff
			r.PartialCost = true
			p.Price = eff
			p.PartialRate = true
		}
	default:
		if validRate(r.Cost) {
			if p.Market == "salad" && p.live() && (newEffReplicas != oldEffReplicas || (p.PartialRate && !r.PartialCost)) {
				closeRunningSegment()
			}
			if p.live() && (newEffReplicas > oldEffReplicas || (p.Market == "salad" && newEffReplicas < oldEffReplicas)) {
				r.Cost = r.Cost * float64(newEffReplicas) / float64(oldEffReplicas)
				r.PartialCost = true
			}
			if p.Market == "salad" && p.PartialRate {
				r.PartialCost = true
			}
			if p.RateConflict {
				r.PartialCost = true
			}
			p.Price = r.Cost
			p.PartialRate = r.PartialCost
		} else {
			p.Price = 0
		}
	}
	if p.Market == "salad" && p.live() {
		newHasSpendRate := false
		newSpendRate := 0.0
		if p.HasBillablePrice {
			newSpendRate = max(0, p.BillablePrice)
			if p.BillableReplicas > 0 && validRate(r.Cost) {
				scaled := r.Cost * float64(p.BillableReplicas) / float64(newEffReplicas)
				if scaled > newSpendRate {
					newSpendRate = scaled
				}
			}
			if p.BillableReplicas == 0 || validRate(newSpendRate) {
				newHasSpendRate = true
			}
		}
		effNewSpend := newSpendRate
		if !newHasSpendRate {
			effNewSpend = r.Cost
		}
		if newHasSpendRate != prevHasSpendRate || math.Abs(effNewSpend-prevSpendRate) > 1e-9 {
			fractionChanged := (prevHasSpendRate && prevSpendRate == 0 && effNewSpend > 1e-9) ||
				(newHasSpendRate && effNewSpend == 0 && prevSpendRate > 1e-9) ||
				(validRate(prevCost) && validRate(r.Cost) && math.Abs(prevSpendRate/prevCost-effNewSpend/r.Cost) > 1e-6)
			if fractionChanged || newEffReplicas != oldEffReplicas || !prevPartial || effNewSpend < prevSpendRate-1e-9 {
				closeRunningSegment()
			}
			r.HasSpendRate = newHasSpendRate
			r.SpendRate = newSpendRate
			changed = true
		}
	}
	if math.Abs(r.Cost-prevCost) > 1e-9 || r.PartialCost != prevPartial {
		changed = true
	}
	return changed
}

func rentalStatePriority(r *Rental) int {
	if r == nil {
		return -1
	}
	switch r.State {
	case "running", "starting":
		return 3
	case "unknown":
		return 2
	case "stopped":
		return 1
	default:
		return 0
	}
}

func betterRental(prev, cur *Rental) bool {
	if prev == nil {
		return true
	}
	if prev.Unconfirmed != cur.Unconfirmed {
		return prev.Unconfirmed
	}
	if pi, ci := rentalStatePriority(prev), rentalStatePriority(cur); pi != ci {
		return ci > pi
	}
	if !prev.live() {
		if prev.DiskCostUnknown != cur.DiskCostUnknown {
			return prev.DiskCostUnknown
		}
		if validRate(prev.DiskCost) != validRate(cur.DiskCost) {
			return validRate(cur.DiskCost)
		}
	}
	if prev.live() && cur.live() && prev.replicaCount() != cur.replicaCount() {
		return cur.replicaCount() > prev.replicaCount()
	}
	prevFull := validRate(prev.Price) && !prev.PartialRate
	curFull := validRate(cur.Price) && !cur.PartialRate
	if !prevFull && curFull {
		return true
	}
	return !validRate(prev.Price) && validRate(cur.Price)
}

// note brings the record up to date with the machines the markets list now:
//   - unresolved pending worker creates are adopted automatically when the provider lists one
//     unambiguous matching contract, and otherwise remain reserved in l.Pending;
//   - live rentals retain their last known positive hourly rate if a listing omits or zeroes Price;
//   - stopped rentals (whether listed directly or returned by Lookup) stay in fleet.json with
//     Stopped=true until m.End(ctx, id) confirms deletion or Lookup confirms absence (404);
//   - recorded machines omitted from an answered listing are verified via rentalLookup before
//     retiring, preserving their slot, state, and positive rate while status is uncertain.
func (f *Fleet) note(ctx context.Context, l *ledger, rentals []Rental, answered map[string]bool) ([]Rental, error) {
	return f.noteWithOptions(ctx, l, rentals, answered, true, true)
}

func (f *Fleet) noteWith(ctx context.Context, l *ledger, rentals []Rental, answered map[string]bool, syncBilling bool) ([]Rental, error) {
	return f.noteWithOptions(ctx, l, rentals, answered, syncBilling, true)
}

// spendJournalWriteError wraps a spent.jsonl append/flush failure whose terminal record has
// already been safely staged into l.PendingSpends in memory (and persisted whenever fleet.json
// is writable). Paid creates still fail closed on this error, while bookkeeping (examiner
// listing, dated billing sync, fleet.json persistence) and emergency worker teardown (`down`,
// `tick` idle/stopped cleanup) continue so live GPUs are never stranded burning money.
type spendJournalWriteError struct{ err error }

func (e *spendJournalWriteError) Error() string { return e.err.Error() }
func (e *spendJournalWriteError) Unwrap() error { return e.err }

func isSpendJournalWriteOnly(err error) bool {
	if err == nil {
		return false
	}
	if _, ok := err.(*spendJournalWriteError); ok {
		return true
	}
	if u, ok := err.(interface{ Unwrap() []error }); ok {
		errs := u.Unwrap()
		if len(errs) == 0 {
			return false
		}
		for _, sub := range errs {
			if !isSpendJournalWriteOnly(sub) {
				return false
			}
		}
		return true
	}
	if u, ok := err.(interface{ Unwrap() error }); ok {
		return isSpendJournalWriteOnly(u.Unwrap())
	}
	return false
}

func (f *Fleet) noteWithOptions(ctx context.Context, l *ledger, rentals []Rental, answered map[string]bool, syncBilling, syncExaminers bool) ([]Rental, error) {
	now := f.now()
	var workersChanged bool
	var journalErr error
	var err error
	if rentals, workersChanged, err = f.reconcileWorkerRentals(ctx, l, rentals, answered, now); err != nil {
		if !isSpendJournalWriteOnly(err) {
			if (workersChanged || f.isLedgerDirty()) && !f.o.DryRun {
				f.markLedgerDirty()
				_ = f.writeLedger(l)
			}
			return rentals, err
		}
		journalErr = err
	}
	for mName, ok := range answered {
		if ok && mName != "" {
			if f.rentalsSyncedAt == nil {
				f.rentalsSyncedAt = map[string]time.Time{}
			}
			ts := now
			if f.rentalsFetchedAt != nil && !f.rentalsFetchedAt[mName].IsZero() {
				ts = f.rentalsFetchedAt[mName]
			}
			f.rentalsSyncedAt[mName] = ts
		}
	}
	if syncExaminers {
		if _, err := f.recordListedExaminers(ctx, l, rentals, answered, now); err != nil {
			if (workersChanged || f.isLedgerDirty()) && !f.o.DryRun {
				f.markLedgerDirty()
				_ = f.writeLedger(l)
			}
			return rentals, errors.Join(journalErr, err)
		}
		if answered["vast"] && f.rentalsFetchedAt != nil && !f.rentalsFetchedAt["vast"].IsZero() {
			f.vastRentalsSyncedAt = f.rentalsFetchedAt["vast"]
		}
	}
	if syncBilling {
		f.syncDatedCharges(ctx, l, answered, f.now())
	} else if syncExaminers {
		f.syncDatedCharges(ctx, l, nil, f.now())
	}
	f.retryOrphanTemplates(ctx, l)
	if werr := f.writeLedger(l); werr != nil {
		return rentals, errors.Join(journalErr, werr)
	}
	return rentals, journalErr
}

// preserveOtherPendingCandidateTransfers retains every non-adopted candidate contract ID from an
// ambiguous pending reservation in l.RetiredTransfers through the billing reconciliation window
// (even when its first invoice has not yet arrived), so clearing or resolving the reservation never
// hides delayed /api/v0/charges invoices or drops billing-freshness requirements during outages.
func (f *Fleet) preserveOtherPendingCandidateTransfers(l *ledger, pr *pendingRent, adoptedID string, now time.Time) bool {
	if l == nil || pr == nil || len(pr.CandidateIDs) == 0 {
		return false
	}
	mut := false
	for _, cid := range pr.CandidateIDs {
		if cid == "" || cid == adoptedID {
			continue
		}
		ck := ledgerKey(pr.Market, cid)
		days := f.mergedDatedFor(l, pr.Market, cid)
		var ts transferState
		if cur := l.RetiredTransfers[ck]; cur != nil {
			ts = cur.clone()
		}
		if ts.Start.IsZero() || (!pr.Created.IsZero() && pr.Created.Before(ts.Start)) {
			ts.Start = pr.Created
		}
		if ts.End.IsZero() {
			ts.End = now
		}
		if now.After(ts.RecordedAt) {
			ts.RecordedAt = now
		}
		if len(days) > 0 {
			ts.mergeDatedCharges(days, ts.Start, now)
		}
		if l.RetiredTransfers == nil {
			l.RetiredTransfers = map[string]*transferState{}
		}
		l.RetiredTransfers[ck] = &ts
		mut = true
	}
	return mut
}

func saladInitialHasSpendRate(p *Rental) bool {
	return p != nil && p.Market == "salad" && p.HasBillablePrice && (p.BillableReplicas == 0 || validRate(p.BillablePrice))
}

// terminalMayBelongToPending reports whether a newly discovered already-destroyed/ended contract
// could be the unresolved create represented by any remaining l.Pending reservation. Contracts
// recorded in pr.KnownIDs or created before pr.Created - 2m definitely predate pr and MUST still
// be retired so their provider invoices are attributed instead of hidden by a shared handle.
func terminalMayBelongToPending(p *Rental, h string, unresolvedPending []*pendingRent, pendingClaimKeys map[string]bool) bool {
	if p == nil {
		return false
	}
	if pendingClaimKeys[ledgerKey(p.Market, p.ID)] {
		return true
	}
	for _, pr := range unresolvedPending {
		if pr == nil || pr.Market != p.Market {
			continue
		}
		if slices.Contains(pr.KnownIDs, p.ID) {
			continue
		}
		if pr.Market == "clore" {
			wantServer := pr.OfferID
			if wantServer == "" {
				wantServer = pr.Host
			}
			if wantServer == "" || p.Host == "" || p.Host != wantServer {
				continue
			}
		} else if pr.Handle != h {
			continue
		}
		if p.Created.IsZero() || pr.Created.IsZero() || !p.Created.Before(pr.Created.Add(-2*time.Minute)) {
			return true
		}
	}
	return false
}

// reconcileWorkerRentals reconciles answered market listings against l.Pending and l.Pods:
//   - replays any staged terminal records in l.PendingSpends to spent.jsonl;
//   - adopts unique unambiguous pending worker matches into l.Pods (or retires already-gone/ended
//     matches directly to spent.jsonl) while leaving genuinely ambiguous matches pending;
//   - records newly visible owned workers and updates rates, transfer counters, and running/stopped/
//     offline billing segments on tracked workers, reporting whether l was mutated;
//   - verifies tracked workers omitted from an answered listing via non-blocking LookupOnce/Lookup
//     before retiring, returning resumed/stopped/unconfirmed rentals appended to the result slice.
func (f *Fleet) reconcileWorkerRentals(ctx context.Context, l *ledger, rentals []Rental, answered map[string]bool, now time.Time) ([]Rental, bool, error) {
	if l.Pods == nil {
		l.Pods = map[string]*podRecord{}
	}
	if l.Pending == nil {
		l.Pending = map[string]*pendingRent{}
	}
	changed := false
	var firstErr error
	if flushed, ferr := f.flushPendingSpends(l); flushed || ferr != nil {
		if flushed {
			changed = true
		}
		if ferr != nil {
			firstErr = ferr
		}
	}
	spentSum, err := f.readSpentSummaryWithPending(l)
	if err != nil {
		return rentals, changed, err
	}
	// 1. Adopt any unresolved pending worker creates that now have a single unambiguous match
	//    in an answered listing; leave genuinely ambiguous matches pending. Drop any pending
	//    create already retired to spent.jsonl before a prior failed ledger write.
	pendingClaimKeys := map[string]bool{}
	var unresolvedPending []*pendingRent
	if len(l.Pending) > 0 {
		for id := range l.Pending {
			if spentSum.byPendingID[id] {
				f.preserveOtherPendingCandidateTransfers(l, l.Pending[id], "", now)
				delete(l.Pending, id)
				changed = true
			}
		}
		pkeys := make([]string, 0, len(l.Pending))
		for id := range l.Pending {
			pkeys = append(pkeys, id)
		}
		sort.Strings(pkeys)
		rentalsByMarket := map[string][]Rental{}
		for mName, ok := range answered {
			if ok {
				rentalsByMarket[mName] = rentals
			}
		}
		matchesByID, claimants := resolvePendingMatches(l, spentSum, rentalsByMarket, pkeys)
		adopted := map[string]bool{}
		for _, id := range pkeys {
			pr := l.Pending[id]
			if pr == nil || !answered[pr.Market] {
				continue
			}
			matches := matchesByID[id]
			if len(matches) == 0 {
				continue
			}
			if len(matches) > 1 {
				f.say("pending worker %s on %s matches %d untracked contracts (%s); leaving pending (verify on %s before resolving)",
					pr.Handle, marketTitle(pr.Market), len(matches), rentalIDList(matches), marketTitle(pr.Market))
				continue
			}
			p := matches[0]
			key := ledgerKey(p.Market, p.ID)
			if len(claimants[key]) > 1 {
				f.say("pending worker %s on %s shares candidate contract %s with another pending handle; leaving pending",
					pr.Handle, marketTitle(pr.Market), p.ID)
				continue
			}
			if adopted[key] {
				f.say("pending worker reservation %s (%s on %s) matches already-adopted contract %s; keeping reservation pending until verified",
					id, pr.Handle, marketTitle(pr.Market), p.ID)
				continue
			}
			adopted[key] = true
			if p.Name == "" {
				p.Name = pr.Handle
			}
			gpu := p.Card
			if gpu == "" {
				gpu = pr.GPU
			}
			host := p.Host
			if host == "" {
				host = pr.Host
			}
			start := p.Created
			if !pr.Created.IsZero() && (start.IsZero() || start.After(pr.Created)) {
				start = pr.Created
			}
			if start.IsZero() || start.After(now) {
				start = now
			}
			if p.State == "gone" || p.State == "ended" {
				// Uniquely attributable terminal/expired provider contract (e.g. a Clore order or
				// Vast instance that already terminated before first reconciliation): retire it
				// once through the supported or conservatively observed end time instead of leaving
				// the pending reservation accruing indefinitely or ignoring its dated invoices.
				statusWord := strings.ToLower(p.Status)
				if statusWord == "" {
					statusWord = p.State
				}
				endAt := resolveStopTime(start, now, p.EndedAt)
				rec := &podRecord{
					ID: p.ID, Market: p.Market, Handle: pr.Handle, GPU: gpu, Cloud: pr.Cloud, PendingID: pr.ID,
					Cost: pr.Cost, SpendRate: p.BillablePrice, HasSpendRate: saladInitialHasSpendRate(p),
					DiskCost: pr.DiskCost, TransferCost: pr.TransferCost,
					FixedCost: pr.FixedCost, FixedCostEstimated: pr.FixedCostEstimated,
					PartialCost: !validRate(pr.Cost), Start: start, Alive: endAt, Tracked: true, Gone: true,
					Why:    "its market already has it " + statusWord,
					Grades: pr.Grades, Host: host, CPU: pr.CPU, Curators: pr.Curators,
					For: pr.For, Round: pr.Round, Report: pr.Report,
				}
				reconcileRentalRateAt(rec, p, endAt)
				l.Pods[key] = rec
				if rerr := f.retire(l, key, endAt); rerr != nil {
					if ps := l.PendingSpends[key]; ps != nil {
						spentSum.addRecord(*ps)
					}
					f.preserveOtherPendingCandidateTransfers(l, pr, p.ID, now)
					changed = true
					if firstErr == nil {
						firstErr = rerr
					}
					continue
				}
				spentSum.addRecord(*rec)
				f.preserveOtherPendingCandidateTransfers(l, pr, p.ID, now)
				delete(l.Pending, id)
				changed = true
				f.event(p, pr.Handle, "gone", rec.Why)
				f.say("retired already-%s pending worker %s on %s (machine %s)", statusWord, pr.Handle, marketTitle(p.Market), p.ID)
				continue
			}
			alive := now
			var stoppedAt, stoppedSeen time.Time
			if p.State == "stopped" {
				// Use a trustworthy provider stop timestamp when available; otherwise preserve
				// the conservative compute-rate accrual reserved while pending up through this
				// first confirmed stop, then accrue storage from now forward.
				stoppedAt = resolveStopTime(start, now, p.StoppedAt)
				stoppedSeen = now
			} else if !p.live() {
				alive = start
			}
			rec := &podRecord{
				ID: p.ID, Market: p.Market, Handle: pr.Handle, GPU: gpu, Cloud: pr.Cloud, PendingID: pr.ID,
				Cost: pr.Cost, SpendRate: p.BillablePrice, HasSpendRate: saladInitialHasSpendRate(p),
				DiskCost: pr.DiskCost, TransferCost: pr.TransferCost,
				FixedCost: pr.FixedCost, FixedCostEstimated: pr.FixedCostEstimated,
				PartialCost: !validRate(pr.Cost),
				Start:       start, Alive: alive, StoppedAt: stoppedAt, StoppedSeen: stoppedSeen, Tracked: true, Stopped: p.State == "stopped", Offline: p.State == "stopped" && p.Offline,
				Grades: pr.Grades, Host: host, CPU: pr.CPU, Curators: pr.Curators,
				For: pr.For, Round: pr.Round, Report: pr.Report,
			}
			reconcileRentalRateAt(rec, p, now)
			l.Pods[key] = rec
			f.preserveOtherPendingCandidateTransfers(l, pr, p.ID, now)
			delete(l.Pending, id)
			changed = true
			f.event(p, pr.Handle, "rented", "adopted after uncertain create")
			f.say("adopted pending worker %s on %s (machine %s)", pr.Handle, marketTitle(p.Market), p.ID)
		}
		for id, pr := range l.Pending {
			if pr == nil {
				continue
			}
			unresolvedPending = append(unresolvedPending, pr)
			for _, cand := range matchesByID[id] {
				if cand != nil {
					ck := ledgerKey(cand.Market, cand.ID)
					pendingClaimKeys[ck] = true
					if addPendingCandidate(pr, cand.ID) {
						changed = true
					}
					if cand.State == "gone" || cand.State == "ended" {
						tr := rentalTransferReading(cand)
						if tr.Observed || tr.DownUnpriced || tr.UpUnpriced || tr.TotalUnpriced {
							var ts transferState
							if cur := l.RetiredTransfers[ck]; cur != nil {
								ts = cur.clone()
							}
							start := cand.Created
							if start.IsZero() {
								start = pr.Created
							}
							attrAt := resolveStopTime(start, now, cand.EndedAt)
							if !ts.End.IsZero() && attrAt.After(ts.End) {
								attrAt = ts.End
							}
							merged := ts.mergeReading(tr, pr.FixedCostEstimated, cand.State, start, attrAt)
							metaChanged := false
							if ts.Start.IsZero() || (!start.IsZero() && start.Before(ts.Start)) {
								ts.Start = start
								metaChanged = true
							}
							if ts.End.IsZero() || attrAt.Before(ts.End) {
								ts.End = attrAt
								metaChanged = true
							}
							if merged || metaChanged {
								if now.After(ts.RecordedAt) {
									ts.RecordedAt = now
								}
								if l.RetiredTransfers == nil {
									l.RetiredTransfers = map[string]*transferState{}
								}
								l.RetiredTransfers[ck] = &ts
								changed = true
							}
						}
					}
				}
			}
		}
	}

	listed := map[string]*Rental{}
	for i := range rentals {
		key := ledgerKey(rentals[i].Market, rentals[i].ID)
		if betterRental(listed[key], &rentals[i]) {
			listed[key] = &rentals[i]
		}
	}
	knownHandles := map[string]bool{}
	for _, k := range f.keys {
		knownHandles[k.Handle] = true
	}
	markLiveDirty := func(r *podRecord, resumedAt time.Time) {
		wasStopped := r.Stopped
		prevAlive := r.Alive
		prevSegs := len(r.Segments)
		r.markLiveAt(now, resumedAt)
		if wasStopped || !r.Alive.Equal(prevAlive) || len(r.Segments) != prevSegs {
			changed = true
		}
	}
	markStoppedDirty := func(r *podRecord, stopAt time.Time, offline bool) {
		wasStopped, wasOffline := r.Stopped, r.Offline
		prevStoppedAt, prevStoppedSeen := r.StoppedAt, r.StoppedSeen
		prevSegs := len(r.Segments)
		r.markStoppedStateAt(now, stopAt, offline)
		if wasStopped != r.Stopped || wasOffline != r.Offline ||
			!prevStoppedAt.Equal(r.StoppedAt) || !prevStoppedSeen.Equal(r.StoppedSeen) ||
			len(r.Segments) != prevSegs {
			changed = true
		}
	}
	for i := range rentals {
		p := &rentals[i]
		h := owner(l, p)
		alreadyRetired := spentSum.hasContract(p.Market, p.ID)
		if !knownHandles[h] && !alreadyRetired {
			continue
		}
		if p.State == "gone" || p.State == "ended" {
			// Managed worker first discovered already destroyed/ended (e.g. restored home or rented
			// by another controller sharing the same worker keys): retire it once into spent.jsonl
			// so provider-dated invoices (and any reported transfer/compute) are attributed to this
			// fleet exactly once without occupying a live slot. Never retire if a live/stopped/unknown
			// duplicate exists in rentals or if an unresolved pending reservation claims this contract/handle.
			if p.ID == "" || p.ID == "dry-run" {
				continue
			}
			key := ledgerKey(p.Market, p.ID)
			if best := listed[key]; best != nil {
				if best.State != "gone" && best.State != "ended" {
					continue
				}
				p = best
			}
			if !alreadyRetired && terminalMayBelongToPending(p, h, unresolvedPending, pendingClaimKeys) {
				// Keep the pending reservation unresolved, while recording this managed candidate ID
				// (and any direct provider transfer evidence) so dated billing and daily spend account
				// for it rather than hiding invoices behind an ambiguous pending reservation.
				for _, pr := range unresolvedPending {
					if terminalMayBelongToPending(p, h, []*pendingRent{pr}, nil) {
						if addPendingCandidate(pr, p.ID) {
							changed = true
						}
					}
				}
				tr := rentalTransferReading(p)
				if tr.Observed || tr.DownUnpriced || tr.UpUnpriced || tr.TotalUnpriced {
					var ts transferState
					if cur := l.RetiredTransfers[key]; cur != nil {
						ts = cur.clone()
					}
					start := p.Created
					if start.IsZero() {
						start = now
					}
					attrAt := resolveStopTime(start, now, p.EndedAt)
					if !ts.End.IsZero() && attrAt.After(ts.End) {
						attrAt = ts.End
					}
					merged := ts.mergeReading(tr, p.FixedCostEstimated, p.State, start, attrAt)
					metaChanged := false
					if ts.Start.IsZero() || (!start.IsZero() && start.Before(ts.Start)) {
						ts.Start = start
						metaChanged = true
					}
					if ts.End.IsZero() || attrAt.Before(ts.End) {
						ts.End = attrAt
						metaChanged = true
					}
					if merged || metaChanged {
						if now.After(ts.RecordedAt) {
							ts.RecordedAt = now
						}
						if l.RetiredTransfers == nil {
							l.RetiredTransfers = map[string]*transferState{}
						}
						l.RetiredTransfers[key] = &ts
						changed = true
					}
				}
				continue
			}
			if l.Pods[key] != nil {
				continue
			}
			if alreadyRetired {
				// Contract is already retired (in spent.jsonl or staged in l.PendingSpends): preserve
				// its original End time and single terminal row while folding any newly reported
				// transfer evidence (e.g. a delayed transfer_cost increase on Vast) into spend.
				// Bound undated transfer evidence to the confirmed service interval [Start, End] so
				// a delayed counter arriving after UTC midnight does not bill the next day.
				tr := rentalTransferReading(p)
				hasTransferEvidence := tr.Observed || tr.DownUnpriced || tr.UpUnpriced || tr.TotalUnpriced
				if ps := l.PendingSpends[key]; ps != nil {
					psChanged := false
					if nonNegFinite(p.FixedCost) && p.FixedCost > ps.FixedCost+1e-9 {
						ps.FixedCost = p.FixedCost
						ps.FixedCostEstimated = p.FixedCostEstimated
						psChanged = true
					}
					if hasTransferEvidence {
						attrAt := now
						if !ps.End.IsZero() && attrAt.After(ps.End) {
							attrAt = ps.End
						}
						ts := ps.transferState().clone()
						if ts.mergeReading(tr, ps.FixedCostEstimated, p.State, ps.Start, attrAt) {
							ps.setTransferState(ts)
							psChanged = true
						}
					}
					if psChanged {
						spentSum.byContract[key] = *ps
						changed = true
					}
				}
				if hasTransferEvidence {
					if rec, ok := spentSum.byContract[key]; ok {
						attrAt := now
						if !rec.End.IsZero() && attrAt.After(rec.End) {
							attrAt = rec.End
						}
						var ts transferState
						if cur := l.RetiredTransfers[key]; cur != nil {
							ts = cur.clone()
						} else {
							ts = rec.transferState().clone()
						}
						if ts.Start.IsZero() {
							ts.Start = rec.Start
						}
						if ts.End.IsZero() {
							ts.End = rec.End
						}
						if now.After(ts.RecordedAt) {
							ts.RecordedAt = now
						}
						if ts.mergeReading(tr, rec.FixedCostEstimated, p.State, rec.Start, attrAt) {
							if l.RetiredTransfers == nil {
								l.RetiredTransfers = map[string]*transferState{}
							}
							l.RetiredTransfers[key] = &ts
							changed = true
						}
					}
				}
				continue
			}
			cost := 0.0
			if validRate(p.Price) {
				cost = p.Price
			}
			start := p.Created
			if start.IsZero() || start.After(now) {
				start = now
			}
			statusWord := strings.ToLower(p.Status)
			if statusWord == "" {
				statusWord = p.State
			}
			endAt := resolveStopTime(start, now, p.EndedAt)
			rec := &podRecord{
				ID: p.ID, Market: p.Market, Handle: h, Host: p.Host, GPU: p.Card,
				Cost: cost, SpendRate: p.BillablePrice, HasSpendRate: saladInitialHasSpendRate(p),
				DiskCost: max(0, p.DiskCost), DiskCostUnknown: p.DiskCostUnknown,
				FixedCost: max(0, p.FixedCost), FixedCostEstimated: p.FixedCostEstimated,
				PartialCost: p.PartialRate || !validRate(cost),
				Start:       start, Alive: endAt, Tracked: true, Gone: true,
				Why: "its market already has it " + statusWord,
			}
			reconcileRentalRateAt(rec, p, endAt)
			l.Pods[key] = rec
			if rerr := f.retire(l, key, endAt); rerr != nil {
				if ps := l.PendingSpends[key]; ps != nil {
					spentSum.addRecord(*ps)
				}
				changed = true
				if firstErr == nil {
					firstErr = rerr
				}
				continue
			}
			spentSum.addRecord(*rec)
			changed = true
			f.event(p, h, "gone", rec.Why)
			continue
		}
		if !knownHandles[h] || (!p.live() && p.State != "stopped") {
			continue
		}
		key := ledgerKey(p.Market, p.ID)
		r := l.Pods[key]
		if r == nil { // rented by another copy of this tool, or by hand
			if spentSum.hasContract(p.Market, p.ID) {
				continue
			}
			cost := 0.0
			if validRate(p.Price) {
				cost = p.Price
			}
			start := p.Created
			if start.IsZero() {
				start = now
			}
			alive := now
			var stoppedAt, stoppedSeen time.Time
			if p.State == "stopped" {
				stoppedAt = resolveStopTime(start, now, p.StoppedAt)
				stoppedSeen = now
			}
			replicas := 0
			if p.live() && p.Replicas > 1 {
				replicas = p.Replicas
			}
			r = &podRecord{ID: p.ID, Market: p.Market, Handle: h, Host: p.Host, GPU: p.Card, Replicas: replicas,
				Cost: cost, SpendRate: p.BillablePrice, HasSpendRate: saladInitialHasSpendRate(p),
				DiskCost: max(0, p.DiskCost), DiskCostUnknown: p.DiskCostUnknown,
				FixedCost: max(0, p.FixedCost), FixedCostEstimated: p.FixedCostEstimated,
				PartialCost: p.PartialRate || p.State == "stopped",
				Start:       start, Alive: alive, StoppedAt: stoppedAt, StoppedSeen: stoppedSeen, Tracked: true, Stopped: p.State == "stopped", Offline: p.State == "stopped" && p.Offline}
			l.Pods[key] = r
			changed = true
		}
		if r.Host == "" && p.Host != "" {
			r.Host = p.Host
			changed = true
		}
		if r.Terminating {
			p.Terminating = true
		}
		if reconcileRentalRateAt(r, p, now) {
			changed = true
		}
		if p.live() {
			markLiveDirty(r, p.ResumedAt)
		}
	}
	retireGone := func(key string, r *podRecord, p *Rental) error {
		if p == nil {
			// If an instance vanished from provider listings without a terminal billing payload,
			// do not let an earlier zero-transfer snapshot erase the pre-launch estimate.
			ts := r.transferState()
			ts.clearUnconfirmedZero(r.FixedCostEstimated)
			r.setTransferState(ts)
		}
		r.Gone = true
		gone := Rental{Market: r.market(), ID: r.ID, Card: r.GPU}
		why := "its market no longer lists it"
		var providerEndAt time.Time
		if p != nil {
			gone = *p
			providerEndAt = p.EndedAt
			why = "its market has it " + strings.ToLower(p.Status)
			if p.Detail != "" && p.Detail != strings.ToLower(p.Status) {
				why += ": " + p.Detail
			}
		}
		if r.Asked {
			why = "ended by itself, or by its market: " + why
		} else {
			r.Cause = causeGone
			why = "taken away before it asked for work: " + why
		}
		r.Why = why
		minEnd := r.currentRunStart()
		if !r.Alive.IsZero() && (minEnd.IsZero() || r.Alive.After(minEnd)) {
			minEnd = r.Alive
		}
		if r.Stopped {
			stoppedAt := r.StoppedAt
			if stoppedAt.IsZero() {
				stoppedAt = r.currentStopStart(now)
			}
			if !stoppedAt.IsZero() && (minEnd.IsZero() || stoppedAt.After(minEnd)) {
				minEnd = stoppedAt
			}
			if !r.StoppedSeen.IsZero() && (minEnd.IsZero() || r.StoppedSeen.After(minEnd)) {
				minEnd = r.StoppedSeen
			}
		}
		// Without a trustworthy provider end timestamp, keep the budget charged through the first
		// confirmed absence (now) rather than retroactively refunding compute back to Alive, and
		// conservatively budget any unobserved [StoppedSeen, endAt] gap on a stopped worker at
		// the compute rate.
		endAt := resolveStopTime(minEnd, now, providerEndAt)
		if p != nil {
			reconcileRentalRateAt(r, p, endAt)
		}
		trustedEnd := !providerEndAt.IsZero() && endAt.Equal(providerEndAt)
		if r.Stopped && !trustedEnd {
			r.markLiveAt(endAt, time.Time{})
		}
		if err := f.retire(l, key, endAt); err != nil {
			if ps := l.PendingSpends[key]; ps != nil {
				spentSum.addRecord(*ps)
			}
			changed = true
			return err
		}
		f.event(&gone, r.Handle, "gone", why)
		recCopy := *r
		recCopy.End = endAt
		spentSum.addRecord(recCopy)
		return nil
	}
	keys := make([]string, 0, len(l.Pods))
	for key := range l.Pods {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	var extra []Rental
	for _, key := range keys {
		r := l.Pods[key]
		if r == nil {
			continue
		}
		p := listed[key]
		// If a prior confirmed retirement already wrote this contract's terminal row to
		// spent.jsonl before a failed fleet.json write, clear the stale ledger entry immediately
		// whenever the contract is not actively listed (avoiding Clore zombies, bogus "gone"
		// events, and transient outage lockouts).
		if r.ID != "" && spentSum.hasContract(r.market(), r.ID) && (p == nil || (!p.live() && p.State != "stopped")) {
			delete(l.Pods, key)
			changed = true
			continue
		}
		if !answered[r.market()] {
			continue
		}
		if p != nil && p.live() {
			if reconcileRentalRateAt(r, p, now) {
				changed = true
			}
			markLiveDirty(r, p.ResumedAt)
			continue
		}
		if p != nil {
			if p.Name == "" {
				p.Name = r.Handle
			}
			if p.State == "stopped" {
				if reconcileRentalRateAt(r, p, now) {
					changed = true
				}
				// Keep stopped instance in fleet.json (with Stopped=true) until m.End(ctx, id)
				// confirms provider deletion or Lookup confirms absence (e.g. to stop Vast disk
				// billing even if a delete fails and a later listing omits the stopped worker).
				wasStopped := r.Stopped
				markStoppedDirty(r, p.StoppedAt, p.Offline)
				if !wasStopped {
					r.Gone = true
					why := "its market has it " + strings.ToLower(p.Status)
					if p.Detail != "" && p.Detail != strings.ToLower(p.Status) {
						why += ": " + p.Detail
					}
					r.Why = why
					changed = true
					f.event(p, r.Handle, "stopped", why)
				}
				continue
			}
			if err := retireGone(key, r, p); err != nil {
				if firstErr == nil {
					firstErr = err
				}
				continue
			}
			changed = true
			continue
		}
		// Known worker omitted from a successful listing: verify by ID before retiring so a
		// truncated/eventually-consistent listing can never free a live slot, drop a stopped
		// worker awaiting deletion, or erase its rate. Prefer non-blocking LookupOnce so a
		// 429 Retry-After on an unrelated omitted worker never stalls teardown or the fleet lock.
		var workerLookup func(context.Context, string) (*Rental, bool, error)
		if m := f.market(r.market()); m != nil {
			if luOnce, ok := m.(rentalLookupOnce); ok {
				workerLookup = luOnce.LookupOnce
			} else if lu, ok := m.(rentalLookup); ok {
				workerLookup = lu.Lookup
			}
		}
		if workerLookup != nil {
			fresh, exists, lerr := workerLookup(ctx, r.ID)
			switch {
			case lerr == nil && !exists:
				if err := retireGone(key, r, nil); err != nil {
					if firstErr == nil {
						firstErr = err
					}
					continue
				}
				changed = true
			case lerr == nil && exists && fresh != nil && fresh.live():
				if fresh.Market == "" {
					fresh.Market = r.market()
				}
				if fresh.Name == "" {
					fresh.Name = r.Handle
				}
				if fresh.Host == "" {
					fresh.Host = r.Host
				}
				fresh.Terminating = r.Terminating
				if reconcileRentalRateAt(r, fresh, now) {
					changed = true
				}
				markLiveDirty(r, fresh.ResumedAt)
				extra = append(extra, *fresh)
			case lerr == nil && exists && fresh != nil:
				if fresh.Market == "" {
					fresh.Market = r.market()
				}
				if fresh.Name == "" {
					fresh.Name = r.Handle
				}
				if fresh.Host == "" {
					fresh.Host = r.Host
				}
				fresh.Terminating = r.Terminating
				if fresh.State == "stopped" {
					if reconcileRentalRateAt(r, fresh, now) {
						changed = true
					}
					markStoppedDirty(r, fresh.StoppedAt, fresh.Offline)
					extra = append(extra, *fresh)
				} else {
					if err := retireGone(key, r, fresh); err != nil {
						if firstErr == nil {
							firstErr = err
						}
						continue
					}
					changed = true
				}
			default:
				extra = append(extra, recordedRental(r, "unconfirmed (omitted from listing)"))
			}
			continue
		}
		extra = append(extra, recordedRental(r, "unconfirmed (omitted from listing)"))
	}
	if len(extra) > 0 {
		rentals = append(rentals, extra...)
	}
	return rentals, changed, firstErr
}

func (f *Fleet) examinerOwnerIDErr() (string, error) {
	if f.examiner != nil {
		if id := f.examiner.ownerID(); id != "" {
			return id, nil
		}
	}
	return ensureExaminerOwner(f.o.Home, false)
}

func (f *Fleet) examinerFallbackRate() float64 {
	if validRate(f.o.Examiner.MaxPrice) {
		return f.o.Examiner.MaxPrice
	}
	return 1.50
}

func (f *Fleet) buildRetiredExtraExaminerRecord(l *ledger, prev ExaminerInstance, endedAt time.Time, why string) podRecord {
	start := prev.Created
	if start.IsZero() || start.After(endedAt) {
		start = endedAt
	}
	alive := prev.ObservedLiveAt
	if alive.IsZero() || alive.Before(start) {
		alive = start
	}
	if alive.After(endedAt) {
		alive = endedAt
	}
	price := prev.Price
	if !validRate(price) || prev.PartialRate {
		price = higherValidRate(price, f.examinerFallbackRate())
		if why != "" {
			why += " (provider rate unavailable; estimated at max price)"
		} else {
			why = "provider rate unavailable; estimated at max price"
		}
	}
	ts := prev.transferState().clone()
	if days := f.mergedDatedFor(l, "vast", prev.ID); len(days) > 0 {
		ts.mergeDatedCharges(days, start, endedAt)
	}
	fixed := nonNegMax(prev.TransferDollars, 0)
	rec := podRecord{
		ID: prev.ID, Market: "vast", Handle: examinerLabelPrefix, GPU: "RTX 5090",
		Cloud: "verified", Cost: price, DiskCost: max(0, prev.DiskCost), DiskCostUnknown: prev.DiskCostUnknown && !validRate(prev.DiskCost),
		FixedCost: fixed, FixedCostEstimated: prev.TransferEstimated || fixed > 0,
		Start: start, Alive: alive, Stopped: prev.Stopped, Offline: prev.Offline,
		StoppedAt: prev.StoppedAt, StoppedSeen: prev.StoppedSeen, ResumeAt: prev.ResumeAt,
		Segments: cloneBillingSegments(prev.Segments), End: endedAt,
		For: "examiner", Why: why,
	}
	if rec.Stopped {
		if !examinerStopConfirmed(rec.Stopped, prev.Unconfirmed, rec.StoppedSeen, endedAt) {
			rec.markLiveAt(endedAt, time.Time{})
		} else {
			rec.markStoppedStateAt(endedAt, time.Time{}, rec.Offline)
		}
	} else {
		rec.Alive = endedAt
	}
	rec.End = endedAt
	rec.setTransferState(ts)
	return rec
}

func rentalToExaminerInstanceRaw(r Rental) ExaminerInstance {
	return ExaminerInstance{
		ID:                    r.ID,
		Label:                 r.Name,
		State:                 r.State,
		Status:                r.Status,
		Stopped:               r.State == "stopped",
		Offline:               r.State == "stopped" && r.Offline,
		Price:                 r.Price,
		BasePrice:             r.BasePrice,
		DiskCost:              r.DiskCost,
		DiskCostUnknown:       r.DiskCostUnknown,
		TransferDollars:       nonNegMax(r.FixedCost, 0),
		TransferEstimated:     r.FixedCostEstimated || nonNegMax(r.FixedCost, 0) > 0,
		ObservedTransferCost:  r.ObservedTransferCost,
		TransferObserved:      r.TransferObserved,
		ObservedTransferDown:  r.ObservedTransferDown,
		TransferDownObserved:  r.TransferDownObserved,
		TransferDownUnpriced:  r.TransferDownUnpriced,
		ObservedTransferUp:    r.ObservedTransferUp,
		TransferUpObserved:    r.TransferUpObserved,
		TransferUpUnpriced:    r.TransferUpUnpriced,
		ObservedTransferTotal: r.ObservedTransferTotal,
		TransferTotalObserved: r.TransferTotalObserved,
		TransferTotalUnpriced: r.TransferTotalUnpriced,
		PartialRate:           r.PartialRate,
		RateConflict:          r.RateConflict,
		Created:               r.Created,
	}
}

func observeListedExtraRental(prev *ExaminerInstance, r Rental, now time.Time) ExaminerInstance {
	inst := rentalToExaminerInstanceRaw(r)
	normalizeFreshExaminerTransfer(&inst, now)
	observeExaminerPollAt(prev, nil, &inst, now, r.StoppedAt, r.ResumedAt)
	if prev != nil {
		inst = mergeExaminerInstance(*prev, inst)
	}
	return inst
}

func mergeTerminalExtraRental(prev *ExaminerInstance, r Rental, now time.Time) ExaminerInstance {
	raw := rentalToExaminerInstanceRaw(r)
	normalizeFreshExaminerTransfer(&raw, now)
	if prev == nil {
		raw.Stopped = false
		raw.Offline = false
		return raw
	}
	out := cloneExaminerInstance(*prev)
	out.State = r.State
	out.Status = r.Status
	if out.Label == "" {
		out.Label = raw.Label
	}
	if out.Created.IsZero() {
		out.Created = raw.Created
	}
	out.Price, out.DiskCost = examinerObservedRate(out.Price, out.DiskCost, raw)
	if validRate(out.DiskCost) || out.Offline {
		out.DiskCostUnknown = false
	}
	if !raw.PartialRate && validRate(raw.Price) {
		out.PartialRate = false
	}
	start := out.Created
	if start.IsZero() {
		start = now
	}
	est, estFlag, ts, _ := mergeExaminerInstanceTransfer(
		out.TransferDollars, out.TransferEstimated, out.transferState(),
		raw, start, now,
	)
	out.TransferDollars = est
	out.TransferEstimated = estFlag
	out.setTransferState(ts)
	return out
}

func terminalStatusWord(r Rental) string {
	s := strings.ToLower(strings.TrimSpace(r.Status))
	if s == "" {
		s = strings.ToLower(strings.TrimSpace(r.State))
	}
	if s == "" {
		s = "gone"
	}
	return s
}

func terminalEndAt(prev *ExaminerInstance, r Rental, now time.Time) time.Time {
	if prev != nil && (prev.State == "ended" || prev.State == "gone") && !prev.ObservedLiveAt.IsZero() && !prev.ObservedLiveAt.After(now) {
		return prev.ObservedLiveAt
	}
	minEnd := r.Created
	if prev != nil {
		if !prev.Created.IsZero() && (minEnd.IsZero() || prev.Created.Before(minEnd)) {
			minEnd = prev.Created
		}
		if lt := prev.latestBillingTime(); !lt.IsZero() && (minEnd.IsZero() || lt.After(minEnd)) {
			minEnd = lt
		}
	}
	return resolveStopTime(minEnd, now, r.EndedAt)
}

func rentalToExaminerInstance(r Rental, now time.Time) ExaminerInstance {
	return observeListedExtraRental(nil, r, now)
}

func (f *Fleet) listedExaminersSlice() []ExaminerInstance {
	if len(f.listedExaminers) == 0 {
		return nil
	}
	ids := make([]string, 0, len(f.listedExaminers))
	for id := range f.listedExaminers {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	out := make([]ExaminerInstance, 0, len(ids))
	for _, id := range ids {
		out = append(out, f.listedExaminers[id])
	}
	return out
}

// recordListedExaminers records currently listed Vast.ai examiner instances belonging to this
// deployment (matching examinerBelongsToOwner, saved InstanceID, or active ReservedLabel),
// persists owned examiners outside examiner.json into ledger.Examiners (verifying omissions via
// Lookup before dropping or retiring them to spent.jsonl), and persists exact ReservedLabel ->
// contract ID mappings in both memory and ledger.ExaminerLabels so subsequent listing omissions,
// outages, or restarts never disconnect persisted invoices or drop active slots.
func (f *Fleet) recordListedExaminers(ctx context.Context, l *ledger, rentals []Rental, answered map[string]bool, now time.Time) (bool, error) {
	changed := false
	ownerID, ownerErr := f.examinerOwnerIDErr()
	if ownerErr != nil {
		return false, ownerErr
	}
	exSt, exErr := f.examinerStateForBudget()
	spentSum, _ := f.readSpentSummary()

	// Hydrate in-memory label and owned-examiner caches from durable fleet.json (and mirror any
	// previously observed in-memory entries back into l after a transient writeLedger failure) so
	// restarts and outages preserve matched IDs and observed owned examiners.
	if l != nil && len(l.ExaminerLabels) > 0 {
		if f.examinerLabelIDs == nil {
			f.examinerLabelIDs = map[string]string{}
		}
		for lbl, cid := range l.ExaminerLabels {
			if lbl != "" && cid != "" && f.examinerLabelIDs[lbl] == "" {
				f.examinerLabelIDs[lbl] = cid
			}
		}
	}
	if l != nil && len(f.examinerLabelIDs) > 0 {
		for lbl, cid := range f.examinerLabelIDs {
			if lbl == "" || cid == "" {
				continue
			}
			if l.ExaminerLabels == nil {
				l.ExaminerLabels = map[string]string{}
			}
			if l.ExaminerLabels[lbl] == "" {
				l.ExaminerLabels[lbl] = cid
				changed = true
			}
		}
	}
	if l != nil && len(l.Examiners) > 0 {
		if f.listedExaminers == nil {
			f.listedExaminers = map[string]ExaminerInstance{}
		}
		for id, inst := range l.Examiners {
			if id == "" || inst == nil {
				continue
			}
			if prev, ok := f.listedExaminers[id]; ok {
				f.listedExaminers[id] = mergeExaminerInstance(*inst, prev)
			} else {
				f.listedExaminers[id] = *inst
			}
		}
	}
	if l != nil && len(f.listedExaminers) > 0 {
		for id, inst := range f.listedExaminers {
			if id == "" {
				continue
			}
			if l.Examiners == nil {
				l.Examiners = map[string]*ExaminerInstance{}
			}
			if prev := l.Examiners[id]; prev == nil {
				cp := inst
				l.Examiners[id] = &cp
				changed = true
			}
		}
	}

	isPendingSpendInState := func(cid string) bool {
		if exSt == nil || cid == "" {
			return false
		}
		for _, p := range exSt.PendingSpends {
			if p.ID == cid {
				return true
			}
		}
		return false
	}
	isExplicitlyTrackedInState := func(cid string) bool {
		if exSt == nil || cid == "" {
			return false
		}
		if exSt.InstanceID == cid {
			return true
		}
		for _, u := range exSt.Unresolved {
			if u.ID == cid {
				return true
			}
		}
		return isPendingSpendInState(cid)
	}
	isTrackedInState := func(cid string) bool {
		if exSt == nil || cid == "" {
			return false
		}
		return isExplicitlyTrackedInState(cid) || f.resolveExaminerIDFor(l, exSt) == cid
	}

	if !answered["vast"] {
		f.vastRentalsAnswered = false
		// Conservatively mark unverified persisted owned examiners Unconfirmed during a listing
		// outage so stopped contracts reserve compute rate and live contracts retain their slots.
		for id, inst := range f.listedExaminers {
			if inst.State != "ended" {
				inst.Unconfirmed = true
				f.listedExaminers[id] = inst
			}
		}
		return changed, nil
	}
	f.vastRentalsAnswered = true
	f.vastRentalsSyncedAt = now
	if f.examinerLabelIDs == nil {
		f.examinerLabelIDs = map[string]string{}
	}
	prevTracked := map[string]ExaminerInstance{}
	for id, inst := range f.listedExaminers {
		prevTracked[id] = inst
	}
	if l != nil {
		for id, inst := range l.Examiners {
			if id != "" && inst != nil {
				if prev, ok := prevTracked[id]; ok {
					prevTracked[id] = mergeExaminerInstance(*inst, prev)
				} else {
					prevTracked[id] = *inst
				}
			}
		}
	}

	listedNow := map[string]ExaminerInstance{}
	listedRentals := map[string]Rental{}
	bestLabelRental := map[string]Rental{}
	for _, r := range rentals {
		if r.Market != "vast" || r.ID == "" {
			continue
		}
		inUnresolved := false
		if exSt != nil {
			_, inUnresolved = findUnresolved(exSt.Unresolved, r.ID)
		}
		owned := examinerBelongsToOwner(r.Name, ownerID) ||
			(exSt != nil && ((exSt.InstanceID != "" && r.ID == exSt.InstanceID) ||
				(exSt.ReservedLabel != "" && r.Name == exSt.ReservedLabel) ||
				inUnresolved))
		if !owned {
			continue
		}
		if prev, seen := listedRentals[r.ID]; !seen || betterRental(&prev, &r) {
			listedRentals[r.ID] = r
		}
		if strings.HasPrefix(r.Name, examinerLabelPrefix) {
			if prev, seen := bestLabelRental[r.Name]; !seen || betterRental(&prev, &r) {
				bestLabelRental[r.Name] = r
			}
		}
	}

	seedFromExaminerState := func(id, lbl string, st *examinerState) ExaminerInstance {
		seed := ExaminerInstance{ID: id, Label: lbl, State: "unknown"}
		if st == nil {
			return seed
		}
		if st.Stopped {
			seed.State = "stopped"
		}
		seed.Created = st.Created
		seed.Price = st.Price
		seed.DiskCost = st.DiskCost
		seed.DiskCostUnknown = st.DiskCostUnknown
		seed.TransferDollars = st.TransferDollars
		seed.TransferEstimated = st.TransferEstimated
		seed.ObservedLiveAt = st.ObservedLiveAt
		seed.Stopped = st.Stopped
		seed.Offline = st.Offline
		seed.Unconfirmed = st.Unconfirmed
		seed.StoppedAt = st.StoppedAt
		seed.StoppedSeen = st.StoppedSeen
		seed.ResumeAt = st.ResumeAt
		seed.Segments = cloneBillingSegments(st.Segments)
		seed.setTransferState(st.transferState())
		return seed
	}

	seedDisplacedContract := func(oldID, lbl string) {
		if oldID == "" {
			return
		}
		if _, inListed := listedRentals[oldID]; inListed {
			return
		}
		if _, exists := prevTracked[oldID]; exists {
			return
		}
		var stForSeed *examinerState
		if exSt != nil && exSt.ReservedLabel != "" && exSt.ReservedLabel == lbl {
			stForSeed = exSt
		}
		prevTracked[oldID] = seedFromExaminerState(oldID, lbl, stForSeed)
	}

	listedLabels := map[string]string{}
	for lbl, r := range bestLabelRental {
		oldMem := f.examinerLabelIDs[lbl]
		oldDisk := ""
		if l != nil && l.ExaminerLabels != nil {
			oldDisk = l.ExaminerLabels[lbl]
		}
		listedLabels[lbl] = r.ID
		f.examinerLabelIDs[lbl] = r.ID
		if l != nil {
			if l.ExaminerLabels == nil {
				l.ExaminerLabels = map[string]string{}
			}
			if l.ExaminerLabels[lbl] != r.ID {
				l.ExaminerLabels[lbl] = r.ID
				changed = true
			}
		}
		// If a reservation label moves to a new contract ID across restarts or polls, never
		// drop the previously mapped contract ID: seed it into prevTracked so the omission
		// lookup loop reconciles, persists, or retires it independently.
		if oldMem != "" && oldMem != r.ID {
			seedDisplacedContract(oldMem, lbl)
		}
		if oldDisk != "" && oldDisk != r.ID {
			seedDisplacedContract(oldDisk, lbl)
		}
	}

	retiredNow := map[string]bool{}
	retireOrFreezeExtra := func(prev ExaminerInstance, endAt time.Time, why string) (bool, ExaminerInstance) {
		if endAt.IsZero() || endAt.After(now) {
			endAt = now
		}
		rec := f.buildRetiredExtraExaminerRecord(l, prev, endAt, why)
		if rec.Round == "" && exErr == nil && exSt != nil && exSt.RoundID != "" {
			if exSt.InstanceID == prev.ID || (exSt.PendingRent && exSt.ReservedLabel != "" && prev.Label == exSt.ReservedLabel) {
				rec.Round = exSt.RoundID
			}
		}
		if !f.o.DryRun {
			if err := appendExaminerSpend(f.spentLog(), rec); err == nil {
				f.pruneUnflushedExaminer(prev.ID)
				return true, ExaminerInstance{}
			}
		}
		frozen := prev
		frozen.State = "ended"
		frozen.Stopped = rec.Stopped
		frozen.Offline = rec.Offline
		frozen.StoppedAt = rec.StoppedAt
		frozen.StoppedSeen = rec.StoppedSeen
		frozen.ResumeAt = rec.ResumeAt
		frozen.Segments = cloneBillingSegments(rec.Segments)
		frozen.Unconfirmed = false
		frozen.ObservedLiveAt = endAt
		return false, frozen
	}

	listedIDs := make([]string, 0, len(listedRentals))
	for id := range listedRentals {
		listedIDs = append(listedIDs, id)
	}
	sort.Strings(listedIDs)
	for _, id := range listedIDs {
		r := listedRentals[id]
		if spentSum != nil && (spentSum.hasContract("vast", id) || spentSum.byExaminerID[id]) {
			continue
		}
		if exErr == nil && isPendingSpendInState(id) {
			continue
		}
		var oldPtr *ExaminerInstance
		if old, hadOld := prevTracked[id]; hadOld {
			cp := old
			oldPtr = &cp
		}
		// Hydrate prior billing history/rates/transfer from examiner.json when this contract
		// matches an Unresolved orphan, active InstanceID, or PendingRent reservation so
		// fresh CLIs preserve offline/stopped interval starts and pre-rental transfer estimates.
		if exErr == nil && exSt != nil {
			if u, ok := findUnresolved(exSt.Unresolved, id); ok {
				if oldPtr == nil {
					cp := cloneExaminerInstance(u)
					oldPtr = &cp
				} else {
					merged := mergeExaminerInstance(u, *oldPtr)
					oldPtr = &merged
				}
			}
			if (exSt.InstanceID != "" && exSt.InstanceID == id) ||
				(exSt.PendingRent && exSt.ReservedLabel != "" && r.Name == exSt.ReservedLabel) {
				stSeed := seedFromExaminerState(id, r.Name, exSt)
				if oldPtr == nil {
					oldPtr = &stSeed
				} else {
					merged := mergeExaminerInstance(stSeed, *oldPtr)
					oldPtr = &merged
				}
			}
		}
		if r.State == "gone" || r.State == "ended" {
			endAt := terminalEndAt(oldPtr, r, now)
			merged := mergeTerminalExtraRental(oldPtr, r, endAt)
			why := "owned examiner reported " + terminalStatusWord(r) + " by provider"
			if retired, frozen := retireOrFreezeExtra(merged, endAt, why); retired {
				retiredNow[id] = true
			} else {
				listedNow[id] = frozen
			}
			continue
		}
		listedNow[id] = observeListedExtraRental(oldPtr, r, now)
	}

	// Verify any previously observed owned examiners that were omitted from this Vast listing via
	// Lookup before dropping or retiring them (just like l.Pods), so transient listing omissions
	// never drop slots, hourly rates, or already-persisted l.DatedCharges.
	prevIDs := make([]string, 0, len(prevTracked))
	for id := range prevTracked {
		if _, ok := listedRentals[id]; !ok {
			prevIDs = append(prevIDs, id)
		}
	}
	sort.Strings(prevIDs)
	var lookupFn func(context.Context, string) (*Rental, bool, error)
	if vm := f.market("vast"); vm != nil {
		if luOnce, ok := vm.(rentalLookupOnce); ok {
			lookupFn = luOnce.LookupOnce
		} else if lu, ok := vm.(rentalLookup); ok {
			lookupFn = lu.Lookup
		}
	}
	for _, id := range prevIDs {
		prev := prevTracked[id]
		if retiredNow[id] || (spentSum != nil && (spentSum.hasContract("vast", id) || spentSum.byExaminerID[id])) {
			continue
		}
		if exErr == nil && isPendingSpendInState(id) {
			continue
		}
		if prev.State == "ended" || (prev.State == "gone" && !prev.ObservedLiveAt.IsZero()) {
			// Previously confirmed absent or terminal (including explicitly tracked examiner.json
			// or PendingRent-matched contracts frozen during dry-run or transient write errors);
			// retry durable retirement to spent.jsonl using the frozen confirmation timestamp,
			// never inflating to now or reverting to a live slot on empty listings.
			endedAt := prev.ObservedLiveAt
			if endedAt.IsZero() || endedAt.After(now) {
				endedAt = now
			}
			if retired, frozen := retireOrFreezeExtra(prev, endedAt, "owned examiner confirmed absent via provider lookup"); retired {
				retiredNow[id] = true
			} else {
				listedNow[id] = frozen
			}
			continue
		}
		if exErr == nil && isTrackedInState(id) {
			// Explicitly tracked examiner.json ID or active PendingRent label match: hydrate any
			// newer examiner.json billing history before marking status unconfirmed across
			// transient listing omissions so stale running l.Examiners entries never lose newer
			// offline segments OR let snapshotFromState keep trusting stale offline $0/hr.
			if exSt != nil {
				if u, ok := findUnresolved(exSt.Unresolved, id); ok {
					prev = mergeExaminerInstance(u, prev)
				}
				if (exSt.InstanceID != "" && exSt.InstanceID == id) ||
					(exSt.PendingRent && exSt.ReservedLabel != "" && (prev.Label == exSt.ReservedLabel || f.resolveExaminerLabelFor(l, exSt.ReservedLabel) == id)) {
					stSeed := seedFromExaminerState(id, prev.Label, exSt)
					prev = mergeExaminerInstance(stSeed, prev)
				}
			}
			prev.Unconfirmed = true
			listedNow[id] = prev
			continue
		}
		if lookupFn != nil {
			fresh, exists, lerr := lookupFn(ctx, id)
			switch {
			case lerr == nil && exists && fresh != nil:
				if fresh.State == "gone" || fresh.State == "ended" {
					endAt := terminalEndAt(&prev, *fresh, now)
					merged := mergeTerminalExtraRental(&prev, *fresh, endAt)
					why := "owned examiner reported " + terminalStatusWord(*fresh) + " via provider lookup"
					if retired, frozen := retireOrFreezeExtra(merged, endAt, why); retired {
						retiredNow[id] = true
					} else {
						listedNow[id] = frozen
					}
				} else {
					listedNow[id] = observeListedExtraRental(&prev, *fresh, now)
				}
			case lerr == nil && !exists:
				// Genuinely destroyed on Vast without a spent.jsonl row: retire cleanly so today's
				// compute and persisted l.DatedCharges are preserved without holding a ghost slot.
				if retired, frozen := retireOrFreezeExtra(prev, now, "owned examiner confirmed absent via provider lookup"); retired {
					retiredNow[id] = true
				} else {
					listedNow[id] = frozen
				}
			default:
				prev.Unconfirmed = true
				listedNow[id] = prev
			}
			continue
		}
		prev.Unconfirmed = true
		listedNow[id] = prev
	}
	// If an explicitly tracked stopped/offline examiner in examiner.json was omitted from this
	// successful Vast listing and wasn't in prevTracked yet, seed an Unconfirmed entry so budget
	// snapshots stop trusting stale $0/hr offline state immediately on omission.
	if exErr == nil && exSt != nil {
		seedOmittedStopped := func(id string, inst ExaminerInstance) {
			if id == "" || retiredNow[id] {
				return
			}
			if _, ok := listedRentals[id]; ok {
				return
			}
			if _, ok := listedNow[id]; ok {
				return
			}
			if spentSum != nil && (spentSum.hasContract("vast", id) || spentSum.byExaminerID[id]) {
				return
			}
			if isPendingSpendInState(id) {
				return
			}
			if inst.Stopped && !inst.Unconfirmed {
				inst.Unconfirmed = true
				listedNow[id] = inst
			}
		}
		if exSt.InstanceID != "" {
			seedOmittedStopped(exSt.InstanceID, seedFromExaminerState(exSt.InstanceID, exSt.ReservedLabel, exSt))
		}
		for _, u := range exSt.Unresolved {
			if u.ID != "" {
				seedOmittedStopped(u.ID, cloneExaminerInstance(u))
			}
		}
	}

	f.listedExaminers = listedNow
	if l != nil {
		// Persist all non-retired owned examiner observations (including explicitly tracked
		// examiner.json IDs and PendingRent label-matched contracts) in l.Examiners so offline/
		// stopped interval starts and frozen terminal timestamps survive CLI restarts and empty
		// listings, while pruning retired/PendingSpends entries.
		nextPersisted := map[string]*ExaminerInstance{}
		for id, inst := range listedNow {
			if retiredNow[id] || (spentSum != nil && (spentSum.hasContract("vast", id) || spentSum.byExaminerID[id])) {
				continue
			}
			if exErr == nil && isPendingSpendInState(id) {
				continue
			}
			cp := inst
			nextPersisted[id] = &cp
		}
		if len(nextPersisted) != len(l.Examiners) {
			changed = true
		} else {
			for id, cur := range nextPersisted {
				old := l.Examiners[id]
				if old == nil || old.State != cur.State || old.Label != cur.Label ||
					!old.Created.Equal(cur.Created) || old.Unconfirmed != cur.Unconfirmed ||
					math.Abs(old.Price-cur.Price) > 1e-9 || old.PartialRate != cur.PartialRate ||
					math.Abs(old.DiskCost-cur.DiskCost) > 1e-9 || old.DiskCostUnknown != cur.DiskCostUnknown ||
					math.Abs(old.TransferDollars-cur.TransferDollars) > 1e-9 ||
					old.TransferObserved != cur.TransferObserved ||
					math.Abs(old.ObservedTransferCost-cur.ObservedTransferCost) > 1e-9 ||
					len(old.TransferCharges) != len(cur.TransferCharges) ||
					old.Stopped != cur.Stopped || old.Offline != cur.Offline ||
					!old.StoppedAt.Equal(cur.StoppedAt) || !old.StoppedSeen.Equal(cur.StoppedSeen) ||
					!old.ObservedLiveAt.Equal(cur.ObservedLiveAt) || !old.ResumeAt.Equal(cur.ResumeAt) ||
					!billingSegmentsEqual(old.Segments, cur.Segments) {
					changed = true
					break
				}
			}
		}
		if len(nextPersisted) == 0 {
			l.Examiners = nil
		} else {
			l.Examiners = nextPersisted
		}
	}

	// Prune stale label -> ID mappings ONLY once examiner.json is readable and the label is no
	// longer listed AND no longer tied to an active reservation/state entry. Keep the active
	// PendingRent ReservedLabel mapping EVEN IF cid is already in spent.jsonl so
	// snapshotFromStateWithDatedResolvedExtra can still resolve effID and suppress the stale
	// PendingRent entry without double-counting until examiner.json is cleared.
	if exErr == nil {
		keepMapping := func(lbl, cid string) bool {
			if lbl == "" || cid == "" {
				return false
			}
			if exSt != nil && exSt.PendingRent && exSt.ReservedLabel == lbl {
				return true
			}
			if retiredNow[cid] || (spentSum != nil && (spentSum.hasContract("vast", cid) || spentSum.byExaminerID[cid])) {
				return false
			}
			if listedLabels[lbl] != "" {
				return true
			}
			if _, stillTracked := listedNow[cid]; stillTracked {
				return true
			}
			if exSt == nil {
				return false
			}
			if exSt.InstanceID == cid {
				return true
			}
			for _, u := range exSt.Unresolved {
				if u.ID == cid {
					return true
				}
			}
			for _, p := range exSt.PendingSpends {
				if p.ID == cid {
					return true
				}
			}
			return false
		}
		for lbl, cid := range f.examinerLabelIDs {
			if !keepMapping(lbl, cid) {
				delete(f.examinerLabelIDs, lbl)
			}
		}
		if l != nil {
			for lbl, cid := range l.ExaminerLabels {
				if !keepMapping(lbl, cid) {
					delete(l.ExaminerLabels, lbl)
					changed = true
				}
			}
			if len(l.ExaminerLabels) == 0 {
				l.ExaminerLabels = nil
			}
		}
	}
	return changed, nil
}

func billingSegmentsEqual(a, b []billingSegment) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !a[i].Start.Equal(b[i].Start) || !a[i].End.Equal(b[i].End) ||
			math.Abs(a[i].Rate-b[i].Rate) > 1e-9 ||
			a[i].Stopped != b[i].Stopped || a[i].Offline != b[i].Offline ||
			a[i].RateUnknown != b[i].RateUnknown {
			return false
		}
	}
	return true
}

func (f *Fleet) resolveExaminerLabelFor(l *ledger, label string) string {
	if label == "" {
		return ""
	}
	if cid := f.examinerLabelIDs[label]; cid != "" {
		return cid
	}
	if l != nil && len(l.ExaminerLabels) > 0 {
		return l.ExaminerLabels[label]
	}
	return ""
}

func (f *Fleet) resolveExaminerIDFor(l *ledger, st *examinerState) string {
	if st == nil {
		return ""
	}
	if st.InstanceID != "" {
		return st.InstanceID
	}
	if st.PendingRent && st.ReservedLabel != "" {
		return f.resolveExaminerLabelFor(l, st.ReservedLabel)
	}
	return ""
}

// examinerStateForBudget returns the current active examiner state from the in-process Examiner
// when attached, or from examiner.json on disk for separate CLI processes (e.g. `stet-cloud up`).
func (f *Fleet) examinerStateForBudget() (*examinerState, error) {
	if f.examiner != nil {
		return f.examiner.StateSnapshot()
	}
	return readExaminerStateErr(f.o.Home)
}

// hasOwnedBillingContract reports whether this fleet owns any active or recently active contract
// (worker pod, pending worker create, retired spend row within [todayStart-24h, now], or
// active/pending-rent/unresolved/pending-spend/listed examiner contract) on `market` that could
// incur unbilled dated charges today.
func (f *Fleet) hasOwnedBillingContract(l *ledger, spentSum *spentSummary, exSt *examinerState, market string, now time.Time) bool {
	if market == "" {
		return false
	}
	if l != nil {
		for _, r := range l.Pods {
			if r != nil && r.ID != "" && r.market() == market {
				return true
			}
		}
		for _, pr := range l.Pending {
			if pr != nil && pr.Market == market {
				return true
			}
		}
	}
	recentCutoff := startOfDay(now).AddDate(0, 0, -1)
	if l != nil {
		for _, r := range l.PendingSpends {
			if r == nil || r.ID == "" || r.market() != market {
				continue
			}
			if r.End.IsZero() || !r.End.Before(recentCutoff) || (!r.Start.IsZero() && !r.Start.Before(recentCutoff)) {
				return true
			}
		}
		for ck, rts := range l.RetiredTransfers {
			if rts == nil {
				continue
			}
			mkt, cid, ok := strings.Cut(ck, ":")
			if !ok {
				mkt, cid = "runpod", ck
			}
			if mkt != market || cid == "" {
				continue
			}
			if rts.recentForBilling(recentCutoff) {
				return true
			}
		}
	}
	if spentSum != nil {
		for _, r := range spentSum.records {
			if r.ID == "" || r.market() != market {
				continue
			}
			if r.End.IsZero() || !r.End.Before(recentCutoff) || (!r.Start.IsZero() && !r.Start.Before(recentCutoff)) {
				return true
			}
		}
	}
	if market == "vast" {
		if len(f.listedExaminers) > 0 || (l != nil && len(l.Examiners) > 0) {
			return true
		}
		if exSt != nil {
			if exSt.InstanceID != "" || (exSt.PendingRent && exSt.ReservedLabel != "") {
				return true
			}
			for _, u := range exSt.Unresolved {
				if u.ID != "" {
					return true
				}
			}
			for _, p := range exSt.PendingSpends {
				if p.ID != "" {
					return true
				}
			}
		}
	}
	return false
}

// syncDatedCharges polls provider billing endpoints (e.g. Vast.ai GET /api/v0/charges) for
// answered markets and reconciles dated bandwidth charges exclusively onto owned contracts
// (tracked in l.Pods, durably retired in spent.jsonl, or active/unresolved/pending in
// examiner.json / f.examiner). Observed dated charges for owned contracts are persisted on
// l.DatedCharges in fleet.json (as well as cached on f.datedCharges) so restarts and separate
// CLI processes preserve them through billing outages. Tracks successful coverage per market in
// f.chargesSyncedAt separately from failed attempts. Unrelated contracts on shared provider
// accounts are strictly ignored. Reports whether l was mutated.
func (f *Fleet) syncDatedCharges(ctx context.Context, l *ledger, answered map[string]bool, now time.Time) bool {
	if l == nil {
		return false
	}
	todayStart := startOfDay(now)
	minLookback := todayStart.AddDate(0, 0, -7)
	recentCutoff := todayStart.AddDate(0, 0, -1)
	spentSum, _ := f.readSpentSummary()
	exSt, _ := f.examinerStateForBudget()

	changed := false
	// First sync any previously persisted l.DatedCharges into f.datedCharges (and vice-versa for
	// owned contracts) so restarts and billing outages always retain the highest observed charges.
	ownedByMarket := map[string]map[string]bool{}
	addOwned := func(market, id string) {
		if market == "" || id == "" {
			return
		}
		if ownedByMarket[market] == nil {
			ownedByMarket[market] = map[string]bool{}
		}
		ownedByMarket[market][id] = true
	}
	for _, r := range l.Pods {
		if r != nil && r.ID != "" {
			addOwned(r.market(), r.ID)
		}
	}
	for _, r := range l.PendingSpends {
		if r != nil && r.ID != "" {
			addOwned(r.market(), r.ID)
		}
	}
	for _, pr := range l.Pending {
		if pr == nil || pr.Market == "" {
			continue
		}
		for _, cid := range pr.CandidateIDs {
			addOwned(pr.Market, cid)
		}
	}
	for ck, rts := range l.RetiredTransfers {
		if rts == nil {
			continue
		}
		mkt, cid, ok := strings.Cut(ck, ":")
		if !ok {
			mkt, cid = "runpod", ck
		}
		addOwned(mkt, cid)
	}
	if spentSum != nil {
		for _, r := range spentSum.records {
			if r.ID != "" {
				addOwned(r.market(), r.ID)
			}
		}
	}
	if exSt != nil {
		if activeExID := f.resolveExaminerIDFor(l, exSt); activeExID != "" {
			addOwned("vast", activeExID)
		}
		for _, u := range exSt.Unresolved {
			addOwned("vast", u.ID)
		}
		for _, p := range exSt.PendingSpends {
			addOwned("vast", p.ID)
		}
	}
	for id := range f.listedExaminers {
		addOwned("vast", id)
	}
	for id, ex := range l.Examiners {
		if id != "" && ex != nil {
			addOwned("vast", id)
		}
	}
	mergeDayMap := func(dst map[string]dayTransferCharge, src map[string]dayTransferCharge) bool {
		mut := false
		for dk, dv := range src {
			inDown, inUp := 0.0, 0.0
			if nonNegFinite(dv.Down) {
				inDown = dv.Down
			}
			if nonNegFinite(dv.Up) {
				inUp = dv.Up
			}
			if inDown <= 1e-9 && inUp <= 1e-9 {
				continue
			}
			prev := dst[dk]
			next := dayTransferCharge{
				Down: max(prev.Down, inDown),
				Up:   max(prev.Up, inUp),
			}
			if next.Down > prev.Down+1e-9 || next.Up > prev.Up+1e-9 {
				dst[dk] = next
				mut = true
			}
		}
		return mut
	}
	recordOwnedDated := func(market, cid string, days map[string]dayTransferCharge) {
		if market == "" || cid == "" || len(days) == 0 || !ownedByMarket[market][cid] {
			return
		}
		if f.datedCharges == nil {
			f.datedCharges = map[string]map[string]map[string]dayTransferCharge{}
		}
		mCache := f.datedCharges[market]
		if mCache == nil {
			mCache = map[string]map[string]dayTransferCharge{}
			f.datedCharges[market] = mCache
		}
		cCache := mCache[cid]
		if cCache == nil {
			cCache = map[string]dayTransferCharge{}
			mCache[cid] = cCache
		}
		mergeDayMap(cCache, days)
		if l.DatedCharges == nil {
			l.DatedCharges = map[string]map[string]dayTransferCharge{}
		}
		ck := ledgerKey(market, cid)
		lDays := l.DatedCharges[ck]
		if lDays == nil {
			lDays = map[string]dayTransferCharge{}
		}
		if mergeDayMap(lDays, days) {
			l.DatedCharges[ck] = lDays
			changed = true
		} else if _, exists := l.DatedCharges[ck]; !exists && len(lDays) > 0 {
			l.DatedCharges[ck] = lDays
			changed = true
		}
	}
	// Hydrate established billing endpoint support from fleet.json, examiner-billing-supported,
	// examiner.json, spent.jsonl, and in-memory clients, and mirror established support across
	// both fleet.json and examiner-billing-supported so worker and examiner CLIs always agree on
	// billing support across restarts.
	markBillingSupported := func(market string) {
		if market == "" {
			return
		}
		if f.chargesSupported == nil {
			f.chargesSupported = map[string]bool{}
		}
		f.chargesSupported[market] = true
		if l.BillingSupported == nil {
			l.BillingSupported = map[string]bool{}
		}
		if !l.BillingSupported[market] {
			l.BillingSupported[market] = true
			changed = true
		}
		if market == "vast" && !f.o.DryRun && !hasExaminerBillingSupported(f.o.Home) {
			markExaminerBillingSupported(f.o.Home)
		}
	}
	for market, ok := range l.BillingSupported {
		if ok && market != "" {
			markBillingSupported(market)
		}
	}
	if hasExaminerBillingSupported(f.o.Home) {
		markBillingSupported("vast")
	}
	if f.examiner != nil && f.examiner.chargesSupported.Load() {
		markBillingSupported("vast")
	}
	if exSt != nil {
		if exSt.BillingSupported || len(exSt.DatedTransfer) > 0 {
			markBillingSupported("vast")
		}
		for _, u := range exSt.Unresolved {
			if len(u.DatedTransfer) > 0 {
				markBillingSupported("vast")
				break
			}
		}
		for _, p := range exSt.PendingSpends {
			if len(p.DatedTransfer) > 0 {
				markBillingSupported("vast")
				break
			}
		}
	}
	if spentSum != nil {
		for _, r := range spentSum.records {
			if len(r.DatedTransfer) > 0 {
				markBillingSupported(r.market())
			}
		}
	}
	for _, m := range f.markets {
		if cs, ok := m.(interface{ ChargesSupported() bool }); ok && cs.ChargesSupported() {
			markBillingSupported(m.Name())
		}
	}
	for _, r := range l.Pods {
		if r != nil && len(r.DatedTransfer) > 0 {
			markBillingSupported(r.market())
		}
	}
	for _, r := range l.PendingSpends {
		if r != nil && len(r.DatedTransfer) > 0 {
			markBillingSupported(r.market())
		}
	}
	for _, ex := range l.Examiners {
		if ex != nil && len(ex.DatedTransfer) > 0 {
			markBillingSupported("vast")
			break
		}
	}
	for market, ok := range f.chargesSupported {
		if ok && market != "" {
			markBillingSupported(market)
		}
	}
	// Hydrate in-memory cache from persisted ledger.DatedCharges.
	for ck, days := range l.DatedCharges {
		if len(days) == 0 {
			continue
		}
		market, cid, ok := strings.Cut(ck, ":")
		if !ok {
			market, cid = "runpod", ck
		}
		if market == "" || cid == "" {
			continue
		}
		markBillingSupported(market)
		if f.datedCharges == nil {
			f.datedCharges = map[string]map[string]map[string]dayTransferCharge{}
		}
		if f.datedCharges[market] == nil {
			f.datedCharges[market] = map[string]map[string]dayTransferCharge{}
		}
		if f.datedCharges[market][cid] == nil {
			f.datedCharges[market][cid] = map[string]dayTransferCharge{}
		}
		mergeDayMap(f.datedCharges[market][cid], days)
	}
	// Also flush any owned in-memory dated charges back into l.DatedCharges so a transient
	// writeLedger failure followed by a billing outage and restart never loses observed charges.
	for market, mCache := range f.datedCharges {
		for cid, days := range mCache {
			recordOwnedDated(market, cid, days)
		}
	}
	// Propagate persisted billing support onto configured market clients immediately (even when
	// answered == nil, e.g. tick's initial lookWith(false)) so attached Examiner instances also
	// know the endpoint previously answered 200 after a process restart.
	for _, m := range f.markets {
		if f.chargesSupported[m.Name()] {
			if cs, ok := m.(interface{ MarkChargesSupported() }); ok {
				cs.MarkChargesSupported()
			}
		}
	}

	for _, m := range f.markets {
		if !answered[m.Name()] {
			continue
		}
		tcLookup, ok := m.(transferChargesLookup)
		if !ok {
			continue
		}
		from := todayStart
		considerFrom := func(t time.Time) {
			if !t.IsZero() {
				if sd := startOfDay(t); sd.Before(from) {
					from = sd
				}
			}
		}
		for _, r := range l.Pods {
			if r != nil && r.market() == m.Name() {
				considerFrom(r.Start)
			}
		}
		for _, r := range l.PendingSpends {
			if r == nil || r.market() != m.Name() || r.ID == "" || r.Start.IsZero() {
				continue
			}
			if r.End.IsZero() || !r.End.Before(recentCutoff) || !r.Start.Before(recentCutoff) {
				considerFrom(r.Start)
			}
		}
		for _, pr := range l.Pending {
			if pr == nil || pr.Market != m.Name() || len(pr.CandidateIDs) == 0 {
				continue
			}
			considerFrom(pr.Created)
		}
		for ck, rts := range l.RetiredTransfers {
			if rts == nil || !rts.recentForBilling(recentCutoff) {
				continue
			}
			mkt, cid, ok := strings.Cut(ck, ":")
			if !ok {
				mkt, cid = "runpod", ck
			}
			if mkt != m.Name() || cid == "" {
				continue
			}
			if !rts.Start.IsZero() {
				considerFrom(rts.Start)
			} else if !rts.RecordedAt.IsZero() {
				considerFrom(rts.RecordedAt)
			}
		}
		if spentSum != nil {
			for _, r := range spentSum.records {
				if r.market() != m.Name() || r.ID == "" || r.Start.IsZero() {
					continue
				}
				if (!r.End.IsZero() && !r.End.Before(recentCutoff)) || !r.Start.Before(recentCutoff) {
					considerFrom(r.Start)
				}
			}
		}
		if m.Name() == "vast" {
			if exSt != nil {
				if f.resolveExaminerIDFor(l, exSt) != "" {
					considerFrom(exSt.Created)
				}
				for _, u := range exSt.Unresolved {
					if u.ID != "" {
						considerFrom(u.Created)
					}
				}
				for _, p := range exSt.PendingSpends {
					if p.ID != "" {
						considerFrom(p.Start)
					}
				}
			}
			for _, ex := range f.listedExaminers {
				if ex.ID != "" {
					considerFrom(ex.Created)
				}
			}
			for _, ex := range l.Examiners {
				if ex != nil && ex.ID != "" {
					considerFrom(ex.Created)
				}
			}
		}
		if from.Before(minLookback) {
			from = minLookback
		}
		reqStart := f.now()
		todayKey := startOfDay(reqStart).Format("2006-01-02")
		if tcDetailed, ok := m.(transferChargesDetailedLookup); ok {
			if f.chargesSupported[m.Name()] {
				if cs, ok := m.(interface{ MarkChargesSupported() }); ok {
					cs.MarkChargesSupported()
				}
			}
			res, err := tcDetailed.TransferChargesDetailed(ctx, from, reqStart)
			for cid, days := range res.ByContract {
				recordOwnedDated(m.Name(), cid, days)
			}
			if !res.Unsupported && (res.Supported || len(res.CompleteDays) > 0 || len(res.ByContract) > 0) {
				markBillingSupported(m.Name())
			}
			unsupportedOK := res.Unsupported && !f.chargesSupported[m.Name()]
			if unsupportedOK || res.CompleteDays[todayKey] {
				if f.chargesSyncedAt == nil {
					f.chargesSyncedAt = map[string]time.Time{}
				}
				f.chargesSyncedAt[m.Name()] = reqStart
				if f.chargesSyncedContracts == nil {
					f.chargesSyncedContracts = map[string]map[string]bool{}
				}
				snap := make(map[string]bool, len(ownedByMarket[m.Name()]))
				for cid := range ownedByMarket[m.Name()] {
					snap[cid] = true
				}
				f.chargesSyncedContracts[m.Name()] = snap
				delete(f.chargesErr, m.Name())
			} else {
				todayErr := res.DayErrors[todayKey]
				if todayErr == nil {
					todayErr = err
				}
				if todayErr == nil && res.Unsupported && f.chargesSupported[m.Name()] {
					todayErr = fmt.Errorf("%s billing endpoint returned unsupported after previously working", marketTitle(m.Name()))
				}
				if f.chargesErr == nil {
					f.chargesErr = map[string]error{}
				}
				f.chargesErr[m.Name()] = todayErr
			}
		} else {
			byContract, err := tcLookup.TransferCharges(ctx, from, reqStart)
			for cid, days := range byContract {
				recordOwnedDated(m.Name(), cid, days)
			}
			if err == nil {
				markBillingSupported(m.Name())
				if f.chargesSyncedAt == nil {
					f.chargesSyncedAt = map[string]time.Time{}
				}
				f.chargesSyncedAt[m.Name()] = reqStart
				if f.chargesSyncedContracts == nil {
					f.chargesSyncedContracts = map[string]map[string]bool{}
				}
				snap := make(map[string]bool, len(ownedByMarket[m.Name()]))
				for cid := range ownedByMarket[m.Name()] {
					snap[cid] = true
				}
				f.chargesSyncedContracts[m.Name()] = snap
				delete(f.chargesErr, m.Name())
			} else {
				if f.chargesErr == nil {
					f.chargesErr = map[string]error{}
				}
				f.chargesErr[m.Name()] = err
			}
		}
	}

	for _, r := range l.Pods {
		if r == nil || r.ID == "" {
			continue
		}
		days := f.mergedDatedFor(l, r.market(), r.ID)
		if len(days) == 0 && len(r.DatedTransfer) == 0 {
			continue
		}
		ts := r.transferState().clone()
		if ts.mergeDatedCharges(days, r.Start, now) {
			r.setTransferState(ts)
			changed = true
		}
	}
	for _, r := range l.PendingSpends {
		if r == nil || r.ID == "" {
			continue
		}
		days := f.mergedDatedFor(l, r.market(), r.ID)
		if len(days) == 0 && len(r.DatedTransfer) == 0 {
			continue
		}
		ts := r.transferState().clone()
		if ts.mergeDatedCharges(days, r.Start, now) {
			r.setTransferState(ts)
			changed = true
		}
	}
	return changed
}

// mergedDatedFor returns the union (per-day, per-direction max) of persisted ledger.DatedCharges
// and in-memory f.datedCharges for an owned contract without mutating either map.
func (f *Fleet) mergedDatedFor(l *ledger, market, id string) map[string]dayTransferCharge {
	if market == "" || id == "" {
		return nil
	}
	var fromLedger, fromMem map[string]dayTransferCharge
	if l != nil && len(l.DatedCharges) > 0 {
		fromLedger = l.DatedCharges[ledgerKey(market, id)]
	}
	if len(f.datedCharges) > 0 {
		fromMem = f.datedCharges[market][id]
	}
	if len(fromLedger) == 0 && len(fromMem) == 0 {
		return nil
	}
	if len(fromLedger) == 0 {
		return fromMem
	}
	if len(fromMem) == 0 {
		return fromLedger
	}
	out := make(map[string]dayTransferCharge, max(len(fromLedger), len(fromMem)))
	for dk, dv := range fromLedger {
		out[dk] = dv
	}
	for dk, dv := range fromMem {
		prev := out[dk]
		out[dk] = dayTransferCharge{
			Down: max(prev.Down, max(0, dv.Down)),
			Up:   max(prev.Up, max(0, dv.Up)),
		}
	}
	return out
}

// refreshStaleDatedCharges re-queries provider billing before a paid create whenever a billing-
// capable market has not had a SUCCESSFUL today-complete read within billingStaleAfter (e.g.
// after a failed initial read or a slow offer search) or crossed a UTC day boundary, persisting
// any newly observed charges to fleet.json. When --daily-budget is set, derives required billing
// markets from owned contracts BEFORE checking configured clients so removing a provider
// credential (e.g. VAST_API_KEY while a Vast examiner or worker is owned) or failing today's
// billing read defers paid creates across all markets rather than bypassing --daily-budget.
func (f *Fleet) refreshStaleDatedCharges(ctx context.Context, l *ledger, _ map[string]bool, _ time.Time) error {
	if l == nil {
		return nil
	}
	spentSum, _ := f.readSpentSummary()
	exSt, _ := f.examinerStateForBudget()
	hasPendingOn := func(mName string) bool {
		for _, pr := range l.Pending {
			if pr != nil && pr.Market == mName && (spentSum == nil || !spentSum.byPendingID[pr.ID]) {
				return true
			}
		}
		return false
	}
	hasRecordedOn := func(mName string) bool {
		for _, r := range l.Pods {
			if r != nil && r.market() == mName && (spentSum == nil || !spentSum.hasContract(mName, r.ID)) {
				return true
			}
		}
		return hasPendingOn(mName)
	}
	syncedFor := func(mName string) time.Time {
		if mName == "vast" {
			if !f.vastRentalsSyncedAt.IsZero() {
				return f.vastRentalsSyncedAt
			}
		}
		return f.rentalsSyncedAt[mName]
	}
	isExpired := func(ts, at time.Time) bool {
		return ts.IsZero() || at.Sub(ts) >= billingStaleAfter || !startOfDay(at).Equal(startOfDay(ts))
	}

	// Re-check provider rental inventory and dated billing in a bounded convergence loop so that
	// if any slow provider I/O (e.g. a 45s post-template inventory read or midnight-crossing call)
	// ages out another market's inventory or billing snapshot, all global admission inputs are
	// refreshed or the purchase defers cleanly before any paid request is issued.
	const maxRefreshPasses = 2
	skippedUnrequiredErr := map[string]bool{}
	var inventoryErr error
	for pass := 0; pass < maxRefreshPasses; pass++ {
		passNow := f.now()
		labelsChanged := false
		refreshedAnswered := map[string]bool{}
		reqStarts := map[string]time.Time{}
		var refreshedRentals []Rental

		pendingUnresolved := exSt != nil && exSt.PendingRent && exSt.InstanceID == "" && exSt.ReservedLabel != "" && f.resolveExaminerLabelFor(l, exSt.ReservedLabel) == ""
		vastStale := isExpired(syncedFor("vast"), passNow)
		if vm := f.market("vast"); vm != nil && (vastStale || pendingUnresolved || hasPendingOn("vast")) {
			reqStart := f.now()
			if rs, err := vm.Rentals(ctx); err == nil {
				for i := range rs {
					if rs[i].Market == "" {
						rs[i].Market = "vast"
					}
				}
				refreshedAnswered["vast"] = true
				reqStarts["vast"] = reqStart
				refreshedRentals = append(refreshedRentals, rs...)
				ch, rerr := f.recordListedExaminers(ctx, l, rs, map[string]bool{"vast": true}, f.now())
				if rerr != nil {
					return rerr
				}
				f.vastRentalsSyncedAt = reqStart
				if ch {
					labelsChanged = true
				}
			} else {
				f.vastRentalsAnswered = false
				if _, rerr := f.recordListedExaminers(ctx, l, nil, map[string]bool{"vast": false}, f.now()); rerr != nil {
					return rerr
				}
				ownerID, ownerErr := f.examinerOwnerIDErr()
				if ownerErr != nil {
					return ownerErr
				}
				if pendingUnresolved || hasPendingOn("vast") || f.hasOwnedBillingContract(l, spentSum, exSt, "vast", f.now()) || ownerID != "" || f.examiner != nil || f.o.Examiner.Addr != "" || f.armed("vast") || f.o.Market == "vast" {
					inventoryErr = &billingCoverageError{Market: "vast", Inventory: true, Err: err}
				} else {
					skippedUnrequiredErr["vast"] = true
				}
			}
		}
		for _, m := range f.markets {
			if m.Name() == "vast" {
				continue
			}
			mNow := f.now()
			if !isExpired(f.rentalsSyncedAt[m.Name()], mNow) && !hasPendingOn(m.Name()) {
				continue
			}
			reqStart := f.now()
			if rs, err := m.Rentals(ctx); err == nil {
				for i := range rs {
					if rs[i].Market == "" {
						rs[i].Market = m.Name()
					}
				}
				refreshedAnswered[m.Name()] = true
				reqStarts[m.Name()] = reqStart
				refreshedRentals = append(refreshedRentals, rs...)
			} else if inventoryErr == nil && (hasRecordedOn(m.Name()) || f.armed(m.Name()) || f.o.Market == m.Name()) {
				inventoryErr = &billingCoverageError{Market: m.Name(), Inventory: true, Err: err}
			} else if !(hasRecordedOn(m.Name()) || f.armed(m.Name()) || f.o.Market == m.Name()) {
				skippedUnrequiredErr[m.Name()] = true
			}
		}
		if len(refreshedAnswered) > 0 {
			recNow := f.now()
			reconciledRentals, workersChanged, rerr := f.reconcileWorkerRentals(ctx, l, refreshedRentals, refreshedAnswered, recNow)
			if rerr != nil {
				if refreshedAnswered["vast"] {
					f.vastRentalsSyncedAt = time.Time{}
				}
				if labelsChanged || workersChanged {
					f.markLedgerDirty()
					if !f.o.DryRun {
						_ = f.writeLedger(l)
					}
				}
				return rerr
			}
			if workersChanged {
				labelsChanged = true
			}
			if f.rentalsSyncedAt == nil {
				f.rentalsSyncedAt = map[string]time.Time{}
			}
			for mName := range refreshedAnswered {
				ts := reqStarts[mName]
				if ts.IsZero() {
					ts = recNow
				}
				f.rentalsSyncedAt[mName] = ts
			}
			// Always re-read spent.jsonl after refreshing inventory so newly retired destroyed
			// examiners (from recordListedExaminers) AND newly retired pending/gone workers (from
			// reconcileWorkerRentals) are immediately visible to curOwnedByMarket and billing gates.
			if ssum, serr := f.readSpentSummary(); serr == nil {
				spentSum = ssum
			}
			if f.lastMarketRentals == nil {
				f.lastMarketRentals = map[string][]Rental{}
			}
			for mName := range refreshedAnswered {
				f.lastMarketRentals[mName] = []Rental{}
			}
			for _, r := range reconciledRentals {
				if r.Market != "" && refreshedAnswered[r.Market] {
					f.lastMarketRentals[r.Market] = append(f.lastMarketRentals[r.Market], r)
				}
			}
		} else if len(l.PendingSpends) > 0 && !f.o.DryRun {
			flushed, ferr := f.flushPendingSpends(l)
			if flushed {
				labelsChanged = true
				if ssum, serr := f.readSpentSummary(); serr == nil {
					spentSum = ssum
				}
			}
			if ferr != nil {
				if labelsChanged {
					f.markLedgerDirty()
					_ = f.writeLedger(l)
				}
				return ferr
			}
		}
		billNow := f.now()
		recentCutoff := startOfDay(billNow).AddDate(0, 0, -1)
		curOwnedByMarket := map[string]map[string]bool{}
		addCurOwned := func(market, id string) {
			if market == "" || id == "" {
				return
			}
			if curOwnedByMarket[market] == nil {
				curOwnedByMarket[market] = map[string]bool{}
			}
			curOwnedByMarket[market][id] = true
		}
		for _, r := range l.Pods {
			if r != nil && r.ID != "" {
				addCurOwned(r.market(), r.ID)
			}
		}
		for _, r := range l.PendingSpends {
			if r == nil || r.ID == "" {
				continue
			}
			if r.End.IsZero() || !r.End.Before(recentCutoff) || (!r.Start.IsZero() && !r.Start.Before(recentCutoff)) {
				addCurOwned(r.market(), r.ID)
			}
		}
		for _, pr := range l.Pending {
			if pr == nil || pr.Market == "" {
				continue
			}
			for _, cid := range pr.CandidateIDs {
				addCurOwned(pr.Market, cid)
			}
		}
		for ck, rts := range l.RetiredTransfers {
			if rts == nil || !rts.recentForBilling(recentCutoff) {
				continue
			}
			mkt, cid, ok := strings.Cut(ck, ":")
			if !ok {
				mkt, cid = "runpod", ck
			}
			addCurOwned(mkt, cid)
		}
		if spentSum != nil {
			for _, r := range spentSum.records {
				if r.ID == "" {
					continue
				}
				if r.End.IsZero() || !r.End.Before(recentCutoff) || (!r.Start.IsZero() && !r.Start.Before(recentCutoff)) {
					addCurOwned(r.market(), r.ID)
				}
			}
		}
		if exSt != nil {
			if activeExID := f.resolveExaminerIDFor(l, exSt); activeExID != "" {
				addCurOwned("vast", activeExID)
			}
			for _, u := range exSt.Unresolved {
				if u.ID != "" {
					addCurOwned("vast", u.ID)
				}
			}
			for _, p := range exSt.PendingSpends {
				if p.ID != "" {
					addCurOwned("vast", p.ID)
				}
			}
		}
		for id := range f.listedExaminers {
			addCurOwned("vast", id)
		}
		for id, ex := range l.Examiners {
			if id != "" && ex != nil {
				addCurOwned("vast", id)
			}
		}
		hasUnsyncedContract := func(market string) bool {
			cur := curOwnedByMarket[market]
			if len(cur) == 0 {
				return false
			}
			syncedSet := f.chargesSyncedContracts[market]
			for cid := range cur {
				if !syncedSet[cid] {
					return true
				}
			}
			return false
		}
		stale := map[string]bool{}
		for _, m := range f.markets {
			if _, ok := m.(transferChargesLookup); !ok {
				continue
			}
			synced := f.chargesSyncedAt[m.Name()]
			if hasUnsyncedContract(m.Name()) {
				// A new owned contract (e.g. a materialized PendingRent examiner or a worker/examiner
				// created within the 30s TTL) has not been reconciled against provider billing yet:
				// invalidate cached coverage so a billing outage fails closed rather than bypassing budget.
				delete(f.chargesSyncedAt, m.Name())
				stale[m.Name()] = true
			} else if isExpired(synced, billNow) {
				stale[m.Name()] = true
			}
		}
		ledgerDirty := labelsChanged || f.isLedgerDirty()
		if len(stale) > 0 {
			if f.syncDatedCharges(ctx, l, stale, billNow) {
				ledgerDirty = true
			}
		}
		if ledgerDirty && !f.o.DryRun {
			f.markLedgerDirty()
			if err := f.writeLedger(l); err != nil {
				return fmt.Errorf("saving fleet ledger: %w", err)
			}
		}
		if inventoryErr != nil {
			return inventoryErr
		}
		// Recheck the current UTC day and age of every global admission input after provider I/O.
		checkNow := f.now()
		expiredInvMarket := ""
		for _, m := range f.markets {
			if skippedUnrequiredErr[m.Name()] {
				continue
			}
			if isExpired(syncedFor(m.Name()), checkNow) {
				expiredInvMarket = m.Name()
				break
			}
		}
		expiredBillMarket := ""
		for _, m := range f.markets {
			if _, ok := m.(transferChargesLookup); !ok {
				continue
			}
			if hasUnsyncedContract(m.Name()) || (f.o.DailyBudget > 0 && f.hasOwnedBillingContract(l, spentSum, exSt, m.Name(), checkNow) && isExpired(f.chargesSyncedAt[m.Name()], checkNow)) {
				expiredBillMarket = m.Name()
				break
			}
		}
		if expiredInvMarket == "" && expiredBillMarket == "" {
			break
		}
		if pass == maxRefreshPasses-1 {
			if expiredInvMarket != "" {
				return &billingCoverageError{
					Market:    expiredInvMarket,
					Inventory: true,
					Err:       fmt.Errorf("%s inventory snapshot expired during admission check", marketTitle(expiredInvMarket)),
				}
			}
			berr := f.chargesErr[expiredBillMarket]
			if berr == nil {
				berr = fmt.Errorf("%s billing snapshot expired during admission check", marketTitle(expiredBillMarket))
			}
			return &billingCoverageError{Market: expiredBillMarket, Err: berr}
		}
	}
	if f.o.DailyBudget <= 0 {
		return nil
	}
	finalNow := f.now()
	// Derive required billing markets from owned contracts (independent of which market clients are
	// currently configured!) plus any configured billing-capable markets.
	candidates := map[string]bool{"vast": true}
	for _, m := range f.markets {
		if _, ok := m.(transferChargesLookup); ok {
			candidates[m.Name()] = true
		}
	}
	marketNames := make([]string, 0, len(candidates))
	for name := range candidates {
		marketNames = append(marketNames, name)
	}
	sort.Strings(marketNames)
	for _, name := range marketNames {
		if !marketUsesDatedBilling(name) {
			if m := f.market(name); m == nil {
				continue
			} else if _, ok := m.(transferChargesLookup); !ok {
				continue
			}
		}
		if !f.hasOwnedBillingContract(l, spentSum, exSt, name, finalNow) {
			continue
		}
		m := f.market(name)
		if m == nil {
			// Allow test-only in-process mock ExaminerProviders that do not implement billing.
			if name == "vast" && f.examiner != nil && f.examiner.prov != nil {
				if _, ok := f.examiner.prov.(transferChargesLookup); !ok {
					continue
				}
			}
			return &billingCoverageError{Market: name, Err: fmt.Errorf("%s billing client is not configured", marketTitle(name))}
		}
		if _, ok := m.(transferChargesLookup); !ok {
			return &billingCoverageError{Market: name, Err: fmt.Errorf("%s billing client does not support dated charges", marketTitle(name))}
		}
		if name == "vast" && !f.vastRentalsAnswered {
			if exSt != nil && exSt.PendingRent && exSt.InstanceID == "" && exSt.ReservedLabel != "" &&
				f.resolveExaminerLabelFor(l, exSt.ReservedLabel) == "" {
				return &billingCoverageError{Market: name, Err: errors.New("Vast.ai instance listing unavailable to reconcile pending examiner reservation")}
			}
			if hasPendingOn("vast") {
				return &billingCoverageError{Market: name, Err: errors.New("Vast.ai instance listing unavailable to reconcile pending worker reservation")}
			}
		}
		synced := f.chargesSyncedAt[name]
		if isExpired(synced, finalNow) {
			berr := f.chargesErr[name]
			if berr == nil {
				berr = fmt.Errorf("%s billing snapshot expired before admission", marketTitle(name))
			}
			return &billingCoverageError{Market: name, Err: berr}
		}
	}
	return nil
}

type spentSummary struct {
	records            []podRecord
	byContract         map[string]podRecord // first terminal record per durable contract key (market:id)
	byPendingID        map[string]bool      // pending create IDs already durably retired in spent.jsonl
	byExaminerID       map[string]bool      // examiner instance IDs already durably retired in spent.jsonl
	incompleteTail     bool                 // true when a trailing partial JSON object (no '\n') needs truncation
	tailOffset         int64                // byte offset right after the last '\n' when incompleteTail is true
	needLeadingNewline bool                 // true when the file ends with a valid JSON object lacking '\n'
}

func (s *spentSummary) hasContract(market, id string) bool {
	if s == nil || id == "" {
		return false
	}
	if market == "" {
		market = "runpod"
	}
	_, ok := s.byContract[ledgerKey(market, id)]
	return ok
}

func (s *spentSummary) addRecord(r podRecord) {
	if r.Market == "vast" && r.For == "examiner" && r.ID != "" {
		s.byExaminerID[r.ID] = true
	}
	if r.ID != "" {
		ck := ledgerKey(r.market(), r.ID)
		if _, seen := s.byContract[ck]; seen {
			return
		}
		s.byContract[ck] = r
	}
	if r.PendingID != "" {
		s.byPendingID[r.PendingID] = true
	}
	s.records = append(s.records, r)
}

func parseSpentRecord(line []byte) (podRecord, error) {
	var r podRecord
	if len(line) == 0 || line[0] != '{' {
		return r, errors.New("expected JSON object")
	}
	if err := json.Unmarshal(line, &r); err != nil {
		return r, err
	}
	return r, nil
}

// isIncompleteJSONObjectPrefix reports whether tail (already TrimSpace'd) failed json.Unmarshal
// solely because it was truncated mid-object at EOF, rather than containing glued records,
// mid-line syntax errors, or type-corrupted JSON fields.
func isIncompleteJSONObjectPrefix(tail []byte, err error) bool {
	if len(tail) == 0 || tail[0] != '{' {
		return false
	}
	var se *json.SyntaxError
	if !errors.As(err, &se) {
		return false
	}
	msg := se.Error()
	return msg == "unexpected end of JSON input" ||
		(se.Offset == int64(len(tail)) && strings.HasPrefix(msg, "invalid character ' ' "))
}

// parseSpentBytes parses spent.jsonl strictly:
//   - Every complete newline-terminated non-empty line MUST parse as a JSON object; malformed
//     history surfaces an explicit error instead of silently dropping spend.
//   - An unterminated final fragment that is a strict incomplete JSON object prefix is classified
//     as an uncommitted partial write (incompleteTail=true, tailOffset=offset after last '\n') so
//     writers under lock truncate it back to tailOffset before appending the retried record.
//     Glued records, type-corrupted objects, or mid-line syntax errors without '\n' fail closed.
//   - A valid JSON object lacking a trailing '\n' is accepted and marked needLeadingNewline=true so
//     the next append separates lines cleanly.
func parseSpentBytes(path string, raw []byte) (*spentSummary, error) {
	sum := &spentSummary{
		byContract:   map[string]podRecord{},
		byPendingID:  map[string]bool{},
		byExaminerID: map[string]bool{},
	}
	pos := 0
	lineNum := 1
	for pos < len(raw) {
		idx := bytes.IndexByte(raw[pos:], '\n')
		if idx >= 0 {
			line := bytes.TrimSpace(raw[pos : pos+idx])
			pos += idx + 1
			if len(line) > 0 {
				r, err := parseSpentRecord(line)
				if err != nil {
					return nil, fmt.Errorf("corrupt spend log %s line %d: %w", path, lineNum, err)
				}
				sum.addRecord(r)
			}
			lineNum++
			continue
		}
		tailStart := int64(pos)
		tail := bytes.TrimSpace(raw[pos:])
		if len(tail) == 0 {
			sum.incompleteTail = true
			sum.tailOffset = tailStart
			break
		}
		r, err := parseSpentRecord(tail)
		if err == nil {
			sum.addRecord(r)
			sum.needLeadingNewline = true
			break
		}
		if !isIncompleteJSONObjectPrefix(tail, err) {
			return nil, fmt.Errorf("corrupt spend log %s line %d: %w", path, lineNum, err)
		}
		sum.incompleteTail = true
		sum.tailOffset = tailStart
		break
	}
	return sum, nil
}

// readSpentFile reads and strictly validates a spent.jsonl file under a shared flock.
func readSpentFile(path string) (*spentSummary, error) {
	fh, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return &spentSummary{
			byContract:   map[string]podRecord{},
			byPendingID:  map[string]bool{},
			byExaminerID: map[string]bool{},
		}, nil
	}
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	if err := syscall.Flock(int(fh.Fd()), syscall.LOCK_SH); err != nil {
		return nil, err
	}
	defer syscall.Flock(int(fh.Fd()), syscall.LOCK_UN)
	raw, err := io.ReadAll(fh)
	if err != nil {
		return nil, err
	}
	return parseSpentBytes(path, raw)
}

// appendSpendRecord durably appends a terminal podRecord to spent.jsonl under an exclusive flock:
//   - Fails closed on any unrecoverable malformed newline-terminated line in spent.jsonl.
//   - Recovers an unterminated partial trailing fragment by truncating back to the last valid
//     newline and syncing before appending.
//   - Separates lines if the previous valid record lacked a trailing newline.
//   - Deduplicates idempotently by durable contract identity (market:id) or examiner instance ID.
//   - Syncs and closes the file before returning nil so callers only clear live state once durable.
func appendSpendRecord(path string, rec podRecord, dedupByContract bool) (bool, error) {
	line, err := json.Marshal(rec)
	if err != nil {
		return false, err
	}
	fh, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return false, err
	}
	fd := int(fh.Fd())
	if err := syscall.Flock(fd, syscall.LOCK_EX); err != nil {
		_ = fh.Close()
		return false, err
	}
	closeFile := func() error {
		if fh == nil {
			return nil
		}
		_ = syscall.Flock(fd, syscall.LOCK_UN)
		cerr := fh.Close()
		fh = nil
		return cerr
	}
	defer func() { _ = closeFile() }()

	raw, err := io.ReadAll(fh)
	if err != nil {
		return false, err
	}
	sum, err := parseSpentBytes(path, raw)
	if err != nil {
		return false, err
	}
	writeOffset := int64(len(raw))
	if sum.incompleteTail {
		if err := fh.Truncate(sum.tailOffset); err != nil {
			return false, err
		}
		if err := fh.Sync(); err != nil {
			return false, err
		}
		writeOffset = sum.tailOffset
	}
	if dedupByContract && rec.ID != "" && sum.hasContract(rec.market(), rec.ID) {
		if !sum.incompleteTail {
			if err := fh.Sync(); err != nil {
				return false, err
			}
		}
		return false, closeFile()
	}
	if !dedupByContract && rec.Market == "vast" && rec.For == "examiner" && rec.ID != "" && sum.byExaminerID[rec.ID] {
		if !sum.incompleteTail {
			if err := fh.Sync(); err != nil {
				return false, err
			}
		}
		return false, closeFile()
	}
	if _, err := fh.Seek(writeOffset, io.SeekStart); err != nil {
		return false, err
	}
	var payload []byte
	if !sum.incompleteTail && sum.needLeadingNewline {
		payload = append(payload, '\n')
	}
	payload = append(payload, line...)
	payload = append(payload, '\n')
	n, err := fh.Write(payload)
	if err != nil || n != len(payload) {
		if err == nil {
			err = io.ErrShortWrite
		}
		_ = fh.Truncate(writeOffset)
		_ = fh.Sync()
		return false, err
	}
	if err := fh.Sync(); err != nil {
		return false, err
	}
	if err := closeFile(); err != nil {
		return false, err
	}
	return true, nil
}

// readSpentSummary parses spent.jsonl once and deduplicates terminal records by durable contract
// identity (market:id), preserving the first confirmed terminal record and end time.
func (f *Fleet) readSpentSummary() (*spentSummary, error) {
	return readSpentFile(f.spentLog())
}

// readSpentSummaryWithPending reads spent.jsonl and folds any staged terminal worker records from
// l.PendingSpends into the returned summary so live/stale views never double-count contracts
// awaiting journal flush.
func (f *Fleet) readSpentSummaryWithPending(l *ledger) (*spentSummary, error) {
	sum, err := f.readSpentSummary()
	if err != nil {
		return nil, err
	}
	if l != nil {
		for _, ps := range l.PendingSpends {
			if ps != nil {
				sum.addRecord(*ps)
			}
		}
	}
	return sum, nil
}

// flushPendingSpends replays terminal worker records staged in l.PendingSpends (after an earlier
// spent.jsonl write failure) into spent.jsonl idempotently by contract identity, removing each
// record only once its durable append succeeds.
func (f *Fleet) flushPendingSpends(l *ledger) (bool, error) {
	if l == nil || len(l.PendingSpends) == 0 || f.o.DryRun {
		return false, nil
	}
	now := f.now()
	keys := make([]string, 0, len(l.PendingSpends))
	for key := range l.PendingSpends {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	flushed := false
	var firstErr error
	for _, key := range keys {
		rec := l.PendingSpends[key]
		if rec == nil {
			delete(l.PendingSpends, key)
			flushed = true
			continue
		}
		recCopy := *clonePodRecord(rec)
		if recCopy.End.IsZero() {
			recCopy.End = podLatestBillingTime(&recCopy)
			if recCopy.End.IsZero() {
				recCopy.End = now
			}
		}
		if recCopy.ID != "" {
			ck := ledgerKey(recCopy.market(), recCopy.ID)
			if rts := l.RetiredTransfers[ck]; rts != nil {
				attrAt := now
				if !recCopy.End.IsZero() && attrAt.After(recCopy.End) {
					attrAt = recCopy.End
				}
				ts := recCopy.transferState().clone()
				if ts.mergeState(*rts, recCopy.FixedCostEstimated, "gone", recCopy.Start, attrAt) {
					recCopy.setTransferState(ts)
				}
			}
			if days := f.mergedDatedFor(l, recCopy.market(), recCopy.ID); len(days) > 0 {
				ts := recCopy.transferState().clone()
				if ts.mergeDatedCharges(days, recCopy.Start, now) {
					recCopy.setTransferState(ts)
				}
			}
		}
		if _, err := appendSpendRecord(f.spentLog(), recCopy, true); err != nil {
			if firstErr == nil {
				firstErr = &spendJournalWriteError{err: err}
			}
			continue
		}
		delete(l.PendingSpends, key)
		delete(l.Pods, key)
		if rec.PendingID != "" {
			f.preserveOtherPendingCandidateTransfers(l, l.Pending[rec.PendingID], rec.ID, now)
			delete(l.Pending, rec.PendingID)
		}
		f.pruneUnflushedPendingSpend(key, rec.PendingID)
		flushed = true
	}
	return flushed, firstErr
}

// retire moves a machine that has ended from the record of live ones to the log of what was
// spent, which is only ever added to. Retirement is idempotent per durable contract identity
// (market:id): if a prior attempt already appended the terminal row before a failed fleet.json
// write, retrying preserves the first confirmed end time and clears l.Pods without appending a
// duplicate row. If spent.jsonl is temporarily unwritable while fleet.json is writable, retire
// stages the frozen terminal record (preserving its contract ID, billing state, and first
// confirmed end time) into l.PendingSpends and removes it from l.Pods/l.Pending so restarts
// replay the exact terminal record once without inflating End or losing invoice attribution.
func (f *Fleet) retire(l *ledger, key string, end time.Time) error {
	r := l.Pods[key]
	if r == nil {
		return nil
	}
	recCopy := *r
	recCopy.TransferCharges = cloneTransferCharges(r.TransferCharges)
	recCopy.DatedTransfer = cloneDatedTransfer(r.DatedTransfer)
	recCopy.Segments = cloneBillingSegments(r.Segments)
	if recCopy.Stopped {
		recCopy.markStopped(end)
	}
	recCopy.End = end
	if _, err := appendSpendRecord(f.spentLog(), recCopy, true); err != nil {
		if l.PendingSpends == nil {
			l.PendingSpends = map[string]*podRecord{}
		}
		if prev := l.PendingSpends[key]; prev == nil {
			l.PendingSpends[key] = clonePodRecord(&recCopy)
		} else {
			mergePendingSpendRecord(prev, &recCopy, end)
		}
		r.End = end
		delete(l.Pods, key)
		if r.PendingID != "" {
			delete(l.Pending, r.PendingID)
		}
		f.pruneUnflushedPod(key, r.PendingID)
		return &spendJournalWriteError{err: err}
	}
	r.End = end
	delete(l.Pods, key)
	if l.PendingSpends != nil {
		delete(l.PendingSpends, key)
	}
	f.pruneUnflushedPendingSpend(key, r.PendingID)
	return nil
}

// spent is about what was spent since a moment: deduplicated ended pods from spent.jsonl,
// staged terminal pods awaiting journal flush in l.PendingSpends, live pods not yet retired,
// and unresolved pending worker reservations not already retired.
func (f *Fleet) spent(l *ledger, since time.Time) (float64, error) {
	return f.spentFor(l, since, nil)
}

// spentFor computes UTC spend since `since`, conservatively charging any stopped ledger contract
// whose current provider status could not be confirmed (`unconfirmed[key]`) at its compute rate
// over the unobserved [StoppedSeen, now] interval without mutating fleet.json on disk.
func (f *Fleet) spentFor(l *ledger, since time.Time, unconfirmed map[string]bool) (float64, error) {
	now := f.now()
	sum, err := f.readSpentSummary()
	if err != nil {
		return 0, err
	}
	total := 0.0
	for _, r := range sum.records {
		rc := r
		if rc.ID != "" {
			ck := ledgerKey(rc.market(), rc.ID)
			if l != nil && l.RetiredTransfers[ck] != nil {
				attrAt := now
				if !rc.End.IsZero() && attrAt.After(rc.End) {
					attrAt = rc.End
				}
				ts := rc.transferState().clone()
				if ts.mergeState(*l.RetiredTransfers[ck], rc.FixedCostEstimated, "gone", rc.Start, attrAt) {
					rc.setTransferState(ts)
				}
			}
			if days := f.mergedDatedFor(l, rc.market(), rc.ID); len(days) > 0 {
				ts := rc.transferState().clone()
				if ts.mergeDatedCharges(days, rc.Start, now) {
					rc.setTransferState(ts)
				}
			}
		}
		total += rc.dollarsBetween(since, now)
	}
	pendingSpendsByContract := map[string]bool{}
	pendingSpendsByPendingID := map[string]bool{}
	for _, r := range l.PendingSpends {
		if r == nil {
			continue
		}
		if r.ID != "" {
			ck := ledgerKey(r.market(), r.ID)
			if _, retired := sum.byContract[ck]; retired {
				continue
			}
			pendingSpendsByContract[ck] = true
		}
		if r.PendingID != "" {
			pendingSpendsByPendingID[r.PendingID] = true
		}
		rc := *clonePodRecord(r)
		if rc.ID != "" {
			ck := ledgerKey(rc.market(), rc.ID)
			if l != nil && l.RetiredTransfers[ck] != nil {
				attrAt := now
				if !rc.End.IsZero() && attrAt.After(rc.End) {
					attrAt = rc.End
				}
				ts := rc.transferState().clone()
				if ts.mergeState(*l.RetiredTransfers[ck], rc.FixedCostEstimated, "gone", rc.Start, attrAt) {
					rc.setTransferState(ts)
				}
			}
			if days := f.mergedDatedFor(l, rc.market(), rc.ID); len(days) > 0 {
				ts := rc.transferState().clone()
				if ts.mergeDatedCharges(days, rc.Start, now) {
					rc.setTransferState(ts)
				}
			}
		}
		if rc.End.IsZero() {
			rc.End = now
		}
		total += rc.dollarsBetweenMode(since, now, true)
	}
	for key, r := range l.Pods {
		if r == nil {
			continue
		}
		if r.ID != "" {
			ck := ledgerKey(r.market(), r.ID)
			if _, retired := sum.byContract[ck]; retired || pendingSpendsByContract[ck] {
				continue
			}
		}
		rc := *r
		rc.Segments = cloneBillingSegments(r.Segments)
		if rc.ID != "" {
			if days := f.mergedDatedFor(l, rc.market(), rc.ID); len(days) > 0 {
				ts := rc.transferState().clone()
				if ts.mergeDatedCharges(days, rc.Start, now) {
					rc.setTransferState(ts)
				}
			}
		}
		if unconfirmed[key] && rc.Stopped {
			rc.markLiveAt(now, time.Time{})
		}
		rc.End = now
		total += rc.dollarsBetweenMode(since, now, false)
	}
	seenPendingCandidates := map[string]bool{}
	pendingKeys := make([]string, 0, len(l.Pending))
	for id := range l.Pending {
		pendingKeys = append(pendingKeys, id)
	}
	sort.Strings(pendingKeys)
	for _, id := range pendingKeys {
		pr := l.Pending[id]
		if pr == nil || sum.byPendingID[pr.ID] || pendingSpendsByPendingID[pr.ID] {
			continue
		}
		total += pr.dollarsBetween(since, now)
		estOffsetRem := 0.0
		if pr.FixedCostEstimated && validRate(pr.FixedCost) && !pr.Created.IsZero() && !pr.Created.Before(since) && !pr.Created.After(now) {
			estOffsetRem = pr.FixedCost
		}
		for _, cid := range pr.CandidateIDs {
			if cid == "" {
				continue
			}
			ck := ledgerKey(pr.Market, cid)
			if seenPendingCandidates[ck] || pendingSpendsByContract[ck] || l.Pods[ck] != nil {
				continue
			}
			if _, retired := sum.byContract[ck]; retired {
				continue
			}
			seenPendingCandidates[ck] = true
			var ts transferState
			if l != nil && l.RetiredTransfers[ck] != nil {
				ts = l.RetiredTransfers[ck].clone()
			}
			if days := f.mergedDatedFor(l, pr.Market, cid); len(days) > 0 {
				ts.mergeDatedCharges(days, pr.Created, now)
			}
			if candDollars := ts.dollarsBetween(0, false, pr.Created, since, now, true); candDollars > 0 {
				if estOffsetRem > 0 {
					offset := min(estOffsetRem, candDollars)
					candDollars -= offset
					estOffsetRem -= offset
				}
				total += candDollars
			}
		}
	}
	if l != nil && len(l.RetiredTransfers) > 0 {
		rtKeys := make([]string, 0, len(l.RetiredTransfers))
		for ck := range l.RetiredTransfers {
			rtKeys = append(rtKeys, ck)
		}
		sort.Strings(rtKeys)
		for _, ck := range rtKeys {
			if seenPendingCandidates[ck] || pendingSpendsByContract[ck] || l.Pods[ck] != nil {
				continue
			}
			if _, retired := sum.byContract[ck]; retired {
				continue
			}
			rts := l.RetiredTransfers[ck]
			if rts == nil {
				continue
			}
			ts := rts.clone()
			mkt, cid, ok := strings.Cut(ck, ":")
			if !ok {
				mkt, cid = "runpod", ck
			}
			baseStart := rts.Start
			if baseStart.IsZero() {
				baseStart = rts.RecordedAt
			}
			if days := f.mergedDatedFor(l, mkt, cid); len(days) > 0 {
				ts.mergeDatedCharges(days, baseStart, now)
			}
			total += ts.dollarsBetween(0, false, baseStart, since, now, true)
		}
	}
	return total, nil
}

func startOfDay(t time.Time) time.Time {
	t = t.UTC()
	return time.Date(t.Year(), t.Month(), t.Day(), 0, 0, 0, 0, time.UTC)
}

// --- looking -------------------------------------------------------------------------------------

// View is one look at everything: the work, the pool and its machines, and the money.
type View struct {
	Work                   *Work
	Workers                []*Worker
	Ledger                 *ledger
	LiveRentals            []*Rental           // deduplicated live fleet worker contracts (one per unique market/id)
	PendingRents           []*pendingRent      // unresolved pending worker create reservations
	OrphanRentals          []*Rental           // fleet ledger contracts whose key is no longer in f.keys
	UnknownRateKeys        map[string]string   // live contracts / pending reservations with no known positive hourly rate
	UnconfirmedKeys        map[string]bool     // ledger contracts whose current provider status could not be confirmed (outage/lookup error)
	MarketKnownIDs         map[string][]string // all non-gone contract IDs listed per market (including unowned on shared accounts)
	AnsweredMarkets        map[string]bool     // markets whose Rentals listing succeeded during this look
	Hourly                 float64             // dollars an hour, every live contract + pending create + active examiner together
	Today                  float64             // about what has been spent today (UTC), including any active examiner
	ExaminerLive           int                 // 1 when an ephemeral examiner GPU is active, else 0
	ExaminerHourly         float64             // active examiner's hourly rate (included in Hourly)
	ExaminerAccrued        float64             // active examiner's accrued spend today (included in Today)
	ExaminerReservedHourly float64             // hourly headroom held back for a required examiner not yet rented
}

func unknownRateLabel(market, id, handle string) string {
	name := handle
	if name == "" {
		name = id
	}
	if market == "" {
		return name
	}
	if name != id && id != "" {
		return fmt.Sprintf("%s (%s on %s)", name, id, marketTitle(market))
	}
	return fmt.Sprintf("%s on %s", name, marketTitle(market))
}

func (v *View) noteUnknownRate(key, label string) {
	if v == nil || key == "" {
		return
	}
	if v.UnknownRateKeys == nil {
		v.UnknownRateKeys = map[string]string{}
	}
	v.UnknownRateKeys[key] = label
}

func (v *View) hourlyUnknown() bool {
	return v != nil && len(v.UnknownRateKeys) > 0
}

func (v *View) unknownRateSummary() string {
	if v == nil || len(v.UnknownRateKeys) == 0 {
		return ""
	}
	labels := make([]string, 0, len(v.UnknownRateKeys))
	for _, lbl := range v.UnknownRateKeys {
		labels = append(labels, lbl)
	}
	sort.Strings(labels)
	return strings.Join(labels, ", ")
}

func (r *Rental) replicaCount() int {
	if r == nil {
		return 0
	}
	if r.Replicas > 1 {
		return r.Replicas
	}
	return 1
}

func (v *View) liveWorkerCount() int {
	if v == nil {
		return 0
	}
	n := len(v.PendingRents)
	for _, r := range v.LiveRentals {
		n += r.replicaCount()
	}
	return n
}

func (v *View) totalLiveCount() int {
	if v == nil {
		return 0
	}
	return v.liveWorkerCount() + v.ExaminerLive
}

func (v *View) liveWorkerHourly() float64 {
	if v == nil {
		return 0
	}
	return max(0, v.Hourly-v.ExaminerHourly)
}

// extraWorkerLiveCount is the number of live worker contracts or pending reservations beyond
// each Worker's single primary slot (e.g. duplicate live contracts sharing one handle, multiple
// pending creates on one handle, or live contracts whose key was revoked).
func (w *Worker) liveSlots() int {
	if w == nil {
		return 0
	}
	if w.Rental != nil && (w.Rental.live() || w.Rental.Unconfirmed) {
		return w.Rental.replicaCount()
	}
	if w.Rental == nil && w.Pending != nil {
		return 1
	}
	return 0
}

func (v *View) extraWorkerLiveCount() int {
	if v == nil {
		return 0
	}
	primary := 0
	for _, w := range v.Workers {
		primary += w.liveSlots()
	}
	return max(0, v.liveWorkerCount()-primary)
}

func (v *View) addLiveRental(r *Rental) {
	if v == nil || r == nil || !r.live() {
		return
	}
	if r.ID != "dry-run" {
		key := ledgerKey(r.Market, r.ID)
		for _, existing := range v.LiveRentals {
			if existing.ID != "dry-run" && ledgerKey(existing.Market, existing.ID) == key {
				return
			}
		}
	}
	v.LiveRentals = append(v.LiveRentals, r)
}

func (v *View) removeLiveRental(market, id string) {
	if v == nil {
		return
	}
	key := ledgerKey(market, id)
	out := v.LiveRentals[:0]
	for _, existing := range v.LiveRentals {
		if ledgerKey(existing.Market, existing.ID) != key {
			out = append(out, existing)
		}
	}
	v.LiveRentals = out
	delete(v.UnknownRateKeys, key)
	delete(v.UnconfirmedKeys, key)
}

func (f *Fleet) examinerSnapshot() (live int, hourly float64, accrued float64, err error) {
	return f.examinerSnapshotFor(nil)
}

func (f *Fleet) extraExaminersFor(l *ledger) []ExaminerInstance {
	merged := map[string]ExaminerInstance{}
	if l != nil {
		for id, inst := range l.Examiners {
			if id != "" && inst != nil {
				merged[id] = *inst
			}
		}
	}
	for id, inst := range f.listedExaminers {
		if id == "" {
			continue
		}
		if prev, ok := merged[id]; ok {
			merged[id] = mergeExaminerInstance(prev, inst)
		} else {
			merged[id] = inst
		}
	}
	if len(merged) == 0 {
		return nil
	}
	ids := make([]string, 0, len(merged))
	for id := range merged {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	out := make([]ExaminerInstance, 0, len(ids))
	for _, id := range ids {
		out = append(out, merged[id])
	}
	return out
}

func (f *Fleet) examinerSnapshotFor(l *ledger) (live int, hourly float64, accrued float64, err error) {
	now := f.now()
	datedFor := func(id string) map[string]dayTransferCharge {
		return f.mergedDatedFor(l, "vast", id)
	}
	resolveLabel := func(label string) string {
		return f.resolveExaminerLabelFor(l, label)
	}
	extra := f.extraExaminersFor(l)
	if f.examiner != nil {
		return f.examiner.ActiveSnapshotWithDatedResolvedExtra(now, datedFor, resolveLabel, extra)
	}
	return activeExaminerFromDiskWithDatedResolvedExtra(f.o.Home, now, f.o.Examiner.Timeout, f.o.Examiner.MaxPrice, datedFor, resolveLabel, extra)
}

// seeStart notes how long a machine took to first ask for work, if it was seen before it had.
func (f *Fleet) seeStart(w *Worker) {
	if f.starting == nil {
		f.starting = map[string]bool{}
	}
	id := ledgerKey(w.Rental.Market, w.Rental.ID)
	if w.Machine == nil || w.Machine.LastSeen < w.Rental.Created.Unix() {
		f.starting[id] = true
		return
	}
	if f.starting[id] {
		delete(f.starting, id)
		f.noteBoot(id, time.Unix(w.Machine.LastSeen, 0).Sub(w.Rental.Created))
	}
}

// refresh reads the markets' keys, and which markets are armed, again: a key added or a
// market armed since the last look counts now. A market whose settings are as they were keeps
// its client, and what the client has learned.
func (f *Fleet) refresh() error {
	a, err := readArming(f.o.Home)
	if err != nil {
		return err
	}
	f.arming = a
	if f.fixed {
		return nil
	}
	creds, err := readCredentials(f.o.Credentials)
	if err != nil {
		return err
	}
	had := map[string]Market{}
	for _, m := range f.markets {
		had[m.Name()] = m
	}
	seen := map[string]string{}
	f.markets, f.off = nil, map[string]string{}
	for _, name := range marketOrder {
		sig := name + "|" + f.o.Cloud
		for _, k := range credentialNames {
			if strings.HasPrefix(k, strings.ToUpper(name)+"_") {
				sig += "|" + creds[k]
			}
		}
		m := had[name]
		if m == nil || f.keysSeen[name] != sig {
			var why string
			if m, why = openMarket(f.o, name, creds); m == nil {
				f.off[name] = why
				continue
			}
		}
		f.markets, seen[name] = append(f.markets, m), sig
	}
	f.keysSeen = seen
	return nil
}

// market is the client of a market a key is found for; nil when there is none.
func (f *Fleet) market(name string) Market {
	for _, m := range f.markets {
		if m.Name() == name {
			return m
		}
	}
	return nil
}

// runpod is RunPod's own client, for what only RunPod does here (logs, ssh).
func (f *Fleet) runpod() *RunPod {
	if m, ok := f.market("runpod").(*runpodMarket); ok {
		return m.rp
	}
	return nil
}

// armed says whether machines may be rented on a market.
func (f *Fleet) armed(name string) bool {
	if f.arming == nil {
		return name == "runpod"
	}
	_, ok := f.arming.Armed[name]
	return ok
}

// armedHave is the markets machines may be rented on, as the start of a sentence: "RunPod
// has", "Vast.ai and RunPod have".
func (f *Fleet) armedHave() string {
	var names []string
	for _, m := range f.markets {
		if f.armed(m.Name()) {
			names = append(names, marketTitle(m.Name()))
		}
	}
	switch len(names) {
	case 0:
		return "No market armed has"
	case 1:
		return names[0] + " has"
	}
	return strings.Join(names[:len(names)-1], ", ") + " and " + names[len(names)-1] + " have"
}

// rentals are the machines on every market a key is found for, and which markets answered. A
// market that does not answer is passed over only when nothing may be rented on it and the
// record has nothing there: otherwise its machines could not be told from free keys, and a
// key could be rented twice.
func (f *Fleet) rentals(ctx context.Context, l *ledger) ([]Rental, map[string]bool, error) {
	spentSum, err := f.readSpentSummary()
	if err != nil {
		return nil, nil, err
	}
	recorded := map[string]int{}
	for _, r := range l.Pods {
		if r == nil || spentSum.hasContract(r.market(), r.ID) {
			continue
		}
		recorded[r.market()]++
	}
	for _, pr := range l.Pending {
		if pr != nil && pr.Market != "" && !spentSum.byPendingID[pr.ID] {
			recorded[pr.Market]++
		}
	}
	for _, name := range marketOrder {
		if n := recorded[name]; n > 0 && f.market(name) == nil {
			return nil, nil, fmt.Errorf("%d machines on %s are in the record (%s), but there is no key for it: %s",
				n, marketTitle(name), filepath.Join(f.o.Home, "fleet.json"), f.off[name])
		}
	}
	answered := map[string]bool{}
	fetchedAt := map[string]time.Time{}
	var all []Rental
	for _, m := range f.markets {
		reqStart := f.now()
		rs, err := m.Rentals(ctx)
		if err != nil {
			// Its machines are taken to be as the record has them, so that their keys are not
			// rented again; nothing of it is retired until it answers.
			if recorded[m.Name()] > 0 {
				f.say("%s did not say what it has rented (%v): its %d machines are taken to be as they were", marketTitle(m.Name()), err, recorded[m.Name()])
				all = append(all, recordedRentals(l, m.Name(), spentSum)...)
			}
			continue
		}
		answered[m.Name()] = true
		fetchedAt[m.Name()] = reqStart
		all = append(all, rs...)
	}
	f.rentalsFetchedAt = fetchedAt
	return all, answered, nil
}

func recordedRental(r *podRecord, status string) Rental {
	state := "running"
	if r.Stopped {
		state = "stopped"
	}
	cost := r.Cost
	if !validRate(cost) {
		cost = 0
	}
	return Rental{
		Market: r.market(), ID: r.ID, Name: r.Handle, Host: r.Host, Card: r.GPU, Replicas: r.Replicas,
		Price: cost, BillablePrice: r.SpendRate, HasBillablePrice: r.HasSpendRate,
		DiskCost: r.DiskCost, DiskCostUnknown: r.DiskCostUnknown, TransferCost: r.TransferCost,
		FixedCost: r.FixedCost, FixedCostEstimated: r.FixedCostEstimated,
		ObservedTransferCost: r.ObservedTransferCost, TransferObserved: r.TransferObserved,
		ObservedTransferDown: r.ObservedTransferDown, TransferDownObserved: r.TransferDownObserved, TransferDownUnpriced: r.TransferDownUnpriced,
		ObservedTransferUp: r.ObservedTransferUp, TransferUpObserved: r.TransferUpObserved, TransferUpUnpriced: r.TransferUpUnpriced,
		ObservedTransferTotal: r.ObservedTransferTotal, TransferTotalObserved: r.TransferTotalObserved, TransferTotalUnpriced: r.TransferTotalUnpriced,
		PartialRate: r.PartialCost, State: state, Offline: r.Stopped && r.Offline, Status: status, Created: r.Start, Terminating: r.Terminating, Unconfirmed: true,
	}
}

// recordedRentals are a market's machines as the record has them, live, excluding contracts
// already durably retired in spent.jsonl.
func recordedRentals(l *ledger, market string, spentSum *spentSummary) []Rental {
	var out []Rental
	for _, r := range l.Pods {
		if r != nil && r.market() == market && !spentSum.hasContract(r.market(), r.ID) {
			out = append(out, recordedRental(r, "as recorded"))
		}
	}
	return out
}

func (f *Fleet) look(ctx context.Context) (*View, error) {
	return f.lookWithOptions(ctx, true, true)
}

func (f *Fleet) lookWith(ctx context.Context, syncBilling bool) (*View, error) {
	return f.lookWithOptions(ctx, syncBilling, true)
}

func (f *Fleet) lookWithOptions(ctx context.Context, syncBilling, syncExaminers bool) (*View, error) {
	return f.lookWithOptionsMode(ctx, syncBilling, syncExaminers, false)
}

func (f *Fleet) lookWithOptionsMode(ctx context.Context, syncBilling, syncExaminers, allowCoordinatorFailure bool) (*View, error) {
	var work *Work
	if f.st == nil {
		if !allowCoordinatorFailure {
			return nil, errors.New("Stet coordinator client is not configured")
		}
		work = &Work{}
	} else {
		var err error
		work, err = f.st.work(ctx, f.op)
		if err != nil {
			if !allowCoordinatorFailure {
				return nil, err
			}
			f.say("coordinator unavailable (%v); continuing forced shutdown without job status", err)
			work = &Work{}
		} else {
			f.onePass = !baselinesWanted(work)
			if work.LeaseSeconds > 0 {
				f.lease = time.Duration(work.LeaseSeconds) * time.Second
			}
		}
	}
	if err := f.refresh(); err != nil {
		return &View{Work: work}, err
	}
	l, err := f.readLedger()
	if err != nil {
		return &View{Work: work}, err
	}
	rentals, answered, err := f.rentals(ctx, l)
	if err != nil {
		return &View{Work: work, Ledger: l}, err
	}
	var noteErr error
	if rentals, noteErr = f.noteWithOptions(ctx, l, rentals, answered, syncBilling, syncExaminers); noteErr != nil && !isSpendJournalWriteOnly(noteErr) {
		return &View{Work: work, Ledger: l}, noteErr
	}
	spentSum, _ := f.readSpentSummaryWithPending(l)
	v := &View{Work: work, Ledger: l, MarketKnownIDs: map[string][]string{}, AnsweredMarkets: answered}
	asked := false
	live := map[string]bool{}
	knownHandles := map[string]bool{}
	for _, k := range f.keys {
		knownHandles[k.Handle] = true
	}
	// Record every live, stopped, or gone rental ID seen on each market (including unowned or
	// already-expired contracts on shared accounts) so subsequent worker creates include them in
	// Launch.KnownIDs / pr.KnownIDs.
	marketSeen := map[string]map[string]bool{}
	for i := range rentals {
		p := &rentals[i]
		if p.Market == "" || p.ID == "" || (!p.live() && p.State != "stopped" && p.State != "gone" && p.State != "ended") {
			continue
		}
		if marketSeen[p.Market] == nil {
			marketSeen[p.Market] = map[string]bool{}
		}
		if !marketSeen[p.Market][p.ID] {
			marketSeen[p.Market][p.ID] = true
			v.MarketKnownIDs[p.Market] = append(v.MarketKnownIDs[p.Market], p.ID)
		}
	}
	for mName := range v.MarketKnownIDs {
		sort.Strings(v.MarketKnownIDs[mName])
	}
	// Deduplicate all rentals by exact (market, contract ID) so capacity and hourly spend are
	// counted once per live contract ID even when multiple contracts share a single handle.
	byKey := map[string]*Rental{}
	var orderKeys []string
	for i := range rentals {
		p := &rentals[i]
		key := ledgerKey(p.Market, p.ID)
		prev := byKey[key]
		if prev == nil {
			byKey[key] = p
			orderKeys = append(orderKeys, key)
		} else if betterRental(prev, p) {
			byKey[key] = p
		}
	}
	// Defense-in-depth: ensure any tracked ledger pod absent from rentals is still accounted for.
	podKeys := make([]string, 0, len(l.Pods))
	for key := range l.Pods {
		podKeys = append(podKeys, key)
	}
	sort.Strings(podKeys)
	for _, key := range podKeys {
		if _, ok := byKey[key]; !ok && l.Pods[key] != nil {
			rr := recordedRental(l.Pods[key], "as recorded")
			byKey[key] = &rr
			orderKeys = append(orderKeys, key)
		}
	}
	byHandle := map[string][]*Rental{}
	for _, key := range orderKeys {
		p := byKey[key]
		if p == nil || (spentSum != nil && spentSum.hasContract(p.Market, p.ID)) {
			continue
		}
		if !p.live() && p.State != "stopped" {
			continue
		}
		rec := l.Pods[key]
		h := owner(l, p)
		if !knownHandles[h] && rec == nil {
			continue
		}
		if rec != nil {
			reconcileRentalRateAt(rec, p, f.now())
			if rec.Terminating {
				p.Terminating = true
			}
			if p.Host == "" && rec.Host != "" {
				p.Host = rec.Host
			}
		}
		if p.Unconfirmed {
			if v.UnconfirmedKeys == nil {
				v.UnconfirmedKeys = map[string]bool{}
			}
			v.UnconfirmedKeys[key] = true
		}
		if p.live() || p.Unconfirmed {
			// When provider listing/lookup could not confirm a stopped contract's current status,
			// conservatively reserve its slot and running compute rate until status is confirmed.
			v.LiveRentals = append(v.LiveRentals, p)
			if validRate(p.Price) {
				v.Hourly += p.Price
			}
			if !validRate(p.Price) || p.PartialRate {
				v.noteUnknownRate(key, unknownRateLabel(p.Market, p.ID, h))
			}
		} else if p.State == "stopped" {
			if !p.Offline {
				diskRate := p.DiskCost
				if rec != nil && rec.stoppedHourlyRate() > diskRate {
					diskRate = rec.stoppedHourlyRate()
				}
				if validRate(diskRate) {
					v.Hourly += diskRate
				} else if p.DiskCostUnknown || (rec != nil && rec.DiskCostUnknown) {
					v.noteUnknownRate(key, unknownRateLabel(p.Market, p.ID, h))
				}
			}
		}
		if knownHandles[h] {
			byHandle[h] = append(byHandle[h], p)
		} else {
			v.OrphanRentals = append(v.OrphanRentals, p)
		}
	}
	pendingByHandle := map[string][]*pendingRent{}
	if len(l.Pending) > 0 {
		pkeys := make([]string, 0, len(l.Pending))
		for id := range l.Pending {
			pkeys = append(pkeys, id)
		}
		sort.Strings(pkeys)
		for _, id := range pkeys {
			pr := l.Pending[id]
			if pr == nil || (spentSum != nil && spentSum.byPendingID[pr.ID]) {
				continue
			}
			v.PendingRents = append(v.PendingRents, pr)
			if validRate(pr.Cost) {
				v.Hourly += pr.Cost
			} else {
				v.noteUnknownRate("pending:"+pr.ID, unknownRateLabel(pr.Market, pr.ID, pr.Handle))
			}
			pendingByHandle[pr.Handle] = append(pendingByHandle[pr.Handle], pr)
		}
	}
	for _, k := range f.keys {
		w := &Worker{Key: k, Machine: work.machine(k.Handle)}
		// Prefer the newest live contract for dispatch (or newest stopped contract when none is
		// live), keeping every additional contract sharing this handle in ExtraRentals so all
		// live contracts count toward capacity/spend and stopped duplicates are cleaned up.
		list := byHandle[k.Handle]
		rentalRank := func(r *Rental) int {
			if (r.State == "running" || r.State == "starting") && !r.Unconfirmed {
				return 3
			}
			if r.Unconfirmed {
				return 2
			}
			if r.State == "unknown" {
				return 1
			}
			return 0
		}
		sort.SliceStable(list, func(i, j int) bool {
			ri, rj := rentalRank(list[i]), rentalRank(list[j])
			if ri != rj {
				return ri > rj
			}
			if list[i].Terminating != list[j].Terminating {
				return !list[i].Terminating
			}
			if !list[i].Created.Equal(list[j].Created) {
				return list[i].Created.After(list[j].Created)
			}
			return list[i].ID > list[j].ID
		})
		if len(list) > 0 {
			w.Rental = list[0]
			if len(list) > 1 {
				w.ExtraRentals = list[1:]
			}
		}
		if ps := pendingByHandle[k.Handle]; len(ps) > 0 {
			w.Pending = ps[0]
		}
		if w.Rental != nil {
			if rec := l.Pods[ledgerKey(w.Rental.Market, w.Rental.ID)]; rec != nil {
				if !validRate(w.Rental.Price) && validRate(rec.Cost) {
					w.Rental.Price = rec.Cost
				}
				w.Plan = rec.Grades
				if !rec.Asked && w.Machine != nil && w.Machine.LastSeen >= w.Rental.Created.Unix() {
					rec.Asked, asked = true, true
					detail := fmt.Sprintf("first asked for work %s after it was rented", time.Unix(w.Machine.LastSeen, 0).Sub(w.Rental.Created).Round(time.Second))
					if w.Machine.Harness != "" {
						detail += ", running stet " + w.Machine.Harness
					}
					f.event(w.Rental, k.Handle, "asked", detail)
				}
				if why, no := w.Machine.refusedCurators(w.Rental.Created); no && rec.Curators {
					w.NoCurators = why
					if rec.Refused == "" {
						rec.Refused, asked = why, true
						f.noCurators(w.Rental, rec, why)
					}
				}
				if !rec.Curators {
					w.GradeOnly = true
				}
			}
			if w.NoCurators != "" || (w.Machine != nil && w.Machine.Curators != nil && !*w.Machine.Curators && w.Machine.LastSeen >= w.Rental.Created.Unix()) {
				w.GradeOnly = true
			}
			w.Grace, w.Speed = f.grace(w.Rental.Market), f.speedOf(w.Rental.Card)
			if m := f.market(w.Rental.Market); m != nil && !m.Caps().SelfEnd {
				w.Silence = quietWithoutSelfEnd
			}
			if f.stillInstalling(ctx, w, f.now()) {
				w.Grace *= 2
			}
		}
		if w.Rental != nil && w.Rental.live() && w.Rental.State != "unknown" {
			f.seeStart(w)
		}
		if window := earlyWindow(work); w.Rental != nil && window > 0 {
			// The latest a machine of its kind could be rented and still start its grades as
			// the server's window opens for it: the most it may hold, trained one after another,
			// ending within the window of the first exam. One waiting for work before then waits
			// only to spend.
			if due := f.firstExamDue(work); !due.IsZero() {
				o := Offer{Market: w.Rental.Market, Card: w.Rental.Card}
				p, _ := f.pass(o.Card)
				chain := f.lead(o) - sitting + time.Duration(max(work.EarlyGradesPerMachine-1, 0))*p
				w.Window = due.Add(-window - chain)
			}
		}
		if w.Rental != nil {
			f.watch(w, f.now())
		}
		for _, p := range list {
			live[ledgerKey(p.Market, p.ID)] = true
		}
		v.Workers = append(v.Workers, w)
	}
	f.forget(live)
	if asked {
		if err := f.writeLedger(l); err != nil {
			return v, errors.Join(noteErr, err)
		}
	}
	if v.Today, err = f.spentFor(l, startOfDay(f.now()), v.UnconfirmedKeys); err != nil {
		return v, errors.Join(noteErr, err)
	}
	if syncExaminers {
		if err := f.syncExaminerView(v); err != nil {
			return v, errors.Join(noteErr, err)
		}
		v.Today += v.ExaminerAccrued
	}
	return v, noteErr
}

// syncExaminerView refreshes v's examiner slot count, hourly rate, unknown/partial rate gates,
// and accrued spend from current examiner state + fleet examiner inventory, keeping v.Hourly
// consistent with any worker/pending/dry-run hourly totals already in v.
func (f *Fleet) syncExaminerView(v *View) error {
	if v == nil || v.Ledger == nil {
		return nil
	}
	exLive, exHourly, exAccrued, err := f.examinerSnapshotFor(v.Ledger)
	if err != nil {
		return err
	}
	v.Hourly = max(0, v.Hourly-v.ExaminerHourly) + exHourly
	v.ExaminerLive, v.ExaminerHourly, v.ExaminerAccrued = exLive, exHourly, exAccrued
	if v.ExaminerLive > 0 {
		// An owned examiner is now actively accounted for in v.Hourly via exHourly; clear any
		// pre-rental reserved examiner headroom so the same examiner is never double-counted.
		v.ExaminerReservedHourly = 0
	}
	for key := range v.UnknownRateKeys {
		if strings.HasPrefix(key, "examiner:") {
			delete(v.UnknownRateKeys, key)
		}
	}
	// Mirror worker unknown/partial rate gating for live/stopped owned examiners outside
	// examiner.json (or lacking a known full launch rate in examiner.json) so incomplete rates
	// never bypass --max-hourly.
	exStForRate, exErr := f.examinerStateForBudget()
	if exErr != nil {
		return exErr
	}
	pendingExIDs := map[string]bool{}
	if exStForRate != nil {
		for _, p := range exStForRate.PendingSpends {
			if p.ID != "" {
				pendingExIDs[p.ID] = true
			}
		}
	}
	for _, ex := range f.extraExaminersFor(v.Ledger) {
		if ex.ID == "" || ex.State == "ended" || ex.State == "gone" || pendingExIDs[ex.ID] || spentHasExaminer(f.o.Home, ex.ID) {
			continue
		}
		savedHasFullRate := false
		if exStForRate != nil {
			if (exStForRate.InstanceID == ex.ID || (exStForRate.PendingRent && f.resolveExaminerLabelFor(v.Ledger, exStForRate.ReservedLabel) == ex.ID)) &&
				validRate(exStForRate.Price) {
				savedHasFullRate = true
			} else if u, ok := findUnresolved(exStForRate.Unresolved, ex.ID); ok && validRate(u.Price) && !u.PartialRate {
				savedHasFullRate = true
			}
		}
		if ex.State == "running" || ex.State == "starting" || ex.State == "unknown" || ex.Unconfirmed {
			if !validRate(ex.Price) || ex.RateConflict || (ex.PartialRate && !savedHasFullRate) {
				v.noteUnknownRate("examiner:"+ex.ID, unknownRateLabel("vast", ex.ID, ex.Label))
			}
		} else if ex.Stopped && !ex.Offline {
			if !validRate(ex.DiskCost) && ex.DiskCostUnknown {
				v.noteUnknownRate("examiner:"+ex.ID, unknownRateLabel("vast", ex.ID, ex.Label))
			}
		}
	}
	return nil
}

// --- renting and ending --------------------------------------------------------------------------

// Not the kinds a grade can be trusted to: those without bf16 (before Ampere), slices of
// one GPU shared with others, a laptop's, and makers other than NVIDIA (grades are taken on
// CUDA).
var unfitGPU = regexp.MustCompile(`(?i)V100|\bT4\b|P100|P40|\bP4\b|K80|M60|Quadro|RTX\s*20[5-9]\d|TITAN|GTX|MIG|Laptop`)

// quietWithoutSelfEnd is how long a machine on a market where it cannot end itself may say
// nothing, holding no job, before it is ended: a stet waiting for work asks far more often.
const quietWithoutSelfEnd = 5 * time.Minute

// need is what every machine rented must have.
func (f *Fleet) need() Need {
	return Need{MinGPUMemGB: f.o.MinGPUMemory, MinCPUs: f.o.MinCPU, MinRAMGB: f.o.MinRAM, DiskGB: f.o.Disk, MinCUDA: f.o.MinCUDA}
}

// graderDisk is the disk a machine that only grades needs, GB: stet and its libraries (~5.4 GB),
// student weights (~1.2 GB), and a round's corpus (~4.8 GB), with headroom for uv cache and
// multiple cached rounds. --disk (default 120 GB) is for machines that run curators too, which
// keep 80 GB free.
const graderDisk = 35

// defaultLease is the assumed server job lease (STET_LEASE) when /admin/work omits lease_seconds,
// and leaseMargin is the headroom kept for corpus download, SFT probe, and exam sitting on top of
// two training passes (baseline + candidate).
const (
	defaultLease = 5 * time.Hour
	leaseMargin  = 30 * time.Minute
)

// curators says whether machines on a market may run curators: on RunPod, and where a probe
// showed stet's container sandbox to hold and curators were let run there (markets.json).
func (f *Fleet) curators(market string) bool {
	if m := f.market(market); m != nil && m.Caps().Curators {
		return true
	}
	if f.arming != nil {
		_, ok := f.arming.Curators[market]
		return ok
	}
	return false
}

// needFor is what a machine on a market must have for its role: grade-only rentals (or markets
// where stet's container sandbox is not known to hold) need only a grader's disk (35 GB) and
// grading VRAM floor; curator rentals need the full curator disk and curator VRAM floor.
func (f *Fleet) needFor(m Market, curators bool) Need {
	n := f.need()
	if !curators || !f.curators(m.Name()) {
		n.DiskGB = min(n.DiskGB, graderDisk)
		n.Curators = false
	} else {
		n.Curators = true
		if f.o.MinCuratorGPUMemory > 0 {
			n.MinGPUMemGB = max(n.MinGPUMemGB, f.o.MinCuratorGPUMemory)
		}
	}
	return n
}

// needOn is the curator-capable market requirement (or grader disk where curators cannot run).
func (f *Fleet) needOn(m Market) Need {
	return f.needFor(m, true)
}

// unfitReason explains why an offer's GPU cannot be trusted with a grade, hold one, or finish a
// two-pass baseline grade inside the server's job lease, or returns "" when it is eligible.
func (f *Fleet) unfitReason(c Offer) string {
	if cc, blocked := blockedRegion(c.Region); blocked {
		return fmt.Sprintf("blocked country/region %s (%q)", cc, c.Region)
	}
	if c.Maker != "NVIDIA" {
		return fmt.Sprintf("non-NVIDIA maker %q", c.Maker)
	}
	if c.MemoryGB < f.o.MinGPUMemory {
		return fmt.Sprintf("%d GB VRAM below --min-gpu-memory %d GB", c.MemoryGB, f.o.MinGPUMemory)
	}
	if unfitGPU.MatchString(c.Model) || unfitGPU.MatchString(c.Card) || unfitGPU.MatchString(c.Name) {
		return "unsupported GPU architecture/class (no native bf16 or unfit for grading)"
	}
	lease := f.lease
	if lease <= 0 {
		lease = defaultLease
	}
	p, _ := f.pass(c.Card)
	if 2*p+leaseMargin > lease {
		return fmt.Sprintf("too slow for %s job lease (estimated %s for two passes + %s margin)",
			lease.Round(time.Minute), (2*p + leaseMargin).Round(time.Minute), leaseMargin.Round(time.Minute))
	}
	return ""
}

// fits says whether an offer's GPU can be trusted with a grade, holds one, and is fast enough to
// finish a two-pass baseline grade inside the server's job lease.
func (f *Fleet) fits(c Offer) bool {
	return f.unfitReason(c) == ""
}

// offerName is an offer's card, with its market where that is not RunPod.
func offerName(o Offer) string {
	if o.Market == "runpod" || o.Market == "" {
		return o.Card
	}
	return o.Card + " on " + marketTitle(o.Market)
}

// choices are what to try, looked up afresh each time machines are rented: every fit kind of
// machine the armed markets have free now (with all, every market a key is found for), the
// fastest first, or with --cheapest the cheapest a grade first (the more trusted first where
// that is the same); or the fit ones among those named with --gpu, in that order, each cheapest
// first. For the organisers' bigger students (long), it is what a student costs on each kind that
// counts, under --long-max-price. With all, a market whose offers cannot be had is passed over and
// why is kept in offerErrs; otherwise that is an error.
func (f *Fleet) choices(ctx context.Context, long, all bool) ([]Offer, error) {
	return f.choicesFor(ctx, long, false, all)
}

func (f *Fleet) choicesFor(ctx context.Context, long, curators, all bool) ([]Offer, error) {
	key := offerKey{long: long, curators: curators}
	if got, ok := f.tickOffers[key]; ok && !all {
		return slices.Clone(got), nil
	}
	out, err := f.choicesNowFor(ctx, long, curators, all)
	if err == nil && !all && f.tickOffers != nil {
		f.tickOffers[key] = slices.Clone(out)
	}
	return out, err
}

// offersWithin is the most a market is waited for to say what it offers, its tries again
// included. Offers are asked before the machines that failed are ended, and what they held
// handed back: in round 10 RunPod's catalog took 4 minutes, four tries of a minute, while a
// machine its host had taken offline held 2 grades.
var offersWithin = 30 * time.Second

func (f *Fleet) choicesNow(ctx context.Context, long, all bool) ([]Offer, error) {
	return f.choicesNowFor(ctx, long, false, all)
}

func (f *Fleet) choicesNowFor(ctx context.Context, long, curators, all bool) ([]Offer, error) {
	if err := f.refresh(); err != nil {
		return nil, err
	}
	ceiling := f.maxPrice(long)
	var offers []Offer
	f.offerErrs = map[string]error{}
	asked := 0
	if f.offerSaid == nil {
		f.offerSaid = map[string]string{}
	}
	defer func() {
		// A market whose offers could not be had is passed over this time, and said once.
		if !all {
			for name, err := range f.offerErrs {
				if msg := fmt.Sprintf("%s's offers could not be had: %v", marketTitle(name), err); msg != f.offerSaid[name] {
					f.say("%s; renting on the other markets", msg)
					f.offerSaid[name] = msg
				}
			}
			for name := range f.offerSaid {
				if f.offerErrs[name] == nil {
					delete(f.offerSaid, name)
				}
			}
		}
	}()
	for _, m := range f.markets {
		if f.o.Market != "" && m.Name() != f.o.Market {
			continue
		}
		if !all && !f.armed(m.Name()) && !(m.Name() == f.o.Market && m.Caps().Rents) {
			continue
		}
		octx, cancel := context.WithTimeout(ctx, offersWithin)
		began := f.now()
		got, err := m.Offers(octx, f.needFor(m, curators || f.probe != ""))
		cancel()
		f.offersSeen(m.Name(), f.now().Sub(began), len(got), err)
		if err != nil {
			f.offerErrs[m.Name()] = err
			continue
		}
		asked++
		for _, o := range got {
			if !validRate(o.Price) {
				continue
			}
			if ceiling <= 0 || o.Price <= ceiling+1e-9 {
				offers = append(offers, o)
			}
		}
	}
	if asked == 0 && len(f.offerErrs) > 0 && !all {
		for _, err := range f.offerErrs {
			return nil, err // no market could say what it has
		}
	}
	rates := f.startRates()
	for i := range offers {
		offers[i].Rate = rates.of(offers[i])
	}
	sortOffers(offers)
	var out []Offer
	if len(f.o.GPUs) > 0 {
		seen := make([]bool, len(offers))
		var rejected []string
		seenRej := map[string]bool{}
		for _, want := range f.o.GPUs {
			for idx, c := range offers {
				if seen[idx] {
					continue
				}
				if strings.EqualFold(c.Model, want) || strings.EqualFold(c.Name, want) || strings.EqualFold(c.Card, want) {
					if reason := f.unfitReason(c); reason != "" {
						rkey := c.Card + ":" + reason
						if !seenRej[rkey] {
							seenRej[rkey] = true
							rejected = append(rejected, fmt.Sprintf("%s (%s)", offerName(c), reason))
						}
						continue
					}
					seen[idx] = true
					out = append(out, c)
				}
			}
		}
		if len(out) == 0 && len(rejected) > 0 && !all {
			f.say("ignoring ineligible --gpu %s: %s", strings.Join(f.o.GPUs, ","), strings.Join(rejected, "; "))
		}
		return out, nil
	}
	for _, c := range offers {
		if f.fits(c) {
			out = append(out, c)
		}
	}
	switch {
	case long:
		byStudent(out, f.speedOf)
	case f.o.Cheapest:
		byGrade(out, f.speedOf)
	default:
		byPace(out, f.speedOf)
	}
	return out, nil
}

// firstExamDue is when the first exam whose grades are wanted before it is due.
func (f *Fleet) firstExamDue(w *Work) time.Time {
	var due time.Time
	for _, r := range w.Rounds {
		if r.GradesEarly > 0 {
			if d := f.o.Policy.examDue(r, f.now()); !d.IsZero() && (due.IsZero() || d.Before(due)) {
				due = d
			}
		}
	}
	return due
}

// examPlan is what forExam knows of each kind: its lead and its pass as learned, and the most
// grades the server lets one machine hold before an exam.
func (f *Fleet) examPlan(w *Work) examPlan {
	pl := examPlan{lead: f.lead, pass: func(c Offer) time.Duration { p, _ := f.pass(c.Card); return p }}
	if w != nil {
		pl.most = w.EarlyGradesPerMachine
		pl.window = earlyWindow(w)
	}
	return pl
}

// earlyWindow is the server's window for early grades: what it says, or, from a server that
// lets a machine hold several (with the window), its 10 minutes when it does not say.
func earlyWindow(w *Work) time.Duration {
	switch {
	case w.EarlyWindowSeconds > 0:
		return time.Duration(w.EarlyWindowSeconds) * time.Second
	case w.EarlyGradesPerMachine > 1:
		return 10 * time.Minute
	}
	return 0
}

// nextGrades is how many grades before an exam a machine rented now for them is taken to take:
// that of the kind forExam would rent now, or, while it waits for a cheaper kind's time, the
// most one may hold. One when the server lets a machine hold only one, or nothing is wanted.
func (f *Fleet) nextGrades(ctx context.Context, w *Work) int {
	pl := f.examPlan(w)
	now := f.now()
	if pl.most <= 1 || f.o.Policy.earlyWanted(w, now) == 0 {
		return 1
	}
	var due time.Time
	for _, r := range w.Rounds {
		if f.o.Policy.early(r, now) > 0 {
			if d := f.o.Policy.examDue(r, now); due.IsZero() || d.Before(due) {
				due = d
			}
		}
	}
	gpus, err := f.choices(ctx, false, false)
	if err != nil || len(gpus) == 0 || due.IsZero() {
		return 1
	}
	left := due.Sub(now)
	if now := forExam(gpus, left, f.o.Settle, f.o.Every, pl); len(now) > 0 {
		return pl.grades(now[0], left)
	}
	return pl.most
}

// launchFor is what a machine is rented with for a worker key.
func (f *Fleet) launchFor(k *Key, site string) Launch {
	env := map[string]string{
		"STET_WORKER_KEY":   base64.StdEncoding.EncodeToString(k.file()),
		"STET_API":          f.st.api,
		"STET_INSTALL":      site + "/install.sh",
		"STET_IDLE_MINUTES": fmt.Sprint(f.o.Idle),
		"STET_WORKER_EDITS": map[bool]string{true: "1", false: "0"}[f.o.Edits],
	}
	if f.o.LongMinutes > 0 {
		env["STET_FARM_MAX_MINUTES"] = fmt.Sprint(f.o.LongMinutes)
	}
	return Launch{Name: k.Handle, Image: f.o.Image, Env: env, Script: workerScript, Need: f.need(), SSHKey: f.o.SSHKey}
}

// launch rents up to n machines on keys that have no pod, in the order chosen, within what
// may be spent an hour. It says what it did as it goes.
func (f *Fleet) launch(ctx context.Context, v *View, n, long, early, runs int, due time.Time) (int, error) {
	return f.launchExcluding(ctx, v, n, long, early, runs, due, nil)
}

func (f *Fleet) launchExcluding(ctx context.Context, v *View, n, long, early, runs int, due time.Time, excludeKeys map[string]bool) (int, error) {
	rented, err := f.launchExcludingRentals(ctx, v, n, long, early, runs, due, excludeKeys)
	return len(rented), err
}

func (f *Fleet) launchExcludingRentals(ctx context.Context, v *View, n, long, early, runs int, due time.Time, excludeKeys map[string]bool) ([]*Rental, error) {
	if n <= 0 {
		return nil, nil
	}
	if v.hourlyUnknown() {
		f.say("not renting another machine: live hourly spend is incomplete (%s has no reported hourly rate yet); waiting for provider rate", v.unknownRateSummary())
		return nil, nil
	}
	site, err := f.st.site(ctx)
	if err != nil {
		return nil, err
	}
	vouched, err := f.st.vouched(ctx, f.op)
	if err != nil {
		return nil, err
	}
	// The machines for the bigger students first, each chosen for what a student costs on
	// it; then those for grades taken before an exam, each kind just in time; then those to
	// run curators, only where they may run; then the rest. Each is the fastest first (or with
	// --cheapest, the cheapest a grade): with the exam posted at the draw (Season 2), a curator
	// machine's grades are wanted as soon as its runs are done, and the first four to take one
	// also measure the round's baseline, so its speed is the round's. In Season 1 it held a
	// grade until the exam and was the cheapest a grade; in Season 2's first round two RTX
	// 5070s rented so set its last 35 minutes, for no less a pass than a 5090's.
	long = min(long, n)
	early = min(early, n-long)
	runs = min(runs, n-long-early)
	grades := n - long - early - runs
	var rented []*Rental
	for _, batch := range []struct {
		n              int
		long, curators bool
		due            time.Time
		what           string
	}{{long, true, false, time.Time{}, "bigger students"}, {early, false, false, due, "early grades"}, {runs, false, true, time.Time{}, "curators"}} {
		got, err := f.launchSomeRentals(ctx, v, batch.n, batch.long, batch.curators, batch.due, site, vouched, batch.what, excludeKeys)
		rented = append(rented, got...)
		if err != nil {
			return rented, err
		}
		if batch.curators && len(got) < batch.n && v.Work != nil {
			// When 24 GB curator GPUs are scarce, pass unfilled curator slots to 12 GB+ graders
			// if grades or farm tasks are actually waiting, rather than leaving those slots idle.
			extraWant := 0
			per := max(f.o.PerWorker, 1)
			gradesWaiting := 0
			for _, r := range v.Work.Rounds {
				gradesWaiting += r.GradesWanted
			}
			extraWant += (gradesWaiting + per - 1) / per
			if f.o.PerFarm > 0 {
				extraWant += (v.Work.FarmWaiting + f.o.PerFarm - 1) / f.o.PerFarm
			}
			if spare := min(batch.n-len(got), max(0, extraWant-grades)); spare > 0 {
				grades += spare
			}
		}
	}
	got, err := f.launchSomeRentals(ctx, v, grades, false, false, time.Time{}, site, vouched, "grades", excludeKeys)
	rented = append(rented, got...)
	return rented, err
}

func (f *Fleet) launchSomeRentals(ctx context.Context, v *View, n int, long, curators bool, due time.Time, site string, vouched map[string]Vouched, what string, excludeKeys map[string]bool) ([]*Rental, error) {
	if n <= 0 {
		return nil, nil
	}
	wantCurators := curators && f.o.Edits && f.probe == ""
	gpus, err := f.choicesFor(ctx, long, wantCurators, false)
	if err != nil {
		return nil, err
	}
	if wantCurators {
		// Machines to run curators, only where stet's container sandbox is known to hold, and
		// not on a host or a CPU that was under the season's floor this week.
		refused, err := f.readRefusals()
		if err != nil {
			f.say("where curators may not run is not known (%v): every host is tried", err)
		}
		var held []Offer
		for _, c := range gpus {
			if f.o.MinCuratorGPUMemory > 0 && c.MemoryGB < f.o.MinCuratorGPUMemory {
				continue
			}
			if _, no := refused.refused(c, f.now()); f.curators(c.Market) && !no {
				held = append(held, c)
			}
		}
		gpus = held
	}
	var grades func(Offer) int // how many grades each machine rented is to take before the exam
	// When each machine rented is expected to report its last grade: its lead, or, rented for
	// grades before an exam, once it has held them until the exam and sat it.
	plan := rentPlan{what: what, round: roundFor(v.Work, what, due), report: func(o Offer) time.Time { return f.now().Add(f.lead(o)) }}
	if !due.IsZero() && len(gpus) > 0 {
		left := due.Sub(f.now())
		pl := f.examPlan(v.Work)
		now := forExam(gpus, left, f.o.Settle, f.o.Every, pl)
		if len(now) == 0 {
			// The cheapest a round is still to come: it is rented in its time.
			msg := fmt.Sprintf("%d graders wanted for the exam due about %s UTC", n, due.UTC().Format("15:04"))
			if next, ok := waitingFor(gpus, left, f.o.Every, pl); ok {
				msg += fmt.Sprintf(": waiting for the cheapest a round, %s at $%.2f an hour (about $%.2f a grade), from %s UTC",
					offerName(next), next.Price, pl.cost(next, pl.full(next)), due.Add(-pl.full(next)).UTC().Format("15:04"))
				if g := pl.grades(next, pl.full(next)); g > 1 {
					msg += fmt.Sprintf(", to take %d grades each", g)
				}
			}
			if msg != f.waitSaid {
				f.say("%s", msg)
				f.waitSaid = msg
			}
			if f.cur != nil {
				f.cur.Plan = msg
			}
			return nil, nil
		}
		gpus = now
		grades = func(o Offer) int { return pl.grades(o, left) }
		plan.report = func(o Offer) time.Time { return f.now().Add(max(left+sitting, pl.lead(o))) }
	}
	if len(gpus) == 0 {
		f.say("%s no GPU free now that fits (%s cloud%s%s); trying again later", f.armedHave(), strings.ToLower(f.o.Cloud), f.ceiling(long), map[bool]string{true: ", --gpu " + strings.Join(f.o.GPUs, ","), false: ""}[len(f.o.GPUs) > 0])
		return nil, nil
	}
	var rented []*Rental
	skippedHandles := map[string]bool{}
	combinedExclude := func() map[string]bool {
		if len(skippedHandles) == 0 {
			return excludeKeys
		}
		out := make(map[string]bool, len(excludeKeys)+len(skippedHandles))
		for h, ok := range excludeKeys {
			if ok {
				out[h] = true
			}
		}
		for h, ok := range skippedHandles {
			if ok {
				out[h] = true
			}
		}
		return out
	}
	for len(rented) < n {
		if len(quietestExcluding(v.Workers, combinedExclude())) == 0 && len(v.PendingRents) == 0 {
			break
		}
		today, err := f.refreshAdmission(ctx, v)
		if err != nil {
			var bcErr *billingCoverageError
			if errors.As(err, &bcErr) {
				if bcErr.Inventory {
					f.say("not renting another machine: %s; deferring purchase", bcErr.Error())
				} else {
					f.say("not renting another machine: %s; deferring purchase under --daily-budget $%.2f", bcErr.Error(), f.o.DailyBudget)
				}
				break
			}
			return rented, err
		}
		if v.hourlyUnknown() {
			f.say("not renting another machine: live hourly spend is incomplete (%s has no reported hourly rate yet); waiting for provider rate", v.unknownRateSummary())
			break
		}
		if f.o.MaxWorkers > 0 && v.totalLiveCount() >= f.o.MaxWorkers {
			f.say("not renting another machine: %d rented already, and --max is %d", v.totalLiveCount(), f.o.MaxWorkers)
			break
		}
		if f.o.DailyBudget > 0 && today >= f.o.DailyBudget {
			f.say("not renting another machine: about $%.2f spent today, and the daily budget is $%.2f", today, f.o.DailyBudget)
			break
		}
		// Recheck handle occupancy AFTER refreshing inventory so any handle that became
		// occupied during offer search or earlier retries is skipped for the next free key.
		free := quietestExcluding(v.Workers, combinedExclude())
		if len(free) == 0 {
			break
		}
		w := free[0]
		if err := f.ready(ctx, w.Key, vouched); err != nil {
			return rented, err
		}
		pod, err := f.rent(ctx, v, w.Key, gpus, site, grades, plan, wantCurators)
		if errors.Is(err, errHandleOccupied) {
			skippedHandles[w.Key.Handle] = true
			continue
		}
		if pod != nil {
			// Preserve the provider-acknowledged rental ID even if local ledger persistence
			// failed so callers (such as cmdProbe) can still tear it down immediately.
			w.Rental = pod
			if rec := v.Ledger.Pods[ledgerKey(pod.Market, pod.ID)]; rec != nil {
				w.Plan = rec.Grades
			}
			rented = append(rented, pod)
		}
		if v.Ledger != nil {
			for _, pr := range v.Ledger.Pending {
				if pr != nil && pr.Handle == w.Key.Handle {
					w.Pending = pr
					break
				}
			}
		}
		if err != nil {
			return rented, err
		}
		if pod == nil {
			break // nothing fits: no point trying the next key
		}
	}
	return rented, nil
}

// quietest lists the keys no machine is rented with, the one the server has heard from
// longest ago first, and one it has never heard from before any. The server gives each
// account one run of an entry: a machine rented again with the key whose last machine ran
// the round's curators would find nothing it may run, wait out its idle minutes, end, and
// be rented again with the same key, while the curators' second runs waited.
func quietest(ws []*Worker) []*Worker {
	return quietestExcluding(ws, nil)
}

func quietestExcluding(ws []*Worker, exclude map[string]bool) []*Worker {
	var free []*Worker
	for _, w := range ws {
		if w.Rental == nil && w.Pending == nil && !exclude[w.Key.Handle] {
			free = append(free, w)
		}
	}
	seen := func(w *Worker) int64 {
		if w.Machine == nil {
			return 0
		}
		return w.Machine.LastSeen
	}
	sort.SliceStable(free, func(i, j int) bool { return seen(free[i]) < seen(free[j]) })
	return free
}

// ready makes sure the server takes a key as one of the organisers' rented machines: the
// organisers' key vouches for it if it does not count yet, and its account is made. A dry
// run says what it would do.
func (f *Fleet) ready(ctx context.Context, k *Key, vouched map[string]Vouched) error {
	if vouched[k.Public].Counts {
		if f.o.DryRun {
			return nil
		}
	} else if f.o.DryRun {
		f.say("would vouch for %s with %s's key", k.Handle, f.op.Handle)
		return nil
	} else {
		if err := f.st.vouch(ctx, f.op, k); err != nil {
			return fmt.Errorf("vouching for %s: %w", k.Handle, err)
		}
		f.say("vouched for %s with %s's key", k.Handle, f.op.Handle)
	}
	worker, err := f.st.account(ctx, k)
	for tries := 0; statusOf(err) == 409 && strings.Contains(err.Error(), "taken") && tries < 3; tries++ {
		// Somebody else has the handle, and handles are anybody's to take. The grant is
		// for the key, not the name, so the key takes another name.
		old := k.Handle
		if err := f.rename(k); err != nil {
			return err
		}
		f.say("%s is somebody else's handle on the server: this key is %s now", old, k.Handle)
		worker, err = f.st.account(ctx, k)
	}
	if err != nil {
		return fmt.Errorf("%s's account: %w", k.Handle, err)
	}
	if !worker {
		return fmt.Errorf("the Stet server does not take %s as one of the organisers' rented machines, though %s vouched for it", k.Handle, f.op.Handle)
	}
	return nil
}

// rent tries each kind of machine in turn, in the order chosen, until a market gives one.
// nil, nil: none could be had within what may be spent.
// grades, when not nil, is how many grades before an exam a machine of each kind is rented to
// take, kept in the record.
// rentPlan is what a machine is rented for: the work, the round, and when it is expected to
// report its last grade.
type rentPlan struct {
	what, round string
	report      func(Offer) time.Time
}

// roundFor is the round a machine rented for what is for: the one whose exam is due, the one
// with curators to run, or else the first open.
func roundFor(w *Work, what string, due time.Time) string {
	if w == nil || len(w.Rounds) == 0 {
		return ""
	}
	for _, r := range w.Rounds {
		switch {
		case what == "curators" && r.RunsWanted > 0:
			return r.ID
		case what == "early grades" && !due.IsZero() && r.ExamDue == due.Unix():
			return r.ID
		case what == "grades" && r.GradesWanted > 0:
			return r.ID
		}
	}
	return w.Rounds[0].ID
}

// errHandleOccupied is returned by f.rent when an inner pre-create inventory refresh discovers
// that the selected worker handle became occupied so launchSomeRentals picks the next free key.
var errHandleOccupied = errors.New("worker handle became occupied during inventory refresh")

// handleOccupied reports whether handle currently has any live, stopped, unconfirmed, or pending
// worker rental in v or v.Ledger.
func (f *Fleet) handleOccupied(v *View, handle string) bool {
	if v == nil || handle == "" {
		return false
	}
	for _, w := range v.Workers {
		if w != nil && w.Key != nil && w.Key.Handle == handle {
			if w.Rental != nil || len(w.ExtraRentals) > 0 || w.Pending != nil {
				return true
			}
		}
	}
	for _, lr := range v.LiveRentals {
		if lr != nil && owner(v.Ledger, lr) == handle {
			return true
		}
	}
	for _, pr := range v.PendingRents {
		if pr != nil && pr.Handle == handle {
			return true
		}
	}
	if v.Ledger != nil {
		spentSum, _ := f.readSpentSummary()
		for _, rec := range v.Ledger.Pods {
			if rec != nil && rec.Handle == handle && (spentSum == nil || !spentSum.hasContract(rec.market(), rec.ID)) {
				return true
			}
		}
		for _, pr := range v.Ledger.Pending {
			if pr != nil && pr.Handle == handle && (spentSum == nil || !spentSum.byPendingID[pr.ID]) {
				return true
			}
		}
	}
	return false
}

// reconcileStaleWorkerRentals rebuilds v's worker inventory (v.LiveRentals, v.PendingRents,
// v.OrphanRentals, v.Workers, v.UnconfirmedKeys, non-examiner v.UnknownRateKeys, v.MarketKnownIDs,
// and worker portion of v.Hourly) from newly refreshed market listings in f.lastMarketRentals
// plus v.Ledger, using the exact same rules as lookWithOptions so pending adoptions, omitted-worker
// lookups, resumed/stopped transitions, retirements, and handle occupancy stay 100% consistent.
func (f *Fleet) reconcileStaleWorkerRentals(v *View, now time.Time) {
	if v == nil || v.Ledger == nil || len(f.lastMarketRentals) == 0 {
		return
	}
	refreshed := f.lastMarketRentals
	f.lastMarketRentals = nil
	spentSum, _ := f.readSpentSummaryWithPending(v.Ledger)
	knownHandles := make(map[string]bool, len(f.keys))
	for _, k := range f.keys {
		knownHandles[k.Handle] = true
	}
	var dryRunRentals []*Rental
	byKey := map[string]*Rental{}
	var orderKeys []string
	insertRental := func(p *Rental) {
		if p == nil || p.ID == "" {
			return
		}
		if p.ID == "dry-run" {
			return
		}
		key := ledgerKey(p.Market, p.ID)
		cp := *p
		if prev := byKey[key]; prev == nil {
			byKey[key] = &cp
			orderKeys = append(orderKeys, key)
		} else if betterRental(prev, &cp) {
			byKey[key] = &cp
		}
	}
	// 1. Preserve rentals from non-refreshed markets plus any dry-run simulated rentals.
	for _, lr := range v.LiveRentals {
		if lr == nil {
			continue
		}
		if lr.ID == "dry-run" {
			dryRunRentals = append(dryRunRentals, lr)
			continue
		}
		if _, wasRefreshed := refreshed[lr.Market]; !wasRefreshed {
			insertRental(lr)
		}
	}
	for _, orph := range v.OrphanRentals {
		if orph != nil {
			if _, wasRefreshed := refreshed[orph.Market]; !wasRefreshed {
				insertRental(orph)
			}
		}
	}
	for _, w := range v.Workers {
		if w == nil {
			continue
		}
		if w.Rental != nil && w.Rental.ID != "dry-run" {
			if _, wasRefreshed := refreshed[w.Rental.Market]; !wasRefreshed {
				insertRental(w.Rental)
			}
		}
		for _, ex := range w.ExtraRentals {
			if ex != nil && ex.ID != "dry-run" {
				if _, wasRefreshed := refreshed[ex.Market]; !wasRefreshed {
					insertRental(ex)
				}
			}
		}
	}
	// 2. Merge reconciled rentals from every refreshed market and update MarketKnownIDs / AnsweredMarkets.
	markets := make([]string, 0, len(refreshed))
	for mName := range refreshed {
		markets = append(markets, mName)
	}
	sort.Strings(markets)
	for _, mName := range markets {
		rs := refreshed[mName]
		if v.AnsweredMarkets == nil {
			v.AnsweredMarkets = map[string]bool{}
		}
		v.AnsweredMarkets[mName] = true
		if v.MarketKnownIDs == nil {
			v.MarketKnownIDs = map[string][]string{}
		}
		seenKnown := make(map[string]bool, len(v.MarketKnownIDs[mName])+len(rs))
		for _, id := range v.MarketKnownIDs[mName] {
			seenKnown[id] = true
		}
		addedKnown := false
		for i := range rs {
			p := rs[i]
			if p.Market == "" {
				p.Market = mName
			}
			if p.ID == "" {
				continue
			}
			if (p.live() || p.State == "stopped" || p.State == "gone" || p.State == "ended") && !seenKnown[p.ID] {
				seenKnown[p.ID] = true
				v.MarketKnownIDs[mName] = append(v.MarketKnownIDs[mName], p.ID)
				addedKnown = true
			}
			insertRental(&p)
		}
		if addedKnown {
			sort.Strings(v.MarketKnownIDs[mName])
		}
	}
	// 3. Defense-in-depth: ensure any tracked ledger pod absent from byKey (e.g. a confirmed
	//    stopped worker on a non-refreshed market in a lightweight workerView) is accounted for.
	prevUnconfirmed := v.UnconfirmedKeys
	podKeys := make([]string, 0, len(v.Ledger.Pods))
	for key := range v.Ledger.Pods {
		podKeys = append(podKeys, key)
	}
	sort.Strings(podKeys)
	for _, key := range podKeys {
		rec := v.Ledger.Pods[key]
		if rec == nil || (spentSum != nil && spentSum.hasContract(rec.market(), rec.ID)) {
			continue
		}
		if _, ok := byKey[key]; !ok {
			rr := recordedRental(rec, "as recorded")
			if _, wasRefreshed := refreshed[rec.market()]; !wasRefreshed {
				rr.Unconfirmed = prevUnconfirmed[key]
			}
			byKey[key] = &rr
			orderKeys = append(orderKeys, key)
		}
	}

	// Preserve examiner unknown-rate keys and examiner hourly contribution across worker rebuild.
	examinerHourly := v.ExaminerHourly
	nextUnknown := map[string]string{}
	for k, lbl := range v.UnknownRateKeys {
		if strings.HasPrefix(k, "examiner:") {
			nextUnknown[k] = lbl
		}
	}
	v.UnknownRateKeys = nextUnknown
	v.LiveRentals = nil
	v.OrphanRentals = nil
	v.UnconfirmedKeys = nil
	v.PendingRents = nil

	workerHourly := 0.0
	byHandle := map[string][]*Rental{}
	for _, key := range orderKeys {
		p := byKey[key]
		if p == nil || (spentSum != nil && spentSum.hasContract(p.Market, p.ID)) {
			continue
		}
		if !p.live() && p.State != "stopped" {
			continue
		}
		rec := v.Ledger.Pods[key]
		h := owner(v.Ledger, p)
		if !knownHandles[h] && rec == nil {
			continue
		}
		if rec != nil {
			reconcileRentalRateAt(rec, p, now)
			if rec.Terminating {
				p.Terminating = true
			}
			if p.Host == "" && rec.Host != "" {
				p.Host = rec.Host
			}
		}
		if p.Unconfirmed {
			if v.UnconfirmedKeys == nil {
				v.UnconfirmedKeys = map[string]bool{}
			}
			v.UnconfirmedKeys[key] = true
		}
		if p.live() || p.Unconfirmed {
			v.LiveRentals = append(v.LiveRentals, p)
			if validRate(p.Price) {
				workerHourly += p.Price
			}
			if !validRate(p.Price) || p.PartialRate {
				v.noteUnknownRate(key, unknownRateLabel(p.Market, p.ID, h))
			}
		} else if p.State == "stopped" {
			if !p.Offline {
				diskRate := p.DiskCost
				if rec != nil && rec.stoppedHourlyRate() > diskRate {
					diskRate = rec.stoppedHourlyRate()
				}
				if validRate(diskRate) {
					workerHourly += diskRate
				} else if p.DiskCostUnknown || (rec != nil && rec.DiskCostUnknown) {
					v.noteUnknownRate(key, unknownRateLabel(p.Market, p.ID, h))
				}
			}
		}
		if knownHandles[h] {
			byHandle[h] = append(byHandle[h], p)
		} else {
			v.OrphanRentals = append(v.OrphanRentals, p)
		}
	}
	for _, dr := range dryRunRentals {
		v.LiveRentals = append(v.LiveRentals, dr)
		if validRate(dr.Price) {
			workerHourly += dr.Price
		}
		if knownHandles[dr.Name] {
			byHandle[dr.Name] = append(byHandle[dr.Name], dr)
		}
	}
	pendingByHandle := map[string][]*pendingRent{}
	if len(v.Ledger.Pending) > 0 {
		pkeys := make([]string, 0, len(v.Ledger.Pending))
		for id := range v.Ledger.Pending {
			pkeys = append(pkeys, id)
		}
		sort.Strings(pkeys)
		for _, id := range pkeys {
			pr := v.Ledger.Pending[id]
			if pr == nil || (spentSum != nil && spentSum.byPendingID[pr.ID]) {
				continue
			}
			v.PendingRents = append(v.PendingRents, pr)
			if validRate(pr.Cost) {
				workerHourly += pr.Cost
			} else {
				v.noteUnknownRate("pending:"+pr.ID, unknownRateLabel(pr.Market, pr.ID, pr.Handle))
			}
			pendingByHandle[pr.Handle] = append(pendingByHandle[pr.Handle], pr)
		}
	}
	v.Hourly = examinerHourly + workerHourly
	if len(v.UnknownRateKeys) == 0 {
		v.UnknownRateKeys = nil
	}
	if len(v.Workers) > 0 {
		rentalRank := func(r *Rental) int {
			if (r.State == "running" || r.State == "starting") && !r.Unconfirmed {
				return 3
			}
			if r.Unconfirmed {
				return 2
			}
			if r.State == "unknown" {
				return 1
			}
			return 0
		}
		for _, w := range v.Workers {
			if w == nil || w.Key == nil {
				continue
			}
			list := byHandle[w.Key.Handle]
			sort.SliceStable(list, func(i, j int) bool {
				ri, rj := rentalRank(list[i]), rentalRank(list[j])
				if ri != rj {
					return ri > rj
				}
				if list[i].Terminating != list[j].Terminating {
					return !list[i].Terminating
				}
				if !list[i].Created.Equal(list[j].Created) {
					return list[i].Created.After(list[j].Created)
				}
				return list[i].ID > list[j].ID
			})
			prevPrimaryKey := ""
			if w.Rental != nil {
				prevPrimaryKey = ledgerKey(w.Rental.Market, w.Rental.ID)
			}
			w.Plan = 0
			w.GradeOnly = false
			w.Silence = 0
			w.Grace = 0
			w.Speed = 0
			if len(list) > 0 {
				w.Rental = list[0]
				if len(list) > 1 {
					w.ExtraRentals = list[1:]
				} else {
					w.ExtraRentals = nil
				}
				if ledgerKey(w.Rental.Market, w.Rental.ID) != prevPrimaryKey {
					w.NoCurators = ""
				}
				if rec := v.Ledger.Pods[ledgerKey(w.Rental.Market, w.Rental.ID)]; rec != nil {
					if !validRate(w.Rental.Price) && validRate(rec.Cost) {
						w.Rental.Price = rec.Cost
					}
					w.Plan = rec.Grades
					if !rec.Curators {
						w.GradeOnly = true
					}
					if rec.Refused != "" {
						w.NoCurators = rec.Refused
					}
				}
				if w.NoCurators != "" || (w.Machine != nil && w.Machine.Curators != nil && !*w.Machine.Curators && w.Machine.LastSeen >= w.Rental.Created.Unix()) {
					w.GradeOnly = true
				}
				w.Grace, w.Speed = f.grace(w.Rental.Market), f.speedOf(w.Rental.Card)
				if m := f.market(w.Rental.Market); m != nil && !m.Caps().SelfEnd {
					w.Silence = quietWithoutSelfEnd
				}
			} else {
				w.Rental = nil
				w.ExtraRentals = nil
				w.NoCurators = ""
			}
			if ps := pendingByHandle[w.Key.Handle]; len(ps) > 0 {
				w.Pending = ps[0]
			} else {
				w.Pending = nil
			}
		}
	}
}

// currentSpentToday recomputes live UTC-day spend (spent.jsonl + live/stopped/pending workers in
// v.Ledger + active/pending examiner spend) AND refreshes v's examiner + worker slot count, hourly
// rate, and unknown-rate gates at f.now() after refreshing stale provider rental inventory and
// billing data (e.g. after a slow offer search) so batch worker creates re-check --max,
// --max-hourly, unknown rates, and --daily-budget together immediately before each paid call.
func (f *Fleet) currentSpentToday(ctx context.Context, v *View) (float64, error) {
	if v == nil || v.Ledger == nil {
		return 0, errors.New("fleet ledger unavailable")
	}
	billingErr := f.refreshStaleDatedCharges(ctx, v.Ledger, v.AnsweredMarkets, f.now())
	now := f.now()
	f.reconcileStaleWorkerRentals(v, now)
	if billingErr != nil {
		var bcErr *billingCoverageError
		if !errors.As(billingErr, &bcErr) {
			return 0, billingErr
		}
	}
	base, err := f.spentFor(v.Ledger, startOfDay(now), v.UnconfirmedKeys)
	if err != nil {
		return 0, fmt.Errorf("reading daily spend: %w", err)
	}
	if err := f.syncExaminerView(v); err != nil {
		return 0, fmt.Errorf("reading examiner spend: %w", err)
	}
	total := base + v.ExaminerAccrued
	if f.o.DryRun {
		for _, dr := range v.LiveRentals {
			if dr != nil && dr.ID == "dry-run" && validRate(dr.FixedCost) {
				total += dr.FixedCost
			}
		}
	}
	v.Today = total
	if billingErr != nil {
		var bcErr *billingCoverageError
		if errors.As(billingErr, &bcErr) && bcErr.Inventory {
			return total, billingErr
		}
		if f.o.DailyBudget > 0 && total < f.o.DailyBudget {
			return total, billingErr
		}
	}
	return total, nil
}

func (f *Fleet) refreshAdmission(ctx context.Context, v *View) (float64, error) {
	if v == nil || (v.Ledger == nil && f.o.DailyBudget <= 0) {
		return 0, nil
	}
	return f.currentSpentToday(ctx, v)
}

func (f *Fleet) rent(ctx context.Context, v *View, k *Key, gpus []Offer, site string, grades func(Offer) int, plan rentPlan, curators bool) (*Rental, error) {
	if v != nil && v.Ledger != nil && len(v.Ledger.OrphanTemplates) > 0 && !f.o.DryRun {
		if f.retryOrphanTemplates(ctx, v.Ledger) {
			_ = f.writeLedger(v.Ledger)
		}
	}
	today, err := f.refreshAdmission(ctx, v)
	if err != nil {
		var bcErr *billingCoverageError
		if errors.As(err, &bcErr) {
			if bcErr.Inventory {
				f.say("not renting another machine: %s; deferring purchase", bcErr.Error())
			} else {
				f.say("not renting another machine: %s; deferring purchase under --daily-budget $%.2f", bcErr.Error(), f.o.DailyBudget)
			}
			return nil, nil
		}
		return nil, err
	}
	if v.hourlyUnknown() {
		f.say("not renting another machine: live hourly spend is incomplete (%s has no reported hourly rate yet); waiting for provider rate", v.unknownRateSummary())
		return nil, nil
	}
	if f.o.MaxWorkers > 0 && v.totalLiveCount() >= f.o.MaxWorkers {
		f.say("not renting another machine: %d rented already, and --max is %d", v.totalLiveCount(), f.o.MaxWorkers)
		return nil, nil
	}
	if f.o.DailyBudget > 0 && today >= f.o.DailyBudget {
		f.say("not renting another machine: about $%.2f spent today, and the daily budget is $%.2f", today, f.o.DailyBudget)
		return nil, nil
	}
	if f.handleOccupied(v, k.Handle) {
		return nil, errHandleOccupied
	}
	tried, dearer, skippedDailyTransfer := 0, 0, 0
	failed := map[string]bool{} // markets that definitively rejected/could not be reached, passed over now
	for _, c := range gpus {
		if failed[c.Market] {
			continue
		}
		price := c.Price
		if !validRate(price) {
			continue
		}
		m := f.market(c.Market)
		if m == nil || (!f.armed(c.Market) && c.Market != f.o.Market) {
			continue // not to be rented on, whatever it offers (but by hand, with up --market)
		}
		fixed := 0.0
		if nonNegFinite(c.FixedCost) && c.FixedCost > 0 {
			fixed = c.FixedCost
		}
		today, err := f.refreshAdmission(ctx, v)
		if err != nil {
			var bcErr *billingCoverageError
			if errors.As(err, &bcErr) {
				if bcErr.Inventory {
					f.say("not renting another machine: %s; deferring purchase", bcErr.Error())
				} else {
					f.say("not renting another machine: %s; deferring purchase under --daily-budget $%.2f", bcErr.Error(), f.o.DailyBudget)
				}
				return nil, nil
			}
			return nil, err
		}
		if v.hourlyUnknown() {
			f.say("not renting another machine: live hourly spend is incomplete (%s has no reported hourly rate yet); waiting for provider rate", v.unknownRateSummary())
			return nil, nil
		}
		if f.o.MaxWorkers > 0 && v.totalLiveCount() >= f.o.MaxWorkers {
			f.say("not renting another machine: %d rented already, and --max is %d", v.totalLiveCount(), f.o.MaxWorkers)
			return nil, nil
		}
		if f.handleOccupied(v, k.Handle) {
			return nil, errHandleOccupied
		}
		if v.Hourly+v.ExaminerReservedHourly+price > f.o.MaxHourly+1e-9 {
			dearer++
			continue
		}
		if f.o.DailyBudget > 0 {
			if today >= f.o.DailyBudget {
				f.say("not renting another machine: about $%.2f spent today, and the daily budget is $%.2f", today, f.o.DailyBudget)
				return nil, nil
			}
			if fixed > 0 && today+fixed > f.o.DailyBudget+1e-9 {
				skippedDailyTransfer++
				continue
			}
		}
		tried++
		if f.o.DryRun {
			f.say("would rent %s on %s (%s cloud, about $%.2f an hour)", k.Handle, offerName(c), c.Trust, price)
			v.Hourly += price
			v.Today += fixed
			dr := &Rental{Market: c.Market, ID: "dry-run", Name: k.Handle, Card: c.Card, State: "starting", Status: "PROVISIONING", Price: price, FixedCost: fixed, Created: f.now()}
			v.addLiveRental(dr)
			return dr, nil
		}
		l := f.launchFor(k, site)
		asCurator := curators && f.o.Edits && f.curators(c.Market) && (f.o.MinCuratorGPUMemory <= 0 || c.MemoryGB >= f.o.MinCuratorGPUMemory)
		if f.probe != "" {
			l.Need = f.needFor(m, true)
			l.Env["STET_PROBE"], l.Env["STET_WORKER_EDITS"] = f.probe, "1"
			if l.SSHKey == "" && c.Market != "runpod" {
				l.SSHKey = sshKey(l) // to read what it found, where the market lets a key in
			}
		} else {
			l.Need = f.needFor(m, asCurator)
			if asCurator {
				l.Env["STET_WORKER_EDITS"] = "1"
			} else {
				l.Env["STET_WORKER_EDITS"] = "0"
			}
		}
		cloud := c.Trust
		if c.Market == "runpod" {
			cloud = cloudOf(c)
		}
		plannedGrades := 0
		if grades != nil {
			if g := grades(c); g > 1 {
				plannedGrades = g
			}
		}
		var plannedReport time.Time
		if plan.report != nil {
			plannedReport = plan.report(c)
		}
		if pacer, ok := m.(interface {
			WaitBeforeRent(context.Context) (bool, error)
		}); ok {
			waited, err := pacer.WaitBeforeRent(ctx)
			if err != nil {
				return nil, err
			}
			if waited {
				if f.rentalsSyncedAt != nil {
					delete(f.rentalsSyncedAt, c.Market)
				}
				if c.Market == "vast" {
					f.vastRentalsSyncedAt = time.Time{}
				}
			}
		}
		if prep, ok := m.(interface {
			PrepareRent(context.Context, Offer, Launch) (Launch, error)
		}); ok {
			prepStart := f.now()
			var perr error
			l, perr = prep.PrepareRent(ctx, c, l)
			if perr != nil {
				try := rentTry{Handle: k.Handle, For: plan.what, Market: c.Market, Offer: c.ID, Card: c.Card, Price: c.Price, MS: f.now().Sub(prepStart).Milliseconds(), Outcome: firstLine(perr.Error())}
				f.rentSeen(try)
				if ctx.Err() != nil {
					return nil, perr
				}
				f.say("renting %s on %s did not work: %v; trying the other markets", k.Handle, marketTitle(c.Market), perr)
				failed[c.Market] = true
				continue
			}
			// Always refresh target-market inventory right after pre-rent provider I/O (e.g. a
			// Lium POST /templates call) before final admission and the paid rent request.
			if f.rentalsSyncedAt != nil {
				delete(f.rentalsSyncedAt, c.Market)
			}
			if c.Market == "vast" {
				f.vastRentalsSyncedAt = time.Time{}
			}
		}
		cleanupPrepared := func() {
			if cleaner, ok := m.(interface {
				CleanupPreparedRent(context.Context, Launch) error
			}); ok && l.TemplateID != "" {
				tid := l.TemplateID
				cleanCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
				defer cancel()
				if cerr := cleaner.CleanupPreparedRent(cleanCtx, l); cerr != nil {
					f.say("could not delete unused prepared template %s on %s: %v (will retry)", tid, marketTitle(c.Market), cerr)
					if v != nil && v.Ledger != nil && !f.o.DryRun {
						if addOrphanTemplate(v.Ledger, c.Market, tid) {
							_ = f.writeLedger(v.Ledger)
						}
					}
				} else if v != nil && v.Ledger != nil && !f.o.DryRun {
					if removeOrphanTemplate(v.Ledger, c.Market, tid) {
						_ = f.writeLedger(v.Ledger)
					}
				}
				l.TemplateID = ""
			}
		}
		today, err = f.refreshAdmission(ctx, v)
		if err != nil {
			cleanupPrepared()
			var bcErr *billingCoverageError
			if errors.As(err, &bcErr) {
				if bcErr.Inventory {
					f.say("not renting another machine: %s; deferring purchase", bcErr.Error())
				} else {
					f.say("not renting another machine: %s; deferring purchase under --daily-budget $%.2f", bcErr.Error(), f.o.DailyBudget)
				}
				return nil, nil
			}
			return nil, err
		}
		if v.hourlyUnknown() {
			cleanupPrepared()
			f.say("not renting another machine: live hourly spend is incomplete (%s has no reported hourly rate yet); waiting for provider rate", v.unknownRateSummary())
			return nil, nil
		}
		if f.o.MaxWorkers > 0 && v.totalLiveCount() >= f.o.MaxWorkers {
			cleanupPrepared()
			f.say("not renting another machine: %d rented already, and --max is %d", v.totalLiveCount(), f.o.MaxWorkers)
			return nil, nil
		}
		if f.handleOccupied(v, k.Handle) {
			cleanupPrepared()
			return nil, errHandleOccupied
		}
		if v.Hourly+v.ExaminerReservedHourly+price > f.o.MaxHourly+1e-9 {
			cleanupPrepared()
			tried--
			dearer++
			continue
		}
		if f.o.DailyBudget > 0 {
			if today >= f.o.DailyBudget {
				cleanupPrepared()
				f.say("not renting another machine: about $%.2f spent today, and the daily budget is $%.2f", today, f.o.DailyBudget)
				return nil, nil
			}
			if fixed > 0 && today+fixed > f.o.DailyBudget+1e-9 {
				cleanupPrepared()
				tried--
				skippedDailyTransfer++
				continue
			}
		}
		knownIDs := map[string]bool{}
		var knownSlice []string
		addKnown := func(market, id string) {
			if market == c.Market && id != "" && !knownIDs[id] {
				knownIDs[id] = true
				knownSlice = append(knownSlice, id)
			}
		}
		if v.Ledger != nil {
			for _, rec := range v.Ledger.Pods {
				if rec != nil {
					addKnown(rec.market(), rec.ID)
				}
			}
			for _, rec := range v.Ledger.PendingSpends {
				if rec != nil {
					addKnown(rec.market(), rec.ID)
				}
			}
		}
		for _, lr := range v.LiveRentals {
			if lr != nil {
				addKnown(lr.Market, lr.ID)
			}
		}
		for _, wk := range v.Workers {
			if wk.Rental != nil {
				addKnown(wk.Rental.Market, wk.Rental.ID)
			}
			for _, ex := range wk.ExtraRentals {
				if ex != nil {
					addKnown(ex.Market, ex.ID)
				}
			}
		}
		for _, id := range v.MarketKnownIDs[c.Market] {
			addKnown(c.Market, id)
		}
		sort.Strings(knownSlice)
		l.KnownIDs = knownIDs
		if v.Ledger.Pending == nil {
			v.Ledger.Pending = map[string]*pendingRent{}
		}
		began := f.now()
		pr := &pendingRent{
			ID:                 newID()[:16],
			Market:             c.Market,
			Handle:             k.Handle,
			OfferID:            c.ID,
			GPU:                c.Card,
			Cloud:              cloud,
			Cost:               price,
			DiskCost:           c.DiskCost,
			TransferCost:       c.TransferCost,
			FixedCost:          fixed,
			FixedCostEstimated: c.FixedCostEstimated,
			Created:            began,
			Grades:             plannedGrades,
			Host:               c.Host,
			CPU:                c.CPU,
			Curators:           l.Env["STET_WORKER_EDITS"] == "1",
			For:                plan.what,
			Round:              plan.round,
			Report:             plannedReport,
			KnownIDs:           knownSlice,
		}
		v.Ledger.Pending[pr.ID] = pr
		if err := f.writeLedger(v.Ledger); err != nil {
			delete(v.Ledger.Pending, pr.ID)
			cleanupPrepared()
			return nil, fmt.Errorf("persisting worker create reservation before rent: %w", err)
		}
		r, err := m.Rent(ctx, c, l)
		if err == nil && (r == nil || r.ID == "") {
			err = fmt.Errorf("%s answered without a rental ID", marketTitle(c.Market))
		}
		try := rentTry{Handle: k.Handle, For: plan.what, Market: c.Market, Offer: c.ID, Card: c.Card, Price: c.Price, MS: f.now().Sub(began).Milliseconds(), Outcome: "rented"}
		switch {
		case errors.Is(err, errNoRoom):
			try.Outcome = "no room: " + firstLine(err.Error())
		case err != nil:
			try.Outcome = firstLine(err.Error())
		default:
			try.ID = r.ID
		}
		f.rentSeen(try)
		if errors.Is(err, errNoRoom) || errors.Is(err, errRentRejected) || errors.Is(err, errRentNotSent) {
			// Definitively did NOT create a contract on the provider: clean up any prepared
			// one-time template, release the reservation, and try the next offer or market.
			cleanupPrepared()
			delete(v.Ledger.Pending, pr.ID)
			if werr := f.writeLedger(v.Ledger); werr != nil {
				return nil, fmt.Errorf("clearing rejected worker create reservation: %w", werr)
			}
			if errors.Is(err, errNoRoom) {
				continue
			}
			f.say("renting %s on %s did not work: %v; trying the other markets", k.Handle, marketTitle(c.Market), err)
			failed[c.Market] = true
			continue
		}
		if err != nil {
			// Ambiguous / unknown create outcome (e.g. incomplete 2xx without contract ID, 5xx,
			// timeout, or lost response): preserve any prepared template, keep the durable
			// reservation in fleet.json, charge its slot and hourly rate against this View, and
			// NEVER fall through to another market.
			pr.Error = firstLine(err.Error())
			v.PendingRents = append(v.PendingRents, pr)
			v.Hourly += pr.Cost
			werr := f.writeLedger(v.Ledger)
			f.say("renting %s on %s had an uncertain outcome (%v); keeping slot and $%.2f/h reserved until reconciled (run `stet-cloud workers resolve` after checking %s)",
				k.Handle, marketTitle(c.Market), err, pr.Cost, marketTitle(c.Market))
			if werr != nil {
				return nil, fmt.Errorf("uncertain create for %s on %s (%v); also failed updating reservation: %w", k.Handle, marketTitle(c.Market), err, werr)
			}
			return nil, fmt.Errorf("uncertain create for %s on %s (slot and $%.2f/h reserved until reconciled): %w", k.Handle, marketTitle(c.Market), pr.Cost, err)
		}
		delete(v.Ledger.Pending, pr.ID)
		r.PendingID = pr.ID
		applyOfferRateToRental(c, r)
		if !validRate(r.Price) {
			r.Price = price
		}
		v.Hourly += r.Price
		v.addLiveRental(r)
		fixedEst := c.FixedCostEstimated || r.FixedCostEstimated
		rentNow := f.now()
		rec := &podRecord{ID: r.ID, Market: r.Market, Handle: k.Handle, GPU: c.Card, Cloud: cloud,
			Cost: r.Price, SpendRate: r.BillablePrice, HasSpendRate: saladInitialHasSpendRate(r),
			DiskCost: max(c.DiskCost, r.DiskCost), TransferCost: c.TransferCost,
			FixedCost: max(fixed, r.FixedCost), FixedCostEstimated: fixedEst,
			Start: began, Alive: rentNow, Tracked: true, PendingID: pr.ID,
			Host: c.Host, CPU: c.CPU, Curators: l.Env["STET_WORKER_EDITS"] == "1", For: plan.what, Round: plan.round, Report: plannedReport}
		ts := rec.transferState()
		ts.mergeReading(rentalTransferReading(r), rec.FixedCostEstimated, r.State, rec.Start, rentNow)
		rec.setTransferState(ts)
		// Seen from its start: a machine that asks for work before the next look still has its
		// boot counted (calibrate.go). Lium's first, at 41 s, never was.
		if f.starting == nil {
			f.starting = map[string]bool{}
		}
		f.starting[ledgerKey(r.Market, r.ID)] = true
		gradesSaid := ""
		if plannedGrades > 1 {
			rec.Grades, gradesSaid = plannedGrades, fmt.Sprintf(", to take %d grades before the exam", plannedGrades)
		}
		v.Ledger.Pods[ledgerKey(r.Market, r.ID)] = rec
		detail := fmt.Sprintf("%s, %s, $%.2f an hour, from offer %s%s; for %s", c.Card, c.Trust, r.Price, c.ID, gradesSaid, plan.what)
		if plan.round != "" {
			detail += " of " + plan.round
		}
		if !rec.Report.IsZero() {
			detail += fmt.Sprintf("; expected to report by %s UTC", rec.Report.UTC().Format("15:04"))
		}
		if c.Region != "" || c.CPU != "" {
			detail += fmt.Sprintf("; in %s on %s", c.Region, c.CPU)
		}
		f.event(r, k.Handle, "rented", detail)
		if err := f.writeLedger(v.Ledger); err != nil {
			return r, err
		}
		if c.Market == "runpod" {
			f.say("rented %s: %s, %s cloud, $%.2f an hour (pod %s)%s", k.Handle, c.Card, c.Trust, r.Price, r.ID, gradesSaid)
		} else {
			f.say("rented %s on %s: %s, %s, $%.2f an hour (machine %s)%s", k.Handle, marketTitle(c.Market), c.Card, c.Trust, r.Price, r.ID, gradesSaid)
		}
		return r, nil
	}
	switch {
	case tried == 0 && skippedDailyTransfer > 0:
		f.say("not renting another machine: %d available offer(s) had startup transfer/order charges exceeding remaining --daily-budget $%.2f (about $%.2f spent today)", skippedDailyTransfer, f.o.DailyBudget, v.Today)
	case tried == 0 && dearer > 0 && v.ExaminerReservedHourly > 0:
		f.say("not renting another machine: at $%.2f an hour or more (plus $%.2f/h reserved for the round's examiner) it would pass --max-hourly $%.2f", v.Hourly+cheapest(gpus), v.ExaminerReservedHourly, f.o.MaxHourly)
	case tried == 0 && dearer > 0:
		f.say("not renting another machine: at $%.2f an hour or more it would pass --max-hourly $%.2f", v.Hourly+cheapest(gpus), f.o.MaxHourly)
	case tried == 0:
		f.say("%s nothing that may be rented for %s just now; trying again later", f.armedHave(), k.Handle)
	case dearer > 0:
		f.say("%s none of the %d kinds of GPU tried free for %s just now, and the other %d would pass --max-hourly $%.2f; trying again later", f.armedHave(), tried, k.Handle, dearer, f.o.MaxHourly)
	default:
		f.say("%s none of the %d kinds of GPU tried free for %s just now; trying again later", f.armedHave(), tried, k.Handle)
	}
	return nil, nil
}

func cheapest(gpus []Offer) float64 {
	low := math.Inf(1)
	for _, c := range gpus {
		low = min(low, c.Price)
	}
	return low
}

// handleHasSurvivingContract reports whether any live/stopped pod or unresolved pending create in
// the fleet ledger still belongs to `handle` (excluding contracts already retired in spentSum), so
// coordinator job release never clears an active job while another contract or pending create on
// the same worker key remains alive or unresolved.
func (f *Fleet) handleHasSurvivingContract(l *ledger, spentSum *spentSummary, handle string) bool {
	if l == nil || handle == "" {
		return false
	}
	for _, rec := range l.Pods {
		if rec == nil || rec.Handle != handle {
			continue
		}
		if spentSum != nil && spentSum.hasContract(rec.market(), rec.ID) {
			continue
		}
		return true
	}
	for _, pr := range l.Pending {
		if pr == nil || pr.Handle != handle {
			continue
		}
		if spentSum != nil && spentSum.byPendingID[pr.ID] {
			continue
		}
		return true
	}
	return false
}

// end ends machines and says why. Provider DELETE errors are logged and retried on the next tick
// while persistence errors are returned; interactive commands (e.g. `down`) use endWithResults so
// failed requested shutdowns return a non-zero error to the caller.
func (f *Fleet) end(ctx context.Context, v *View, endings []Ending) error {
	_, writeErr := f.endWithResults(ctx, v, endings)
	return writeErr
}

func (f *Fleet) endWithResults(ctx context.Context, v *View, endings []Ending) (endErr, writeErr error) {
	var retireErr error
	var toRelease []*Worker
	releasedHandles := map[string]bool{}
	for _, e := range endings {
		r := e.Rental
		if r == nil && e.Worker != nil {
			r = e.Worker.Rental
		}
		if r == nil {
			continue
		}
		handle := r.Name
		if e.Worker != nil && e.Worker.Key != nil {
			handle = e.Worker.Key.Handle
		}
		if handle == "" {
			handle = r.ID
		}
		if f.o.DryRun {
			f.say("would end %s: %s", handle, e.Why)
			continue
		}
		m := f.market(r.Market)
		if m == nil {
			f.say("could not end %s: there is no key for %s now", handle, marketTitle(r.Market))
			endErr = errors.Join(endErr, fmt.Errorf("ending %s (%s on %s): no market key configured", handle, r.ID, marketTitle(r.Market)))
			continue
		}
		why, cause := e.Why, ""
		if e.Failed && e.Worker != nil && e.Worker.Rental == r {
			// What became of it is asked before it is gone: its market's word, and its log.
			var said string
			cause, said = f.diagnose(ctx, e.Worker)
			why += ": " + said
		}
		key := ledgerKey(r.Market, r.ID)
		rec := v.Ledger.Pods[key]
		preHourlyRate := 0.0
		switch {
		case r.live() || r.Unconfirmed:
			if validRate(r.Price) {
				preHourlyRate = r.Price
			}
		case r.State == "stopped" && !r.Offline:
			preHourlyRate = r.DiskCost
			if rec != nil && rec.stoppedHourlyRate() > preHourlyRate {
				preHourlyRate = rec.stoppedHourlyRate()
			}
		}
		unconfirmedStopped := rec != nil && rec.Stopped && (r.Unconfirmed || r.Status == "as recorded" || r.Status == "unconfirmed (omitted from listing)")
		if unconfirmedStopped {
			var fresh *Rental
			var exists bool
			var lerr error
			hasLookup := false
			if e.Forced {
				if luOnce, ok := m.(rentalLookupOnce); ok {
					fresh, exists, lerr = luOnce.LookupOnce(ctx, r.ID)
					hasLookup = true
				}
			} else if lu, ok := m.(rentalLookup); ok {
				fresh, exists, lerr = lu.Lookup(ctx, r.ID)
				hasLookup = true
			}
			if hasLookup && lerr == nil && exists && fresh != nil {
				now := f.now()
				reconcileRentalRateAt(rec, fresh, now)
				if fresh.live() {
					rec.markLiveAt(now, fresh.ResumedAt)
					unconfirmedStopped = false
					if fresh.State != "unknown" && !e.Forced && !r.Terminating && !rec.Terminating {
						r.State = fresh.State
						r.Unconfirmed = false
						delete(v.UnconfirmedKeys, key)
						v.addLiveRental(r)
						if validRate(fresh.Price) {
							r.Price = fresh.Price
							r.PartialRate = fresh.PartialRate
							if !fresh.PartialRate {
								delete(v.UnknownRateKeys, key)
							}
							v.Hourly = max(0, v.Hourly-preHourlyRate) + fresh.Price
						}
						f.say("left %s on %s: provider confirmed it resumed running", handle, marketTitle(r.Market))
						continue
					}
				} else if fresh.State == "stopped" {
					rec.markStoppedStateAt(now, fresh.StoppedAt, fresh.Offline)
					unconfirmedStopped = false
				}
			}
		}
		if err := m.End(ctx, r.ID); err != nil {
			// Said, and tried again at the next look; ledger entry is retained until deleted.
			f.say("could not end %s on %s: %v", handle, marketTitle(r.Market), err)
			endErr = errors.Join(endErr, fmt.Errorf("ending %s (%s on %s): %w", handle, r.ID, marketTitle(r.Market), err))
			continue
		}
		v.removeLiveRental(r.Market, r.ID)
		if validRate(preHourlyRate) {
			v.Hourly = max(0, v.Hourly-preHourlyRate)
		}
		endAt := f.now()
		if unconfirmedStopped && rec != nil && rec.Stopped {
			rec.markLiveAt(endAt, time.Time{})
		}
		pendingID := ""
		if rec != nil {
			rec.Why, rec.Cause = why, cause
			pendingID = rec.PendingID
			if pendingID != "" {
				if pr := v.Ledger.Pending[pendingID]; pr != nil {
					f.preserveOtherPendingCandidateTransfers(v.Ledger, pr, rec.ID, endAt)
				}
			}
		}
		if err := f.retire(v.Ledger, key, endAt); err != nil {
			f.say("ended %s on %s, but retiring to spent.jsonl failed: %v", handle, marketTitle(r.Market), err)
			retireErr = errors.Join(retireErr, err)
		} else {
			if pendingID != "" {
				delete(v.Ledger.Pending, pendingID)
			}
			f.event(r, handle, "ended", why)
			f.say("ended %s: %s", handle, why)
		}
		if e.Worker != nil {
			if e.Worker.Rental == r {
				if len(e.Worker.ExtraRentals) > 0 {
					e.Worker.Rental = e.Worker.ExtraRentals[0]
					e.Worker.ExtraRentals = e.Worker.ExtraRentals[1:]
				} else {
					e.Worker.Rental = nil
				}
			} else {
				kept := e.Worker.ExtraRentals[:0]
				for _, ex := range e.Worker.ExtraRentals {
					if ex != r {
						kept = append(kept, ex)
					}
				}
				e.Worker.ExtraRentals = kept
			}
			// What it held is handed back only once no other contract remains on that key, after
			// all requested provider teardowns and fleet.json persistence complete.
			if e.Worker.Rental == nil && e.Worker.Key != nil && !releasedHandles[e.Worker.Key.Handle] {
				releasedHandles[e.Worker.Key.Handle] = true
				toRelease = append(toRelease, e.Worker)
			}
		}
	}
	if !f.o.DryRun {
		writeErr = errors.Join(retireErr, f.writeLedger(v.Ledger))
	}
	if len(toRelease) > 0 {
		spentSum, _ := f.readSpentSummaryWithPending(v.Ledger)
		var safeRelease []*Worker
		for _, wk := range toRelease {
			if wk != nil && wk.Key != nil && !f.handleHasSurvivingContract(v.Ledger, spentSum, wk.Key.Handle) {
				safeRelease = append(safeRelease, wk)
			}
		}
		if len(safeRelease) > 0 {
			f.release(ctx, safeRelease)
		}
	}
	return endErr, writeErr
}

// release hands back the jobs of machines that are gone. It is said, not stopped for, when it
// cannot be done: the job's lease runs out in the end anyway, and the next look tries again.
func (f *Fleet) release(ctx context.Context, gone []*Worker) {
	if f.st == nil {
		return
	}
	for _, wk := range gone {
		if f.o.DryRun {
			f.say("would hand back what %s holds: it is not rented any more", wk.Key.Handle)
			continue
		}
		jobs, students, err := f.st.release(ctx, f.op, wk.Key.Public)
		switch {
		case err != nil:
			f.say("could not hand back what %s holds, though it is not rented any more: %v", wk.Key.Handle, err)
		case jobs+students > 0:
			f.say("handed back what %s held when it was ended: %s", wk.Key.Handle, held(jobs, students))
		}
	}
}

func held(jobs, students int) string {
	var parts []string
	switch jobs {
	case 0:
	case 1:
		parts = append(parts, "1 job")
	default:
		parts = append(parts, fmt.Sprintf("%d jobs", jobs))
	}
	switch students {
	case 0:
	case 1:
		parts = append(parts, "1 of the organisers' students")
	default:
		parts = append(parts, fmt.Sprintf("%d of the organisers' students", students))
	}
	return strings.Join(parts, " and ")
}

func (f *Fleet) say(format string, args ...any) {
	msg := fmt.Sprintf(format, args...)
	f.sayMu.Lock()
	defer f.sayMu.Unlock()
	fmt.Fprintf(f.out, "%s  %s\n", f.now().UTC().Format("15:04:05"), msg)
	if f.cur != nil {
		f.cur.Said = append(f.cur.Said, msg)
	}
}
