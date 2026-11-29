package main

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// --- Vast.ai (https://docs.vast.ai/api-reference) ----------------------------------------------
//
// Vast lists each host's machine as an offer of its own, with what its host charges for the
// GPU, for disk by the month, and for each GB downloaded. Its API takes a key limited to
// searching offers and to its own instances (misc, instance_read, instance_write).

const vastAPI = "https://console.vast.ai"

type vastMarket struct {
	a                *api
	chargesSupported atomic.Bool
}

func newVast(base, key string) *vastMarket {
	return &vastMarket{a: newAPI("vast", base, "Authorization", "Bearer "+key)}
}

func (m *vastMarket) MarkChargesSupported()  { m.chargesSupported.Store(true) }
func (m *vastMarket) ChargesSupported() bool { return m.chargesSupported.Load() }

func (m *vastMarket) Name() string { return "vast" }

// A machine on Vast can end itself with CONTAINER_API_KEY, a key that reaches only it.
func (m *vastMarket) Caps() Caps { return Caps{Rents: true, SelfEnd: true} }

// vastOffer is one offer, of the fields read here.
type vastOffer struct {
	ID           int64   `json:"id"`
	GPUName      string  `json:"gpu_name"`
	GPURAM       float64 `json:"gpu_ram"` // MB
	NumGPUs      int     `json:"num_gpus"`
	DPHBase      float64 `json:"dph_base"`
	DPHTotal     float64 `json:"dph_total"`
	StorageCost  float64 `json:"storage_cost"`   // dollars a GB a month
	InetDownCost float64 `json:"inet_down_cost"` // dollars a GB
	InetDown     float64 `json:"inet_down"`      // Mbps
	CUDAMaxGood  float64 `json:"cuda_max_good"`
	Verification string  `json:"verification"`
	HostingType  int     `json:"hosting_type"` // 1: a data centre
	Geolocation  string  `json:"geolocation"`
	GPUArch      string  `json:"gpu_arch"`
	MachineID    int64   `json:"machine_id"`
	CPUName      string  `json:"cpu_name"`
}

// vastNames are Vast's names for cards whose names elsewhere differ from them.
var vastNames = map[string]string{
	"RTX 4080S": "RTX 4080 SUPER", "RTX 4070S": "RTX 4070 SUPER", "RTX 4070S Ti": "RTX 4070 Ti SUPER",
	"RTX 2000Ada": "RTX 2000 Ada Generation", "RTX 4000Ada": "RTX 4000 Ada Generation",
	"RTX 5000Ada": "RTX 5000 Ada Generation", "RTX 6000Ada": "RTX 6000 Ada Generation",
	"RTX PRO 6000 WS": "RTX PRO 6000 Blackwell Workstation Edition", "RTX PRO 6000 S": "RTX PRO 6000 Blackwell Server Edition",
	"RTX PRO 4000": "RTX PRO 4000 Blackwell", "RTX PRO 4500": "RTX PRO 4500 Blackwell", "RTX PRO 5000": "RTX PRO 5000 Blackwell",
}

// vastHost is the machine an offer is on, as Vast numbers it ("": not said).
func vastHost(id int64) string {
	if id <= 0 {
		return ""
	}
	return strconv.FormatInt(id, 10)
}

func vastCard(name string) string {
	if c, ok := vastNames[name]; ok {
		return c
	}
	return shortGPU(name)
}

// vastQuery is the search for offers that meet the need: verified hosts, one NVIDIA GPU, a
// driver new enough, the CPUs, memory and disk asked for, a host that keeps its machines up and
// downloads quickly, and is there for three hours more at least.
func vastQuery(n Need) map[string]any {
	q := map[string]any{
		"type": "ondemand", "limit": 2000, "order": [][]string{{"dph_total", "asc"}},
		"verified": map[string]any{"eq": true}, "rentable": map[string]any{"eq": true}, "rented": map[string]any{"eq": false},
		"external": map[string]any{"eq": false}, "num_gpus": map[string]any{"eq": 1}, "gpu_arch": map[string]any{"eq": "nvidia"},
		"reliability": map[string]any{"gte": 0.97}, "inet_down": map[string]any{"gte": 100}, "duration": map[string]any{"gte": 3 * 3600},
	}
	if n.MinGPUMemGB > 0 {
		q["gpu_ram"] = map[string]any{"gte": n.MinGPUMemGB * 1000}
	}
	if n.MinCUDA != "" {
		if v, err := strconv.ParseFloat(n.MinCUDA, 64); err == nil {
			q["cuda_max_good"] = map[string]any{"gte": v}
		}
	}
	if n.MinCPUs > 0 {
		q["cpu_cores_effective"] = map[string]any{"gte": n.MinCPUs}
	}
	if n.MinRAMGB > 0 {
		q["cpu_ram"] = map[string]any{"gte": n.MinRAMGB * 1000}
	}
	if n.DiskGB > 0 {
		q["disk_space"] = map[string]any{"gte": n.DiskGB}
		q["allocated_storage"] = n.DiskGB
	}
	return q
}

func nonNegFinite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) && x >= 0 }

// vastOfferPrice computes a conservative positive hourly rate for a Vast.ai offer, taking the
// greater of Vast's reported dph_total and the explicit component sum (dph_base + disk + optional
// download transfer estimate), and rejecting offers with no usable positive rate.
func vastOfferPrice(o vastOffer, diskGB int, downloadGB float64) (float64, bool) {
	price, _, _, ok := vastOfferBreakdown(o, diskGB, downloadGB)
	return price, ok
}

// vastOfferBreakdown computes the conservative all-in hourly rate for a Vast.ai offer alongside
// its known hourly storage and amortized download-transfer components so subsequent base-only
// instance listings never erase known storage or transfer costs.
func vastOfferBreakdown(o vastOffer, diskGB int, downloadGB float64) (price, diskCost, dlCost float64, ok bool) {
	base := 0.0
	if validRate(o.DPHTotal) {
		base = o.DPHTotal
	}
	if diskGB > 0 && nonNegFinite(o.StorageCost) {
		diskCost = float64(diskGB) * o.StorageCost / 720.0
	}
	if validRate(o.DPHBase) {
		comp := o.DPHBase + diskCost
		if comp > base {
			base = comp
		}
	}
	if !validRate(base) {
		return 0, 0, 0, false
	}
	if downloadGB > 0 && nonNegFinite(o.InetDownCost) {
		dlCost = downloadGB * o.InetDownCost / expectedLife.Hours()
	}
	price = base + dlCost
	if !validRate(price) {
		return 0, 0, 0, false
	}
	return price, diskCost, dlCost, true
}

// Cold-start download allowances for Vast.ai workers on metered-ingress hosts (inet_down_cost):
//   - Grader-only workers download a standard round's Common Crawl shards (~4 GB), the pinned
//     ERNIE-4.5-0.3B student (~0.73 GB), exam/scripts, and runtime packages -> 6 GB.
//   - Curator-capable workers (--edits) additionally download shipped/submitted curator assets
//     (e.g. DCLM's two fastText models alone total 3.56 GB, reader's Qwen3-0.6B is 1.52 GB, with
//     a 10 GiB Season 3 asset cap) -> 16 GB.
const (
	workerGraderDownloadGB  = 6.0
	workerCuratorDownloadGB = 16.0
)

func workerDownloadGBFor(curators bool) float64 {
	if curators {
		return workerCuratorDownloadGB
	}
	return workerGraderDownloadGB
}

func workerOfferTransferDollars(inetDownCost, downloadGB float64) float64 {
	if nonNegFinite(inetDownCost) && inetDownCost > 0 && downloadGB > 0 {
		return downloadGB * inetDownCost
	}
	return 0
}

// validateVastEnvelope checks that an HTTP 200 Vast.ai JSON response is a non-empty JSON object
// without an explicit error envelope (`"success": false` or a non-empty `"error"` field).
func validateVastEnvelope(raw []byte) (map[string]json.RawMessage, error) {
	b := bytes.TrimSpace(raw)
	if len(b) == 0 {
		return nil, &APIError{Market: "vast", Status: 200, Detail: "empty response body"}
	}
	if b[0] != '{' {
		return nil, &APIError{Market: "vast", Status: 200, Detail: "expected JSON object"}
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(b, &fields); err != nil {
		return nil, err
	}
	var env struct {
		Success *bool           `json:"success"`
		Error   json.RawMessage `json:"error"`
		Msg     string          `json:"msg"`
		Detail  string          `json:"detail"`
	}
	if err := json.Unmarshal(b, &env); err != nil {
		return nil, err
	}
	detail := strings.TrimSpace(env.Msg)
	if detail == "" {
		detail = strings.TrimSpace(env.Detail)
	}
	errTrim := bytes.TrimSpace(env.Error)
	hasErrField := len(errTrim) > 0 &&
		!bytes.Equal(errTrim, []byte("null")) &&
		!bytes.Equal(errTrim, []byte(`""`)) &&
		!bytes.Equal(errTrim, []byte("false")) &&
		!bytes.Equal(errTrim, []byte("0"))
	if env.Success != nil && !*env.Success {
		if detail == "" && hasErrField {
			detail = strings.Trim(string(errTrim), `"`)
		}
		if detail == "" {
			detail = "Vast reported success=false"
		}
		return nil, &APIError{Market: "vast", Status: 200, Detail: detail}
	}
	if hasErrField {
		if detail == "" {
			detail = strings.Trim(string(errTrim), `"`)
		}
		return nil, &APIError{Market: "vast", Status: 200, Detail: detail}
	}
	return fields, nil
}

type vastInstancesPage struct {
	Instances   []vastInstance
	NextToken   *string
	Count       *int
	TotalCount  *int
	LabelCounts map[string]int
}

func decodeOptionalVastInt(fields map[string]json.RawMessage, name string) (*int, error) {
	raw, ok := fields[name]
	if !ok {
		return nil, nil
	}
	trim := bytes.TrimSpace(raw)
	if len(trim) == 0 || bytes.Equal(trim, []byte("null")) {
		return nil, nil
	}
	var n int
	if err := json.Unmarshal(trim, &n); err != nil {
		return nil, err
	}
	if n < 0 {
		return nil, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("invalid negative inventory %s=%d", name, n)}
	}
	return &n, nil
}

// decodeVastInstancesPage validates a Vast.ai /api/v1/instances/ response envelope, requires
// an explicit JSON array in "instances", and validates optional pagination metadata
// ("instances_found"/"count", "total_instances"/"total_count", "label_counts") before accepting
// the page as fresh inventory.
func decodeVastInstancesPage(raw []byte) (vastInstancesPage, error) {
	var page vastInstancesPage
	fields, err := validateVastEnvelope(raw)
	if err != nil {
		return page, err
	}
	instRaw, ok := fields["instances"]
	if !ok {
		return page, &APIError{Market: "vast", Status: 200, Detail: "missing instances array in inventory response"}
	}
	instTrim := bytes.TrimSpace(instRaw)
	if len(instTrim) == 0 || instTrim[0] != '[' {
		return page, &APIError{Market: "vast", Status: 200, Detail: "instances field is not a JSON array"}
	}
	if err := json.Unmarshal(instTrim, &page.Instances); err != nil {
		return page, err
	}
	for _, inst := range page.Instances {
		if inst.ID <= 0 {
			return page, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("inventory response returned instance with invalid id %d", inst.ID)}
		}
	}
	if ntRaw, hasNT := fields["next_token"]; hasNT {
		ntTrim := bytes.TrimSpace(ntRaw)
		if len(ntTrim) > 0 && !bytes.Equal(ntTrim, []byte("null")) {
			var tok string
			if err := json.Unmarshal(ntTrim, &tok); err != nil {
				return page, err
			}
			page.NextToken = &tok
		}
	}
	foundCount, err := decodeOptionalVastInt(fields, "instances_found")
	if err != nil {
		return page, err
	}
	legacyCount, err := decodeOptionalVastInt(fields, "count")
	if err != nil {
		return page, err
	}
	if foundCount != nil && legacyCount != nil && *foundCount != *legacyCount {
		return page, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("inventory page instances_found=%d disagrees with count=%d", *foundCount, *legacyCount)}
	}
	if foundCount != nil {
		if *foundCount != len(page.Instances) {
			return page, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("inventory page instances_found=%d does not match %d returned instances", *foundCount, len(page.Instances))}
		}
		page.Count = foundCount
	} else if legacyCount != nil {
		if *legacyCount != len(page.Instances) {
			return page, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("inventory page count=%d does not match %d returned instances", *legacyCount, len(page.Instances))}
		}
		page.Count = legacyCount
	}
	totalInstances, err := decodeOptionalVastInt(fields, "total_instances")
	if err != nil {
		return page, err
	}
	legacyTotal, err := decodeOptionalVastInt(fields, "total_count")
	if err != nil {
		return page, err
	}
	if totalInstances != nil && legacyTotal != nil && *totalInstances != *legacyTotal {
		return page, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("inventory page total_instances=%d disagrees with total_count=%d", *totalInstances, *legacyTotal)}
	}
	if totalInstances != nil {
		if *totalInstances < len(page.Instances) {
			return page, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("inventory page total_instances=%d is smaller than %d returned instances", *totalInstances, len(page.Instances))}
		}
		page.TotalCount = totalInstances
	} else if legacyTotal != nil {
		if *legacyTotal < len(page.Instances) {
			return page, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("inventory page total_count=%d is smaller than %d returned instances", *legacyTotal, len(page.Instances))}
		}
		page.TotalCount = legacyTotal
	}
	if lcRaw, hasLC := fields["label_counts"]; hasLC {
		lcTrim := bytes.TrimSpace(lcRaw)
		if len(lcTrim) > 0 && !bytes.Equal(lcTrim, []byte("null")) {
			if lcTrim[0] != '{' {
				return page, &APIError{Market: "vast", Status: 200, Detail: "label_counts field is not a JSON object"}
			}
			var counts map[string]int
			if err := json.Unmarshal(lcTrim, &counts); err != nil {
				return page, err
			}
			for lbl, n := range counts {
				if n < 0 {
					return page, &APIError{Market: "vast", Status: 200, Detail: fmt.Sprintf("invalid negative label_counts[%q]=%d", lbl, n)}
				}
			}
			page.LabelCounts = counts
		}
	}
	return page, nil
}

// decodeVastOffersPage validates a Vast.ai /api/v0/bundles/ response envelope and requires an
// explicit JSON array in "offers".
func decodeVastOffersPage(raw []byte) ([]vastOffer, error) {
	fields, err := validateVastEnvelope(raw)
	if err != nil {
		return nil, err
	}
	offRaw, ok := fields["offers"]
	if !ok {
		return nil, &APIError{Market: "vast", Status: 200, Detail: "missing offers array in bundle response"}
	}
	offTrim := bytes.TrimSpace(offRaw)
	if len(offTrim) == 0 || offTrim[0] != '[' {
		return nil, &APIError{Market: "vast", Status: 200, Detail: "offers field is not a JSON array"}
	}
	var offers []vastOffer
	if err := json.Unmarshal(offTrim, &offers); err != nil {
		return nil, err
	}
	return offers, nil
}

func (m *vastMarket) Offers(ctx context.Context, n Need) ([]Offer, error) {
	var raw json.RawMessage
	if _, err := m.a.do(ctx, "POST", "/api/v0/bundles/", vastQuery(n), &raw); err != nil {
		return nil, err
	}
	rawOffers, err := decodeVastOffersPage(raw)
	if err != nil {
		return nil, err
	}
	dlGB := workerDownloadGBFor(n.Curators)
	var offers []Offer
	for _, o := range rawOffers {
		if o.NumGPUs != 1 {
			continue
		}
		if _, blocked := blockedRegion(o.Geolocation); blocked {
			continue
		}
		price, diskCost, dlCost, ok := vastOfferBreakdown(o, n.DiskGB, dlGB)
		if !ok {
			continue
		}
		trust := "verified"
		if o.HostingType == 1 {
			trust = "datacenter"
		}
		fixedEst := workerOfferTransferDollars(o.InetDownCost, dlGB)
		offers = append(offers, Offer{
			Market: "vast", Card: vastCard(o.GPUName), Model: o.GPUName, Name: o.GPUName, ID: strconv.FormatInt(o.ID, 10),
			Maker: "NVIDIA", MemoryGB: int(math.Round(o.GPURAM / 1024)), Price: price, DiskCost: diskCost, TransferCost: dlCost,
			FixedCost: fixedEst, FixedCostEstimated: fixedEst > 0, Stock: 1,
			CUDA: strconv.FormatFloat(o.CUDAMaxGood, 'f', -1, 64), Trust: trust, Region: o.Geolocation,
			Host: vastHost(o.MachineID), CPU: strings.TrimSpace(o.CPUName),
		})
	}
	return offers, nil
}

// Rent rents one offer: the image, with the worker as its only process (bash -c, as on
// RunPod), its settings in its environment, and the disk asked for, labelled with the worker
// key's handle. Vast refuses an offer that has gone (404, 410): the next may do. An answer lost
// or lacking a contract ID is looked for by its label (excluding any pre-existing known IDs) and
// otherwise returns an ambiguous error so the caller keeps its pre-rental reservation.
func (m *vastMarket) Rent(ctx context.Context, o Offer, l Launch) (*Rental, error) {
	env := map[string]string{"STET_MARKET": "vast"}
	for k, v := range l.Env {
		env[k] = v
	}
	body := map[string]any{
		"client_id": "me", "image": l.Image, "label": l.Name, "disk": l.Need.DiskGB, "env": env,
		"runtype": "args", "args": []string{"bash", "-c", l.Script}, "cancel_unavail": true, "target_state": "running",
	}
	var out struct {
		Success     *bool  `json:"success"`
		NewContract int64  `json:"new_contract"`
		Msg         string `json:"msg"`
	}
	findCreated := func() *Rental {
		rs, lerr := m.Rentals(ctx)
		if lerr != nil {
			return nil
		}
		var matched []*Rental
		for i := range rs {
			if rs[i].Name == l.Name && rs[i].live() && !l.KnownIDs[rs[i].ID] {
				applyOfferRateToRental(o, &rs[i])
				matched = append(matched, &rs[i])
			}
		}
		if len(matched) == 1 {
			return matched[0]
		}
		return nil
	}
	status, err := m.a.doOnce(ctx, "PUT", "/api/v0/asks/"+url.PathEscape(o.ID)+"/", body, &out)
	switch {
	case err == nil && out.NewContract > 0 && (out.Success == nil || *out.Success):
		return &Rental{Market: "vast", ID: strconv.FormatInt(out.NewContract, 10), Name: l.Name, Card: o.Card,
			Price: o.Price, DiskCost: o.DiskCost, TransferCost: o.TransferCost, FixedCost: o.FixedCost, FixedCostEstimated: o.FixedCostEstimated, State: "starting", Status: "created", Created: time.Now()}, nil
	case err == nil && out.Success != nil && !*out.Success:
		return nil, fmt.Errorf("%w: Vast.ai refused new instance (%d): %s", errRentRejected, status, out.Msg)
	case err == nil:
		if found := findCreated(); found != nil {
			return found, nil
		}
		return nil, fmt.Errorf("Vast.ai answered %d to a new instance without a contract ID: %s", status, out.Msg)
	case errors.Is(err, errRequestNotSent):
		return nil, fmt.Errorf("%w: %w", errRentNotSent, err)
	case status == 404 || status == 410 || (status == 400 && strings.Contains(err.Error(), "no_such_ask")):
		// Gone between the search and the rent: Vast says so with a 400 too.
		return nil, fmt.Errorf("%w (%v)", errNoRoom, err)
	case status >= 400 && status < 500 && status != http.StatusRequestTimeout:
		return nil, fmt.Errorf("%w (%v)", errRentRejected, err)
	case status == 0 || status == http.StatusRequestTimeout || status >= 500:
		if found := findCreated(); found != nil {
			return found, nil
		}
	}
	return nil, err
}

// vastPort is one host port mapping reported on a Vast.ai instance.
type vastPort struct {
	HostPort string `json:"HostPort"`
}

// vastInstancePricing is the nested pricing summary Vast.ai returns under `instance`.
type vastInstancePricing struct {
	GPUCostPerHour         *float64 `json:"gpuCostPerHour,omitempty"`
	DiskHour               *float64 `json:"diskHour,omitempty"`
	TotalHour              *float64 `json:"totalHour,omitempty"`
	DiscountTotalHour      *float64 `json:"discountTotalHour,omitempty"`
	DiscountedTotalPerHour *float64 `json:"discountedTotalPerHour,omitempty"`
}

// vastInstance is one of the account's instances, of the fields read here.
type vastInstance struct {
	ID                  int64                 `json:"id"`
	Label               *string               `json:"label"`
	ActualStatus        *string               `json:"actual_status"`
	IntendedStatus      string                `json:"intended_status"`
	CurState            string                `json:"cur_state"`
	StatusMsg           *string               `json:"status_msg"`
	GPUName             string                `json:"gpu_name"`
	DPHBase             float64               `json:"dph_base"`
	DPHTotal            float64               `json:"dph_total"`
	DiskSpace           float64               `json:"disk_space"`
	StorageCost         float64               `json:"storage_cost"`
	StorageTotalCost    float64               `json:"storage_total_cost"`
	InstancePricing     *vastInstancePricing  `json:"instance,omitempty"`
	InetDownCost        float64               `json:"inet_down_cost"`
	InetUpCost          float64               `json:"inet_up_cost"`
	InetDownBilled      *float64              `json:"inet_down_billed,omitempty"`
	InetUpBilled        *float64              `json:"inet_up_billed,omitempty"`
	TransferCostBilled  *float64              `json:"transfer_cost,omitempty"`
	StartDate           float64               `json:"start_date"`
	PublicIPAddr        string                `json:"public_ipaddr"`
	Ports               map[string][]vastPort `json:"ports"`
	diskSpaceSet        bool
	storageCostSet      bool
	storageTotalCostSet bool
	inetDownCostSet     bool
	inetUpCostSet       bool
}

func (v *vastInstance) UnmarshalJSON(data []byte) error {
	type alias vastInstance
	var raw struct {
		alias
		RawDiskSpace        *float64 `json:"disk_space"`
		RawStorageCost      *float64 `json:"storage_cost"`
		RawStorageTotalCost *float64 `json:"storage_total_cost"`
		RawInetDownCost     *float64 `json:"inet_down_cost"`
		RawInetUpCost       *float64 `json:"inet_up_cost"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*v = vastInstance(raw.alias)
	if raw.RawDiskSpace != nil {
		v.DiskSpace = *raw.RawDiskSpace
		v.diskSpaceSet = true
	}
	if raw.RawStorageCost != nil {
		v.StorageCost = *raw.RawStorageCost
		v.storageCostSet = true
	}
	if raw.RawStorageTotalCost != nil {
		v.StorageTotalCost = *raw.RawStorageTotalCost
		v.storageTotalCostSet = true
	}
	if raw.RawInetDownCost != nil {
		v.InetDownCost = *raw.RawInetDownCost
		v.inetDownCostSet = true
	}
	if raw.RawInetUpCost != nil {
		v.InetUpCost = *raw.RawInetUpCost
		v.inetUpCostSet = true
	}
	return nil
}

// vastInstanceRate extracts the conservative hourly rate from a Vast.ai instance listing.
// Explicit hourly storage fields (`instance.diskHour`, `storage_total_cost`, and
// `disk_space * storage_cost / 720`) are decoded before aggregate differences so stopped instances
// that report `dph_total == dph_base` or omit `dph_total` still preserve their storage rate.
// When Vast omits dph_total and falls back to dph_base (+ any reported disk storage component),
// partial is true so the ledger preserves previously known storage/transfer cost components.
func vastInstanceRate(i vastInstance) (price, basePrice, diskCost float64, partial bool) {
	price, basePrice, diskCost, partial, _ = vastInstanceRateInfo(i)
	return price, basePrice, diskCost, partial
}

func vastInstanceRateInfo(i vastInstance) (price, basePrice, diskCost float64, partial, conflict bool) {
	if nonNegFinite(i.DiskSpace) && i.DiskSpace > 0 && nonNegFinite(i.StorageCost) {
		diskCost = i.DiskSpace * i.StorageCost / 720.0
	}
	if i.storageTotalCostSet && nonNegFinite(i.StorageTotalCost) && i.StorageTotalCost > diskCost {
		diskCost = i.StorageTotalCost
	}
	if i.InstancePricing != nil && i.InstancePricing.DiskHour != nil && nonNegFinite(*i.InstancePricing.DiskHour) && *i.InstancePricing.DiskHour > diskCost {
		diskCost = *i.InstancePricing.DiskHour
	}
	if validRate(i.DPHBase) {
		basePrice = i.DPHBase
	}
	baseConflict := false
	if i.InstancePricing != nil && i.InstancePricing.GPUCostPerHour != nil && validRate(*i.InstancePricing.GPUCostPerHour) {
		if !validRate(basePrice) {
			basePrice = *i.InstancePricing.GPUCostPerHour
		} else if math.Abs(*i.InstancePricing.GPUCostPerHour-basePrice) > 1e-6 {
			if *i.InstancePricing.GPUCostPerHour > basePrice {
				basePrice = *i.InstancePricing.GPUCostPerHour
			}
			baseConflict = true
		}
	}
	if validRate(i.DPHTotal) {
		price = i.DPHTotal
		if validRate(basePrice) && basePrice+diskCost > price {
			if i.InstancePricing != nil && i.InstancePricing.GPUCostPerHour != nil && validRate(*i.InstancePricing.GPUCostPerHour) && *i.InstancePricing.GPUCostPerHour > i.DPHTotal+1e-6 {
				baseConflict = true
			}
			price = basePrice + diskCost
		}
		return price, basePrice, diskCost, baseConflict, baseConflict
	}
	if validRate(basePrice) {
		return basePrice + diskCost, basePrice, diskCost, true, baseConflict
	}
	return 0, 0, diskCost, false, baseConflict
}

// vastStoppedDiskCost infers storage billing for a stopped Vast.ai instance when Vast omits
// storage_cost/disk_space: a stopped dph_total lower than dph_base (or with dph_base == 0) is the
// storage-only rate; a dph_total above dph_base carries the storage delta.
func vastStoppedDiskCost(state string, dphTotal, basePrice, diskCost float64) float64 {
	if state != "stopped" || !validRate(dphTotal) {
		return diskCost
	}
	switch {
	case !validRate(basePrice) || dphTotal < basePrice:
		if dphTotal > diskCost {
			return dphTotal
		}
	case dphTotal > basePrice:
		if extra := dphTotal - basePrice; extra > diskCost {
			return extra
		}
	}
	return diskCost
}

// vastState is what an instance's state comes to: starting until its container runs, stopped once
// it has exited, gone offline, or been stopped (which still bills its disk unless offline), gone
// when explicitly destroyed/deleted, and unknown for Vast's documented unrecoverable "unknown"
// (or any unrecognized non-terminal) status so the fleet keeps ownership/billing and destroys it.
func vastState(i vastInstance) (state, status string) {
	s := ""
	if i.ActualStatus != nil {
		s = strings.ToLower(strings.TrimSpace(*i.ActualStatus))
	}
	switch {
	case s == "running":
		return "running", s
	case s == "destroyed" || s == "deleted":
		return "gone", s
	case s == "unknown":
		return "unknown", s
	case s == "exited" || s == "offline" || s == "stopped" || i.IntendedStatus == "stopped" || i.CurState == "stopped":
		return "stopped", s
	case s == "" || s == "loading" || s == "created" || s == "scheduling" || s == "starting":
		return "starting", s
	}
	return "unknown", s
}

// vastStoppedDiskCostUnknown reports whether a stopped Vast.ai instance's storage rate could not
// be determined (no explicit storage_total_cost, instance.diskHour, or storage_cost and no
// positive dph_total while disk storage is attached or unreported), distinguishing unknown pricing
// from an explicit $0.00/h free-storage report. Confirmed offline instances are exempt from Vast
// compute and storage charges so their storage rate is not needed while offline.
func vastStoppedDiskCostUnknown(state, status string, i vastInstance, basePrice, diskCost float64) bool {
	if state != "stopped" || status == "offline" || validRate(diskCost) {
		return false
	}
	if i.InstancePricing != nil && i.InstancePricing.DiskHour != nil && nonNegFinite(*i.InstancePricing.DiskHour) && *i.InstancePricing.DiskHour == 0 {
		return false
	}
	if i.storageTotalCostSet && nonNegFinite(i.StorageTotalCost) && i.StorageTotalCost == 0 {
		return false
	}
	if i.storageCostSet && nonNegFinite(i.StorageCost) && i.StorageCost == 0 {
		return false
	}
	if i.diskSpaceSet && nonNegFinite(i.DiskSpace) && i.DiskSpace == 0 {
		return false
	}
	if validRate(i.DPHTotal) && validRate(basePrice) {
		return false
	}
	return true
}

// vastBilledKiBPerGiB converts Vast.ai's instance-level inet_down_billed / inet_up_billed fields
// (reported in KiB, e.g. 36761.6 = 35.9 MiB on a fresh container pull, 171966464 = 164 GiB on a
// 149 GB model pull) into GiB to match inet_down_cost / inet_up_cost ($/GiB = internet_*_cost_per_tb / 1024).
const vastBilledKiBPerGiB = 1024.0 * 1024.0

// vastInstanceTransferReading extracts provider-reported observed transfer spend broken down by
// direction (inet_down_billed / inet_up_billed with confirmed unit rates) and any authoritative
// combined transfer_cost, so alternating partial directional polls merge cumulatively without
// dropping known charges or double-counting repeated readings. When one direction has positive or
// malformed billed usage without a usable unit rate, any validly priced direction is STILL kept as
// a lower bound while the missing direction is flagged via DownUnpriced / UpUnpriced.
func vastInstanceTransferReading(i vastInstance) transferReading {
	var tr transferReading
	if i.TransferCostBilled != nil {
		if nonNegFinite(*i.TransferCostBilled) {
			tr.Total = *i.TransferCostBilled
			tr.TotalObserved = true
		} else {
			tr.TotalUnpriced = true
		}
	}
	if i.InetDownBilled != nil {
		if !nonNegFinite(*i.InetDownBilled) {
			tr.DownUnpriced = true
		} else if *i.InetDownBilled > 0 {
			if !nonNegFinite(i.InetDownCost) || (i.InetDownCost == 0 && !i.inetDownCostSet) {
				tr.DownUnpriced = true
			} else if d := (*i.InetDownBilled / vastBilledKiBPerGiB) * i.InetDownCost; nonNegFinite(d) {
				tr.Down = d
				tr.DownObserved = true
			} else {
				tr.DownUnpriced = true
			}
		} else {
			tr.Down = 0
			tr.DownObserved = true
		}
	}
	if i.InetUpBilled != nil {
		if !nonNegFinite(*i.InetUpBilled) {
			tr.UpUnpriced = true
		} else if *i.InetUpBilled > 0 {
			if !nonNegFinite(i.InetUpCost) || (i.InetUpCost == 0 && !i.inetUpCostSet) {
				tr.UpUnpriced = true
			} else if u := (*i.InetUpBilled / vastBilledKiBPerGiB) * i.InetUpCost; nonNegFinite(u) {
				tr.Up = u
				tr.UpObserved = true
			} else {
				tr.UpUnpriced = true
			}
		} else {
			tr.Up = 0
			tr.UpObserved = true
		}
	}
	if tr.TotalObserved {
		tr.DownUnpriced = false
		tr.UpUnpriced = false
		tr.TotalUnpriced = false
	}
	if !tr.TotalObserved && !tr.DownObserved && !tr.UpObserved {
		return tr
	}
	dirSum := 0.0
	if tr.DownObserved {
		dirSum += tr.Down
	}
	if tr.UpObserved {
		dirSum += tr.Up
	}
	eff := dirSum
	if tr.TotalObserved && tr.Total > eff {
		eff = tr.Total
	}
	if !nonNegFinite(eff) {
		return transferReading{DownUnpriced: tr.DownUnpriced, UpUnpriced: tr.UpUnpriced, TotalUnpriced: true}
	}
	tr.Effective = eff
	tr.Observed = true
	return tr
}

// vastInstanceObservedTransfer extracts provider-reported effective observed transfer spend when an
// instance payload includes actual billed bandwidth usage or direct transfer charges.
func vastInstanceObservedTransfer(i vastInstance) (float64, bool) {
	tr := vastInstanceTransferReading(i)
	if !tr.Observed {
		return 0, false
	}
	return tr.Effective, true
}

func vastInstanceRental(i vastInstance) Rental {
	state, status := vastState(i)
	offline := state == "stopped" && status == "offline"
	name := ""
	if i.Label != nil {
		name = *i.Label
	}
	price, basePrice, diskCost, partial, conflict := vastInstanceRateInfo(i)
	diskCost = vastStoppedDiskCost(state, i.DPHTotal, basePrice, diskCost)
	diskCostUnknown := vastStoppedDiskCostUnknown(state, status, i, basePrice, diskCost)
	fixedEst := workerOfferTransferDollars(i.InetDownCost, workerGraderDownloadGB)
	if strings.HasPrefix(name, examinerLabelPrefix) {
		fixedEst = examinerOfferTransferDollars(i.InetDownCost)
	}
	tr := vastInstanceTransferReading(i)
	var created time.Time
	if i.StartDate > 0 {
		created = time.Unix(int64(i.StartDate), 0)
	}
	r := Rental{Market: "vast", ID: strconv.FormatInt(i.ID, 10), Name: name, Card: vastCard(i.GPUName),
		Price: price, BasePrice: basePrice, DiskCost: diskCost, DiskCostUnknown: diskCostUnknown,
		FixedCost: fixedEst, FixedCostEstimated: fixedEst > 0,
		ObservedTransferCost: tr.Effective, TransferObserved: tr.Observed,
		ObservedTransferDown: tr.Down, TransferDownObserved: tr.DownObserved, TransferDownUnpriced: tr.DownUnpriced,
		ObservedTransferUp: tr.Up, TransferUpObserved: tr.UpObserved, TransferUpUnpriced: tr.UpUnpriced,
		ObservedTransferTotal: tr.Total, TransferTotalObserved: tr.TotalObserved, TransferTotalUnpriced: tr.TotalUnpriced,
		PartialRate: partial, RateConflict: conflict, State: state, Offline: offline, Status: status, Created: created}
	r.Phase = status
	if r.Phase == "" {
		r.Phase = "scheduling"
	}
	r.Up = map[bool]string{true: "yes", false: "no"}[status == "running"]
	if i.StatusMsg != nil {
		r.Detail = strings.TrimSpace(*i.StatusMsg)
	}
	if r.Detail == "" {
		r.Detail = r.Phase
	}
	return r
}

func vastRentalStateRank(r Rental) int {
	switch r.State {
	case "running", "starting":
		return 4
	case "unknown":
		return 3
	case "stopped":
		if r.Offline {
			return 1
		}
		return 2
	default:
		return 0
	}
}

type vastOptFieldValidity struct {
	present bool
	ok      bool
	val     float64
}

func checkVastOptField(present bool, val float64) vastOptFieldValidity {
	if !present {
		return vastOptFieldValidity{}
	}
	return vastOptFieldValidity{present: true, ok: nonNegFinite(val), val: val}
}

func checkVastPtrField(p *float64) vastOptFieldValidity {
	if p == nil {
		return vastOptFieldValidity{}
	}
	return vastOptFieldValidity{present: true, ok: nonNegFinite(*p), val: *p}
}

func mergeVastFieldValidity(id int64, field string, a, b vastOptFieldValidity) (vastOptFieldValidity, error) {
	if !a.present {
		return b, nil
	}
	if !b.present {
		return a, nil
	}
	if a.ok != b.ok {
		return vastOptFieldValidity{}, fmt.Errorf("Vast inventory repeated instance %d with conflicting %s validity (%v vs %v)", id, field, a.val, b.val)
	}
	if !a.ok {
		return a, nil
	}
	if b.val > a.val {
		return b, nil
	}
	return a, nil
}

// vastDecodedRow holds one Vast instance whose monetary rates and transfer charges were computed
// strictly within that individual row BEFORE deduplicating/merging across overlapping pages, so
// cross-page merging never mixes a quantity from one copy with a unit price from another or lets
// a low top-level rate shadow a higher nested pricing representation.
type vastDecodedRow struct {
	id               int64
	rental           Rental
	publicIP         string
	hostPort         string
	examinerTransfer float64
	rateConflict     bool

	// Raw per-field validity & rate metadata used solely for conflict detection across pages
	// (never cross-multiplied across copies).
	transferCost      vastOptFieldValidity
	downBilled        vastOptFieldValidity
	upBilled          vastOptFieldValidity
	downCost          vastOptFieldValidity
	upCost            vastOptFieldValidity
	diskSpace         vastOptFieldValidity
	storageCost       vastOptFieldValidity
	storageTotalCost  vastOptFieldValidity
	gpuCostPerHour    vastOptFieldValidity
	diskHour          vastOptFieldValidity
	totalHour         vastOptFieldValidity
	discountTotalHour vastOptFieldValidity
	discountedTPH     vastOptFieldValidity
}

func decodeVastRow(i vastInstance) vastDecodedRow {
	hostPort := ""
	for _, p := range i.Ports["8000/tcp"] {
		if hp := strings.TrimSpace(p.HostPort); hp != "" {
			hostPort = hp
			break
		}
	}
	_, _, _, _, conflict := vastInstanceRateInfo(i)
	rental := vastInstanceRental(i)
	rental.RateConflict = conflict
	row := vastDecodedRow{
		id:               i.ID,
		rental:           rental,
		publicIP:         strings.TrimSpace(i.PublicIPAddr),
		hostPort:         hostPort,
		examinerTransfer: examinerOfferTransferDollars(i.InetDownCost),
		rateConflict:     conflict,
		transferCost:     checkVastPtrField(i.TransferCostBilled),
		downBilled:       checkVastPtrField(i.InetDownBilled),
		upBilled:         checkVastPtrField(i.InetUpBilled),
		downCost:         checkVastOptField(i.inetDownCostSet, i.InetDownCost),
		upCost:           checkVastOptField(i.inetUpCostSet, i.InetUpCost),
		diskSpace:        checkVastOptField(i.diskSpaceSet, i.DiskSpace),
		storageCost:      checkVastOptField(i.storageCostSet, i.StorageCost),
		storageTotalCost: checkVastOptField(i.storageTotalCostSet, i.StorageTotalCost),
	}
	if i.InstancePricing != nil {
		row.gpuCostPerHour = checkVastPtrField(i.InstancePricing.GPUCostPerHour)
		row.diskHour = checkVastPtrField(i.InstancePricing.DiskHour)
		row.totalHour = checkVastPtrField(i.InstancePricing.TotalHour)
		row.discountTotalHour = checkVastPtrField(i.InstancePricing.DiscountTotalHour)
		row.discountedTPH = checkVastPtrField(i.InstancePricing.DiscountedTotalPerHour)
	}
	return row
}

// mergeVastDecodedRows merges overlapping paginated copies of the same Vast contract ID using the
// monetary figures already computed within each row. Conflicting labels or counter validity fail
// closed; conflicting pricing representations preserve the higher conservative rate AND mark
// PartialRate=true so purchases defer until a consistent listing is observed.
func mergeVastDecodedRows(prev, cur vastDecodedRow) (vastDecodedRow, error) {
	if strings.TrimSpace(prev.rental.Name) != "" && strings.TrimSpace(cur.rental.Name) != "" && prev.rental.Name != cur.rental.Name {
		return vastDecodedRow{}, fmt.Errorf("Vast inventory repeated instance %d with conflicting labels %q and %q", prev.id, prev.rental.Name, cur.rental.Name)
	}
	var err error
	out := cur
	other := prev
	if vastRentalStateRank(prev.rental) > vastRentalStateRank(cur.rental) {
		out, other = prev, cur
	}
	if out.transferCost, err = mergeVastFieldValidity(prev.id, "transfer_cost", prev.transferCost, cur.transferCost); err != nil {
		return vastDecodedRow{}, err
	}
	if out.downBilled, err = mergeVastFieldValidity(prev.id, "inet_down_billed", prev.downBilled, cur.downBilled); err != nil {
		return vastDecodedRow{}, err
	}
	if out.upBilled, err = mergeVastFieldValidity(prev.id, "inet_up_billed", prev.upBilled, cur.upBilled); err != nil {
		return vastDecodedRow{}, err
	}
	if out.downCost, err = mergeVastFieldValidity(prev.id, "inet_down_cost", prev.downCost, cur.downCost); err != nil {
		return vastDecodedRow{}, err
	}
	if out.upCost, err = mergeVastFieldValidity(prev.id, "inet_up_cost", prev.upCost, cur.upCost); err != nil {
		return vastDecodedRow{}, err
	}
	if out.diskSpace, err = mergeVastFieldValidity(prev.id, "disk_space", prev.diskSpace, cur.diskSpace); err != nil {
		return vastDecodedRow{}, err
	}
	if out.storageCost, err = mergeVastFieldValidity(prev.id, "storage_cost", prev.storageCost, cur.storageCost); err != nil {
		return vastDecodedRow{}, err
	}
	if out.storageTotalCost, err = mergeVastFieldValidity(prev.id, "storage_total_cost", prev.storageTotalCost, cur.storageTotalCost); err != nil {
		return vastDecodedRow{}, err
	}
	if out.gpuCostPerHour, err = mergeVastFieldValidity(prev.id, "instance.gpuCostPerHour", prev.gpuCostPerHour, cur.gpuCostPerHour); err != nil {
		return vastDecodedRow{}, err
	}
	if out.diskHour, err = mergeVastFieldValidity(prev.id, "instance.diskHour", prev.diskHour, cur.diskHour); err != nil {
		return vastDecodedRow{}, err
	}
	if out.totalHour, err = mergeVastFieldValidity(prev.id, "instance.totalHour", prev.totalHour, cur.totalHour); err != nil {
		return vastDecodedRow{}, err
	}
	if out.discountTotalHour, err = mergeVastFieldValidity(prev.id, "instance.discountTotalHour", prev.discountTotalHour, cur.discountTotalHour); err != nil {
		return vastDecodedRow{}, err
	}
	if out.discountedTPH, err = mergeVastFieldValidity(prev.id, "instance.discountedTotalPerHour", prev.discountedTPH, cur.discountedTPH); err != nil {
		return vastDecodedRow{}, err
	}

	rOut, rOther := out.rental, other.rental
	if strings.TrimSpace(rOut.Name) == "" && strings.TrimSpace(rOther.Name) != "" {
		rOut.Name = rOther.Name
	}
	if rOut.Card == "" && rOther.Card != "" {
		rOut.Card = rOther.Card
	}
	if rOut.Detail == "" && rOther.Detail != "" {
		rOut.Detail = rOther.Detail
	}
	if out.publicIP == "" && other.publicIP != "" {
		out.publicIP = other.publicIP
	}
	if out.hostPort == "" && other.hostPort != "" {
		out.hostPort = other.hostPort
	}
	if !rOther.Created.IsZero() && (rOut.Created.IsZero() || rOther.Created.Before(rOut.Created)) {
		rOut.Created = rOther.Created
	}

	// Merge per-row hourly compute rates without letting a lower top-level rate hide a higher
	// nested pricing representation. Conflicting representations preserve the higher rate and
	// mark PartialRate=true so admission defers purchases until a consistent poll arrives.
	pA, pB := prev.rental, cur.rental
	hasA, hasB := validRate(pA.Price), validRate(pB.Price)
	priceConflict := false
	switch {
	case hasA && hasB:
		rOut.Price = max(pA.Price, pB.Price)
		switch {
		case !pA.PartialRate && !pB.PartialRate:
			if math.Abs(pA.Price-pB.Price) > 1e-6 || (validRate(pA.BasePrice) && validRate(pB.BasePrice) && math.Abs(pA.BasePrice-pB.BasePrice) > 1e-6) {
				priceConflict = true
			}
			rOut.PartialRate = priceConflict
		case !pA.PartialRate && pB.PartialRate:
			covered := pB.Price <= pA.Price+1e-6 && (!validRate(pA.BasePrice) || !validRate(pB.BasePrice) || math.Abs(pA.BasePrice-pB.BasePrice) <= 1e-6)
			if !covered {
				priceConflict = true
			}
			rOut.PartialRate = !covered
		case pA.PartialRate && !pB.PartialRate:
			covered := pA.Price <= pB.Price+1e-6 && (!validRate(pA.BasePrice) || !validRate(pB.BasePrice) || math.Abs(pA.BasePrice-pB.BasePrice) <= 1e-6)
			if !covered {
				priceConflict = true
			}
			rOut.PartialRate = !covered
		default:
			rOut.PartialRate = true
		}
	case hasA:
		rOut.Price = pA.Price
		rOut.PartialRate = pA.PartialRate
	case hasB:
		rOut.Price = pB.Price
		rOut.PartialRate = pB.PartialRate
	default:
		rOut.Price = 0
		rOut.PartialRate = pA.PartialRate || pB.PartialRate
	}
	rOut.BasePrice = 0
	if validRate(pA.BasePrice) {
		rOut.BasePrice = pA.BasePrice
	}
	if validRate(pB.BasePrice) && pB.BasePrice > rOut.BasePrice {
		rOut.BasePrice = pB.BasePrice
	}

	// Merge per-row computed disk rates without cross-multiplying disk_space * storage_cost across rows.
	rOut.DiskCost = 0
	if validRate(pA.DiskCost) {
		rOut.DiskCost = pA.DiskCost
	}
	if validRate(pB.DiskCost) && pB.DiskCost > rOut.DiskCost {
		rOut.DiskCost = pB.DiskCost
	}
	if validRate(pA.DiskCost) && validRate(pB.DiskCost) && math.Abs(pA.DiskCost-pB.DiskCost) > 1e-6 {
		priceConflict = true
		rOut.PartialRate = true
	}
	if rOut.State == "stopped" && !rOut.Offline && !validRate(rOut.DiskCost) {
		aStoppedOnline := pA.State == "stopped" && !pA.Offline
		bStoppedOnline := pB.State == "stopped" && !pB.Offline
		switch {
		case aStoppedOnline && bStoppedOnline:
			rOut.DiskCostUnknown = pA.DiskCostUnknown && pB.DiskCostUnknown
		case aStoppedOnline:
			rOut.DiskCostUnknown = pA.DiskCostUnknown
		case bStoppedOnline:
			rOut.DiskCostUnknown = pB.DiskCostUnknown
		}
	} else {
		rOut.DiskCostUnknown = false
	}

	// Merge per-row computed transfer dollars without cross-multiplying billed GB * unit cost across rows.
	rOut.FixedCost = max(max(0, pA.FixedCost), max(0, pB.FixedCost))
	rOut.FixedCostEstimated = rOut.FixedCost > 0
	out.examinerTransfer = max(max(0, prev.examinerTransfer), max(0, cur.examinerTransfer))
	trA, trB := rentalTransferReading(&pA), rentalTransferReading(&pB)
	var tr transferReading
	tr.TotalObserved = trA.TotalObserved || trB.TotalObserved
	if tr.TotalObserved {
		tr.Total = max(trA.Total, trB.Total)
	}
	tr.DownObserved = trA.DownObserved || trB.DownObserved
	if tr.DownObserved {
		tr.Down = max(trA.Down, trB.Down)
	}
	tr.UpObserved = trA.UpObserved || trB.UpObserved
	if tr.UpObserved {
		tr.Up = max(trA.Up, trB.Up)
	}
	// Preserve unpriced directional/total usage on one page unless the other page's priced
	// directional counter OR authoritative total can be shown to cover at least that same billed
	// volume (never let a stale zero transfer_cost / zero inet_down_billed from an earlier page
	// erase 20 GB of unpriced usage on a later page).
	prevCoversCurDown := (trA.DownObserved || trA.TotalObserved) && prev.downBilled.present && prev.downBilled.ok &&
		cur.downBilled.present && cur.downBilled.ok && prev.downBilled.val >= cur.downBilled.val-1e-9
	curCoversPrevDown := (trB.DownObserved || trB.TotalObserved) && cur.downBilled.present && cur.downBilled.ok &&
		prev.downBilled.present && prev.downBilled.ok && cur.downBilled.val >= prev.downBilled.val-1e-9
	tr.DownUnpriced = (trA.DownUnpriced && !curCoversPrevDown) || (trB.DownUnpriced && !prevCoversCurDown)

	prevCoversCurUp := (trA.UpObserved || trA.TotalObserved) && prev.upBilled.present && prev.upBilled.ok &&
		cur.upBilled.present && cur.upBilled.ok && prev.upBilled.val >= cur.upBilled.val-1e-9
	curCoversPrevUp := (trB.UpObserved || trB.TotalObserved) && cur.upBilled.present && cur.upBilled.ok &&
		prev.upBilled.present && prev.upBilled.ok && cur.upBilled.val >= prev.upBilled.val-1e-9
	tr.UpUnpriced = (trA.UpUnpriced && !curCoversPrevUp) || (trB.UpUnpriced && !prevCoversCurUp)

	prevCoversCurTotal := trA.TotalObserved &&
		(!cur.downBilled.present || !cur.downBilled.ok || (prev.downBilled.present && prev.downBilled.ok && prev.downBilled.val >= cur.downBilled.val-1e-9)) &&
		(!cur.upBilled.present || !cur.upBilled.ok || (prev.upBilled.present && prev.upBilled.ok && prev.upBilled.val >= cur.upBilled.val-1e-9))
	curCoversPrevTotal := trB.TotalObserved &&
		(!prev.downBilled.present || !prev.downBilled.ok || (cur.downBilled.present && cur.downBilled.ok && cur.downBilled.val >= prev.downBilled.val-1e-9)) &&
		(!prev.upBilled.present || !prev.upBilled.ok || (cur.upBilled.present && cur.upBilled.ok && cur.upBilled.val >= prev.upBilled.val-1e-9))
	tr.TotalUnpriced = (trA.TotalUnpriced && !curCoversPrevTotal) || (trB.TotalUnpriced && !prevCoversCurTotal)
	if tr.TotalObserved || tr.DownObserved || tr.UpObserved {
		eff := 0.0
		if tr.DownObserved {
			eff += tr.Down
		}
		if tr.UpObserved {
			eff += tr.Up
		}
		if tr.TotalObserved && tr.Total > eff {
			eff = tr.Total
		}
		if nonNegFinite(eff) {
			tr.Effective = eff
			tr.Observed = true
		} else {
			tr.TotalUnpriced = true
		}
	}
	rOut.ObservedTransferCost = tr.Effective
	rOut.TransferObserved = tr.Observed
	rOut.ObservedTransferDown = tr.Down
	rOut.TransferDownObserved = tr.DownObserved
	rOut.TransferDownUnpriced = tr.DownUnpriced
	rOut.ObservedTransferUp = tr.Up
	rOut.TransferUpObserved = tr.UpObserved
	rOut.TransferUpUnpriced = tr.UpUnpriced
	rOut.ObservedTransferTotal = tr.Total
	rOut.TransferTotalObserved = tr.TotalObserved
	rOut.TransferTotalUnpriced = tr.TotalUnpriced

	// Flag conflicting explicit bandwidth unit prices across copies so purchases defer on that poll
	// while keeping the exact per-row computed transfer spend (never cross-multiplying max GB * max $/GB).
	if prev.downCost.present && cur.downCost.present && prev.downCost.ok && cur.downCost.ok && math.Abs(prev.downCost.val-cur.downCost.val) > 1e-6 {
		priceConflict = true
		rOut.PartialRate = true
	}
	if prev.upCost.present && cur.upCost.present && prev.upCost.ok && cur.upCost.ok && math.Abs(prev.upCost.val-cur.upCost.val) > 1e-6 {
		priceConflict = true
		rOut.PartialRate = true
	}
	// Preserve any explicit intra-row or cross-row pricing conflict so neither another page nor a
	// previously saved rate in fleet.json can silently clear contradictory current pricing.
	out.rateConflict = prev.rateConflict || cur.rateConflict || priceConflict
	if out.rateConflict {
		rOut.PartialRate = true
		rOut.RateConflict = true
	}
	out.rental = rOut
	return out, nil
}

// listVastRows traverses all /api/v1/instances/ pages and verifies pagination completeness
// (per-page instances_found/count, distinct contract IDs vs reported total_instances/total_count,
// and label_counts coverage) while computing monetary amounts strictly within each row before
// merging duplicate copies across overlapping pages.
func (m *vastMarket) listVastRows(ctx context.Context) ([]vastDecodedRow, error) {
	return m.listVastRowsWith(ctx, true)
}

func (m *vastMarket) listVastRowsWith(ctx context.Context, retry bool) ([]vastDecodedRow, error) {
	var all []vastDecodedRow
	idxByID := map[int64]int{}
	after := ""
	seenTokens := map[string]bool{}
	hasTotal := false
	maxTotal := 0
	lastTotal := 0
	maxLabelCounts := map[string]int{}
	for page := 0; page < 100; page++ {
		q := url.Values{"limit": {"25"}}
		if after != "" {
			q.Set("after_token", after)
		}
		var raw json.RawMessage
		// The path ends in a slash: without it Vast answers 301.
		var err error
		if retry {
			_, err = m.a.do(ctx, "GET", "/api/v1/instances/?"+q.Encode(), nil, &raw)
		} else {
			_, err = m.a.doOnce(ctx, "GET", "/api/v1/instances/?"+q.Encode(), nil, &raw)
		}
		if err != nil {
			return nil, err
		}
		p, err := decodeVastInstancesPage(raw)
		if err != nil {
			return nil, err
		}
		if p.TotalCount != nil {
			if !hasTotal || *p.TotalCount > maxTotal {
				maxTotal = *p.TotalCount
			}
			hasTotal = true
			lastTotal = *p.TotalCount
		}
		for lbl, n := range p.LabelCounts {
			if n > maxLabelCounts[lbl] {
				maxLabelCounts[lbl] = n
			}
		}
		newDistinctOnPage := 0
		for _, i := range p.Instances {
			row := decodeVastRow(i)
			if idx, exists := idxByID[i.ID]; exists {
				merged, merr := mergeVastDecodedRows(all[idx], row)
				if merr != nil {
					return nil, merr
				}
				all[idx] = merged
				continue
			}
			idxByID[i.ID] = len(all)
			newDistinctOnPage++
			all = append(all, row)
		}
		if page > 0 && len(p.Instances) > 0 && newDistinctOnPage == 0 {
			return nil, fmt.Errorf("Vast inventory page %d returned %d duplicate instances with 0 new contract IDs", page+1, len(p.Instances))
		}
		if p.NextToken == nil || *p.NextToken == "" {
			if hasTotal && len(idxByID) < maxTotal {
				return nil, fmt.Errorf("Vast inventory incomplete: reported total_instances/total_count=%d (last=%d) but returned %d distinct instances", maxTotal, lastTotal, len(idxByID))
			}
			seenLabels := map[string]int{}
			for _, row := range all {
				seenLabels[row.rental.Name]++
			}
			for lbl, want := range maxLabelCounts {
				if want > 0 && seenLabels[lbl] < want {
					return nil, fmt.Errorf("Vast inventory incomplete: label_counts reported %d for %q but returned %d distinct instances", want, lbl, seenLabels[lbl])
				}
			}
			return all, nil
		}
		if seenTokens[*p.NextToken] || *p.NextToken == after {
			return nil, fmt.Errorf("Vast inventory pagination repeated next_token %q", *p.NextToken)
		}
		seenTokens[*p.NextToken] = true
		after = *p.NextToken
	}
	return all, fmt.Errorf("Vast listed more than 2,500 instances")
}

func (m *vastMarket) Rentals(ctx context.Context) ([]Rental, error) {
	rows, err := m.listVastRows(ctx)
	if err != nil {
		return nil, err
	}
	all := make([]Rental, 0, len(rows))
	for _, row := range rows {
		all = append(all, row.rental)
	}
	return all, nil
}

// RentalsOnce lists Vast.ai instances without retrying 429/5xx backoffs so emergency forced
// shutdowns can check for extra owned contracts without stalling behind rate-limit sleeps.
func (m *vastMarket) RentalsOnce(ctx context.Context) ([]Rental, error) {
	rows, err := m.listVastRowsWith(ctx, false)
	if err != nil {
		return nil, err
	}
	all := make([]Rental, 0, len(rows))
	for _, row := range rows {
		all = append(all, row.rental)
	}
	return all, nil
}

// Lookup verifies one Vast.ai instance directly by ID when a listing omits it.
func (m *vastMarket) Lookup(ctx context.Context, id string) (*Rental, bool, error) {
	return m.lookupWith(ctx, id, true)
}

// LookupOnce performs a single non-blocking per-ID lookup without retry or Retry-After sleeps so
// background examiner reconciliation never stalls the fleet lock behind provider rate limits.
func (m *vastMarket) LookupOnce(ctx context.Context, id string) (*Rental, bool, error) {
	return m.lookupWith(ctx, id, false)
}

func (m *vastMarket) lookupWith(ctx context.Context, id string, retry bool) (*Rental, bool, error) {
	var body json.RawMessage
	var status int
	var err error
	if retry {
		status, err = m.a.do(ctx, "GET", "/api/v0/instances/"+url.PathEscape(id)+"/", nil, &body)
	} else {
		status, err = m.a.doOnce(ctx, "GET", "/api/v0/instances/"+url.PathEscape(id)+"/", nil, &body)
	}
	if status == 404 {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	fields, err := validateVastEnvelope(body)
	if err != nil {
		return nil, false, err
	}
	b := bytes.TrimSpace(fields["instances"])
	if len(b) == 0 {
		return nil, false, fmt.Errorf("Vast.ai lookup for %q returned empty response without instances field", id)
	}
	if string(b) == "null" {
		return nil, false, nil
	}
	var inst vastInstance
	if b[0] == '[' {
		var list []vastInstance
		if err := json.Unmarshal(b, &list); err != nil {
			return nil, false, err
		}
		if len(list) == 0 {
			return nil, false, nil
		}
		found := false
		for _, cand := range list {
			if cand.ID > 0 && strconv.FormatInt(cand.ID, 10) == id {
				inst = cand
				found = true
				break
			}
		}
		if !found {
			return nil, false, fmt.Errorf("Vast.ai lookup for %q returned instances without matching id", id)
		}
	} else {
		if err := json.Unmarshal(b, &inst); err != nil {
			return nil, false, err
		}
		if inst.ID <= 0 || strconv.FormatInt(inst.ID, 10) != id {
			return nil, false, fmt.Errorf("Vast.ai lookup for %q returned unexpected instance id %d", id, inst.ID)
		}
	}
	r := vastInstanceRental(inst)
	return &r, true, nil
}

// Logs are what the instance's container has said: Vast puts the last n lines where they can be
// fetched, a moment after it is asked.
func (m *vastMarket) Logs(ctx context.Context, id string, n int) ([]string, error) {
	var out struct {
		ResultURL string `json:"result_url"`
	}
	if _, err := m.a.do(ctx, "PUT", "/api/v0/instances/request_logs/"+url.PathEscape(id)+"/", map[string]any{"tail": strconv.Itoa(n)}, &out); err != nil {
		return nil, err
	}
	if out.ResultURL == "" {
		return nil, errors.New("Vast gave no place to fetch the logs from")
	}
	for try := 0; try < 8; try++ {
		if err := m.a.sleep(ctx, 3*time.Second); err != nil {
			return nil, err
		}
		req, err := http.NewRequestWithContext(ctx, "GET", out.ResultURL, nil)
		if err != nil {
			return nil, err
		}
		resp, err := m.a.http.Do(req)
		if err != nil {
			continue
		}
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		resp.Body.Close()
		if resp.StatusCode == 200 && !bytes.Contains(data, []byte("<Error>")) {
			return lastLines(strings.Split(strings.TrimRight(string(data), "\n"), "\n"), n), nil
		}
	}
	return nil, errors.New("Vast's logs were not there to fetch")
}

// End destroys an instance: stopped, its disk would still be billed. One already gone is not
// an error.
func (m *vastMarket) End(ctx context.Context, id string) error {
	var raw json.RawMessage
	status, err := m.a.do(ctx, "DELETE", "/api/v0/instances/"+url.PathEscape(id)+"/", nil, &raw)
	if status == 404 {
		return nil
	}
	if err != nil {
		return err
	}
	confirmed := false
	if len(bytes.TrimSpace(raw)) > 0 {
		fields, verr := validateVastEnvelope(raw)
		if verr != nil {
			return verr
		}
		if sRaw, ok := fields["success"]; ok {
			var s bool
			if json.Unmarshal(bytes.TrimSpace(sRaw), &s) == nil && s {
				confirmed = true
			}
		}
	}
	if confirmed {
		return nil
	}
	// HTTP 2xx DELETE without explicit {"success": true} (e.g. empty body or {}): verify by ID
	// and inventory before treating the contract as deleted so a still-running machine is never
	// prematurely retired.
	fresh, exists, lerr := m.LookupOnce(ctx, id)
	if lerr != nil {
		return fmt.Errorf("Vast.ai DELETE %s returned HTTP %d without confirmation and lookup failed: %w", id, status, lerr)
	}
	if exists && fresh != nil {
		if fresh.State == "gone" || fresh.State == "ended" {
			return nil
		}
		return fmt.Errorf("Vast.ai DELETE %s returned HTTP %d without confirmation and instance is still %s", id, status, fresh.State)
	}
	rs, rerr := m.Rentals(ctx)
	if rerr != nil {
		return fmt.Errorf("Vast.ai DELETE %s returned HTTP %d without confirmation and inventory check failed: %w", id, status, rerr)
	}
	for _, r := range rs {
		if r.ID == id && r.State != "gone" && r.State != "ended" {
			return fmt.Errorf("Vast.ai DELETE %s returned HTTP %d without confirmation and instance is still listed as %s", id, status, r.State)
		}
	}
	return nil
}

// Check asks who the key belongs to, and the credit left.
func (m *vastMarket) Check(ctx context.Context) (Account, error) {
	var u struct {
		Credit float64 `json:"credit"` // prepaid, and not yet spent
		CanPay bool    `json:"can_pay"`
	}
	if _, err := m.a.do(ctx, "GET", "/api/v0/users/current/", nil, &u); err != nil {
		return Account{}, err
	}
	var instRaw json.RawMessage
	if _, err := m.a.do(ctx, "GET", "/api/v1/instances/?limit=1", nil, &instRaw); err != nil {
		return Account{}, err
	}
	if _, err := decodeVastInstancesPage(instRaw); err != nil {
		return Account{}, err
	}
	a := Account{Balance: u.Credit, Known: true}
	if !u.CanPay {
		a.Note = "Vast says the account cannot pay"
	}
	return a, nil
}

func examinerOfferTransferDollars(inetDownCost float64) float64 {
	if nonNegFinite(inetDownCost) && inetDownCost > 0 {
		return examinerDownloadGB * inetDownCost
	}
	return 0
}

var examinerBandwidthTiers = []int{1500, 500, 200}

// ExaminerOffers searches Vast.ai for verified single RTX 5090 hosts suited to serving the
// Season 3 pinned Inkling-2-Mini vLLM container, preferring gigabit+ hosts (>=1500 Mbps) so the
// vLLM image + 18 GB model weights pull quickly, and falling back to >=500 / >=200 Mbps when
// supply is tight. Metered ingress charges for the 18 GB model pull are included in offer
// filtering, ranking, and daily spend accounting.
func (m *vastMarket) ExaminerOffers(ctx context.Context, maxPrice float64) ([]ExaminerOffer, error) {
	return m.ExaminerOffersWithTransferCap(ctx, maxPrice, -1)
}

// ExaminerOffersWithTransferCap searches Vast.ai across bandwidth tiers (1500 -> 500 -> 200 Mbps)
// and enforces both the effective hourly ceiling (price + transferDollars <= maxPrice) and an
// optional remaining daily cold-start transfer allowance (maxTransfer >= 0) so slower affordable
// or free-ingress tiers are queried when every faster-tier host exceeds the remaining daily budget.
func (m *vastMarket) ExaminerOffersWithTransferCap(ctx context.Context, maxPrice, maxTransfer float64) ([]ExaminerOffer, error) {
	offers, _, err := m.ExaminerOffersByTier(ctx, maxPrice, maxTransfer, 0, nil)
	return offers, err
}

// ExaminerOffersByTier searches Vast.ai starting from bandwidth tier index startTier
// (0: 1500 Mbps, 1: 500 Mbps, 2: 200 Mbps), skipping offer IDs in excludeIDs and enforcing both
// maxPrice and optional maxTransfer >= 0. Returns the matching offers and the tier index that
// produced them so callers can advance directly to the next slower tier after definitive stockouts.
func (m *vastMarket) ExaminerOffersByTier(ctx context.Context, maxPrice, maxTransfer float64, startTier int, excludeIDs map[string]bool) ([]ExaminerOffer, int, error) {
	for tier := max(0, startTier); tier < len(examinerBandwidthTiers); tier++ {
		minDown := examinerBandwidthTiers[tier]
		q := map[string]any{
			"type": "ondemand", "limit": 2000, "order": [][]string{{"dph_total", "asc"}},
			"allocated_storage": examinerDiskGB,
			"verified":          map[string]any{"eq": true}, "rentable": map[string]any{"eq": true}, "rented": map[string]any{"eq": false},
			"external": map[string]any{"eq": false}, "num_gpus": map[string]any{"eq": 1}, "gpu_name": map[string]any{"eq": "RTX 5090"},
			"cuda_max_good": map[string]any{"gte": 13.2}, "disk_space": map[string]any{"gte": examinerDiskGB},
			"reliability": map[string]any{"gte": 0.97}, "inet_down": map[string]any{"gte": minDown}, "duration": map[string]any{"gte": 3600},
		}
		if maxPrice > 0 {
			q["dph_total"] = map[string]any{"lte": maxPrice}
		}
		var raw json.RawMessage
		if _, err := m.a.do(ctx, "POST", "/api/v0/bundles/", q, &raw); err != nil {
			return nil, tier, err
		}
		rawOffers, err := decodeVastOffersPage(raw)
		if err != nil {
			return nil, tier, err
		}
		var offers []ExaminerOffer
		for _, o := range rawOffers {
			if o.NumGPUs != 1 {
				continue
			}
			if _, blocked := blockedRegion(o.Geolocation); blocked {
				continue
			}
			idStr := strconv.FormatInt(o.ID, 10)
			if excludeIDs[idStr] {
				continue
			}
			price, diskCost, _, ok := vastOfferBreakdown(o, examinerDiskGB, 0)
			if !ok {
				continue
			}
			transferDollars := examinerOfferTransferDollars(o.InetDownCost)
			if maxPrice > 0 && price+transferDollars > maxPrice+1e-9 {
				continue
			}
			if maxTransfer >= 0 && transferDollars > maxTransfer+1e-9 {
				continue
			}
			offers = append(offers, ExaminerOffer{
				ID: idStr, Card: vastCard(o.GPUName), Price: price, DiskCost: diskCost,
				TransferDollars: transferDollars,
				CUDA:            o.CUDAMaxGood, Region: o.Geolocation, InetDown: o.InetDown,
			})
		}
		if len(offers) > 0 {
			sort.SliceStable(offers, func(i, j int) bool {
				ei, ej := offers[i].effectiveHourly(), offers[j].effectiveHourly()
				if ei != ej {
					return ei < ej
				}
				return offers[i].Price < offers[j].Price
			})
			return offers, tier, nil
		}
	}
	return nil, len(examinerBandwidthTiers), nil
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// vastMaxOnstartChars is Vast.ai's published maximum length for the `onstart` field on instance
// creation requests (api-reference/openapi.yaml).
const vastMaxOnstartChars = 4048

// examinerOnstartPayload builds the full Vast.ai examiner startup shell script that:
//  1. Immediately writes and arms a detached Python 3 self-destruct watchdog BEFORE any fallible
//     setup, computing its sleep from an absolute STET_EXAMINER_EXPIRE_AT deadline (or
//     STET_EXAMINER_TTL_SECONDS) read from process env OR /etc/environment (with baked launch-time
//     deadline fallback), so slow image pulls, /etc/environment-only delivery, or missing TLS
//     material can never extend container lifetime past the rental deadline.
//  2. Materializes the per-instance TLS certificate & private key (0600) in /tmp from hex-encoded
//     environment variables (with /etc/environment fallback), self-destructing promptly on failure.
//  3. Launches vLLM over HTTPS (--ssl-certfile / --ssl-keyfile) with the per-instance Bearer key,
//     streaming non-secret startup logs to container stdout (/proc/1/fd/1) so Vast logs remain
//     observable while onstart exits 0 promptly, and self-destructing if vLLM exits unexpectedly.
func examinerOnstartPayload(l ExaminerLaunch, servedName string) string {
	ttl := l.TTLSeconds
	if ttl <= 0 {
		ttl = 45 * 60
	}
	expireAt := l.ExpireAt
	args := []string{"vllm", "serve", shellQuote(l.Model)}
	if l.Revision != "" {
		args = append(args, "--revision", shellQuote(l.Revision))
	}
	args = append(args,
		"--served-model-name", shellQuote(servedName),
		"--reasoning-parser", "inkling",
		"--tensor-parallel-size", "1",
		"--max-model-len", "4096",
		"--max-num-seqs", "32",
		"--gpu-memory-utilization", "0.88",
		"--host", "0.0.0.0", "--port", "8000",
		"--ssl-certfile", "/tmp/stet-examiner-cert.pem",
		"--ssl-keyfile", "/tmp/stet-examiner-key.pem",
		"--api-key", `"$STET_EXAMINER_API_KEY"`,
	)
	return strings.Join([]string{
		`export PATH="/usr/local/bin:/opt/venv/bin:/venv/bin:$PATH"`,
		`LOG=/tmp/stet-vllm.log`,
		`[ -w /proc/1/fd/1 ] && LOG=/proc/1/fd/1`,
		`echo "[stet-examiner] onstart begin" >>"$LOG" 2>&1 || true`,
		`cat >/tmp/stet-selfdestruct.py <<'PY'`,
		`import os, sys, time, urllib.error, urllib.request`,
		`def _env(name):`,
		`    v = os.environ.get(name, "").strip()`,
		`    if v: return v`,
		`    try:`,
		`        for line in open("/etc/environment", encoding="utf-8", errors="ignore"):`,
		`            line = line.strip()`,
		`            if line.startswith("export "): line = line[7:].strip()`,
		`            if line.startswith(name + "="):`,
		`                return line.split("=", 1)[1].strip().strip("\"'")`,
		`    except OSError:`,
		`        pass`,
		`    return ""`,
		`def _pos_int(s):`,
		`    try:`,
		`        v = int(s)`,
		`        return v if v > 0 else 0`,
		`    except (TypeError, ValueError):`,
		`        return 0`,
		`def _compute_delay():`,
		`    if len(sys.argv) > 1 and sys.argv[1] != "":`,
		`        return max(0, int(sys.argv[1]))`,
		`    exp = _pos_int(_env("STET_EXAMINER_EXPIRE_AT"))`,
		`    if exp > 0:`,
		`        return max(0, exp - int(time.time()))`,
		fmt.Sprintf(`    baked_exp = %d`, expireAt),
		`    ttl = _pos_int(_env("STET_EXAMINER_TTL_SECONDS"))`,
		`    if ttl > 0:`,
		`        if baked_exp > 0:`,
		`            return min(ttl, max(0, baked_exp - int(time.time())))`,
		`        return ttl`,
		`    if baked_exp > 0:`,
		`        return max(0, baked_exp - int(time.time()))`,
		fmt.Sprintf(`    return %d`, ttl),
		`delay = _compute_delay()`,
		`if delay > 0: time.sleep(delay)`,
		`cid, key = _env("CONTAINER_ID"), _env("CONTAINER_API_KEY")`,
		`if not cid or not key: sys.exit(0)`,
		`url = f"https://console.vast.ai/api/v0/instances/{cid}/"`,
		`for attempt in range(30):`,
		`    req = urllib.request.Request(url, method="DELETE", headers={"Authorization": f"Bearer {key}"})`,
		`    try:`,
		`        with urllib.request.urlopen(req, timeout=15) as r:`,
		`            if r.status in (200, 204, 404): break`,
		`    except urllib.error.HTTPError as e:`,
		`        if e.code == 404: break`,
		`    except Exception:`,
		`        pass`,
		`    time.sleep(30 if attempt < 10 else 120)`,
		`PY`,
		`nohup python3 /tmp/stet-selfdestruct.py >/tmp/stet-ttl.log 2>&1 &`,
		`if ! python3 -c 'import os` + "\n" +
			`def _env(n):` + "\n" +
			`    v = os.environ.get(n, "").strip()` + "\n" +
			`    if v: return v` + "\n" +
			`    try:` + "\n" +
			`        for line in open("/etc/environment", encoding="utf-8", errors="ignore"):` + "\n" +
			`            line = line.strip()` + "\n" +
			`            if line.startswith("export "): line = line[7:].strip()` + "\n" +
			`            if line.startswith(n + "="): return line.split("=", 1)[1].strip().strip("\"\x27")` + "\n" +
			`    except OSError: pass` + "\n" +
			`    return ""` + "\n" +
			`for p,k in (("/tmp/stet-examiner-cert.pem","STET_EXAMINER_CERT_HEX"),("/tmp/stet-examiner-key.pem","STET_EXAMINER_KEY_HEX")):` + "\n" +
			`    raw = bytes.fromhex(_env(k))` + "\n" +
			`    if not raw: raise SystemExit(f"missing {k}")` + "\n" +
			`    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)` + "\n" +
			`    with os.fdopen(fd, "wb") as fh:` + "\n" +
			`        fh.write(raw)' >>"$LOG" 2>&1; then`,
		`  echo "[stet-examiner] TLS materialization failed; self-destructing in 15s" >>"$LOG" 2>&1 || true`,
		`  nohup python3 /tmp/stet-selfdestruct.py 15 >/tmp/stet-ttl-fail.log 2>&1 &`,
		`  exit 1`,
		`fi`,
		`set -eu`,
		`cat >/tmp/stet-vllm.sh <<'SH'`,
		`#!/bin/sh`,
		`export PATH="/usr/local/bin:/opt/venv/bin:/venv/bin:$PATH"`,
		`if [ -z "${STET_EXAMINER_API_KEY:-}" ] && [ -r /etc/environment ]; then`,
		`  STET_EXAMINER_API_KEY="$(python3 -c 'import re` + "\n" +
			`for l in open("/etc/environment", encoding="utf-8", errors="ignore"):` + "\n" +
			`    m = re.match(r"^(?:export\s+)?STET_EXAMINER_API_KEY=(.*)$", l.strip())` + "\n" +
			`    if m: print(m.group(1).strip().strip("\"\x27")); break')"`,
		`  export STET_EXAMINER_API_KEY`,
		`fi`,
		`echo "[stet-examiner] launching vllm ($(command -v vllm || echo missing))"`,
		strings.Join(args, " "),
		`rc=$?`,
		`echo "[stet-examiner] vllm exited rc=$rc; self-destructing in 15s"`,
		`python3 /tmp/stet-selfdestruct.py 15`,
		`SH`,
		`chmod 700 /tmp/stet-vllm.sh`,
		`nohup sh /tmp/stet-vllm.sh >>"$LOG" 2>&1 &`,
	}, "\n")
}

// examinerOnstartScript wraps examinerOnstartPayload in a deterministic gzip+base64 bootstrap so
// the serialized Vast.ai `onstart` field stays comfortably under Vast's 4,048-character API limit.
func examinerOnstartScript(l ExaminerLaunch, servedName string) string {
	payload := examinerOnstartPayload(l, servedName)
	var buf bytes.Buffer
	gz, err := gzip.NewWriterLevel(&buf, gzip.BestCompression)
	if err != nil {
		return payload
	}
	gz.OS = 255
	if _, err := gz.Write([]byte(payload)); err != nil {
		return payload
	}
	if err := gz.Close(); err != nil {
		return payload
	}
	encoded := base64.StdEncoding.EncodeToString(buf.Bytes())
	return strings.Join([]string{
		`export PATH="/usr/local/bin:/opt/venv/bin:/venv/bin:$PATH"`,
		`python3 -c 'import base64,gzip,os,sys;p="/tmp/stet-onstart.sh";f=os.fdopen(os.open(p,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o700),"wb");f.write(gzip.decompress(base64.b64decode(sys.argv[1])));f.close();os.execvp("sh",["sh",p])' '` + encoded + `'`,
	}, "\n")
}

// RentExaminer rents one Vast.ai RTX 5090 running the pinned immutable vLLM OpenAI-compatible
// server container over peer-verified HTTPS (--ssl-certfile/--ssl-keyfile) with a per-instance
// Bearer API key, TCP port 8000 exposed, and a container-side self-destruct TTL watchdog.
func (m *vastMarket) RentExaminer(ctx context.Context, offerID string, l ExaminerLaunch) (string, error) {
	if len(l.CertPEM) == 0 || len(l.KeyPEM) == 0 {
		return "", errors.New("examiner launch requires per-instance TLS cert and key")
	}
	ttl := l.TTLSeconds
	if ttl <= 0 {
		ttl = 45 * 60
	}
	expireAt := l.ExpireAt
	if expireAt <= 0 {
		expireAt = time.Now().Unix() + int64(ttl)
	}
	l.TTLSeconds = ttl
	l.ExpireAt = expireAt
	env := map[string]string{
		"-p 8000:8000":              "1",
		"STET_EXAMINER_CERT_HEX":    hex.EncodeToString(l.CertPEM),
		"STET_EXAMINER_KEY_HEX":     hex.EncodeToString(l.KeyPEM),
		"STET_EXAMINER_API_KEY":     l.APIKey,
		"STET_EXAMINER_TTL_SECONDS": strconv.Itoa(ttl),
		"STET_EXAMINER_EXPIRE_AT":   strconv.FormatInt(expireAt, 10),
	}
	if l.HFToken != "" {
		env["HF_TOKEN"] = l.HFToken
	}
	disk := l.DiskGB
	if disk <= 0 {
		disk = examinerDiskGB
	}
	servedName := l.Model
	if l.Revision != "" {
		servedName = l.Model + "@" + l.Revision
	}
	onstart := examinerOnstartScript(l, servedName)
	if len(onstart) > vastMaxOnstartChars {
		return "", fmt.Errorf("%w: examiner onstart script length %d exceeds Vast.ai limit %d", errRentNotSent, len(onstart), vastMaxOnstartChars)
	}
	body := map[string]any{
		"client_id":      "me",
		"image":          l.Image,
		"label":          l.Label,
		"disk":           disk,
		"env":            env,
		"runtype":        "ssh",
		"onstart":        onstart,
		"cancel_unavail": true,
		"target_state":   "running",
	}
	var out struct {
		Success     *bool  `json:"success"`
		NewContract int64  `json:"new_contract"`
		Msg         string `json:"msg"`
	}
	status, err := m.a.doOnce(ctx, "PUT", "/api/v0/asks/"+url.PathEscape(offerID)+"/", body, &out)
	switch {
	case err == nil && out.NewContract > 0 && (out.Success == nil || *out.Success):
		return strconv.FormatInt(out.NewContract, 10), nil
	case err == nil && out.Success != nil && !*out.Success:
		return "", fmt.Errorf("%w: Vast.ai refused examiner rental (%d): %s", errRentRejected, status, out.Msg)
	case err == nil:
		// Incomplete 2xx response (e.g. {"success":true} with no new_contract): the contract may
		// still have been created on Vast.ai. Try label reconciliation immediately and otherwise
		// return an ambiguous (non-errRentRejected) error so the controller keeps the reservation.
		if rs, lerr := m.ListExaminers(ctx); lerr == nil {
			for _, r := range rs {
				if r.Label == l.Label && examinerStateUsable(r.State) {
					return r.ID, nil
				}
			}
		}
		return "", fmt.Errorf("Vast.ai answered %d to a new examiner instance without a contract ID (keeping reservation %s): %s", status, l.Label, out.Msg)
	case errors.Is(err, errRequestNotSent):
		return "", fmt.Errorf("%w: %w", errRentNotSent, err)
	case status == 404 || status == 410 || (status == 400 && strings.Contains(err.Error(), "no_such_ask")):
		return "", fmt.Errorf("%w (%v)", errNoRoom, err)
	case status >= 400 && status < 500 && status != http.StatusRequestTimeout:
		return "", fmt.Errorf("%w (%v)", errRentRejected, err)
	case status == 0 || status == http.StatusRequestTimeout || status >= 500:
		if rs, lerr := m.ListExaminers(ctx); lerr == nil {
			for _, r := range rs {
				if r.Label == l.Label && examinerStateUsable(r.State) {
					return r.ID, nil
				}
			}
		}
	}
	return "", err
}

// ListExaminers lists every Vast.ai instance labelled as a stet-cloud ephemeral examiner,
// including its mapped public IP and host port for container port 8000/tcp.
func (m *vastMarket) ListExaminers(ctx context.Context) ([]ExaminerInstance, error) {
	rows, err := m.listVastRows(ctx)
	if err != nil {
		return nil, err
	}
	var all []ExaminerInstance
	for _, row := range rows {
		r := row.rental
		if !strings.HasPrefix(r.Name, examinerLabelPrefix) {
			continue
		}
		all = append(all, ExaminerInstance{
			ID: r.ID, Label: r.Name, State: r.State, Status: r.Status,
			Stopped: r.State == "stopped", Offline: r.Offline,
			PublicIP: row.publicIP, HostPort: row.hostPort,
			Price: r.Price, BasePrice: r.BasePrice, DiskCost: r.DiskCost, DiskCostUnknown: r.DiskCostUnknown,
			TransferDollars: row.examinerTransfer, TransferEstimated: row.examinerTransfer > 0,
			ObservedTransferCost: r.ObservedTransferCost, TransferObserved: r.TransferObserved,
			ObservedTransferDown: r.ObservedTransferDown, TransferDownObserved: r.TransferDownObserved, TransferDownUnpriced: r.TransferDownUnpriced,
			ObservedTransferUp: r.ObservedTransferUp, TransferUpObserved: r.TransferUpObserved, TransferUpUnpriced: r.TransferUpUnpriced,
			ObservedTransferTotal: r.ObservedTransferTotal, TransferTotalObserved: r.TransferTotalObserved, TransferTotalUnpriced: r.TransferTotalUnpriced,
			PartialRate: r.PartialRate, RateConflict: r.RateConflict, Created: r.Created,
		})
	}
	return all, nil
}

// vastChargeMatchesDay reports whether a charge line item returned by a single-UTC-day
// `/api/v0/charges` query for `[dayStart, nextDayStart)` belongs to that day. Interval lines
// spanning midnight (`start < nextDayStart && end > dayStart`) match the queried day so Vast's
// day-scoped totals are attributed to the exact queried UTC day rather than the contract's first
// day, while non-overlapping lines from other days (e.g. from minimal filter-ignoring fixtures)
// are excluded.
func vastChargeMatchesDay(startTS, endTS, dayTS float64, dayStart, nextDayStart int64) bool {
	loDay := float64(dayStart)
	hiDay := float64(nextDayStart)
	if dayTS > 0 {
		return dayTS >= loDay && dayTS < hiDay
	}
	if startTS > 0 && endTS > 0 {
		lo, hi := min(startTS, endTS), max(startTS, endTS)
		if lo < hi {
			return lo < hiDay && hi > loDay
		}
		return lo >= loDay && lo < hiDay
	}
	if startTS > 0 {
		return startTS >= loDay && startTS < hiDay
	}
	if endTS > 0 {
		return endTS >= loDay && endTS < hiDay
	}
	return true
}

// TransferCharges queries Vast.ai's dated charges endpoint (GET /api/v0/charges) one UTC day at a
// time across [from, to] (newest day first) for instance bandwidth line items (`bwd` download,
// `bwu` upload), keyed by contract ID -> UTC day ("2006-01-02") -> dayTransferCharge.
func (m *vastMarket) TransferCharges(ctx context.Context, from, to time.Time) (map[string]map[string]dayTransferCharge, error) {
	res, err := m.TransferChargesDetailed(ctx, from, to)
	return res.ByContract, err
}

// TransferChargesDetailed queries Vast.ai's dated charges endpoint (GET /api/v0/charges) one UTC
// day at a time across [from, to] (newest day first) and reports per-day completeness so a
// historical day failure (e.g. 404 or 429 on yesterday) never discards a successful current-day
// response or falsely blocks today's admission. Only returns Unsupported=true (nil error) when
// the very first query (toDay, page 0) answers 404/405/501 (endpoint absent).
func (m *vastMarket) TransferChargesDetailed(ctx context.Context, from, to time.Time) (datedChargesResult, error) {
	fromDay := startOfDay(from)
	toDay := startOfDay(to)
	if toDay.Before(fromDay) {
		toDay = fromDay
	}
	type vastChargeItem struct {
		Start  float64 `json:"start"`
		End    float64 `json:"end"`
		Type   string  `json:"type"`
		Amount float64 `json:"amount"`
	}
	type vastChargeRow struct {
		ID         json.RawMessage  `json:"id"`
		Start      float64          `json:"start"`
		End        float64          `json:"end"`
		Day        float64          `json:"day"`
		Type       string           `json:"type"`
		Source     string           `json:"source"`
		InstanceID int64            `json:"instance_id"`
		Amount     float64          `json:"amount"`
		Items      []vastChargeItem `json:"items"`
	}
	outMap := map[string]map[string]dayTransferCharge{}
	completeDays := map[string]bool{}
	dayErrors := map[string]error{}
	mergeDayMap := func(dayKey string, src map[string]dayTransferCharge) {
		for cid, dv := range src {
			if cid == "" || (dv.Down <= 1e-9 && dv.Up <= 1e-9) {
				continue
			}
			if outMap[cid] == nil {
				outMap[cid] = map[string]dayTransferCharge{}
			}
			cur := outMap[cid][dayKey]
			cur.Down += dv.Down
			cur.Up += dv.Up
			outMap[cid][dayKey] = cur
		}
	}
	var firstErr error
	succeededAnyPage := false
	for day := toDay; !day.Before(fromDay); day = day.AddDate(0, 0, -1) {
		dayStart := day.Unix()
		nextDayStart := day.AddDate(0, 0, 1).Unix()
		dayKey := day.Format("2006-01-02")
		filters, err := json.Marshal(map[string]any{
			"day": map[string]int64{
				"gte": dayStart,
				"lte": nextDayStart - 1,
			},
			"type": map[string][]string{
				"in": {"instance"},
			},
		})
		if err != nil {
			dayErrors[dayKey] = err
			if firstErr == nil {
				firstErr = err
			}
			return datedChargesResult{ByContract: outMap, CompleteDays: completeDays, DayErrors: dayErrors, Supported: m.chargesSupported.Load()}, firstErr
		}
		after := ""
		dayOK := true
		completedPages := false
		cursorLoopOrTrunc := false
		seenTokens := map[string]bool{}
		seenRowIDs := map[string]bool{}
		seenContracts := map[string]bool{}
		seenUnIDdContracts := map[string]bool{}
		totalAcceptedRows := 0
		allUnIDdTableWithContract := true
		maxExpectedTotal := -1
		dayMap := map[string]dayTransferCharge{}
		page0Map := map[string]dayTransferCharge{}
		addDayCharge := func(dst map[string]dayTransferCharge, cid, kind string, amount float64) {
			if cid == "" || !validRate(amount) {
				return
			}
			cur := dst[cid]
			switch strings.ToLower(strings.TrimSpace(kind)) {
			case "bwd":
				cur.Down += amount
			case "bwu":
				cur.Up += amount
			default:
				return
			}
			dst[cid] = cur
		}
		for page := 0; page < 50; page++ {
			q := url.Values{
				"select_filters": {string(filters)},
				"format":         {"table"},
				"latest_first":   {"true"},
				"limit":          {"500"},
			}
			if after != "" {
				q.Set("after_token", after)
			}
			var raw json.RawMessage
			status, err := m.a.doOnce(ctx, "GET", "/api/v0/charges?"+q.Encode(), nil, &raw)
			if err != nil {
				lacksBillingScope := (status == http.StatusUnauthorized || status == http.StatusForbidden) &&
					strings.Contains(strings.ToLower(err.Error()), "billing_read")
				if !succeededAnyPage && !m.chargesSupported.Load() && page == 0 && day.Equal(toDay) &&
					(status == http.StatusNotFound || status == http.StatusMethodNotAllowed || status == http.StatusNotImplemented || lacksBillingScope) {
					return datedChargesResult{Unsupported: true}, nil
				}
				dayOK = false
				dayErrors[dayKey] = err
				if firstErr == nil {
					firstErr = err
				}
				if status == 0 || status == http.StatusTooManyRequests || status >= 500 || ctx.Err() != nil {
					// Preserve verified non-looping pages fetched before this transient error.
					mergeDayMap(dayKey, dayMap)
					return datedChargesResult{ByContract: outMap, CompleteDays: completeDays, DayErrors: dayErrors, Supported: m.chargesSupported.Load()}, firstErr
				}
				break
			}
			var pageErr error
			if status != http.StatusOK {
				pageErr = fmt.Errorf("Vast.ai charges for %s returned unexpected HTTP %d", dayKey, status)
			} else if len(bytes.TrimSpace(raw)) == 0 {
				pageErr = fmt.Errorf("Vast.ai charges for %s returned empty body", dayKey)
			}
			var resp struct {
				Success   *bool            `json:"success"`
				Error     string           `json:"error"`
				Msg       string           `json:"msg"`
				Count     *int             `json:"count"`
				Total     *int             `json:"total"`
				Results   *[]vastChargeRow `json:"results"`
				Charges   *[]vastChargeRow `json:"charges"`
				NextToken *string          `json:"next_token"`
			}
			if pageErr == nil {
				if _, verr := validateVastEnvelope(raw); verr != nil {
					pageErr = fmt.Errorf("Vast.ai charges for %s: %w", dayKey, verr)
				} else if uerr := json.Unmarshal(raw, &resp); uerr != nil {
					pageErr = fmt.Errorf("Vast.ai charges for %s returned invalid JSON: %w", dayKey, uerr)
				} else if resp.Results == nil && resp.Charges == nil {
					pageErr = fmt.Errorf("Vast.ai charges for %s omitted results/charges array", dayKey)
				} else {
					// Endpoint returned a valid HTTP 200 charges envelope: establish support so a
					// subsequent transient 404 is treated as incomplete coverage, not unsupported.
					succeededAnyPage = true
					m.chargesSupported.Store(true)
					if resp.Count != nil && *resp.Count < 0 {
						pageErr = fmt.Errorf("Vast.ai charges for %s returned negative count %d", dayKey, *resp.Count)
					} else if resp.Total != nil && *resp.Total < 0 {
						pageErr = fmt.Errorf("Vast.ai charges for %s returned negative total %d", dayKey, *resp.Total)
					} else if resp.Count != nil && resp.Total != nil && *resp.Count > *resp.Total {
						pageErr = fmt.Errorf("Vast.ai charges for %s returned count=%d exceeding total=%d", dayKey, *resp.Count, *resp.Total)
					}
				}
			}
			// Validate cursor progression BEFORE accepting this page's rows so a self-repeating
			// cursor, empty-string cursor, or multi-page cursor cycle never marks the day complete
			// or re-adds previously seen pages into durable max-watermark ledgers.
			nextTok := ""
			hasNextTok := false
			if pageErr == nil && resp.NextToken != nil {
				nextTok = *resp.NextToken
				if strings.TrimSpace(nextTok) == "" {
					pageErr = fmt.Errorf("Vast.ai charges pagination for %s returned empty non-null next_token", dayKey)
				} else if nextTok == after || seenTokens[nextTok] {
					pageErr = fmt.Errorf("Vast.ai charges pagination for %s repeated cursor %q", dayKey, nextTok)
					cursorLoopOrTrunc = true
				} else {
					hasNextTok = true
				}
			}
			if pageErr != nil {
				dayOK = false
				dayErrors[dayKey] = pageErr
				if firstErr == nil {
					firstErr = pageErr
				}
				break
			}
			var rows []vastChargeRow
			if resp.Results != nil && len(*resp.Results) > 0 {
				rows = *resp.Results
			} else if resp.Charges != nil && len(*resp.Charges) > 0 {
				rows = *resp.Charges
			}
			pageMap := map[string]dayTransferCharge{}
			pageContracts := map[string]bool{}
			pageUnIDdContracts := map[string]bool{}
			pageAbsentIDTableContracts := map[string]bool{}
			pageRowIDs := map[string]bool{}
			pageAllUnIDdTableWithContract := true
			for _, row := range rows {
				contractKey := strings.TrimSpace(row.Source)
				if contractKey == "" && row.InstanceID > 0 {
					contractKey = "instance-" + strconv.FormatInt(row.InstanceID, 10)
				}
				rowType := strings.ToLower(strings.TrimSpace(row.Type))
				isTableRow := rowType == "instance" || len(row.Items) > 0
				idStr := strings.TrimSpace(string(row.ID))
				idAbsent := idStr == "" || idStr == "null" || idStr == `""`
				hasExplicitID := !idAbsent && idStr != "0"
				if hasExplicitID || !isTableRow || contractKey == "" {
					pageAllUnIDdTableWithContract = false
				}
				if hasExplicitID {
					if seenRowIDs[idStr] {
						// Stalled/overlapping pagination re-serving an already-seen row ID across
						// pages cannot mark the day complete (it may have dropped unseen contracts).
						pageErr = fmt.Errorf("Vast.ai charges pagination for %s repeated row id %s across pages", dayKey, idStr)
						cursorLoopOrTrunc = true
						break
					}
					if pageRowIDs[idStr] {
						// Duplicate explicit row ID within a single page cannot satisfy count/total
						// (it may have displaced an unseen contract).
						pageErr = fmt.Errorf("Vast.ai charges for %s repeated row id %s on page %d", dayKey, idStr, page)
						cursorLoopOrTrunc = true
						break
					}
					if contractKey != "" && seenUnIDdContracts[contractKey] {
						// Earlier page returned an un-ID'd row for this contract; seeing it again
						// on a later page (even with an ID) is ambiguous pagination.
						pageErr = fmt.Errorf("Vast.ai charges pagination for %s repeated contract %q across pages after un-ID'd row", dayKey, contractKey)
						cursorLoopOrTrunc = true
						break
					}
					pageRowIDs[idStr] = true
				} else if contractKey != "" && seenContracts[contractKey] {
					// An un-ID'd row for a contract already returned on an earlier page
					// indicates overlapping/ambiguous pagination; refuse to sum it into the
					// monotonic durable ledger and fail coverage for this day.
					pageErr = fmt.Errorf("Vast.ai charges pagination for %s repeated contract %q across pages without unique row id", dayKey, contractKey)
					cursorLoopOrTrunc = true
					break
				} else if idAbsent && isTableRow && contractKey != "" && pageAbsentIDTableContracts[contractKey] {
					// Duplicate un-ID'd per-contract table row within the same page.
					pageErr = fmt.Errorf("Vast.ai charges for %s repeated un-ID'd table row for contract %q on page %d", dayKey, contractKey, page)
					cursorLoopOrTrunc = true
					break
				}
				if contractKey != "" {
					pageContracts[contractKey] = true
					if !hasExplicitID {
						pageUnIDdContracts[contractKey] = true
					}
					if idAbsent && isTableRow {
						pageAbsentIDTableContracts[contractKey] = true
					}
				}
				cid := ""
				if strings.HasPrefix(row.Source, "instance-") {
					cid = strings.TrimSpace(strings.TrimPrefix(row.Source, "instance-"))
				} else if row.InstanceID > 0 {
					cid = strconv.FormatInt(row.InstanceID, 10)
				}
				if cid == "" {
					continue
				}
				if rowType != "" && rowType != "instance" && rowType != "bwd" && rowType != "bwu" {
					continue
				}
				if len(row.Items) > 0 {
					for _, it := range row.Items {
						sTS, eTS := it.Start, it.End
						if sTS <= 0 && eTS <= 0 {
							sTS, eTS = row.Start, row.End
						} else if sTS > 0 && eTS <= 0 && row.End >= sTS {
							eTS = row.End
						} else if eTS > 0 && sTS <= 0 && row.Start > 0 && row.Start <= eTS {
							sTS = row.Start
						}
						if vastChargeMatchesDay(sTS, eTS, row.Day, dayStart, nextDayStart) {
							addDayCharge(pageMap, cid, it.Type, it.Amount)
						}
					}
				} else if rowType == "bwd" || rowType == "bwu" {
					if vastChargeMatchesDay(row.Start, row.End, row.Day, dayStart, nextDayStart) {
						addDayCharge(pageMap, cid, rowType, row.Amount)
					}
				}
			}
			if pageErr == nil && resp.Count != nil {
				if len(rows) != *resp.Count {
					pageErr = fmt.Errorf("Vast.ai charges for %s reported count=%d but returned %d rows", dayKey, *resp.Count, len(rows))
				} else if pageAllUnIDdTableWithContract && len(pageContracts) != *resp.Count {
					pageErr = fmt.Errorf("Vast.ai charges for %s reported count=%d but returned %d distinct contracts", dayKey, *resp.Count, len(pageContracts))
				}
			}
			if pageErr != nil {
				dayOK = false
				dayErrors[dayKey] = pageErr
				if firstErr == nil {
					firstErr = pageErr
				}
				break
			}
			if !pageAllUnIDdTableWithContract {
				allUnIDdTableWithContract = false
			}
			totalAcceptedRows += len(rows)
			if hasNextTok {
				seenTokens[nextTok] = true
			}
			for idStr := range pageRowIDs {
				seenRowIDs[idStr] = true
			}
			for ck := range pageContracts {
				seenContracts[ck] = true
			}
			for ck := range pageUnIDdContracts {
				seenUnIDdContracts[ck] = true
			}
			for cid, dv := range pageMap {
				cur := dayMap[cid]
				cur.Down += dv.Down
				cur.Up += dv.Up
				dayMap[cid] = cur
				if page == 0 {
					p0 := page0Map[cid]
					p0.Down += dv.Down
					p0.Up += dv.Up
					page0Map[cid] = p0
				}
			}
			if resp.Total != nil && *resp.Total > maxExpectedTotal {
				maxExpectedTotal = *resp.Total
			}
			if !hasNextTok {
				completedPages = true
				break
			}
			after = nextTok
		}
		if dayOK && !completedPages {
			dayOK = false
			cursorLoopOrTrunc = true
			truncErr := fmt.Errorf("Vast.ai charges pagination for %s exceeded 50 pages", dayKey)
			dayErrors[dayKey] = truncErr
			if firstErr == nil {
				firstErr = truncErr
			}
		}
		if dayOK && maxExpectedTotal >= 0 {
			if totalAcceptedRows != maxExpectedTotal {
				dayOK = false
				if totalAcceptedRows > maxExpectedTotal {
					cursorLoopOrTrunc = true
				}
				totErr := fmt.Errorf("Vast.ai charges for %s returned %d rows, expected total %d", dayKey, totalAcceptedRows, maxExpectedTotal)
				dayErrors[dayKey] = totErr
				if firstErr == nil {
					firstErr = totErr
				}
			} else if allUnIDdTableWithContract && len(seenContracts) != maxExpectedTotal {
				dayOK = false
				cursorLoopOrTrunc = true
				totErr := fmt.Errorf("Vast.ai charges for %s returned %d distinct contracts, expected total %d", dayKey, len(seenContracts), maxExpectedTotal)
				dayErrors[dayKey] = totErr
				if firstErr == nil {
					firstErr = totErr
				}
			}
		}
		if dayOK {
			mergeDayMap(dayKey, dayMap)
			completeDays[dayKey] = true
		} else if cursorLoopOrTrunc {
			// On a cyclic, duplicate-contract, or truncated cursor stream, preserve ONLY the single
			// guaranteed-unrepeated page 0 so repeated un-ID'd rows across broken cursors can never
			// poison durable max-watermark ledgers.
			mergeDayMap(dayKey, page0Map)
		} else {
			mergeDayMap(dayKey, dayMap)
		}
	}
	return datedChargesResult{ByContract: outMap, CompleteDays: completeDays, DayErrors: dayErrors, Supported: m.chargesSupported.Load()}, firstErr
}

func (m *vastMarket) EndExaminer(ctx context.Context, id string) error {
	return m.End(ctx, id)
}
