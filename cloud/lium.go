package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

// --- Lium (https://docs.lium.io) ---------------------------------------------------------------
//
// Lium lists each provider's node as an executor, with its GPUs, its driver and a price for each
// GPU. Its nodes are in two tiers: secure, and spot, which a provider may take back at any time;
// only secure ones are offered. Its key is sent as X-API-Key.

const liumAPI = "https://lium.io/api"

type liumMarket struct{ a *api }

func newLium(base, key string) *liumMarket {
	return &liumMarket{a: newAPI("lium", base, "X-API-Key", key)}
}

func (m *liumMarket) Name() string { return "lium" }

func (m *liumMarket) Caps() Caps { return Caps{Rents: true} }

// The image a machine on Lium runs: Lium's own Ubuntu 24.04 with CUDA 13.0, which its nodes
// keep pulled, and whose pull is not billed (a pod is billed from RUNNING).
const liumImage, liumImageTag = "daturaai/pytorch", "2.12.0-py3.12-cuda13.0.2-devel-ubuntu24.04-dind-lium1"

// liumCommand is the worker as Lium's start command: Lium refuses one with a shell's
// characters unless it is all one bash -c '…'.
const liumCommand = `bash -c '` + workerInner + `'`

// liumHours is how long Lium lets a pod live, whatever becomes of the fleet: its own backstop.
const liumHours = 6

// liumExecutor is one node, of the fields read here. Memory and disk are in kB.
type liumExecutor struct {
	ID                   string  `json:"id"`
	MachineName          string  `json:"machine_name"`
	PricePerGPU          float64 `json:"price_per_gpu"`
	GPUCount             int     `json:"gpu_count"`
	AvailableGPUCount    int     `json:"available_gpu_count"`
	MinGPUCountForRental *int    `json:"min_gpu_count_for_rental"`
	Tier                 string  `json:"tier"`
	FrequentRentFailures bool    `json:"frequent_rent_failures"`
	MaxCUDAVersion       float64 `json:"max_cuda_version"`
	Specs                struct {
		CPU struct {
			Count int `json:"count"`
		} `json:"cpu"`
		GPU struct {
			Driver  string `json:"driver"`
			Details []struct {
				Name     string  `json:"name"`
				Capacity float64 `json:"capacity"` // MiB
			} `json:"details"`
		} `json:"gpu"`
		RAM struct {
			Total float64 `json:"total"`
		} `json:"ram"`
		HardDisk struct {
			Free float64 `json:"free"`
		} `json:"hard_disk"`
	} `json:"specs"`
	Location struct {
		CountryCode string `json:"country_code"`
	} `json:"location"`
}

// liumOffer is a node as an offer of one of its GPUs, if it has one to give that meets the need:
// a secure node, free, that rents a GPU at a time, with a driver new enough, and its CPUs,
// memory and disk shared out among its GPUs enough for one.
func liumOffer(e liumExecutor, n Need) (Offer, bool) {
	if _, blocked := blockedRegion(e.Location.CountryCode); blocked {
		return Offer{}, false
	}
	gpus := max(e.GPUCount, 1)
	if e.Tier != "secure" || e.AvailableGPUCount < 1 || e.FrequentRentFailures || !validRate(e.PricePerGPU) {
		return Offer{}, false
	}
	if e.MinGPUCountForRental != nil && *e.MinGPUCountForRental > 1 {
		return Offer{}, false
	}
	cuda := driverCUDA(e.Specs.GPU.Driver)
	if e.MaxCUDAVersion > 0 {
		cuda = strconv.FormatFloat(e.MaxCUDAVersion, 'f', -1, 64)
	}
	if !cudaAtLeast(cuda, n.MinCUDA) {
		return Offer{}, false
	}
	if e.Specs.CPU.Count/gpus < n.MinCPUs || e.Specs.RAM.Total/1e6/float64(gpus) < float64(n.MinRAMGB) || e.Specs.HardDisk.Free/1e6 < float64(n.DiskGB) {
		return Offer{}, false
	}
	mem := 0.0
	if len(e.Specs.GPU.Details) > 0 {
		mem = e.Specs.GPU.Details[0].Capacity
	}
	maker := "NVIDIA"
	if !strings.HasPrefix(e.MachineName, "NVIDIA") {
		maker = strings.SplitN(e.MachineName, " ", 2)[0]
	}
	return Offer{
		Market: "lium", Card: shortGPU(e.MachineName), Model: e.MachineName, Name: shortGPU(e.MachineName), ID: e.ID,
		Maker: maker, MemoryGB: int(math.Round(mem / 1024)), Price: e.PricePerGPU, Stock: e.AvailableGPUCount,
		CUDA: cuda, Trust: e.Tier, Region: e.Location.CountryCode,
	}, true
}

// Offers are the nodes Lium lists, of those that meet the need. The list is the one its site
// shows, which needs no key.
func (m *liumMarket) Offers(ctx context.Context, n Need) ([]Offer, error) {
	var nodes []liumExecutor
	if _, err := m.a.do(ctx, "GET", "/executors?view=summary&reliable_only=true", nil, &nodes); err != nil {
		return nil, err
	}
	var out []Offer
	for _, e := range nodes {
		if o, ok := liumOffer(e, n); ok {
			out = append(out, o)
		}
	}
	return out, nil
}

// PrepareRent creates Lium's one-time container template before Fleet performs its final
// admission refresh and writes the pending reservation, so a slow POST /templates call never
// ages an approved admission snapshot before POST /executors/{id}/rent.
func (m *liumMarket) PrepareRent(ctx context.Context, _ Offer, l Launch) (Launch, error) {
	if sshKey(l) == "" {
		return l, fmt.Errorf("%w: Lium rents only with an SSH public key: there is none in ~/.ssh", errRentRejected)
	}
	if l.TemplateID != "" {
		return l, nil
	}
	// A Lium container's own disk is a few GB, most of it the image's: stet, its libraries
	// and what it fetches go on the pod's volume, /workspace.
	env := map[string]string{"STET_MARKET": "lium", "STET_WORKER_SCRIPT": gzipB64(l.Script),
		"STET_WORKER_HOME": "/workspace/root", "STET_WORKER_OPT": "/workspace/opt/stet"}
	// Lium's machines only grade: neither of stet's sandboxes can be made there (probed Nov 21:
	// Sysbox holds the one seccomp listener the container sandbox needs, and bubblewrap
	// cannot mount proc, nor have systemd's scope for its limits).
	for k, v := range l.Env {
		env[k] = v
	}
	var tpl struct {
		ID string `json:"id"`
	}
	if _, err := m.a.doOnce(ctx, "POST", "/templates", map[string]any{
		"name": "stet-" + l.Name + "-" + newID()[:8], "docker_image": liumImage, "docker_image_tag": liumImageTag,
		"category": "PYTORCH", "volumes": []string{"/workspace"}, "environment": env, "startup_commands": liumCommand,
		"is_private": true, "one_time_template": true,
	}, &tpl); err != nil {
		if errors.Is(err, errRequestNotSent) {
			return l, fmt.Errorf("%w: Lium's template for %s: %w", errRentNotSent, l.Name, err)
		}
		// Template creation alone never rents a GPU instance.
		return l, fmt.Errorf("%w: Lium's template for %s: %w", errRentRejected, l.Name, err)
	}
	if tpl.ID == "" {
		return l, fmt.Errorf("%w: Lium made a template, and gave no ID for it", errRentRejected)
	}
	l.TemplateID = tpl.ID
	return l, nil
}

// CleanupPreparedRent deletes a prepared one-time Lium template when the fleet abandons the
// purchase attempt before sending POST /executors/{id}/rent (or after a confirmed rejection that
// never created a pod), avoiding leaked orphan templates while preserving templates for uncertain
// sent rent outcomes.
func (m *liumMarket) CleanupPreparedRent(ctx context.Context, l Launch) error {
	if strings.TrimSpace(l.TemplateID) == "" {
		return nil
	}
	status, err := m.a.doOnce(ctx, "DELETE", "/templates/"+url.PathEscape(l.TemplateID), nil, nil)
	if err != nil && status != 404 {
		return err
	}
	return nil
}

// Rent rents one GPU on a node. Lium takes a container's settings only from a template, so each
// machine has a template of its own, used once: its environment, the worker script among it,
// and the worker as the container's command. The rent pays no more than the price offered
// (409 when it rose: the next offer may do) and ends the pod by itself after liumHours.
func (m *liumMarket) Rent(ctx context.Context, o Offer, l Launch) (*Rental, error) {
	key := sshKey(l)
	if key == "" {
		return nil, fmt.Errorf("%w: Lium rents only with an SSH public key: there is none in ~/.ssh", errRentRejected)
	}
	if l.TemplateID == "" {
		var err error
		l, err = m.PrepareRent(ctx, o, l)
		if err != nil {
			return nil, err
		}
	}
	body := map[string]any{
		"pod_name": l.Name, "user_public_key": key, "template_id": l.TemplateID, "gpu_count": 1, "termination_hours": liumHours,
		"expected_price_per_gpu_hour": o.Price, "enable_backups": false, "enable_jupyter": false, "enable_volume_encryption": false,
	}
	idem := map[string]string{"Idempotency-Key": newID()}
	var out struct {
		Success *bool  `json:"success"`
		PodID   string `json:"pod_id"`
	}
	status, err := m.a.doWithOnce(ctx, "POST", "/executors/"+url.PathEscape(o.ID)+"/rent", idem, body, &out)
	findCreated := func() *Rental {
		rs, lerr := m.Rentals(ctx)
		if lerr != nil {
			return nil
		}
		var matched []*Rental
		for i := range rs {
			if rs[i].Name == l.Name && rs[i].live() && !l.KnownIDs[rs[i].ID] {
				if !validRate(rs[i].Price) && validRate(o.Price) {
					rs[i].Price = o.Price
				}
				matched = append(matched, &rs[i])
			}
		}
		if len(matched) == 1 {
			return matched[0]
		}
		return nil
	}
	switch {
	case err == nil && out.PodID != "" && (out.Success == nil || *out.Success):
		return &Rental{Market: "lium", ID: out.PodID, Name: l.Name, Card: o.Card, Price: o.Price, State: "starting", Status: "PENDING", Created: time.Now()}, nil
	case err == nil && out.Success != nil && !*out.Success:
		return nil, fmt.Errorf("%w: Lium refused rent (%d)", errRentRejected, status)
	case err == nil:
		if found := findCreated(); found != nil {
			return found, nil
		}
		return nil, fmt.Errorf("Lium answered %d to a rent, without a pod", status)
	case errors.Is(err, errRequestNotSent):
		return nil, fmt.Errorf("%w: %w", errRentNotSent, err)
	case status == 400 || status == 404 || status == 409 || status == 410:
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

// liumPod is one of the account's pods, of the fields read here.
type liumPod struct {
	ID          string   `json:"id"`
	PodName     string   `json:"pod_name"`
	GPUName     string   `json:"gpu_name"`
	Status      string   `json:"status"`
	Price       *float64 `json:"price"`
	CreatedAt   string   `json:"created_at"` // without a zone: UTC
	Phase       *string  `json:"phase"`      // while it is created: "pulling image", "starting container", …
	SSH         string   `json:"ssh_connect_cmd"`
	NodeOffline bool     `json:"node_offline"` // its node fails its health checks
}

// liumTime reads Lium's times, which come with or without a zone (UTC when without).
func liumTime(s string) time.Time {
	for _, layout := range []string{time.RFC3339Nano, "2006-01-02T15:04:05.999999999"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t
		}
	}
	return time.Time{}
}

// liumState is what a pod's status comes to.
func liumState(status string) string {
	switch status {
	case "PENDING", "START_PENDING", "REBOOT_PENDING":
		return "starting"
	case "RUNNING":
		return "running"
	case "STOPPED", "STOP_PENDING", "FAILED", "CREATION_FAILED", "BROKEN", "REBOOT_FAILED":
		return "stopped"
	case "DELETING":
		return "gone"
	}
	return strings.ToLower(status)
}

func liumPodRental(p liumPod) Rental {
	price := 0.0
	if p.Price != nil {
		price = *p.Price
	}
	r := Rental{Market: "lium", ID: p.ID, Name: p.PodName, Card: shortGPU(p.GPUName), Price: price,
		State: liumState(p.Status), Status: p.Status, Created: liumTime(p.CreatedAt)}
	r.Phase = strings.ToLower(p.Status)
	if p.Phase != nil && *p.Phase != "" {
		r.Phase += ": " + *p.Phase
	}
	r.Up = map[bool]string{true: "yes", false: "no"}[p.Status == "RUNNING"]
	r.Detail = r.Phase
	if p.NodeOffline {
		r.Phase += " (node offline)"
		r.Detail = r.Phase
	}
	return r
}

// Rentals are the pods the key may see: with pod visibility "own", those it rented.
func (m *liumMarket) Rentals(ctx context.Context) ([]Rental, error) {
	return m.rentalsWith(ctx, true)
}

func (m *liumMarket) RentalsOnce(ctx context.Context) ([]Rental, error) {
	return m.rentalsWith(ctx, false)
}

func (m *liumMarket) rentalsWith(ctx context.Context, retry bool) ([]Rental, error) {
	var raw json.RawMessage
	var err error
	if retry {
		_, err = m.a.do(ctx, "GET", "/pods", nil, &raw)
	} else {
		_, err = m.a.doOnce(ctx, "GET", "/pods", nil, &raw)
	}
	if err != nil {
		return nil, err
	}
	b := bytes.TrimSpace(raw)
	if len(b) == 0 || b[0] != '[' {
		return nil, &APIError{Market: "lium", Status: 200, Detail: "missing pods array in inventory response"}
	}
	var pods []liumPod
	if err := json.Unmarshal(b, &pods); err != nil {
		return nil, err
	}
	out := make([]Rental, 0, len(pods))
	for _, p := range pods {
		out = append(out, liumPodRental(p))
	}
	return out, nil
}

// Lookup verifies one Lium pod directly by ID when a listing omits it.
func (m *liumMarket) Lookup(ctx context.Context, id string) (*Rental, bool, error) {
	return m.lookupWith(ctx, id, true)
}

func (m *liumMarket) LookupOnce(ctx context.Context, id string) (*Rental, bool, error) {
	return m.lookupWith(ctx, id, false)
}

func (m *liumMarket) lookupWith(ctx context.Context, id string, retry bool) (*Rental, bool, error) {
	var p liumPod
	var status int
	var err error
	if retry {
		status, err = m.a.do(ctx, "GET", "/pods/"+url.PathEscape(id), nil, &p)
	} else {
		status, err = m.a.doOnce(ctx, "GET", "/pods/"+url.PathEscape(id), nil, &p)
	}
	if status == 404 {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	if p.ID == "" || p.ID != id {
		return nil, false, fmt.Errorf("Lium lookup for %q returned unexpected pod id %q", id, p.ID)
	}
	r := liumPodRental(p)
	return &r, true, nil
}

// sshTo is where to log in to a pod: "root@host", and the port.
func (m *liumMarket) sshTo(ctx context.Context, id string) (string, int, error) {
	var pods []liumPod
	if _, err := m.a.do(ctx, "GET", "/pods", nil, &pods); err != nil {
		return "", 0, err
	}
	for _, p := range pods {
		if p.ID == id {
			var who string
			var port int
			if _, err := fmt.Sscanf(p.SSH, "ssh %s -p %d", &who, &port); err == nil {
				return who, port, nil
			}
			return "", 0, fmt.Errorf("Lium gives no way in to it yet (%q)", p.SSH)
		}
	}
	return "", 0, errors.New("Lium does not list it")
}

// Logs are what Lium has of a pod: its container's, and its own of making it.
func (m *liumMarket) Logs(ctx context.Context, id string, n int) ([]string, error) {
	var raw json.RawMessage
	if _, err := m.a.do(ctx, "GET", "/pods/"+url.PathEscape(id)+"/logs", nil, &raw); err != nil {
		var pod struct {
			PodStatus json.RawMessage `json:"pod_status"`
		}
		if _, perr := m.a.do(ctx, "GET", "/pods/"+url.PathEscape(id), nil, &pod); perr != nil || len(pod.PodStatus) == 0 {
			return nil, err
		}
		return lastLines(logLines(pod.PodStatus), n), nil
	}
	return lastLines(logLines(raw), n), nil
}

// End deletes a pod; one already gone is not an error.
func (m *liumMarket) End(ctx context.Context, id string) error {
	status, err := m.a.do(ctx, "DELETE", "/pods/"+url.PathEscape(id), nil, nil)
	if status == 404 {
		return nil
	}
	return err
}

// Check asks for the account: the key works, and the balance left.
func (m *liumMarket) Check(ctx context.Context) (Account, error) {
	var me struct {
		Balance float64 `json:"balance"`
	}
	if _, err := m.a.do(ctx, "GET", "/users/me", nil, &me); err != nil {
		return Account{}, err
	}
	if _, err := m.a.do(ctx, "GET", "/pods", nil, nil); err != nil {
		return Account{}, err
	}
	return Account{Balance: me.Balance, Known: true}, nil
}
