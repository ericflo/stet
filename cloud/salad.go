package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// --- Salad (https://docs.salad.com/reference) --------------------------------------------------
//
// Salad rents GPUs in people's own PCs, by class of GPU ("RTX 4090 (24 GB)") rather than by
// machine, at a price an hour for each priority: at high priority a machine is not taken back
// for somebody else's work. The price takes in the CPUs and memory. A machine is a container
// group of one replica, in one project of one organization. Its key, Salad-Api-Key, is a user's,
// and reaches every organization the user is in: the fleet's is a second user's, in stet's
// organization alone.

const saladAPI = "https://api.salad.com/api/public"

// saladPriority is the priority machines are rented at, and priced by.
const saladPriority = "high"

type saladMarket struct {
	a            *api
	org, project string
	mu           sync.Mutex
	classes      []saladClass
	classesAt    time.Time
	stock        map[string]int // by class ID, as last asked
	stockAt      map[string]time.Time
	now          func() time.Time
}

func newSalad(base, key, org, project string) *saladMarket {
	return &saladMarket{a: newAPI("salad", base, "Salad-Api-Key", key), org: org, project: project,
		stock: map[string]int{}, stockAt: map[string]time.Time{}, now: time.Now}
}

func (m *saladMarket) Name() string { return "salad" }

func (m *saladMarket) Caps() Caps { return Caps{Rents: true} }

func (m *saladMarket) orgPath() string { return "/organizations/" + url.PathEscape(m.org) }

type saladClass struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Type   string `json:"gpu_class_type"`
	Prices []struct {
		Price    string `json:"price"`
		Priority string `json:"priority"`
	} `json:"prices"`
}

func (c saladClass) price(priority string) float64 {
	for _, p := range c.Prices {
		if p.Priority == priority {
			v, _ := strconv.ParseFloat(p.Price, 64)
			return v
		}
	}
	return 0
}

// saladName is a class's name in two: "RTX 4090 (24 GB)" is an RTX 4090 with 24 GB.
var saladName = regexp.MustCompile(`^(.*?)\s*\((\d+)\s*GB\)$`)

func saladCard(name string) (card string, memGB int) {
	if m := saladName.FindStringSubmatch(name); m != nil {
		memGB, _ = strconv.Atoi(m[2])
		return m[1], memGB
	}
	return name, 0
}

func saladMaker(name string) string {
	if strings.HasPrefix(name, "AMD") {
		return "AMD"
	}
	return "NVIDIA"
}

// gpuClasses are the classes Salad rents, asked again every ten minutes at most.
func (m *saladMarket) gpuClasses(ctx context.Context) ([]saladClass, error) {
	return m.gpuClassesWith(ctx, true)
}

func (m *saladMarket) gpuClassesWith(ctx context.Context, retry bool) ([]saladClass, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.classes != nil && m.now().Sub(m.classesAt) < 10*time.Minute {
		return m.classes, nil
	}
	var out struct {
		Items []saladClass `json:"items"`
	}
	var err error
	if retry {
		_, err = m.a.do(ctx, "GET", m.orgPath()+"/gpu-classes", nil, &out)
	} else {
		_, err = m.a.doOnce(ctx, "GET", m.orgPath()+"/gpu-classes", nil, &out)
	}
	if err != nil {
		return nil, err
	}
	m.classes, m.classesAt = out.Items, m.now()
	return m.classes, nil
}

// available is how many machines of a class are free at the priority rented at, for a machine
// of the size needed. Salad asks that this be asked sparingly: each class's answer is kept for
// ten minutes.
func (m *saladMarket) available(ctx context.Context, class string, n Need) (int, error) {
	m.mu.Lock()
	if at, ok := m.stockAt[class]; ok && m.now().Sub(at) < 10*time.Minute {
		s := m.stock[class]
		m.mu.Unlock()
		return s, nil
	}
	m.mu.Unlock()
	body := map[string]any{"gpu_classes": []string{class}}
	if n.MinCPUs > 0 {
		body["cpu"] = n.MinCPUs
	}
	if n.MinRAMGB > 0 {
		body["memory"] = n.MinRAMGB * 1024
	}
	if n.DiskGB > 0 {
		body["storage_amount"] = int64(n.DiskGB) << 30
	}
	var out struct {
		High   int `json:"available_gpu_high"`
		Medium int `json:"available_gpu_medium"`
		Low    int `json:"available_gpu_low"`
		Batch  int `json:"available_gpu_batch"`
	}
	if _, err := m.a.do(ctx, "POST", m.orgPath()+"/availability/sce-gpu-availability", body, &out); err != nil {
		return 0, err
	}
	s := map[string]int{"high": out.High, "medium": out.Medium, "low": out.Low, "batch": out.Batch}[saladPriority]
	m.mu.Lock()
	m.stock[class], m.stockAt[class] = s, m.now()
	m.mu.Unlock()
	return s, nil
}

// Offers are the classes that could hold a grade, with how many are free now. Only those that
// fit are asked about. Salad does not say the hosts' drivers: the machine checks its own.
func (m *saladMarket) Offers(ctx context.Context, n Need) ([]Offer, error) {
	classes, err := m.gpuClasses(ctx)
	if err != nil {
		return nil, err
	}
	var out []Offer
	for _, c := range classes {
		card, mem := saladCard(c.Name)
		price := c.price(saladPriority)
		if saladMaker(c.Name) != "NVIDIA" || mem < n.MinGPUMemGB || unfitGPU.MatchString(c.Name) || !validRate(price) {
			continue
		}
		stock, err := m.available(ctx, c.ID, n)
		if err != nil {
			return nil, err
		}
		if stock <= 0 {
			continue
		}
		out = append(out, Offer{Market: "salad", Card: card, Model: c.Name, Name: card, ID: c.ID, Maker: "NVIDIA",
			MemoryGB: mem, Price: price, Stock: stock, Trust: c.Type})
	}
	return out, nil
}

// Rent makes a container group of one replica on the class offered, at the priority rented
// at, with the worker as its command and the size needed. Its name has more after the handle,
// since Salad never takes a name twice; its display name is the handle. An answer lost on the
// way is looked for by its name.
func (m *saladMarket) Rent(ctx context.Context, o Offer, l Launch) (*Rental, error) {
	name := l.Name + "-" + newID()[:5]
	env := map[string]string{"STET_MARKET": "salad", "STET_WORKER_SCRIPT": gzipB64(l.Script)}
	for k, v := range l.Env {
		env[k] = v
	}
	body := map[string]any{
		"name": name, "display_name": l.Name, "replicas": 1, "autostart_policy": true, "restart_policy": "never",
		"container": map[string]any{
			"image": l.Image, "command": []string{"bash", "-c", workerInner}, "environment_variables": env, "priority": saladPriority,
			"resources": map[string]any{"cpu": max(l.Need.MinCPUs, 1), "memory": max(l.Need.MinRAMGB, 1) * 1024,
				"gpu_classes": []string{o.ID}, "storage_amount": int64(max(l.Need.DiskGB, 1)) << 30},
		},
	}
	path := m.orgPath() + "/projects/" + url.PathEscape(m.project) + "/containers"
	var out saladGroup
	status, err := m.a.doOnce(ctx, "POST", path, body, &out)
	if err != nil {
		switch {
		case errors.Is(err, errRequestNotSent):
			return nil, fmt.Errorf("%w: %w", errRentNotSent, err)
		case status >= 400 && status < 500 && status != http.StatusRequestTimeout:
			return nil, fmt.Errorf("%w (%v)", errRentRejected, err)
		case status == 0 || status == http.StatusRequestTimeout || status >= 500:
			if _, gerr := m.a.do(ctx, "GET", path+"/"+url.PathEscape(name), nil, &out); gerr == nil && out.Name == name {
				err = nil
			}
		}
	}
	if err != nil {
		return nil, err
	}
	state := saladState(out.CurrentState.Status)
	if state == "" || state == "unknown" {
		state = "starting"
	}
	r := &Rental{Market: "salad", ID: name, Name: l.Name, Card: o.Card, Price: o.Price, State: state, Status: out.CurrentState.Status, Created: time.Now()}
	if out.CurrentState.Counts != nil && out.CurrentState.Counts.Running != nil && *out.CurrentState.Counts.Running >= 0 {
		running := *out.CurrentState.Counts.Running
		r.BillableReplicas = running
		if running == 0 || validRate(o.Price) {
			r.HasBillablePrice = true
			if validRate(o.Price) {
				r.BillablePrice = o.Price * float64(running)
			}
		}
	} else if out.CurrentState.Counts == nil && (state == "starting" || state == "stopped") {
		// Salad does not bill container instances while allocating/creating before entering running.
		r.HasBillablePrice = true
		r.BillableReplicas = 0
		r.BillablePrice = 0
	}
	return r, nil
}

type saladStatusCounts struct {
	Allocating *int `json:"allocating_count"`
	Creating   *int `json:"creating_count"`
	Running    *int `json:"running_count"`
	Stopping   *int `json:"stopping_count"`
}

func saladCountVal(p *int) int {
	if p == nil || *p < 0 {
		return 0
	}
	return *p
}

// saladGroup is one container group, of the fields read here.
type saladGroup struct {
	ID           string    `json:"id"`
	Name         string    `json:"name"`
	DisplayName  string    `json:"display_name"`
	Replicas     int       `json:"replicas"`
	Priority     string    `json:"priority"`
	CreateTime   time.Time `json:"create_time"`
	CurrentState struct {
		Status      string             `json:"status"`
		Description *string            `json:"description"`
		Counts      *saladStatusCounts `json:"instance_status_counts"`
	} `json:"current_state"`
	Container struct {
		Resources struct {
			GPUClasses []string `json:"gpu_classes"`
		} `json:"resources"`
	} `json:"container"`
}

func saladState(status string) string {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "pending", "deploying", "preparing":
		return "starting"
	case "running":
		return "running"
	case "stopped", "succeeded", "failed":
		return "stopped"
	}
	return "unknown"
}

func saladGroupRental(g saladGroup, byID map[string]saladClass) Rental {
	var allocating, creating, running, stopping int
	hasCounts := g.CurrentState.Counts != nil
	hasRunningCount := false
	if hasCounts {
		allocating = saladCountVal(g.CurrentState.Counts.Allocating)
		creating = saladCountVal(g.CurrentState.Counts.Creating)
		stopping = saladCountVal(g.CurrentState.Counts.Stopping)
		if g.CurrentState.Counts.Running != nil && *g.CurrentState.Counts.Running >= 0 {
			running = *g.CurrentState.Counts.Running
			hasRunningCount = true
		}
	}
	active := allocating + creating + running + stopping
	state := saladState(g.CurrentState.Status)
	if active > 0 && state != "starting" {
		state = "running"
	}
	replicas := 1
	if state == "running" || state == "starting" || state == "unknown" {
		replicas = max(1, active, g.Replicas)
	}
	r := Rental{
		Market: "salad", ID: g.Name, Name: g.DisplayName,
		Replicas: replicas, State: state, Status: g.CurrentState.Status, Created: g.CreateTime,
	}
	switch {
	case running > 0:
		r.Up, r.Phase = "yes", "running"
	case creating > 0:
		r.Up, r.Phase = "no", "creating: pulling the image"
	case allocating > 0:
		r.Up, r.Phase = "no", "allocating: looking for a node"
	case stopping > 0:
		r.Up, r.Phase = "no", "stopping"
	default:
		r.Up, r.Phase = "no", g.CurrentState.Status
	}
	r.Detail = r.Phase
	if replicas > 1 {
		r.Detail += fmt.Sprintf(" (%d replicas)", replicas)
	}
	if d := g.CurrentState.Description; d != nil && *d != "" {
		r.Detail += ": " + *d
	}
	var unitPrice float64
	missingClassPrice := false
	for _, cid := range g.Container.Resources.GPUClasses {
		sc, ok := byID[cid]
		if !ok {
			missingClassPrice = true
			continue
		}
		p := sc.price(g.Priority)
		if r.Card == "" {
			r.Card, _ = saladCard(sc.Name)
		}
		if validRate(p) {
			if p > unitPrice {
				unitPrice = p
				r.Card, _ = saladCard(sc.Name)
			}
		} else {
			missingClassPrice = true
		}
	}
	if len(g.Container.Resources.GPUClasses) == 0 {
		missingClassPrice = true
	}
	if validRate(unitPrice) {
		r.Price = unitPrice * float64(replicas)
	}
	// Salad bills only container instances in the "running" state (not allocating/creating/stopping),
	// while requested Replicas and prospective Price still reserve admission slots and hourly headroom.
	// Require an explicit non-negative running_count (not omitted/null) before recording a $0/h
	// billable rate on a running group, and only mark HasBillablePrice=true when running_count==0
	// or unitPrice is known so an unpriced running group is never frozen as a $0/h ZeroBilled segment.
	if hasRunningCount {
		r.BillableReplicas = running
		if r.BillableReplicas == 0 {
			r.HasBillablePrice = true
			r.BillablePrice = 0
		} else if validRate(unitPrice) {
			r.HasBillablePrice = true
			r.BillablePrice = unitPrice * float64(r.BillableReplicas)
		}
	} else if !hasCounts && (state == "starting" || state == "stopped") {
		r.HasBillablePrice = true
		r.BillableReplicas = 0
		r.BillablePrice = 0
	}
	if missingClassPrice {
		r.PartialRate = true
	}
	return r
}

// Rentals are the project's container groups, each one machine. A group's display name is
// the worker key's handle; its name has more after it, since Salad never takes a name twice.
func (m *saladMarket) Rentals(ctx context.Context) ([]Rental, error) {
	return m.rentalsWith(ctx, true)
}

func (m *saladMarket) RentalsOnce(ctx context.Context) ([]Rental, error) {
	return m.rentalsWith(ctx, false)
}

func (m *saladMarket) rentalsWith(ctx context.Context, retry bool) ([]Rental, error) {
	var raw json.RawMessage
	var err error
	if retry {
		_, err = m.a.do(ctx, "GET", m.orgPath()+"/projects/"+url.PathEscape(m.project)+"/containers", nil, &raw)
	} else {
		_, err = m.a.doOnce(ctx, "GET", m.orgPath()+"/projects/"+url.PathEscape(m.project)+"/containers", nil, &raw)
	}
	if err != nil {
		return nil, err
	}
	b := bytes.TrimSpace(raw)
	if len(b) == 0 || b[0] != '{' {
		return nil, &APIError{Market: "salad", Status: 200, Detail: "expected JSON object in Salad inventory response"}
	}
	var out struct {
		Items json.RawMessage `json:"items"`
	}
	if err := json.Unmarshal(b, &out); err != nil {
		return nil, err
	}
	ib := bytes.TrimSpace(out.Items)
	if len(ib) == 0 || ib[0] != '[' {
		return nil, &APIError{Market: "salad", Status: 200, Detail: "missing items array in Salad inventory response"}
	}
	var items []saladGroup
	if err := json.Unmarshal(ib, &items); err != nil {
		return nil, err
	}
	classes, _ := m.gpuClassesWith(ctx, retry) // for the price; without them it is not known
	byID := map[string]saladClass{}
	for _, c := range classes {
		byID[c.ID] = c
	}
	var rentals []Rental
	for _, g := range items {
		rentals = append(rentals, saladGroupRental(g, byID))
	}
	return rentals, nil
}

// Lookup verifies one Salad container group directly by ID when a listing omits it.
func (m *saladMarket) Lookup(ctx context.Context, id string) (*Rental, bool, error) {
	return m.lookupWith(ctx, id, true)
}

func (m *saladMarket) LookupOnce(ctx context.Context, id string) (*Rental, bool, error) {
	return m.lookupWith(ctx, id, false)
}

func (m *saladMarket) lookupWith(ctx context.Context, id string, retry bool) (*Rental, bool, error) {
	var g saladGroup
	var status int
	var err error
	if retry {
		status, err = m.a.do(ctx, "GET", m.orgPath()+"/projects/"+url.PathEscape(m.project)+"/containers/"+url.PathEscape(id), nil, &g)
	} else {
		status, err = m.a.doOnce(ctx, "GET", m.orgPath()+"/projects/"+url.PathEscape(m.project)+"/containers/"+url.PathEscape(id), nil, &g)
	}
	if status == 404 {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	if g.Name == "" || g.Name != id {
		return nil, false, fmt.Errorf("Salad lookup for %q returned unexpected container group %q", id, g.Name)
	}
	classes, _ := m.gpuClassesWith(ctx, retry)
	byID := map[string]saladClass{}
	for _, c := range classes {
		byID[c.ID] = c
	}
	r := saladGroupRental(g, byID)
	return &r, true, nil
}

// Logs are what the container group's container has said, from Salad's log store (queries are
// limited a day, so this is asked only of a machine that failed, or a probe); failing that, what
// Salad's system has said of the group.
func (m *saladMarket) Logs(ctx context.Context, id string, n int) ([]string, error) {
	now := m.now().UTC()
	// Salad refuses this query with the project's name in it too; a group's name is the
	// organization's alone anyway.
	q := fmt.Sprintf(`resource.type = "container" AND resource.labels.container_group_name = "%s"`, id)
	var raw json.RawMessage
	_, err := m.a.do(ctx, "POST", m.orgPath()+"/log-entries", map[string]any{
		"query": q, "start_time": now.Add(-6 * time.Hour).Format(time.RFC3339), "end_time": now.Format(time.RFC3339),
		"sort_order": "asc", "page_size": max(n, 1),
	}, &raw)
	if err == nil {
		if lines := logLines(raw); len(lines) > 0 {
			return lastLines(lines, n), nil
		}
	}
	var sys json.RawMessage
	if _, serr := m.a.do(ctx, "GET", m.orgPath()+"/projects/"+url.PathEscape(m.project)+"/containers/"+url.PathEscape(id)+"/system-logs", nil, &sys); serr != nil {
		if err != nil {
			return nil, err
		}
		return nil, serr
	}
	return lastLines(logLines(sys), n), nil
}

// End deletes a container group; one already gone is not an error.
func (m *saladMarket) End(ctx context.Context, id string) error {
	status, err := m.a.do(ctx, "DELETE", m.orgPath()+"/projects/"+url.PathEscape(m.project)+"/containers/"+url.PathEscape(id), nil, nil)
	if status == 404 {
		return nil
	}
	return err
}

// Check asks for the organization's quotas and the project: the key works, the organization is
// the user's, and the project is there. Salad does not say the balance.
func (m *saladMarket) Check(ctx context.Context) (Account, error) {
	var q struct {
		Groups struct {
			Quota int `json:"container_replicas_quota"`
			Used  int `json:"container_replicas_used"`
		} `json:"container_groups_quotas"`
	}
	if _, err := m.a.do(ctx, "GET", m.orgPath()+"/quotas", nil, &q); err != nil {
		var e *APIError
		if errors.As(err, &e) && e.Status == 404 {
			return Account{}, fmt.Errorf("Salad has no organization %q that this key's user is in (SALAD_ORG)", m.org)
		}
		return Account{}, err
	}
	// Salad's API has no call that reads a project; listing its container groups is refused
	// with 404 (project_not_found_exception) when there is no such project.
	if _, err := m.a.do(ctx, "GET", m.orgPath()+"/projects/"+url.PathEscape(m.project)+"/containers", nil, nil); err != nil {
		var e *APIError
		if errors.As(err, &e) && e.Status == 404 {
			return Account{}, fmt.Errorf("the organization %q has no project %q: make it at portal.salad.com, or set SALAD_PROJECT to the one there", m.org, m.project)
		}
		return Account{}, err
	}
	return Account{Note: fmt.Sprintf("%d of %d replicas in use", q.Groups.Used, q.Groups.Quota)}, nil
}
