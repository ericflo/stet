package main

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// --- Clore.ai (https://docs.clore.ai/for-hosts/api) --------------------------------------------
//
// Clore lists each host's server, with a price a day in each currency it takes. Orders are paid
// from a balance kept in USD-Blockchain, bought with USDT or USDC. Its key, sent as "auth", is
// the account's own, with no scopes. It answers 200 even when it says no, with a code: 0 is yes.

const cloreAPI = "https://api.clore.ai/v1"

// cloreCurrency is the currency orders are paid in.
const cloreCurrency = "USD-Blockchain"

// cloreFee is what Clore adds to an on-demand order, and once to each order that lives past ten
// minutes.
const cloreFee, cloreOrderFee = 0.05, 0.10

type cloreMarket struct {
	a         *api
	lastOrder time.Time // Clore takes one order every five seconds
	sleep     func(context.Context, time.Duration) error
}

func newClore(base, key string) *cloreMarket {
	return &cloreMarket{a: newAPI("clore", base, "auth", key), sleep: sleepCtx}
}

func (m *cloreMarket) Name() string { return "clore" }

func (m *cloreMarket) Caps() Caps { return Caps{Rents: true} }

// cloreHours is how long Clore lets an order live, whatever becomes of the fleet: its own
// backstop.
const cloreHours = 6

// cloreEnvValue is the longest value Clore takes for one variable.
const cloreEnvValue = 1536

// do is a call to Clore, with its code read: anything but 0 is an error.
func (m *cloreMarket) do(ctx context.Context, method, path string, body any, into func([]byte) error) error {
	return m.doWithOpts(ctx, method, path, body, into, true)
}

func (m *cloreMarket) doOnce(ctx context.Context, method, path string, body any, into func([]byte) error) error {
	return m.doWithOpts(ctx, method, path, body, into, false)
}

func (m *cloreMarket) doWithOpts(ctx context.Context, method, path string, body any, into func([]byte) error, retry bool) error {
	var raw json.RawMessage
	if _, err := m.a.doWithOpts(ctx, method, path, nil, body, &raw, retry); err != nil {
		return err
	}
	var c struct {
		Code  *int   `json:"code"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return err
	}
	if c.Code == nil || *c.Code != 0 {
		code := -1
		if c.Code != nil {
			code = *c.Code
		}
		return &APIError{Market: "clore", Status: 200, Detail: cloreCode(code, c.Error)}
	}
	if into != nil {
		return into(raw)
	}
	return nil
}

func cloreCode(code int, detail string) string {
	what := map[int]string{1: "the database failed", 2: "a request it does not take", 3: "the key is not valid", 4: "the endpoint is not there", 5: "too many requests", 6: "an error"}[code]
	if what == "" {
		what = "it said no"
	}
	if detail != "" {
		what += ": " + detail
	}
	return fmt.Sprintf("code %d, %s", code, what)
}

// cloreServer is one server on the marketplace, of the fields read here.
type cloreServer struct {
	ID          int64    `json:"id"`
	MRL         int      `json:"mrl"` // the longest it may be rented for, hours
	Rented      bool     `json:"rented"`
	AllowedCoin []string `json:"allowed_coins"`
	Price       struct {
		OnDemand map[string]float64 `json:"on_demand"` // a day
	} `json:"price"`
	Specs struct {
		CPU    string  `json:"cpu"`  // its model: "Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz"
		CPUs   string  `json:"cpus"` // cores/threads
		RAM    float64 `json:"ram"`  // GB
		Disk   string  `json:"disk"` // "<name> 247.3GB"
		GPU    string  `json:"gpu"`  // "1x NVIDIA GeForce RTX 3060"
		GPURAM float64 `json:"gpuram"`
		Net    struct {
			CC   string  `json:"cc"`
			Down float64 `json:"down"` // Mbit/s
		} `json:"net"`
	} `json:"specs"`
	CUDA string `json:"cuda_version"`
}

var cloreDisk = regexp.MustCompile(`([\d.]+)\s*GB\s*$`)
var cloreGPU = regexp.MustCompile(`^(\d+)x\s+(.*)$`)

// clorePrice is an on-demand price a day as it comes to all in, an hour.
func clorePrice(perDay float64) float64 {
	return perDay/24*(1+cloreFee) + cloreOrderFee/expectedLife.Hours()
}

// cloreOffer is a server as an offer, if it meets the need: free, one GPU, paid in the
// currency used, with a driver new enough, CPU threads, memory and disk enough, a connection
// that downloads quickly, and rentable for two hours at least.
func cloreOffer(s cloreServer, n Need) (Offer, bool) {
	if _, blocked := blockedRegion(s.Specs.Net.CC); blocked {
		return Offer{}, false
	}
	g := cloreGPU.FindStringSubmatch(s.Specs.GPU)
	price := s.Price.OnDemand[cloreCurrency]
	if s.Rented || g == nil || g[1] != "1" || !validRate(price) || s.MRL < 2 || !cudaAtLeast(s.CUDA, n.MinCUDA) {
		return Offer{}, false
	}
	takes := false
	for _, c := range s.AllowedCoin {
		takes = takes || c == cloreCurrency
	}
	threads := 0
	if _, t, ok := strings.Cut(s.Specs.CPUs, "/"); ok {
		threads, _ = strconv.Atoi(t)
	} else {
		threads, _ = strconv.Atoi(s.Specs.CPUs)
	}
	disk := 0.0
	if d := cloreDisk.FindStringSubmatch(s.Specs.Disk); d != nil {
		disk, _ = strconv.ParseFloat(d[1], 64)
	}
	if !takes || threads < n.MinCPUs || s.Specs.RAM < float64(n.MinRAMGB)-0.5 || disk < float64(n.DiskGB) || s.Specs.Net.Down < 100 {
		return Offer{}, false
	}
	model := g[2]
	maker := "NVIDIA"
	if !strings.HasPrefix(model, "NVIDIA") {
		maker = strings.SplitN(model, " ", 2)[0]
	}
	return Offer{
		Market: "clore", Card: shortGPU(model), Model: model, Name: shortGPU(model), ID: strconv.FormatInt(s.ID, 10),
		Maker: maker, MemoryGB: int(s.Specs.GPURAM + 0.5), Price: clorePrice(price), TransferCost: cloreOrderFee / expectedLife.Hours(), FixedCost: cloreOrderFee, Ask: price, Stock: 1, CUDA: s.CUDA,
		Trust: "community", Region: s.Specs.Net.CC, Host: strconv.FormatInt(s.ID, 10), CPU: strings.TrimSpace(s.Specs.CPU),
	}, true
}

// Offers are the servers on the marketplace, of those that meet the need. The marketplace needs
// no key.
func (m *cloreMarket) Offers(ctx context.Context, n Need) ([]Offer, error) {
	var out struct {
		Servers []cloreServer `json:"servers"`
	}
	if err := m.do(ctx, "GET", "/marketplace", nil, func(raw []byte) error { return json.Unmarshal(raw, &out) }); err != nil {
		return nil, err
	}
	var offers []Offer
	for _, s := range out.Servers {
		if o, ok := cloreOffer(s, n); ok {
			offers = append(offers, o)
		}
	}
	return offers, nil
}

// cloreScript is worker.sh in the environment, gzipped, base64'd and cut into values Clore takes
// (it takes 1,536 characters a value, 12,288 in all), and the command that puts it back
// together and runs it.
func cloreScript(script string) (env map[string]string, command string) {
	env = map[string]string{}
	parts := splitEnv(env, "STET_WORKER_SCRIPT_", gzipB64(script))
	return env, `bash -c "echo ` + strings.Join(parts, "") + ` | base64 -d | gunzip > /root/stet-worker.sh && exec bash /root/stet-worker.sh"`
}

// gzipB64 is a text gzipped and base64'd.
func gzipB64(s string) string {
	var b bytes.Buffer
	z, _ := gzip.NewWriterLevel(&b, gzip.BestCompression)
	z.Write([]byte(s))
	z.Close()
	return base64.StdEncoding.EncodeToString(b.Bytes())
}

// splitEnv puts a long value into the environment in pieces a value Clore takes, named prefix0,
// prefix1, ..., and says them as $names in order.
func splitEnv(env map[string]string, prefix, v string) []string {
	var parts []string
	for i := 0; len(v) > 0; i++ {
		n := min(len(v), cloreEnvValue)
		k := fmt.Sprintf("%s%d", prefix, i)
		env[k], v = v[:n], v[n:]
		parts = append(parts, "$"+k)
	}
	return parts
}

// WaitBeforeRent paces consecutive Clore order creations before Fleet refreshes admission so
// the 5-second inter-order delay never ages an already-approved admission snapshot. It reports
// whether it waited so the caller can force a fresh post-wait admission read.
func (m *cloreMarket) WaitBeforeRent(ctx context.Context) (bool, error) {
	if m.lastOrder.IsZero() {
		return false, nil
	}
	waited := false
	if wait := 5*time.Second - time.Since(m.lastOrder); wait > 0 {
		if err := m.sleep(ctx, wait); err != nil {
			return false, err
		}
		waited = true
	}
	m.lastOrder = time.Time{}
	return waited, nil
}

// Rent orders a server on demand, paid in USD-Blockchain, at the price it was offered at,
// ended by Clore after cloreHours whatever becomes of the fleet. Clore does not say what order
// it made: it is found among the account's by its server, made since it was asked for.
func (m *cloreMarket) Rent(ctx context.Context, o Offer, l Launch) (*Rental, error) {
	server, err := strconv.ParseInt(o.ID, 10, 64)
	if err != nil {
		return nil, fmt.Errorf("%w: a Clore server's ID: %q", errRentRejected, o.ID)
	}
	if !m.lastOrder.IsZero() {
		if wait := 5*time.Second - time.Since(m.lastOrder); wait > 0 {
			if err := m.sleep(ctx, wait); err != nil {
				return nil, fmt.Errorf("%w: %w", errRentNotSent, err)
			}
		}
	}
	env, command := cloreScript(l.Script)
	env["STET_MARKET"] = "clore"
	for k, v := range l.Env {
		if len(v) > cloreEnvValue && strings.HasPrefix(k, "STET_PROBE") {
			splitEnv(env, k+"_", v) // the worker puts STET_PROBE_0, _1, ... back together
			continue
		}
		env[k] = v
	}
	ports := map[string]string{}
	if l.SSHKey != "" {
		env["PUBLIC_KEY"] = l.SSHKey // the worker starts sshd for it
		ports["22"] = "tcp"
	}
	body := map[string]any{
		"currency": cloreCurrency, "image": l.Image, "renting_server": server, "type": "on-demand",
		"env": env, "command": command, "rental_hours": cloreHours, "ports": ports,
	}
	if o.Ask > 0 {
		body["required_price"] = o.Ask
	}
	asked := time.Now().Add(-time.Minute)
	m.lastOrder = time.Now()
	if err := m.doOnce(ctx, "POST", "/create_order", body, nil); err != nil {
		if errors.Is(err, errRequestNotSent) {
			return nil, fmt.Errorf("%w: %w", errRentNotSent, err)
		}
		var e *APIError
		if errors.As(err, &e) {
			switch {
			case e.Status == 200 && strings.HasPrefix(e.Detail, "code 6,") && !strings.Contains(e.Detail, "balance"):
				return nil, fmt.Errorf("%w (%v)", errNoRoom, err)
			case e.Status == 200 && (strings.HasPrefix(e.Detail, "code 2,") || strings.HasPrefix(e.Detail, "code 3,") || strings.HasPrefix(e.Detail, "code 4,") || strings.HasPrefix(e.Detail, "code 5,") || strings.HasPrefix(e.Detail, "code 6,")):
				return nil, fmt.Errorf("%w (%v)", errRentRejected, err)
			case e.Status >= 400 && e.Status < 500 && e.Status != http.StatusRequestTimeout:
				return nil, fmt.Errorf("%w (%v)", errRentRejected, err)
			}
		}
		return nil, err
	}
	for try := 0; try < 6; try++ {
		rs, err := m.orders(ctx)
		if err == nil {
			var found []cloreRental
			for _, r := range rs {
				if r.server == server && (r.Created.IsZero() || !r.Created.Before(asked)) && r.State != "gone" && !l.KnownIDs[r.ID] {
					found = append(found, r)
				}
			}
			if len(found) == 1 {
				found[0].Rental.Name, found[0].Rental.State = l.Name, "starting"
				return &found[0].Rental, nil
			}
			if len(found) > 1 {
				return nil, fmt.Errorf("Clore listed %d ambiguous untracked orders for server %d", len(found), server)
			}
		}
		if err := m.sleep(ctx, 2*time.Second); err != nil {
			return nil, err
		}
	}
	return nil, fmt.Errorf("Clore took an order for server %d, and does not list it", server)
}

// cloreOrder is one of the account's orders, of the fields read here. An order has no name:
// which worker key it was rented for is in the fleet's record.
type cloreOrder struct {
	ID       int64   `json:"id"`
	Price    float64 `json:"price"` // a day
	Currency string  `json:"currency"`
	CT       int64   `json:"ct"`
	SI       int64   `json:"si"`
	Expired  bool    `json:"expired"`
	Spot     bool    `json:"spot"`
	Specs    struct {
		GPU string `json:"gpu"`
	} `json:"specs"`
	PubCluster []string `json:"pub_cluster"` // the hosts its ports are forwarded on
	TCPPorts   []string `json:"tcp_ports"`   // "22:10000": the container's port, and where it is
}

type cloreRental struct {
	Rental
	server int64
}

func (m *cloreMarket) Rentals(ctx context.Context) ([]Rental, error) {
	return m.rentalsWith(ctx, true)
}

func (m *cloreMarket) RentalsOnce(ctx context.Context) ([]Rental, error) {
	return m.rentalsWith(ctx, false)
}

func (m *cloreMarket) rentalsWith(ctx context.Context, retry bool) ([]Rental, error) {
	os, err := m.ordersWith(ctx, retry)
	if err != nil {
		return nil, err
	}
	rentals := make([]Rental, len(os))
	for i := range os {
		rentals[i] = os[i].Rental
	}
	return rentals, nil
}

// orders are the account's orders, with the server each is on.
func (m *cloreMarket) orders(ctx context.Context) ([]cloreRental, error) {
	return m.ordersWith(ctx, true)
}

func (m *cloreMarket) ordersWith(ctx context.Context, retry bool) ([]cloreRental, error) {
	var orders []cloreOrder
	decode := func(raw []byte) error {
		var out struct {
			Orders json.RawMessage `json:"orders"`
		}
		if err := json.Unmarshal(raw, &out); err != nil {
			return err
		}
		ob := bytes.TrimSpace(out.Orders)
		if len(ob) == 0 || ob[0] != '[' {
			return &APIError{Market: "clore", Status: 200, Detail: "missing orders array in inventory response"}
		}
		return json.Unmarshal(ob, &orders)
	}
	var err error
	if retry {
		err = m.do(ctx, "GET", "/my_orders", nil, decode)
	} else {
		err = m.doOnce(ctx, "GET", "/my_orders", nil, decode)
	}
	if err != nil {
		return nil, err
	}
	var rentals []cloreRental
	for _, o := range orders {
		card := o.Specs.GPU
		if g := cloreGPU.FindStringSubmatch(card); g != nil {
			card = g[2]
		}
		state := "running"
		if o.Expired {
			state = "gone"
		}
		status := map[bool]string{true: "expired", false: "active"}[o.Expired]
		host := ""
		if o.SI > 0 {
			host = strconv.FormatInt(o.SI, 10)
		}
		var created time.Time
		if o.CT > 0 {
			created = time.Unix(o.CT, 0)
		}
		price := 0.0
		if (o.Currency == "" || o.Currency == cloreCurrency) && validRate(o.Price) {
			price = o.Price / 24 * (1 + cloreFee)
		}
		rentals = append(rentals, cloreRental{Rental{Market: "clore", ID: strconv.FormatInt(o.ID, 10), Host: host, Card: shortGPU(card),
			Price: price, BasePrice: price, State: state, Status: status, Created: created,
			Phase: "order " + status, Detail: "order " + status + " (Clore says no more of it)"}, o.SI})
	}
	return rentals, nil
}

// sshTo is where to log in to an order's container: its port 22, forwarded.
func (m *cloreMarket) sshTo(ctx context.Context, id string) (string, int, error) {
	var out struct {
		Orders []cloreOrder `json:"orders"`
	}
	if err := m.do(ctx, "GET", "/my_orders", nil, func(raw []byte) error { return json.Unmarshal(raw, &out) }); err != nil {
		return "", 0, err
	}
	for _, o := range out.Orders {
		if strconv.FormatInt(o.ID, 10) != id {
			continue
		}
		for _, p := range o.TCPPorts {
			if in, at, ok := strings.Cut(p, ":"); ok && in == "22" && len(o.PubCluster) > 0 {
				port, err := strconv.Atoi(at)
				if err == nil {
					return "root@" + o.PubCluster[0], port, nil
				}
			}
		}
		return "", 0, errors.New("Clore forwards no port 22 for it yet")
	}
	return "", 0, errors.New("Clore does not list it")
}

// End cancels an order. If /cancel_order fails, treat it as already ended only when Clore
// positively lists this exact order ID as expired/gone in /my_orders; never treat omission from
// a listing as proof of cancellation.
func (m *cloreMarket) End(ctx context.Context, id string) error {
	n, err := strconv.ParseInt(id, 10, 64)
	if err != nil {
		return fmt.Errorf("a Clore order's ID: %q", id)
	}
	err = m.do(ctx, "POST", "/cancel_order", map[string]any{"id": n}, nil)
	if err == nil {
		return nil
	}
	if os, lerr := m.orders(ctx); lerr == nil {
		for _, o := range os {
			if o.ID == id && o.State == "gone" {
				return nil
			}
		}
	}
	return err
}

// Check asks for the wallets: the key works, and the balance in the currency orders are paid in.
func (m *cloreMarket) Check(ctx context.Context) (Account, error) {
	var out struct {
		Wallets []struct {
			Name    string  `json:"name"`
			Balance float64 `json:"balance"`
		} `json:"wallets"`
	}
	if err := m.do(ctx, "GET", "/wallets", nil, func(raw []byte) error { return json.Unmarshal(raw, &out) }); err != nil {
		return Account{}, err
	}
	for _, w := range out.Wallets {
		if w.Name == cloreCurrency {
			return Account{Balance: w.Balance, Known: true}, nil
		}
	}
	return Account{Note: "no " + cloreCurrency + " wallet"}, nil
}
