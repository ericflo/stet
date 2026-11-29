package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeExaminerProv struct {
	mu          sync.Mutex
	offers      []ExaminerOffer
	insts       map[string]ExaminerInstance
	rented      []ExaminerLaunch
	ended       []string
	nextID      int
	failIDs     map[string]error
	endErr      map[string]error
	listErr     error
	onList      func()
	onRent      func()
	offerPrices []float64
}

func testExaminerBudget() ExaminerBudget {
	return ExaminerBudget{MaxWorkers: 6, MaxHourly: 4.00}
}

func (p *fakeExaminerProv) ExaminerOffers(ctx context.Context, maxPrice float64) ([]ExaminerOffer, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.offerPrices = append(p.offerPrices, maxPrice)
	var out []ExaminerOffer
	for _, o := range p.offers {
		if maxPrice <= 0 || o.Price <= maxPrice {
			out = append(out, o)
		}
	}
	return out, nil
}

func (p *fakeExaminerProv) RentExaminer(ctx context.Context, offerID string, l ExaminerLaunch) (string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.failIDs[offerID]; err != nil {
		return "", err
	}
	p.nextID++
	id := "ex-" + string(rune('0'+p.nextID))
	p.rented = append(p.rented, l)
	if p.insts == nil {
		p.insts = map[string]ExaminerInstance{}
	}
	price := 0.62
	for _, o := range p.offers {
		if o.ID == offerID {
			price = o.Price
			break
		}
	}
	p.insts[id] = ExaminerInstance{
		ID: id, Label: l.Label, State: "starting", Status: "loading",
		Price: price, Created: time.Now(),
	}
	hook := p.onRent
	p.mu.Unlock()
	if hook != nil {
		hook()
	}
	p.mu.Lock()
	return id, nil
}

func (p *fakeExaminerProv) ListExaminers(ctx context.Context) ([]ExaminerInstance, error) {
	p.mu.Lock()
	hook := p.onList
	p.mu.Unlock()
	if hook != nil {
		hook()
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.listErr != nil {
		return nil, p.listErr
	}
	var out []ExaminerInstance
	for _, inst := range p.insts {
		out = append(out, inst)
	}
	return out, nil
}

func (p *fakeExaminerProv) EndExaminer(ctx context.Context, id string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.endErr[id]; err != nil {
		return err
	}
	p.ended = append(p.ended, id)
	delete(p.insts, id)
	return nil
}

type testClock struct {
	mu sync.Mutex
	t  time.Time
}

func newTestClock(t time.Time) *testClock { return &testClock{t: t} }
func (c *testClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}
func (c *testClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}
func (c *testClock) Set(t time.Time) {
	c.mu.Lock()
	c.t = t
	c.mu.Unlock()
}

func startTLSServerWithCert(t *testing.T, certPEM, keyPEM []byte, handler http.Handler) *httptest.Server {
	t.Helper()
	cert, err := tls.X509KeyPair(certPEM, keyPEM)
	if err != nil {
		t.Fatalf("X509KeyPair: %v", err)
	}
	srv := httptest.NewUnstartedServer(handler)
	srv.TLS = &tls.Config{Certificates: []tls.Certificate{cert}}
	srv.StartTLS()
	return srv
}

func TestExaminerFullLifecycleProxyAuthAndTeardown(t *testing.T) {
	// Deliberately use a past date (2020) so this test ALSO proves examinerTLSConfig uses ex.now
	// (never wall-clock time.Now()), preventing future CI certificate-expiry time-bombs.
	clk := newTestClock(time.Date(2020, 6, 1, 12, 0, 0, 0, time.UTC))
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.62, CUDA: 13.3, InetDown: 1200}},
	}
	home := t.TempDir()
	var spent []podRecord
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
	ex.onSpent = func(rec podRecord) error { spent = append(spent, rec); return nil }

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	addr, stopProxy, err := ex.Start(ctx)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer stopProxy()
	proxyBase := "http://" + addr.String()

	// 1. Idle (no open round): proxy returns 503 and nothing is rented.
	resp, err := http.Get(proxyBase + "/v1/models")
	if err != nil {
		t.Fatalf("GET idle proxy: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("idle proxy status = %d, want 503", resp.StatusCode)
	}
	if err := ex.Reconcile(ctx, &Work{}, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile idle: %v", err)
	}
	if len(prov.rented) != 0 {
		t.Fatalf("rented %d instances when idle", len(prov.rented))
	}

	// 2. Round opens with ExamAt == 0 -> rents 1x RTX 5090 with pinned image/model/revision,
	//    256-bit API key, per-instance TLS cert+key, owner label, and TTL.
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00001", Entries: 4, ExamAt: 0}}}
	if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile open: %v", err)
	}
	if len(prov.rented) != 1 {
		t.Fatalf("expected 1 examiner rented, got %d", len(prov.rented))
	}
	launch := prov.rented[0]
	if launch.Image != defaultExaminerImage || launch.Model != defaultExaminerModel || launch.Revision != defaultExaminerRevision {
		t.Fatalf("unpinned examiner launch: %+v", launch)
	}
	if len(launch.APIKey) != 64 || len(launch.CertPEM) == 0 || len(launch.KeyPEM) == 0 || launch.TTLSeconds != 45*60 {
		t.Fatalf("incomplete security/TTL launch fields: keyLen=%d certLen=%d keyPEMLen=%d ttl=%d",
			len(launch.APIKey), len(launch.CertPEM), len(launch.KeyPEM), launch.TTLSeconds)
	}
	if !examinerBelongsToOwner(launch.Label, ex.ownerID()) {
		t.Fatalf("launch label %q does not belong to owner %q", launch.Label, ex.ownerID())
	}
	if st := readExaminerState(home); st == nil || st.InstanceID != "ex-1" || st.APIKey != launch.APIKey || st.CertPEM != string(launch.CertPEM) {
		t.Fatalf("examiner.json missing state or pinned cert: %+v", st)
	}

	// Fake upstream vLLM HTTPS server using the exact per-instance TLS cert+key & Bearer auth.
	vllm := startTLSServerWithCert(t, launch.CertPEM, launch.KeyPEM, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.TLS == nil {
			w.WriteHeader(http.StatusUpgradeRequired)
			return
		}
		if r.Header.Get("Authorization") != "Bearer "+launch.APIKey {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":"bad key"}`))
			return
		}
		if r.URL.Path == "/v1/models" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{"id": defaultExaminerModel + "@" + defaultExaminerRevision}},
			})
			return
		}
		if r.URL.Path == "/v1/chat/completions" {
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "cmpl-tls-ok", "choices": []any{}})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer vllm.Close()
	vu, _ := url.Parse(vllm.URL)

	// Still booting -> proxy remains 503.
	resp, _ = http.Get(proxyBase + "/v1/models")
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("booting proxy status = %d, want 503", resp.StatusCode)
	}

	// 3. Container becomes running with mapped IP:port -> Reconcile probes https:///v1/models over
	//    peer-verified pinned TLS and enables proxy.
	prov.mu.Lock()
	inst := prov.insts["ex-1"]
	inst.State, inst.Status = "running", "running"
	inst.PublicIP, inst.HostPort = vu.Hostname(), vu.Port()
	inst.Created = clk.Now()
	prov.insts["ex-1"] = inst
	prov.mu.Unlock()

	clk.Advance(4 * time.Minute)
	if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile ready: %v", err)
	}
	if st := readExaminerState(home); st == nil || !strings.HasPrefix(st.Upstream, "https://") {
		t.Fatalf("examiner upstream must be https://, got %+v", st)
	}
	resp, err = http.Post(proxyBase+"/v1/chat/completions", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatalf("POST proxied chat: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 || !strings.Contains(string(body), "cmpl-tls-ok") {
		t.Fatalf("proxied chat over pinned TLS: HTTP %d %s", resp.StatusCode, string(body))
	}

	// 4. Exam is posted (ExamAt > 0) -> Reconcile destroys Vast instance at once, clears state, records spend.
	clk.Advance(11 * time.Minute)
	postedWork := &Work{Rounds: []WorkRound{{ID: "s3-o00001", Entries: 4, ExamAt: clk.Now().Unix()}}}
	if err := ex.Reconcile(ctx, postedWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile posted: %v", err)
	}
	if len(prov.ended) != 1 || prov.ended[0] != "ex-1" {
		t.Fatalf("expected ex-1 destroyed after exam posted, ended=%v", prov.ended)
	}
	if readExaminerState(home) != nil {
		t.Fatalf("examiner.json should be removed after teardown")
	}
	if len(spent) != 1 || spent[0].For != "examiner" {
		t.Fatalf("expected examiner spend record, got %+v", spent)
	}
	resp, _ = http.Get(proxyBase + "/v1/models")
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("post-teardown proxy status = %d, want 503", resp.StatusCode)
	}
}

// Review 11 P1 #4: examiner remote hop MUST refuse plaintext HTTP and MUST reject a MITM HTTPS
// server presenting any certificate other than the pinned per-instance certificate before sending
// the Bearer key or exam content.
func TestExaminerRejectsPlaintextHTTPAndWrongTLSCertificate(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.62}},
	}
	home := t.TempDir()
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, func() time.Time { return now }, nil, false)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	addr, stopProxy, err := ex.Start(ctx)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer stopProxy()

	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00009", Entries: 1, ExamAt: 0}}}
	if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile open: %v", err)
	}

	// 1. Plaintext HTTP server on the instance's mapped port MUST fail TLS probe (never gets Bearer key).
	plainGotAuth := false
	plainSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			plainGotAuth = true
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": defaultExaminerModel + "@" + defaultExaminerRevision}}})
	}))
	defer plainSrv.Close()
	pu, _ := url.Parse(plainSrv.URL)
	prov.mu.Lock()
	inst := prov.insts["ex-1"]
	inst.State, inst.PublicIP, inst.HostPort = "running", pu.Hostname(), pu.Port()
	prov.insts["ex-1"] = inst
	prov.mu.Unlock()

	if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile plaintext: %v", err)
	}
	if plainGotAuth {
		t.Fatalf("plaintext HTTP server received Authorization header!")
	}
	resp, _ := http.Get("http://" + addr.String() + "/v1/models")
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("proxy must stay 503 against plaintext upstream, got %d", resp.StatusCode)
	}

	// 2. HTTPS server presenting a DIFFERENT self-signed cert (MITM) MUST fail peer cert pinning!
	wrongCert, wrongKey, err := generateExaminerCert(now, 45*time.Minute)
	if err != nil {
		t.Fatalf("generateExaminerCert: %v", err)
	}
	mitmGotAuth := false
	mitmSrv := startTLSServerWithCert(t, wrongCert, wrongKey, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			mitmGotAuth = true
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": defaultExaminerModel + "@" + defaultExaminerRevision}}})
	}))
	defer mitmSrv.Close()
	mu, _ := url.Parse(mitmSrv.URL)
	prov.mu.Lock()
	inst = prov.insts["ex-1"]
	inst.PublicIP, inst.HostPort = mu.Hostname(), mu.Port()
	prov.insts["ex-1"] = inst
	prov.mu.Unlock()

	if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile MITM: %v", err)
	}
	if mitmGotAuth {
		t.Fatalf("MITM TLS server with unpinned cert received Authorization header!")
	}
	resp, _ = http.Get("http://" + addr.String() + "/v1/models")
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("proxy must stay 503 against unpinned TLS cert, got %d", resp.StatusCode)
	}
}

func TestExaminerOrphanCleanupAndTimeoutAndLoopbackGuard(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	home := t.TempDir()
	owner := loadOrCreateExaminerOwner(home)
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.65, CUDA: 13.3, InetDown: 900}},
		insts: map[string]ExaminerInstance{
			"orphan-99": {ID: "orphan-99", Label: examinerLabelPrefix + "-" + owner + "-s3-o00000-deadbeef", State: "running", Price: 0.65, Created: now.Add(-10 * time.Minute)},
		},
	}
	ex := newExaminer(ExaminerConfig{Addr: "0.0.0.0:8000", Timeout: 30 * time.Minute, MaxPrice: 1.50}, home, prov, func() time.Time { return now }, nil, false)

	// Non-loopback address MUST be refused.
	if _, _, err := ex.Start(context.Background()); err == nil {
		t.Fatalf("expected Start to reject non-loopback 0.0.0.0:8000")
	}

	// Owned orphan without local examiner.json is destroyed when idle.
	if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile orphan idle: %v", err)
	}
	if len(prov.ended) != 1 || prov.ended[0] != "orphan-99" {
		t.Fatalf("expected owned orphan-99 destroyed, ended=%v", prov.ended)
	}

	// Rent for an open round, then advance past hard 30m Timeout -> destroyed & replaced.
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00002", Entries: 2, ExamAt: 0}}}
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile open: %v", err)
	}
	if len(prov.rented) != 1 {
		t.Fatalf("expected 1 rented, got %d", len(prov.rented))
	}
	now = now.Add(31 * time.Minute)
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile past timeout: %v", err)
	}
	if len(prov.ended) != 2 || prov.ended[1] != "ex-1" {
		t.Fatalf("expected timed-out ex-1 destroyed, ended=%v", prov.ended)
	}
	if len(prov.rented) != 2 {
		t.Fatalf("expected fresh replacement examiner rented after timeout, rented=%d", len(prov.rented))
	}
	if prov.rented[0].Label == prov.rented[1].Label {
		t.Fatalf("replacement examiner must have a distinct Vast label from timed-out VM: %q", prov.rented[1].Label)
	}
}

func TestExaminerConcurrentProbeAndTeardownNoRaceAndNoStaleRevival(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	probeStarted := make(chan struct{})
	releaseProbe := make(chan struct{})
	var once sync.Once

	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.62}},
	}
	home := t.TempDir()
	var buf strings.Builder
	f := &Fleet{
		o:   &Options{Home: home},
		st:  &Stet{},
		out: &buf,
		now: func() time.Time { return now },
	}
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, func() time.Time { return now }, f.say, false)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	addr, stopProxy, err := ex.Start(ctx)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer stopProxy()

	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00003", Entries: 1, ExamAt: 0}}}
	if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile rent: %v", err)
	}
	launch := prov.rented[0]
	vllm := startTLSServerWithCert(t, launch.CertPEM, launch.KeyPEM, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			once.Do(func() {
				close(probeStarted)
				<-releaseProbe
			})
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{"id": defaultExaminerModel + "@" + defaultExaminerRevision}},
			})
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer vllm.Close()
	vu, _ := url.Parse(vllm.URL)

	prov.mu.Lock()
	inst := prov.insts["ex-1"]
	inst.State, inst.PublicIP, inst.HostPort = "running", vu.Hostname(), vu.Port()
	prov.insts["ex-1"] = inst
	prov.mu.Unlock()

	// Start background ProbeIfBooting; pause inside /v1/models while Reconcile tears down ex-1
	// AND Fleet.beginLook/endLook concurrently mutate f.cur under -race.
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		ex.ProbeIfBooting(ctx)
	}()
	<-probeStarted

	_ = f.beginLook()
	postedWork := &Work{Rounds: []WorkRound{{ID: "s3-o00003", Entries: 1, ExamAt: now.Unix()}}}
	if err := ex.Reconcile(ctx, postedWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile teardown: %v", err)
	}
	f.endLook(now, nil)

	// Unblock stale /v1/models response from destroyed ex-1: must NOT revive proxy or recreate examiner.json.
	close(releaseProbe)
	wg.Wait()

	if readExaminerState(home) != nil {
		t.Fatalf("stale ProbeIfBooting recreated examiner.json after teardown")
	}
	resp, err := http.Get("http://" + addr.String() + "/v1/models")
	if err != nil {
		t.Fatalf("GET proxy after stale probe: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("stale ProbeIfBooting revived destroyed proxy: HTTP %d, want 503", resp.StatusCode)
	}
}

func TestExaminerTimeoutEndFailureAndZeroCreatedSpend(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.62}},
		endErr: map[string]error{"ex-1": errors.New("transient Vast 503")},
	}
	home := t.TempDir()
	var spent []podRecord
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 30 * time.Minute, MaxPrice: 1.50}, home, prov, func() time.Time { return now }, nil, false)
	ex.onSpent = func(rec podRecord) error { spent = append(spent, rec); return nil }

	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00004", Entries: 1, ExamAt: 0}}}
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile open: %v", err)
	}
	prov.mu.Lock()
	inst := prov.insts["ex-1"]
	inst.Created = time.Time{}
	prov.insts["ex-1"] = inst
	prov.mu.Unlock()

	now = now.Add(31 * time.Minute)
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err == nil {
		t.Fatalf("expected error when EndExaminer fails on timeout")
	}
	if len(prov.rented) != 1 {
		t.Fatalf("transient EndExaminer failure must not rent duplicate VM, rented=%d", len(prov.rented))
	}
	if st := readExaminerState(home); st == nil || st.InstanceID != "ex-1" {
		t.Fatalf("failed teardown must preserve ex-1 in examiner.json, got %+v", st)
	}

	prov.mu.Lock()
	delete(prov.endErr, "ex-1")
	prov.mu.Unlock()
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile retry timeout: %v", err)
	}
	if len(spent) != 1 {
		t.Fatalf("expected 1 spend record, got %d", len(spent))
	}
	wantStart := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	if !spent[0].Start.Equal(wantStart) {
		t.Fatalf("zero inst.Created should fall back to saved.Created (%s), got %s", wantStart, spent[0].Start)
	}
}

// Review 11 P2 #7: two deployments sharing one Vast account must scope adoption and cleanup strictly
// to their own persistent owner ID so an idle controller never deletes another deployment's examiner.
func TestExaminerOwnerIsolationPreventsCrossDeploymentDeletion(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.62}},
	}
	ex1 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, t.TempDir(), prov, func() time.Time { return now }, nil, false)
	ex2 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, t.TempDir(), prov, func() time.Time { return now }, nil, false)

	// Controller 1 rents an examiner for an open round.
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00005", Entries: 2, ExamAt: 0}}}
	if err := ex1.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("ex1 Reconcile: %v", err)
	}
	if len(prov.insts) != 1 {
		t.Fatalf("expected 1 live examiner, got %d", len(prov.insts))
	}

	// Controller 2 has NO open work and reconciles -> MUST NOT touch Controller 1's active examiner!
	if err := ex2.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
		t.Fatalf("ex2 Reconcile idle: %v", err)
	}
	if len(prov.ended) != 0 || len(prov.insts) != 1 {
		t.Fatalf("controller 2 deleted controller 1's examiner! ended=%v remaining=%d", prov.ended, len(prov.insts))
	}

	// Controller 2's EnforceTimeout also ignores Controller 1's expired instance.
	now = now.Add(2 * time.Hour)
	if err := ex2.EnforceTimeout(context.Background()); err != nil {
		t.Fatalf("ex2 EnforceTimeout: %v", err)
	}
	if len(prov.ended) != 0 || len(prov.insts) != 1 {
		t.Fatalf("controller 2 timed out controller 1's examiner! ended=%v", prov.ended)
	}
}

// Review 11 P2 #8: when deleting an owned live orphan fails transiently on an open round, Reconcile
// must keep the deletion pending and refuse to rent a replacement until removal is confirmed.
func TestExaminerFailedOrphanDeletionBlocksReplacementRental(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	home := t.TempDir()
	owner := loadOrCreateExaminerOwner(home)
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.62}},
		insts: map[string]ExaminerInstance{
			"orphan-1": {ID: "orphan-1", Label: examinerLabelPrefix + "-" + owner + "-s3-o00001-11223344", State: "running", Price: 0.62, Created: now.Add(-5 * time.Minute)},
		},
		endErr: map[string]error{"orphan-1": errors.New("transient Vast 500")},
	}
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, func() time.Time { return now }, nil, false)
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00006", Entries: 1, ExamAt: 0}}}

	// Transient error deleting orphan -> Reconcile MUST fail and MUST NOT rent a 2nd examiner!
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err == nil {
		t.Fatalf("expected error when live orphan deletion fails")
	}
	if len(prov.rented) != 0 || len(prov.insts) != 1 {
		t.Fatalf("must not rent replacement while orphan-1 is still live: rented=%d insts=%d", len(prov.rented), len(prov.insts))
	}

	// Next tick deletion succeeds -> orphan destroyed AND 1 replacement rented cleanly.
	delete(prov.endErr, "orphan-1")
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile after orphan delete recovers: %v", err)
	}
	if len(prov.ended) != 1 || prov.ended[0] != "orphan-1" || len(prov.rented) != 1 || len(prov.insts) != 1 {
		t.Fatalf("after recovery: ended=%v rented=%d insts=%d", prov.ended, len(prov.rented), len(prov.insts))
	}
}

// Review 11 P1 #6: a Stet /admin/work outage (503) must NOT disable --examiner-timeout enforcement,
// and the Vast launch script must embed TLS flags + a container-side self-destruct TTL watchdog.
func TestExaminerEnforceTimeoutDuringStetOutageAndSelfDestructPayload(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.62}},
	}
	home := t.TempDir()
	var spent []podRecord
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, func() time.Time { return now }, nil, false)
	ex.onSpent = func(rec podRecord) error { spent = append(spent, rec); return nil }

	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00007", Entries: 1, ExamAt: 0}}}
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile rent: %v", err)
	}
	// Verify container-side onstart bootstrap stays under Vast's 4,048-char limit and embeds TLS
	// flags and Vast self-destruct TTL watchdog in its payload.
	launch := prov.rented[0]
	onstart := examinerOnstartScript(launch, launch.Model+"@"+launch.Revision)
	if len(onstart) > vastMaxOnstartChars {
		t.Fatalf("onstart script length %d exceeds Vast.ai limit %d", len(onstart), vastMaxOnstartChars)
	}
	script := examinerOnstartPayload(launch, launch.Model+"@"+launch.Revision)
	for _, want := range []string{"--ssl-certfile", "--ssl-keyfile", "STET_EXAMINER_TTL_SECONDS", "CONTAINER_API_KEY", "console.vast.ai/api/v0/instances/"} {
		if !strings.Contains(script, want) {
			t.Fatalf("onstart payload missing %q:\n%s", want, script)
		}
	}

	// Simulate Stet /admin/work returning 503 for 2 hours: EnforceTimeout destroys ex-1 independently!
	stet503 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer stet503.Close()
	op, _ := newKey("op")
	f := &Fleet{
		o:        &Options{Home: home, Every: time.Minute},
		st:       newStet(stet503.URL),
		op:       op,
		out:      io.Discard,
		now:      func() time.Time { return now },
		examiner: ex,
		fixed:    true,
	}
	now = now.Add(2 * time.Hour)
	if err := tick(context.Background(), f); err == nil {
		t.Fatalf("expected tick to report Stet 503 error")
	}
	if len(prov.ended) != 1 || prov.ended[0] != "ex-1" {
		t.Fatalf("Stet 503 outage must still enforce hard 45m timeout; ended=%v", prov.ended)
	}
	if readExaminerState(home) != nil || len(spent) != 1 {
		t.Fatalf("expected state cleared and spend recorded after outage timeout; state=%v spent=%d", readExaminerState(home), len(spent))
	}
}

type stubWorkerMarket struct {
	mu      sync.Mutex
	name    string
	offers  []Offer
	rentals []Rental
	nextID  int
}

func (m *stubWorkerMarket) Name() string { return m.name }
func (m *stubWorkerMarket) Caps() Caps   { return Caps{Rents: true, SelfEnd: true, Curators: true} }
func (m *stubWorkerMarket) Offers(ctx context.Context, n Need) ([]Offer, error) {
	return m.offers, nil
}
func (m *stubWorkerMarket) Rent(ctx context.Context, o Offer, l Launch) (*Rental, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nextID++
	r := Rental{
		Market: m.name, ID: "wk-" + string(rune('0'+m.nextID)), Name: l.Name,
		Card: o.Card, Price: o.Price, State: "running", Status: "running", Created: time.Now(),
	}
	m.rentals = append(m.rentals, r)
	return &r, nil
}
func (m *stubWorkerMarket) Rentals(ctx context.Context) ([]Rental, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]Rental(nil), m.rentals...), nil
}
func (m *stubWorkerMarket) End(ctx context.Context, id string) error { return nil }
func (m *stubWorkerMarket) Check(ctx context.Context) (Account, error) {
	return Account{Balance: 100}, nil
}

// Review 11 P1 #5: examiner rentals must count against --max, --max-hourly, status, and daily spend
// from launch, so --max 6 --max-hourly 4 with 12 curators waiting never rents 7 GPUs or > $4.00/h.
func TestExaminerRespectsFleetMaxWorkersAndMaxHourlyInSingleTick(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	home := t.TempDir()
	op, _ := newKey("op")

	// Fake Stet server: 1 open round with 12 curators waiting and ExamAt == 0.
	stetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/api/v1/admin/work":
			_ = json.NewEncoder(w).Encode(Work{
				Rounds: []WorkRound{{ID: "s3-o00008", Entries: 12, RunsWanted: 12, ExamAt: 0}},
			})
		case r.URL.Path == "/api/v1/season":
			_ = json.NewEncoder(w).Encode(map[string]any{"site": "https://example.invalid"})
		case r.URL.Path == "/api/v1/admin/workers" && r.Method == "GET":
			_ = json.NewEncoder(w).Encode(map[string]any{"workers": []any{}})
		case r.URL.Path == "/api/v1/admin/workers" && r.Method == "POST":
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true})
		case r.URL.Path == "/api/v1/accounts":
			_ = json.NewEncoder(w).Encode(map[string]any{"account": map[string]any{"anchor": true, "worker": true}})
		default:
			_ = json.NewEncoder(w).Encode(map[string]any{})
		}
	}))
	defer stetSrv.Close()

	// Fake worker market offering 24 GB GPUs at $0.57/h (matching Review 11 Finding 5's exact repro).
	workerMarket := &stubWorkerMarket{
		name: "runpod",
		offers: []Offer{{
			Market: "runpod", ID: "gpu-57", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090",
			Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure",
		}},
	}
	exProv := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, func() time.Time { return now }, nil, false)

	var keys []*Key
	for i := 1; i <= 8; i++ {
		k, _ := newKey("stet-rp-0" + string(rune('0'+i)))
		keys = append(keys, k)
	}
	o := &Options{
		Home: home, Every: time.Minute, Cloud: "secure", Idle: 20,
		MinCuratorGPUMemory: 24, MinGPUMemory: 12,
		Policy: Policy{MaxWorkers: 6, MaxHourly: 4.00, Edits: true, PerWorker: 6},
	}
	f := &Fleet{
		o: o, st: newStet(stetSrv.URL), op: op, out: io.Discard,
		now: func() time.Time { return now }, fixed: true,
		markets: []Market{workerMarket}, keys: keys, examiner: ex,
	}

	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick: %v", err)
	}
	totalGPUs := len(workerMarket.rentals) + len(exProv.insts)
	totalHourly := float64(len(workerMarket.rentals))*0.57 + 0.62*float64(len(exProv.insts))
	if len(exProv.insts) != 1 || len(workerMarket.rentals) != 5 || totalGPUs != 6 {
		t.Fatalf("want 1 examiner + 5 workers = 6 GPUs (<= --max 6), got examiner=%d workers=%d total=%d",
			len(exProv.insts), len(workerMarket.rentals), totalGPUs)
	}
	if totalHourly > 4.00+1e-9 {
		t.Fatalf("total hourly $%.2f exceeded --max-hourly $4.00", totalHourly)
	}
	// View.Hourly and View.Today MUST include the active examiner immediately from launch!
	now = now.Add(30 * time.Minute)
	v, err := f.look(context.Background())
	if err != nil {
		t.Fatalf("look: %v", err)
	}
	if v.ExaminerLive != 1 || v.Hourly < totalHourly-1e-6 || v.Hourly > totalHourly+1e-6 {
		t.Fatalf("View.Hourly must include active examiner ($%.2f): got ExaminerLive=%d Hourly=$%.2f", totalHourly, v.ExaminerLive, v.Hourly)
	}
	// Accrued examiner spend for 30m at $0.62/h = $0.31 must be included in v.Today.
	if v.ExaminerAccrued < 0.30 || v.ExaminerAccrued > 0.32 || v.Today < v.ExaminerAccrued {
		t.Fatalf("View.Today must include active examiner spend ($0.31): ExaminerAccrued=$%.3f Today=$%.3f", v.ExaminerAccrued, v.Today)
	}

	// Verify examiner itself refuses to rent if hourly headroom would exceed --max-hourly.
	ex2 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, t.TempDir(), &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}, func() time.Time { return now }, nil, false)
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00009", Entries: 1, ExamAt: 0}}}
	if err := ex2.Reconcile(context.Background(), openWork, ExaminerBudget{LiveWorkers: 5, MaxWorkers: 6, HourlyNow: 3.50, MaxHourly: 4.00}); err != nil {
		t.Fatalf("Reconcile hourly cap: %v", err)
	}
	if live, _, _, err := ex2.ActiveSnapshot(now); err != nil || live != 0 {
		t.Fatalf("examiner must not rent when $3.50 + $0.62 > --max-hourly $4.00: live=%d err=%v", live, err)
	}

	// Gate 4 P2 #5: cmdUp must count v.ExaminerLive against --max so `stet-cloud up 1` with
	// 5 workers + 1 active examiner at --max 6 rents 0 additional machines.
	beforeWorkers := len(workerMarket.rentals)
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("cmdUp at capacity with active examiner: %v", err)
	}
	if len(workerMarket.rentals) != beforeWorkers {
		t.Fatalf("cmdUp exceeded --max 6 (5 workers + 1 examiner): rented %d more", len(workerMarket.rentals)-beforeWorkers)
	}
}

// Gate 4 P1 #1, P2 #8, P2 #9: verify onstart cert/key materialization creates files with mode 0600,
// legacy examiner.json instances without ownerID are still cleaned up across upgrades, and failed
// deletion of a stopped owned orphan blocks renting a replacement.
func TestExaminerOnstart0600PermsLegacyUpgradeAndStoppedOrphanBlock(t *testing.T) {
	now := time.Date(2020, 6, 1, 12, 0, 0, 0, time.UTC)
	certPEM, keyPEM, err := generateExaminerCert(now, 45*time.Minute)
	if err != nil {
		t.Fatalf("generateExaminerCert: %v", err)
	}
	// 1. Execute the exact Python cert/key materialization snippet from examinerOnstartPayload
	//    against a temp directory and assert both files are created with mode 0600, while also
	//    verifying the compressed onstart bootstrap stays within Vast's 4,048-char limit and passes sh -n!
	tmp := t.TempDir()
	launch := ExaminerLaunch{
		Model: defaultExaminerModel, Revision: defaultExaminerRevision, APIKey: "k",
		CertPEM: certPEM, KeyPEM: keyPEM, TTLSeconds: 2700,
	}
	onstart := examinerOnstartScript(launch, defaultExaminerModel+"@"+defaultExaminerRevision)
	if len(onstart) > vastMaxOnstartChars {
		t.Fatalf("onstart bootstrap length %d exceeds Vast limit %d", len(onstart), vastMaxOnstartChars)
	}
	if out, err := exec.Command("sh", "-n", "-c", onstart).CombinedOutput(); err != nil {
		t.Fatalf("onstart bootstrap failed sh -n syntax check: %v\n%s\n%s", err, out, onstart)
	}
	script := examinerOnstartPayload(launch, defaultExaminerModel+"@"+defaultExaminerRevision)
	// 0. Validate shell syntax of the complete decoded onstart payload with sh -n.
	if out, err := exec.Command("sh", "-n", "-c", script).CombinedOutput(); err != nil {
		t.Fatalf("onstart payload failed sh -n syntax check: %v\n%s\n%s", err, out, script)
	}
	// Extract the python3 cert writer lines (between python3 -c ' and closing ').
	startIdx := strings.Index(script, "python3 -c '")
	if startIdx < 0 {
		t.Fatalf("cert writer missing from onstart script")
	}
	rest := script[startIdx+len("python3 -c '"):]
	endIdx := strings.Index(rest, "' >>")
	if endIdx < 0 {
		t.Fatalf("unterminated python3 -c block in onstart script")
	}
	pyCode := strings.ReplaceAll(rest[:endIdx], "/tmp/", tmp+"/")
	cmd := exec.Command("python3", "-c", pyCode)
	cmd.Env = append(os.Environ(),
		"STET_EXAMINER_CERT_HEX="+hex.EncodeToString(certPEM),
		"STET_EXAMINER_KEY_HEX="+hex.EncodeToString(keyPEM),
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("cert materializer failed: %v\n%s", err, out)
	}
	for name, want := range map[string][]byte{"stet-examiner-cert.pem": certPEM, "stet-examiner-key.pem": keyPEM} {
		p := filepath.Join(tmp, name)
		fi, err := os.Stat(p)
		if err != nil {
			t.Fatalf("stat %s: %v", name, err)
		}
		if fi.Mode().Perm() != 0o600 {
			t.Fatalf("%s permissions = %04o, want 0600", name, fi.Mode().Perm())
		}
		got, err := os.ReadFile(p)
		if err != nil || string(got) != string(want) {
			t.Fatalf("%s content mismatch", name)
		}
	}

	// 2. Legacy examiner.json referencing an instance without ownerID in its label is still
	//    discovered and cleanly destroyed when idle (no leaked instance across upgrade).
	homeLegacy := t.TempDir()
	if err := writeExaminerState(homeLegacy, &examinerState{
		InstanceID: "legacy-1", RoundID: "s3-o00001", APIKey: "oldkey", Price: 0.62, Created: now,
	}); err != nil {
		t.Fatalf("writeExaminerState: %v", err)
	}
	provLegacy := &fakeExaminerProv{
		insts: map[string]ExaminerInstance{
			"legacy-1": {ID: "legacy-1", Label: "stet-examiner-s3-o00001-deadbeef", State: "running", Price: 0.62, Created: now},
		},
	}
	exLegacy := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute}, homeLegacy, provLegacy, func() time.Time { return now }, nil, false)
	if err := exLegacy.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile legacy idle: %v", err)
	}
	if len(provLegacy.ended) != 1 || provLegacy.ended[0] != "legacy-1" {
		t.Fatalf("legacy examiner.json instance must be cleaned up across upgrade, ended=%v", provLegacy.ended)
	}

	// 3. Failed deletion of a STOPPED owned orphan (still billing disk on Vast) blocks renting a replacement.
	homeStop := t.TempDir()
	owner := loadOrCreateExaminerOwner(homeStop)
	provStop := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.62}},
		insts: map[string]ExaminerInstance{
			"stopped-1": {ID: "stopped-1", Label: examinerLabelPrefix + "-" + owner + "-s3-o00001-11223344", State: "stopped", Price: 0.62, Created: now},
		},
		endErr: map[string]error{"stopped-1": errors.New("transient 500")},
	}
	exStop := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute}, homeStop, provStop, func() time.Time { return now }, nil, false)
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00010", Entries: 1, ExamAt: 0}}}
	if err := exStop.Reconcile(context.Background(), openWork, testExaminerBudget()); err == nil {
		t.Fatalf("expected error when deleting stopped owned orphan fails")
	}
	if len(provStop.rented) != 0 {
		t.Fatalf("must not rent replacement while stopped orphan deletion failed, rented=%d", len(provStop.rented))
	}
}

// Review 12 P1 #4: explicit zero ceilings (--max 0 or --max-hourly 0) parsed via real CLI flags
// must prevent renting a paid examiner just as they prevent renting workers, and negative caps
// must be rejected at flag parsing.
func TestExaminerZeroCapsEnforcedFromRealCLIFlags(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	stetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/admin/work":
			_ = json.NewEncoder(w).Encode(Work{
				Rounds: []WorkRound{{ID: "s3-o00020", Entries: 1, RunsWanted: 1, ExamAt: 0}},
			})
		case "/api/v1/season":
			_ = json.NewEncoder(w).Encode(map[string]any{"site": "https://example.invalid"})
		case "/api/v1/admin/workers":
			_ = json.NewEncoder(w).Encode(map[string]any{"workers": []any{}})
		case "/api/v1/accounts":
			_ = json.NewEncoder(w).Encode(map[string]any{"account": map[string]any{"anchor": true, "worker": true}})
		default:
			_ = json.NewEncoder(w).Encode(map[string]any{})
		}
	}))
	defer stetSrv.Close()

	for _, tc := range []struct {
		name string
		args []string
	}{
		{"max_zero", []string{"--max", "0", "--max-hourly", "4"}},
		{"max_hourly_zero", []string{"--max", "6", "--max-hourly", "0"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			var o Options
			fs := flags("scale", &o)
			if _, err := parse(fs, append([]string{"--home", home, "--api", stetSrv.URL, "--examiner-addr", "127.0.0.1:0"}, tc.args...)); err != nil {
				t.Fatalf("parse %v: %v", tc.args, err)
			}
			exProv := &fakeExaminerProv{
				offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			}
			ex := newExaminer(o.Examiner, home, exProv, func() time.Time { return now }, nil, false)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			workerMarket := &stubWorkerMarket{
				name:   "runpod",
				offers: []Offer{{Market: "runpod", ID: "gpu-1", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090", Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure"}},
			}
			f := &Fleet{
				o: &o, st: newStet(stetSrv.URL), op: op, out: io.Discard,
				now: func() time.Time { return now }, fixed: true,
				markets: []Market{workerMarket}, keys: []*Key{k1}, examiner: ex,
			}
			if err := tick(context.Background(), f); err != nil {
				t.Fatalf("tick: %v", err)
			}
			if len(exProv.rented) != 0 || len(workerMarket.rentals) != 0 {
				t.Fatalf("%s rented machines under explicit zero ceiling: examiners=%d workers=%d",
					tc.name, len(exProv.rented), len(workerMarket.rentals))
			}
		})
	}

	// Negative limits and zero --examiner-max-price must be rejected during flag parsing.
	for _, bad := range [][]string{{"--max", "-1"}, {"--max-hourly", "-0.5"}, {"--daily-budget", "-1"}, {"--examiner-max-price", "0"}, {"--examiner-max-price", "-1"}} {
		var o Options
		fs := flags("scale", &o)
		if _, err := parse(fs, bad); err == nil {
			t.Fatalf("expected parse to reject invalid flag %v", bad)
		}
	}
}

// Review 12 P2 #5: standalone reconcileExaminerOnce must serialize with cmdUp via f.lock so both
// cannot spend the last --max slot concurrently, and must defer new rentals when fleet.json or
// spent.jsonl cannot be read while still allowing idle teardown.
func TestStandaloneExaminerSerializesWithUpAndDefersOnAccountingError(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	home := t.TempDir()
	op, _ := newKey("op")
	k1, _ := newKey("stet-rp-01")

	examAt := int64(0)
	var mu sync.Mutex
	stetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		ea := examAt
		mu.Unlock()
		switch r.URL.Path {
		case "/api/v1/admin/work":
			_ = json.NewEncoder(w).Encode(Work{
				Rounds: []WorkRound{{ID: "s3-o00021", Entries: 1, RunsWanted: 1, ExamAt: ea}},
			})
		case "/api/v1/season":
			_ = json.NewEncoder(w).Encode(map[string]any{"site": "https://example.invalid"})
		case "/api/v1/admin/workers":
			_ = json.NewEncoder(w).Encode(map[string]any{"workers": []any{}})
		case "/api/v1/accounts":
			_ = json.NewEncoder(w).Encode(map[string]any{"account": map[string]any{"anchor": true, "worker": true}})
		default:
			_ = json.NewEncoder(w).Encode(map[string]any{})
		}
	}))
	defer stetSrv.Close()

	listEntered := make(chan struct{})
	releaseList := make(chan struct{})
	var listOnce sync.Once
	exProv := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
		onList: func() {
			listOnce.Do(func() {
				close(listEntered)
				<-releaseList
			})
		},
	}
	workerMarket := &stubWorkerMarket{
		name:   "runpod",
		offers: []Offer{{Market: "runpod", ID: "gpu-1", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090", Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure"}},
	}

	makeFleet := func(ex *Examiner) *Fleet {
		return &Fleet{
			o: &Options{
				Home: home, Every: time.Minute, Cloud: "secure", Idle: 20,
				MinCuratorGPUMemory: 24, MinGPUMemory: 12,
				Policy: Policy{MaxWorkers: 1, MaxHourly: 4.00, Edits: true, PerWorker: 6},
			},
			st: newStet(stetSrv.URL), op: op, out: io.Discard,
			now: func() time.Time { return now }, fixed: true,
			markets: []Market{workerMarket}, keys: []*Key{k1}, examiner: ex,
		}
	}

	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, func() time.Time { return now }, nil, false)
	fStandalone := makeFleet(ex)
	fUp := makeFleet(nil) // separate CLI process (`stet-cloud up 1`) sharing --home

	errCh := make(chan error, 1)
	go func() {
		errCh <- reconcileExaminerOnce(context.Background(), fStandalone)
	}()
	<-listEntered

	upDone := make(chan error, 1)
	go func() {
		upDone <- cmdUp(context.Background(), fUp, 1)
	}()
	// Give cmdUp a moment to contend on f.lock, then release standalone reconciliation.
	time.Sleep(40 * time.Millisecond)
	close(releaseList)

	if err := <-errCh; err != nil {
		t.Fatalf("reconcileExaminerOnce: %v", err)
	}
	if err := <-upDone; err != nil {
		t.Fatalf("cmdUp: %v", err)
	}
	totalLive := len(exProv.insts) + len(workerMarket.rentals)
	if len(exProv.insts) != 1 || len(workerMarket.rentals) != 0 || totalLive != 1 {
		t.Fatalf("concurrent standalone examiner + up exceeded --max 1: examiners=%d workers=%d",
			len(exProv.insts), len(workerMarket.rentals))
	}

	// Now corrupt fleet.json -> teardown on ExamAt > 0 MUST still succeed, while a new rental on
	// an open round MUST be deferred with an accounting error (never treating unknown spend as 0).
	if err := os.WriteFile(filepath.Join(home, "fleet.json"), []byte("{not-json"), 0o600); err != nil {
		t.Fatalf("write corrupt fleet.json: %v", err)
	}
	mu.Lock()
	examAt = now.Unix()
	mu.Unlock()
	if err := reconcileExaminerOnce(context.Background(), fStandalone); err != nil {
		t.Fatalf("idle teardown should succeed even when fleet.json is corrupt: %v", err)
	}
	if len(exProv.insts) != 0 {
		t.Fatalf("expected active examiner torn down on ExamAt > 0, remaining=%d", len(exProv.insts))
	}
	mu.Lock()
	examAt = 0
	mu.Unlock()
	if err := reconcileExaminerOnce(context.Background(), fStandalone); err == nil {
		t.Fatalf("expected accounting error to defer new examiner rental when fleet.json is corrupt")
	}
	if len(exProv.insts) != 0 {
		t.Fatalf("must not rent new examiner when fleet.json is unreadable, got %d", len(exProv.insts))
	}
}

// Review 12 P2 #6: when an examiner self-terminates (e.g. via its container watchdog) and disappears
// from Vast before restart/reconciliation, its accrued spend must be written idempotently to
// spent.jsonl (bounded by Timeout) rather than vanishing to $0.000.
func TestExaminerSelfTerminatedRecordsBoundedIdempotentDailySpend(t *testing.T) {
	clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
	home := t.TempDir()
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}
	appendSpent := func(rec podRecord) error {
		return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec)
	}

	ex1 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
	ex1.onSpent = appendSpent
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00022", Entries: 1, ExamAt: 0}}}
	if err := ex1.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile rent: %v", err)
	}

	// Simulate 45m runtime followed by container self-destruct AND a 2-hour controller outage.
	clk.Advance(2 * time.Hour)
	prov.mu.Lock()
	delete(prov.insts, "ex-1")
	prov.mu.Unlock()

	// Fresh restarted controller (new Examiner loading examiner.json from disk) reconciles idle.
	// Because the end time is unconfirmed before provider reconciliation (a slow image pull or
	// broken startup could have kept the VM alive past 45m), ActiveSnapshot keeps accruing through
	// now ($1.24 for 2h at $0.62/h) rather than optimistically capping at $0.465 before confirmation.
	ex2 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
	ex2.onSpent = appendSpent
	if _, _, snapAccrued, err := ex2.ActiveSnapshot(clk.Now()); err != nil || snapAccrued < 1.239 || snapAccrued > 1.241 {
		t.Fatalf("ActiveSnapshot after 2h outage before provider confirmation must accrue full 2h ($1.24), got $%.4f err=%v", snapAccrued, err)
	}
	if err := ex2.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile after self-destruct: %v", err)
	}
	if readExaminerState(home) != nil {
		t.Fatalf("expected examiner.json cleared after missing-instance reconciliation")
	}

	// Verify spent.jsonl recorded the conservative 2h charge ($1.24 = 0.62 * 2), NOT $0.000.
	f := &Fleet{o: &Options{Home: home}, now: clk.Now}
	spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
	if err != nil {
		t.Fatalf("f.spent: %v", err)
	}
	if spentToday < 1.239 || spentToday > 1.241 {
		t.Fatalf("expected conservative 2h daily spend $1.24 after unconfirmed disappearance, got $%.4f", spentToday)
	}

	// Re-calling EnforceTimeout / recordMissingSaved for the same instance ID must be idempotent.
	ex2.recordMissingSaved(examinerState{InstanceID: "ex-1", RoundID: "s3-o00022", Price: 0.62, Created: clk.Now().Add(-2 * time.Hour)}, "duplicate")
	spentAgain, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
	if err != nil {
		t.Fatalf("f.spent again: %v", err)
	}
	if spentAgain < 1.239 || spentAgain > 1.241 {
		t.Fatalf("expected idempotent spend $1.24 (no double-charge), got $%.4f", spentAgain)
	}
}

// Review 12 P2 #7: when remaining fleet hourly headroom ($0.60/h) is lower than --examiner-max-price
// ($1.50/h) and the fastest tier (>=1500 Mbps) only has a $1.20/h card while the >=500 Mbps tier has
// an affordable $0.50/h card, Reconcile must pass the effective headroom into ExaminerOffers so Vast
// falls through to the affordable slower tier and rents the $0.50/h 5090.
func TestExaminerOfferSearchFallsThroughToAffordableSlowerTier(t *testing.T) {
	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	var rentedOfferID string
	var seenQueries []float64
	vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "GET" && strings.HasPrefix(r.URL.Path, "/api/v1/instances/"):
			_ = json.NewEncoder(w).Encode(map[string]any{"instances": []any{}})
		case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
			var q map[string]any
			_ = json.NewDecoder(r.Body).Decode(&q)
			minDown := 0.0
			if m, ok := q["inet_down"].(map[string]any); ok {
				minDown, _ = m["gte"].(float64)
			}
			maxDPH := 999.0
			if m, ok := q["dph_total"].(map[string]any); ok {
				maxDPH, _ = m["lte"].(float64)
			}
			seenQueries = append(seenQueries, minDown)
			offers := []vastOffer{}
			all := []vastOffer{
				{ID: 15001, GPUName: "RTX 5090", NumGPUs: 1, DPHTotal: 1.20, DPHBase: 1.20, InetDown: 2000, CUDAMaxGood: 13.3},
				{ID: 5001, GPUName: "RTX 5090", NumGPUs: 1, DPHTotal: 0.50, DPHBase: 0.50, InetDown: 600, CUDAMaxGood: 13.3},
			}
			for _, o := range all {
				if o.InetDown >= minDown && o.DPHTotal <= maxDPH+1e-9 {
					offers = append(offers, o)
				}
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"offers": offers})
		case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
			rentedOfferID = strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/asks/"), "/")
			_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 77777})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer vastSrv.Close()

	vm := newVast(vastSrv.URL, "test-vast-key")
	home := t.TempDir()
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return now }, nil, false)
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00023", Entries: 1, ExamAt: 0}}}
	// Fleet has $0.60/h headroom ($4.00 cap - $3.40 live).
	budget := ExaminerBudget{LiveWorkers: 4, MaxWorkers: 6, HourlyNow: 3.40, MaxHourly: 4.00}
	if err := ex.Reconcile(context.Background(), openWork, budget); err != nil {
		t.Fatalf("Reconcile: %v", err)
	}
	if rentedOfferID != "5001" {
		t.Fatalf("expected fallthrough to $0.50/h 500 Mbps offer 5001 (queries=%v), got %q", seenQueries, rentedOfferID)
	}
}

// Review 13 P2 #8: a temporary spent.jsonl write failure must propagate an error, retain a
// retryable terminal spend record in examiner.json (still counted in daily accrual), and flush
// the exact $0.31 charge once spent.jsonl becomes writable again — without double-charging.
func TestExaminerTemporarySpendLogWriteErrorRetainsAndFlushesCharge(t *testing.T) {
	clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
	home := t.TempDir()
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}
	spentPath := filepath.Join(home, "spent.jsonl")
	prodWriter := func(rec podRecord) error {
		return appendExaminerSpend(spentPath, rec)
	}

	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
	ex.onSpent = prodWriter
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00024", Entries: 1, ExamAt: 0}}}
	if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile rent: %v", err)
	}

	// Let the $0.62/h examiner run 30 minutes ($0.31) and disappear, while spent.jsonl is unwritable.
	clk.Advance(30 * time.Minute)
	prov.mu.Lock()
	delete(prov.insts, "ex-1")
	prov.mu.Unlock()
	if err := os.Mkdir(spentPath, 0o700); err != nil {
		t.Fatalf("block spent.jsonl with directory: %v", err)
	}

	// Reconciliation MUST return an error and retain the pending $0.31 charge in examiner.json!
	if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err == nil {
		t.Fatalf("expected Reconcile error when spent.jsonl is unwritable")
	}
	st := readExaminerState(home)
	if st == nil || st.InstanceID != "" || len(st.PendingSpends) != 1 || st.PendingSpends[0].ID != "ex-1" {
		t.Fatalf("expected examiner.json to retain pending spend for ex-1 with empty InstanceID, got %+v", st)
	}
	// Daily accrual must STILL reflect $0.31 while pending flush (both in-memory and from disk).
	if live, hourly, acc, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 0 || hourly != 0 || acc < 0.309 || acc > 0.311 {
		t.Fatalf("ActiveSnapshot while pending flush: live=%d hourly=%.2f accrued=%.4f err=%v, want 0/0/$0.31", live, hourly, acc, err)
	}
	if live, hourly, acc, err := activeExaminerFromDisk(home, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 0 || hourly != 0 || acc < 0.309 || acc > 0.311 {
		t.Fatalf("activeExaminerFromDisk while pending flush: live=%d hourly=%.2f accrued=%.4f err=%v, want 0/0/$0.31", live, hourly, acc, err)
	}

	// Gate 4 P2 #2 & #3: even when a second stray fails deletion while saved ex-1 ends and
	// spent.jsonl is unwritable, saved state clears immediately (no double-count, no End inflation).
	prov2 := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}
	home2 := t.TempDir()
	spentPath2 := filepath.Join(home2, "spent.jsonl")
	exP := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home2, prov2, clk.Now, nil, false)
	exP.onSpent = func(rec podRecord) error { return appendExaminerSpend(spentPath2, rec) }
	if err := exP.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile rent exP: %v", err)
	}
	owner2 := exP.ownerID()
	prov2.mu.Lock()
	ex1Inst := prov2.insts["ex-1"]
	ex1Inst.Created = clk.Now()
	prov2.insts["ex-1"] = ex1Inst
	prov2.insts["stray-2"] = ExaminerInstance{ID: "stray-2", Label: examinerLabelPrefix + "-" + owner2 + "-s3-o00024-deadbeef", State: "running", Price: 0.62, Created: clk.Now()}
	prov2.endErr = map[string]error{"stray-2": errors.New("transient Vast 500")}
	prov2.mu.Unlock()
	clk.Advance(30 * time.Minute)
	if err := os.Mkdir(spentPath2, 0o700); err != nil {
		t.Fatalf("block spentPath2: %v", err)
	}
	if err := exP.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err == nil {
		t.Fatalf("expected error while stray-2 fails deletion")
	}
	// ex-1 was confirmed ended -> InstanceID must be cleared so ex-1 is NOT double-counted, while
	// still-live unresolved stray-2 ($0.62/h, up 30m = $0.31) IS counted -> live=1, hourly=$0.62,
	// accrued=$0.62 ($0.31 pending ex-1 + $0.31 live stray-2, NOT $0.93).
	if live, hourly, acc, err := exP.ActiveSnapshot(clk.Now()); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 || acc < 0.619 || acc > 0.621 {
		t.Fatalf("expected live stray-2 + single-counted pending ex-1: live=%d hourly=%.2f acc=%.4f err=%v", live, hourly, acc, err)
	}
	// Advance clock another 10m and re-reconcile: ex-1's pending End must NOT inflate past 30m ($0.31).
	clk.Advance(10 * time.Minute)
	prov2.mu.Lock()
	delete(prov2.endErr, "stray-2")
	prov2.mu.Unlock()
	if err := exP.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err == nil {
		t.Fatalf("expected spend log error while spentPath2 still blocked")
	}
	if err := os.Remove(spentPath2); err != nil {
		t.Fatalf("unblock spentPath2: %v", err)
	}
	if err := exP.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
		t.Fatalf("flush spentPath2: %v", err)
	}
	raw2, err := os.ReadFile(spentPath2)
	if err != nil {
		t.Fatalf("read spentPath2: %v", err)
	}
	foundEx1 := false
	for _, ln := range strings.Split(strings.TrimSpace(string(raw2)), "\n") {
		var r podRecord
		if json.Unmarshal([]byte(ln), &r) == nil && r.ID == "ex-1" {
			foundEx1 = true
			if got := r.End.Sub(r.Start); got != 30*time.Minute {
				t.Fatalf("ex-1 terminal duration inflated: got %s, want 30m", got)
			}
		}
	}
	if !foundEx1 {
		t.Fatalf("expected ex-1 record in spentPath2, got %s", raw2)
	}

	// Make spent.jsonl writable again and reconcile with a fresh restarted Examiner!
	if err := os.Remove(spentPath); err != nil {
		t.Fatalf("unblock spent.jsonl: %v", err)
	}
	ex2 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
	ex2.onSpent = prodWriter
	if err := ex2.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
		t.Fatalf("Reconcile after spent.jsonl recovered: %v", err)
	}
	if readExaminerState(home) != nil {
		t.Fatalf("expected examiner.json removed once pending spend flushed")
	}
	f := &Fleet{o: &Options{Home: home}, now: clk.Now}
	spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
	if err != nil {
		t.Fatalf("f.spent: %v", err)
	}
	if spentToday < 0.309 || spentToday > 0.311 {
		t.Fatalf("expected recovered $0.31 daily spend, got $%.4f", spentToday)
	}
	// Idempotent on repeat reconciliation.
	if err := ex2.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
		t.Fatalf("third Reconcile: %v", err)
	}
	spentAgain, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
	if err != nil || spentAgain < 0.309 || spentAgain > 0.311 {
		t.Fatalf("expected idempotent $0.31 daily spend, got $%.4f err=%v", spentAgain, err)
	}
}

// Review 13 P2 #9: when `scale` tick() fetches /admin/work cleanly with ExamAt > 0 and then
// fails reading the worker ledger (fleet.json), tick() MUST still tear down the active examiner
// instead of leaving it running until TTL, while still blocking new rentals when ExamAt == 0.
func TestScaleTickTearsDownExaminerWhenExamPostedDespiteUnreadableLedger(t *testing.T) {
	clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
	home := t.TempDir()
	var mu sync.Mutex
	examAt := int64(0)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		ea := examAt
		mu.Unlock()
		if r.URL.Path == "/api/v1/admin/work" {
			_ = json.NewEncoder(w).Encode(Work{
				Rounds: []WorkRound{{ID: "s3-o00025", Entries: 1, ExamAt: ea, DrawnAt: clk.Now().Unix()}},
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	exProv := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
	// Rent an active examiner while ExamAt == 0.
	if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00025", Entries: 1, ExamAt: 0}}}, testExaminerBudget()); err != nil {
		t.Fatalf("initial examiner rent: %v", err)
	}
	if len(exProv.insts) != 1 {
		t.Fatalf("expected 1 active examiner, got %d", len(exProv.insts))
	}

	// Corrupt fleet.json so f.readLedger() fails inside f.look().
	if err := os.WriteFile(filepath.Join(home, "fleet.json"), []byte("{corrupt ledger"), 0o600); err != nil {
		t.Fatalf("write corrupt fleet.json: %v", err)
	}
	// Mark exam posted on /admin/work.
	mu.Lock()
	examAt = clk.Now().Unix()
	mu.Unlock()

	op, err := newKey("stet")
	if err != nil {
		t.Fatalf("newKey: %v", err)
	}
	f := &Fleet{
		o: &Options{
			Home: home, Every: time.Minute, Cloud: "secure", Idle: 20,
			MinCuratorGPUMemory: 24, MinGPUMemory: 12,
			Policy: Policy{MaxWorkers: 4, MaxHourly: 4.0},
		},
		st:       newStet(srv.URL),
		op:       op,
		examiner: ex,
		now:      clk.Now,
		out:      io.Discard,
		fixed:    true,
	}

	// tick() MUST return the ledger error AND immediately destroy the active examiner!
	if err := tick(context.Background(), f); err == nil {
		t.Fatalf("expected tick() to return fleet.json ledger error")
	}
	if len(exProv.ended) != 1 || len(exProv.insts) != 0 {
		t.Fatalf("tick() with ExamAt > 0 and corrupt fleet.json MUST destroy examiner immediately: ended=%v remaining=%d", exProv.ended, len(exProv.insts))
	}
	if readExaminerState(home) != nil {
		t.Fatalf("expected examiner.json cleared after teardown")
	}

	// Now flip ExamAt back to 0 while fleet.json is still corrupt: tick() MUST NOT rent a new examiner!
	mu.Lock()
	examAt = 0
	mu.Unlock()
	if err := tick(context.Background(), f); err == nil {
		t.Fatalf("expected tick() error when fleet.json is still corrupt")
	}
	if len(exProv.insts) != 0 {
		t.Fatalf("tick() with ExamAt == 0 and corrupt fleet.json must NOT rent a new examiner, got %d", len(exProv.insts))
	}
}

// Review 14 P1 #4: when an owned orphan examiner fails EndExaminer on an ExamAt > 0 tick,
// tick() must count the live unresolved orphan against --max and --max-hourly (and defer new
// worker launches on examiner reconciliation errors) while still allowing idle worker teardown;
// once the orphan is later destroyed, the next tick launches the worker cleanly.
func TestFailedOrphanTeardownBlocksWorkerLaunchInSameTick(t *testing.T) {
	clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
	home := t.TempDir()
	op, _ := newKey("op")
	k1, _ := newKey("stet-rp-01")

	stetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/admin/work":
			_ = json.NewEncoder(w).Encode(Work{
				Rounds: []WorkRound{{ID: "s3-o00030", Entries: 1, RunsWanted: 1, ExamAt: clk.Now().Unix(), DrawnAt: clk.Now().Unix()}},
			})
		case "/api/v1/season":
			_ = json.NewEncoder(w).Encode(map[string]any{"site": "https://example.invalid"})
		case "/api/v1/admin/workers":
			_ = json.NewEncoder(w).Encode(map[string]any{"workers": []any{}})
		case "/api/v1/accounts":
			_ = json.NewEncoder(w).Encode(map[string]any{"account": map[string]any{"anchor": true, "worker": true}})
		default:
			_ = json.NewEncoder(w).Encode(map[string]any{})
		}
	}))
	defer stetSrv.Close()

	owner := loadOrCreateExaminerOwner(home)
	exProv := &fakeExaminerProv{
		insts: map[string]ExaminerInstance{
			"orphan-1": {
				ID: "orphan-1", Label: examinerLabelPrefix + "-" + owner + "-s3-o00029-deadbeef",
				State: "running", Price: 0.62, Created: clk.Now().Add(-10 * time.Minute),
			},
		},
		endErr: map[string]error{"orphan-1": errors.New("transient Vast 500")},
	}
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
	workerMarket := &stubWorkerMarket{
		name: "runpod",
		offers: []Offer{{
			Market: "runpod", ID: "gpu-57", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090",
			Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure",
		}},
	}
	f := &Fleet{
		o: &Options{
			Home: home, Every: time.Minute, Cloud: "secure", Idle: 20,
			MinCuratorGPUMemory: 24, MinGPUMemory: 12,
			Policy: Policy{MaxWorkers: 1, MaxHourly: 1.00, Edits: true, PerWorker: 6},
		},
		st: newStet(stetSrv.URL), op: op, out: io.Discard,
		now: clk.Now, fixed: true, markets: []Market{workerMarket}, keys: []*Key{k1}, examiner: ex,
	}

	// Tick 1: orphan-1 teardown fails -> MUST rent 0 workers (respecting --max 1 and --max-hourly $1.00)!
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick 1: %v", err)
	}
	if len(workerMarket.rentals) != 0 {
		t.Fatalf("failed orphan teardown must block worker launch in same tick: got %d workers", len(workerMarket.rentals))
	}
	if live, hourly, _, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
		t.Fatalf("ActiveSnapshot must count live unresolved orphan: live=%d hourly=%.2f err=%v", live, hourly, err)
	}
	// Gate 4 P1 #2: unresolved orphan MUST be persisted to examiner.json so a separate CLI process
	// (`stet-cloud up 1`, with fUp.examiner == nil) ALSO sees live=1 and rents 0 workers!
	if live, hourly, _, err := activeExaminerFromDisk(home, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
		t.Fatalf("activeExaminerFromDisk must count persisted unresolved orphan: live=%d hourly=%.2f err=%v", live, hourly, err)
	}
	fUp := &Fleet{
		o: &Options{
			Home: home, Every: time.Minute, Cloud: "secure", Idle: 20,
			MinCuratorGPUMemory: 24, MinGPUMemory: 12,
			Policy: Policy{MaxWorkers: 1, MaxHourly: 1.00, Edits: true, PerWorker: 6},
		},
		st: newStet(stetSrv.URL), op: op, out: io.Discard,
		now: clk.Now, fixed: true, markets: []Market{workerMarket}, keys: []*Key{k1}, examiner: nil,
	}
	if err := cmdUp(context.Background(), fUp, 1); err != nil {
		t.Fatalf("cmdUp with persisted unresolved orphan: %v", err)
	}
	if len(workerMarket.rentals) != 0 {
		t.Fatalf("separate cmdUp process must NOT rent worker while unresolved orphan is persisted: got %d", len(workerMarket.rentals))
	}

	// Tick 2: orphan-1 teardown succeeds -> unresolved clears on disk and worker launches cleanly!
	exProv.mu.Lock()
	delete(exProv.endErr, "orphan-1")
	exProv.mu.Unlock()
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick 2: %v", err)
	}
	if len(exProv.insts) != 0 || len(workerMarket.rentals) != 1 {
		t.Fatalf("after orphan cleared, want 0 examiners and 1 worker: examiners=%d workers=%d", len(exProv.insts), len(workerMarket.rentals))
	}
	if readExaminerState(home) != nil {
		t.Fatalf("expected examiner.json cleared once unresolved orphan is destroyed")
	}

	// Gate 4 P2 #3: failed teardown of a timed-out saved instance must NOT skip ending or tracking
	// subsequent owned strays in the same Reconcile pass.
	home2 := t.TempDir()
	owner2 := loadOrCreateExaminerOwner(home2)
	cert2, _, err := generateExaminerCert(clk.Now().Add(-2*time.Hour), 45*time.Minute)
	if err != nil {
		t.Fatalf("generateExaminerCert: %v", err)
	}
	if err := writeExaminerState(home2, &examinerState{
		InstanceID: "saved-old", RoundID: "s3-o00030", APIKey: "k2", CertPEM: string(cert2),
		Price: 0.62, Created: clk.Now().Add(-2 * time.Hour),
	}); err != nil {
		t.Fatalf("writeExaminerState: %v", err)
	}
	prov2 := &fakeExaminerProv{
		insts: map[string]ExaminerInstance{
			"saved-old": {ID: "saved-old", Label: examinerLabelPrefix + "-" + owner2 + "-s3-o00030-11111111", State: "running", Price: 0.62, Created: clk.Now().Add(-2 * time.Hour)},
			"stray-ok":  {ID: "stray-ok", Label: examinerLabelPrefix + "-" + owner2 + "-s3-o00029-22222222", State: "running", Price: 0.62, Created: clk.Now().Add(-10 * time.Minute)},
			"stray-err": {ID: "stray-err", Label: examinerLabelPrefix + "-" + owner2 + "-s3-o00028-33333333", State: "running", Price: 0.62, Created: clk.Now().Add(-10 * time.Minute)},
		},
		endErr: map[string]error{
			"saved-old": errors.New("Vast 500 on saved-old"),
			"stray-err": errors.New("Vast 500 on stray-err"),
		},
	}
	ex2 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home2, prov2, clk.Now, nil, false)
	if err := ex2.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00030", Entries: 1, ExamAt: 0}}}, testExaminerBudget()); err == nil {
		t.Fatalf("expected error when timed-out saved-old and stray-err fail teardown")
	}
	// stray-ok MUST still have been ended despite saved-old failing, AND BOTH saved-old + stray-err
	// MUST be counted (live=2, hourly=$1.24) both in memory and on disk!
	if len(prov2.ended) != 1 || prov2.ended[0] != "stray-ok" {
		t.Fatalf("stray-ok must still be ended when saved-old fails timeout teardown: ended=%v", prov2.ended)
	}
	if live, hourly, _, err := ex2.ActiveSnapshot(clk.Now()); err != nil || live != 2 || hourly < 1.239 || hourly > 1.241 {
		t.Fatalf("ActiveSnapshot must count both failed timed-out saved-old and stray-err: live=%d hourly=%.2f err=%v", live, hourly, err)
	}
	if live, hourly, _, err := activeExaminerFromDisk(home2, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 2 || hourly < 1.239 || hourly > 1.241 {
		t.Fatalf("activeExaminerFromDisk must count both failed timed-out saved-old and stray-err: live=%d hourly=%.2f err=%v", live, hourly, err)
	}
}

// Review 14 P1 #5: examiner.json persistence failures must never silently allow renting an
// unrecorded VM or let a separate CLI process (`stet-cloud up 1`) see a free slot. Covers:
//   - directory blocker / unreadable examiner.json before rent -> 0 VMs rented AND cmdUp fails;
//   - corrupt examiner.json -> cmdUp fails and rents 0 workers;
//   - post-rental persist failure -> unwinds immediately when EndExaminer succeeds, and retains
//     disk PendingRent / in-memory reservation when unwind also fails;
//   - PendingRent reservation written before crash -> blocks cmdUp AND is adopted on recovery.
func TestExaminerStatePersistenceFailureBlocksRentAndSeparateCLIUp(t *testing.T) {
	clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
	op, _ := newKey("op")
	k1, _ := newKey("stet-rp-01")
	stetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/admin/work":
			_ = json.NewEncoder(w).Encode(Work{
				Rounds: []WorkRound{{ID: "s3-o00031", Entries: 1, RunsWanted: 1, ExamAt: 0}},
			})
		case "/api/v1/season":
			_ = json.NewEncoder(w).Encode(map[string]any{"site": "https://example.invalid"})
		case "/api/v1/admin/workers":
			_ = json.NewEncoder(w).Encode(map[string]any{"workers": []any{}})
		case "/api/v1/accounts":
			_ = json.NewEncoder(w).Encode(map[string]any{"account": map[string]any{"anchor": true, "worker": true}})
		default:
			_ = json.NewEncoder(w).Encode(map[string]any{})
		}
	}))
	defer stetSrv.Close()

	makeFleet := func(home string, ex *Examiner, wm Market) *Fleet {
		return &Fleet{
			o: &Options{
				Home: home, Every: time.Minute, Cloud: "secure", Idle: 20,
				MinCuratorGPUMemory: 24, MinGPUMemory: 12,
				Policy: Policy{MaxWorkers: 1, MaxHourly: 1.00, Edits: true, PerWorker: 6},
			},
			st: newStet(stetSrv.URL), op: op, out: io.Discard,
			now: clk.Now, fixed: true, markets: []Market{wm}, keys: []*Key{k1}, examiner: ex,
		}
	}

	t.Run("directory_blocker_prevents_rent_and_blocks_separate_up", func(t *testing.T) {
		home := t.TempDir()
		if err := os.Mkdir(examinerStatePath(home), 0o700); err != nil {
			t.Fatalf("mkdir examiner.json blocker: %v", err)
		}
		exProv := &fakeExaminerProv{offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}}}
		wm := &stubWorkerMarket{name: "runpod", offers: []Offer{{Market: "runpod", ID: "gpu-57", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090", Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure"}}}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
		fEx := makeFleet(home, ex, wm)
		fUp := makeFleet(home, nil, wm)

		if err := reconcileExaminerOnce(context.Background(), fEx); err == nil {
			t.Fatalf("expected reconcileExaminerOnce error when examiner.json is a directory")
		}
		if len(exProv.rented) != 0 || len(exProv.insts) != 0 {
			t.Fatalf("must NOT rent examiner when examiner.json is unwritable: rented=%d insts=%d", len(exProv.rented), len(exProv.insts))
		}
		if err := cmdUp(context.Background(), fUp, 1); err == nil {
			t.Fatalf("expected cmdUp error when examiner.json is unreadable directory")
		}
		if len(wm.rentals) != 0 {
			t.Fatalf("cmdUp must NOT rent worker when examiner.json cannot be read: got %d", len(wm.rentals))
		}
	})

	t.Run("corrupt_examiner_json_blocks_up", func(t *testing.T) {
		home := t.TempDir()
		if err := os.WriteFile(examinerStatePath(home), []byte("{corrupt"), 0o600); err != nil {
			t.Fatalf("write corrupt examiner.json: %v", err)
		}
		wm := &stubWorkerMarket{name: "runpod", offers: []Offer{{Market: "runpod", ID: "gpu-57", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090", Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure"}}}
		fUp := makeFleet(home, nil, wm)
		if err := cmdUp(context.Background(), fUp, 1); err == nil {
			t.Fatalf("expected cmdUp error when examiner.json is corrupt")
		}
		if len(wm.rentals) != 0 {
			t.Fatalf("cmdUp must NOT rent worker when examiner.json is corrupt, got %d", len(wm.rentals))
		}
	})

	t.Run("post_rental_persist_failure_unwinds_or_keeps_reservation", func(t *testing.T) {
		// Case A: EndExaminer succeeds -> VM is immediately unwound!
		homeA := t.TempDir()
		exProvA := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			onRent: func() {
				_ = os.Remove(examinerStatePath(homeA))
				_ = os.Mkdir(examinerStatePath(homeA), 0o700)
			},
		}
		exA := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, homeA, exProvA, clk.Now, nil, false)
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00031", Entries: 1, ExamAt: 0}}}
		if err := exA.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 1.00}); err == nil {
			t.Fatalf("expected Reconcile error on post-rental persist failure")
		}
		if len(exProvA.insts) != 0 || len(exProvA.ended) != 1 {
			t.Fatalf("expected immediate unwind on post-rental persist failure: insts=%d ended=%v", len(exProvA.insts), exProvA.ended)
		}

		// Case B: EndExaminer ALSO fails -> separate cmdUp is STILL blocked (0 workers)!
		homeB := t.TempDir()
		exProvB := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			endErr: map[string]error{"ex-1": errors.New("Vast 500")},
			onRent: func() {
				_ = os.Remove(examinerStatePath(homeB))
				_ = os.Mkdir(examinerStatePath(homeB), 0o700)
			},
		}
		wmB := &stubWorkerMarket{name: "runpod", offers: []Offer{{Market: "runpod", ID: "gpu-57", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090", Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure"}}}
		exB := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, homeB, exProvB, clk.Now, nil, false)
		if err := exB.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 1.00}); err == nil {
			t.Fatalf("expected Reconcile error on post-rental persist + unwind failure")
		}
		if live, _, _, err := exB.ActiveSnapshot(clk.Now()); err != nil || live != 1 {
			t.Fatalf("in-memory ActiveSnapshot must still count unwound-failed VM as live=1: live=%d err=%v", live, err)
		}
		fUpB := makeFleet(homeB, nil, wmB)
		if err := cmdUp(context.Background(), fUpB, 1); err == nil {
			t.Fatalf("expected cmdUp error when examiner.json is blocked after failed unwind")
		}
		if len(wmB.rentals) != 0 {
			t.Fatalf("cmdUp must rent 0 workers after failed unwind, got %d", len(wmB.rentals))
		}
	})

	t.Run("pending_rent_reservation_blocks_up_and_adopts_on_recovery", func(t *testing.T) {
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		certPEM, _, err := generateExaminerCert(clk.Now(), 45*time.Minute)
		if err != nil {
			t.Fatalf("generateExaminerCert: %v", err)
		}
		label := examinerLabelPrefix + "-" + owner + "-s3-o00031-cafebabe"
		if err := writeExaminerState(home, &examinerState{
			PendingRent: true, ReservedLabel: label, RoundID: "s3-o00031",
			APIKey: "secretkey", CertPEM: string(certPEM), Price: 0.62, Created: clk.Now(),
		}); err != nil {
			t.Fatalf("write PendingRent state: %v", err)
		}
		wm := &stubWorkerMarket{name: "runpod", offers: []Offer{{Market: "runpod", ID: "gpu-57", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090", Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure"}}}
		fUp := makeFleet(home, nil, wm)
		if err := cmdUp(context.Background(), fUp, 1); err != nil {
			t.Fatalf("cmdUp with PendingRent reservation: %v", err)
		}
		if len(wm.rentals) != 0 {
			t.Fatalf("PendingRent reservation must occupy --max 1 slot so cmdUp rents 0 workers, got %d", len(wm.rentals))
		}
		// Restarted Examiner finds the matching Vast instance and adopts it without renting a duplicate!
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			insts: map[string]ExaminerInstance{
				"ex-adopted": {ID: "ex-adopted", Label: label, State: "starting", Price: 0.62, Created: clk.Now()},
			},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
		if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00031", Entries: 1, ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 1, MaxHourly: 1.00}); err != nil {
			t.Fatalf("Reconcile adoption: %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("must adopt matching PendingRent VM rather than renting a 2nd VM: rented=%d", len(exProv.rented))
		}
		st := readExaminerState(home)
		if st == nil || st.InstanceID != "ex-adopted" || st.PendingRent {
			t.Fatalf("expected adopted InstanceID=ex-adopted with PendingRent=false, got %+v", st)
		}
	})

	// Gate 4 P2 #4: ambiguous non-errNoRoom RentExaminer failure (e.g. network timeout / 502 after
	// Vast actually created the VM) must retain PendingRent on disk so separate cmdUp sees live=1
	// and the next Reconcile adopts the created VM rather than destroying it as an unadoptable stray.
	t.Run("ambiguous_rent_error_retains_pending_rent_and_adopts_on_next_tick", func(t *testing.T) {
		home := t.TempDir()
		var createdLabel string
		exProv := &fakeExaminerProv{
			offers:  []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			failIDs: map[string]error{"off-5090": errors.New("502 Bad Gateway")},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00031", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 1.00}); err == nil {
			t.Fatalf("expected Reconcile error on 502 from RentExaminer")
		}
		st := readExaminerState(home)
		if st == nil || !st.PendingRent || st.ReservedLabel == "" {
			t.Fatalf("ambiguous 502 must retain PendingRent reservation on disk, got %+v", st)
		}
		createdLabel = st.ReservedLabel

		// Separate cmdUp sees PendingRent (live=1) and rents 0 workers!
		wm := &stubWorkerMarket{name: "runpod", offers: []Offer{{Market: "runpod", ID: "gpu-57", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090", Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure"}}}
		fUp := makeFleet(home, nil, wm)
		if err := cmdUp(context.Background(), fUp, 1); err != nil {
			t.Fatalf("cmdUp during ambiguous PendingRent: %v", err)
		}
		if len(wm.rentals) != 0 {
			t.Fatalf("cmdUp must NOT rent worker while PendingRent is retained after ambiguous 502, got %d", len(wm.rentals))
		}

		// Vast actually created the VM with createdLabel -> next Reconcile adopts it (0 ended, 0 re-rented)!
		exProv.mu.Lock()
		exProv.insts = map[string]ExaminerInstance{
			"ex-delayed": {ID: "ex-delayed", Label: createdLabel, State: "starting", Price: 0.62, Created: clk.Now()},
		}
		delete(exProv.failIDs, "off-5090")
		exProv.mu.Unlock()
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 1.00}); err != nil {
			t.Fatalf("Reconcile adoption after ambiguous 502: %v", err)
		}
		if len(exProv.ended) != 0 || len(exProv.rented) != 0 {
			t.Fatalf("expected clean adoption with 0 ended and 0 re-rented, ended=%v rented=%d", exProv.ended, len(exProv.rented))
		}
		st2 := readExaminerState(home)
		if st2 == nil || st2.InstanceID != "ex-delayed" || st2.PendingRent {
			t.Fatalf("expected adopted ex-delayed with PendingRent=false, got %+v", st2)
		}
	})
}

// Review 14 P2 #6: if the provider listing omits the hourly rate (Price <= 0) on normal teardown,
// spend recording must fall back to saved.Price (and Vast ListExaminers falls back to dph_base)
// so accrued daily spend ($0.31) is preserved; if no valid rate exists at all (stray with Price=0),
// it must NOT write $0.00 to spent.jsonl and must instead keep a pending spend record & return error.
func TestExaminerMissingProviderRateFallsBackToSavedAndKeepsUnknownPending(t *testing.T) {
	t.Run("saved_rate_fallback_preserves_daily_spend_on_normal_teardown", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }

		if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00032", Entries: 1, ExamAt: 0}}}, testExaminerBudget()); err != nil {
			t.Fatalf("Reconcile rent: %v", err)
		}
		// Align instance Created with test clock and advance 30m -> accrued $0.31.
		prov.mu.Lock()
		inst := prov.insts["ex-1"]
		inst.Created = clk.Now()
		inst.Price = 0 // Provider omits hourly rate on final listing!
		prov.insts["ex-1"] = inst
		prov.mu.Unlock()
		clk.Advance(30 * time.Minute)

		if _, _, accBefore, err := ex.ActiveSnapshot(clk.Now()); err != nil || accBefore < 0.309 || accBefore > 0.311 {
			t.Fatalf("expected $0.31 accrued before teardown, got $%.4f err=%v", accBefore, err)
		}
		if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
			t.Fatalf("Reconcile teardown with missing provider rate: %v", err)
		}
		f := &Fleet{o: &Options{Home: home}, now: clk.Now}
		spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
		if err != nil {
			t.Fatalf("f.spent: %v", err)
		}
		if spentToday < 0.309 || spentToday > 0.311 {
			t.Fatalf("daily spend must remain $0.31 after teardown with omitted provider rate, got $%.4f", spentToday)
		}
	})

	t.Run("vast_list_examiners_falls_back_to_dph_base", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			lbl := "stet-examiner-0123456789ab-s3-o00032-deadbeef"
			st := "running"
			_ = json.NewEncoder(w).Encode(map[string]any{
				"instances": []map[string]any{{
					"id": 99001, "label": lbl, "actual_status": st,
					"dph_total": 0.0, "dph_base": 0.62, "start_date": 1700000000,
				}},
			})
		}))
		defer vastSrv.Close()
		vm := newVast(vastSrv.URL, "test-key")
		insts, err := vm.ListExaminers(context.Background())
		if err != nil || len(insts) != 1 || insts[0].Price < 0.619 || insts[0].Price > 0.621 {
			t.Fatalf("ListExaminers should fall back to dph_base $0.62 when dph_total==0, got %+v err=%v", insts, err)
		}
	})

	t.Run("unknown_rate_stray_records_conservative_fallback_and_never_deadlocks", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			insts: map[string]ExaminerInstance{
				"stray-zero": {
					ID: "stray-zero", Label: examinerLabelPrefix + "-" + owner + "-s3-o00032-deadbeef",
					State: "running", Price: 0, Created: clk.Now().Add(-30 * time.Minute),
				},
			},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }

		// Ending an unknown-rate stray must NOT write $0.00 and must NOT leave a permanent
		// unflushable PendingSpend that deadlocks future examiner rentals or worker autoscaling:
		// it records conservatively at MaxPrice ($1.50/h * 0.5h = $0.75) and stays healthy.
		if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
			t.Fatalf("Reconcile unknown-rate stray should succeed with conservative MaxPrice fallback: %v", err)
		}
		if !spentHasExaminer(home, "stray-zero") {
			t.Fatalf("expected conservative spend record written for stray-zero")
		}
		f := &Fleet{o: &Options{Home: home}, now: clk.Now}
		spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
		if err != nil {
			t.Fatalf("f.spent: %v", err)
		}
		if spentToday < 0.749 || spentToday > 0.751 {
			t.Fatalf("expected conservative $0.75 daily spend (not $0.00!), got $%.4f", spentToday)
		}
		if readExaminerState(home) != nil {
			t.Fatalf("expected examiner.json clean (no unflushable PendingSpends deadlock)")
		}
		// Subsequent round needing an exam MUST rent normally without being deadlocked!
		if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00033", Entries: 1, ExamAt: 0}}}, testExaminerBudget()); err != nil {
			t.Fatalf("subsequent Reconcile must not be deadlocked after unknown-rate stray: %v", err)
		}
		if len(prov.rented) != 1 {
			t.Fatalf("expected 1 examiner rented on subsequent round, got %d", len(prov.rented))
		}
	})
}

// Review 15 P1 #2: when RentExaminer times out after creating a contract on Vast and the next
// provider listing (15s later) temporarily omits the instance (eventual consistency), Reconcile
// must keep PendingRent, ReservedLabel, and its $0.62/h budget slot across stale listings rather
// than clearing state and renting a second paid GPU; once the delayed instance appears, it must
// be adopted cleanly so only 1 GPU at $0.62/h ever exists. Confirmed 4xx rejections release the
// reservation immediately, and expiry past examinerPendingRentGrace allows retrying.
func TestPendingRentSurvivesStaleListingAndPreventsDoubleRental(t *testing.T) {
	t.Run("stale_empty_list_between_timeout_and_visibility_prevents_second_rental", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		op, _ := newKey("op")
		k1, _ := newKey("stet-rp-01")
		stetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/api/v1/admin/work":
				_ = json.NewEncoder(w).Encode(Work{
					Rounds: []WorkRound{{ID: "s3-o00035", Entries: 1, RunsWanted: 1, ExamAt: 0}},
				})
			case "/api/v1/season":
				_ = json.NewEncoder(w).Encode(map[string]any{"site": "https://example.invalid"})
			case "/api/v1/admin/workers":
				_ = json.NewEncoder(w).Encode(map[string]any{"workers": []any{}})
			case "/api/v1/accounts":
				_ = json.NewEncoder(w).Encode(map[string]any{"account": map[string]any{"anchor": true, "worker": true}})
			default:
				_ = json.NewEncoder(w).Encode(map[string]any{})
			}
		}))
		defer stetSrv.Close()

		// Simulate RentExaminer timing out AFTER Vast actually accepted creation under l.Label.
		exProv := &fakeExaminerProv{
			offers:  []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			failIDs: map[string]error{"off-5090": errors.New("context deadline exceeded")},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
		wm := &stubWorkerMarket{
			name:   "runpod",
			offers: []Offer{{Market: "runpod", ID: "gpu-57", Card: "RTX 4090", Model: "NVIDIA GeForce RTX 4090", Maker: "NVIDIA", Price: 0.57, MemoryGB: 24, Trust: "secure"}},
		}
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00035", Entries: 1, RunsWanted: 1, ExamAt: 0}}}

		// Poll 1 (T0): RentExaminer times out -> PendingRent reservation written & kept!
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err == nil {
			t.Fatalf("expected timeout error from Poll 1 RentExaminer")
		}
		st1 := readExaminerState(home)
		if st1 == nil || !st1.PendingRent || st1.ReservedLabel == "" {
			t.Fatalf("expected PendingRent persisted after timeout, got %+v", st1)
		}
		origLabel := st1.ReservedLabel

		// Clear failIDs so IF Reconcile erroneously tries to rent a 2nd time, it WOULD create a 2nd VM!
		exProv.mu.Lock()
		delete(exProv.failIDs, "off-5090")
		exProv.mu.Unlock()

		// Poll 2 (T0 + 15s): provider listing succeeds but is STALE (returns empty []).
		// Reconcile MUST keep PendingRent, original ReservedLabel, and $0.62/h budget charge,
		// and MUST NOT rent a second GPU or allow cmdUp/tick to rent a worker!
		clk.Advance(15 * time.Second)
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err != nil {
			t.Fatalf("Poll 2 stale list should wait cleanly without error: %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("stale empty listing triggered a second paid rental! rented=%d", len(exProv.rented))
		}
		st2 := readExaminerState(home)
		if st2 == nil || !st2.PendingRent || st2.ReservedLabel != origLabel || st2.Price != 0.62 {
			t.Fatalf("expected original PendingRent reservation preserved across stale list, got %+v", st2)
		}
		if live, hourly, _, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
			t.Fatalf("ActiveSnapshot during stale-list grace: live=%d hourly=%.2f err=%v, want 1/$0.62", live, hourly, err)
		}
		fUp := &Fleet{
			o: &Options{
				Home: home, Every: time.Minute, Cloud: "secure", Idle: 20,
				MinCuratorGPUMemory: 24, MinGPUMemory: 12,
				Policy: Policy{MaxWorkers: 1, MaxHourly: 0.70, Edits: true, PerWorker: 6},
			},
			st: newStet(stetSrv.URL), op: op, out: io.Discard,
			now: clk.Now, fixed: true, markets: []Market{wm}, keys: []*Key{k1}, examiner: nil,
		}
		if err := cmdUp(context.Background(), fUp, 1); err != nil {
			t.Fatalf("cmdUp during stale-list grace: %v", err)
		}
		if len(wm.rentals) != 0 {
			t.Fatalf("cmdUp exceeded --max 1 / $0.70/h during PendingRent grace: workers=%d", len(wm.rentals))
		}

		// Poll 3 (T0 + 30s): delayed VM finally becomes visible under origLabel -> adopted cleanly!
		clk.Advance(15 * time.Second)
		exProv.mu.Lock()
		exProv.insts = map[string]ExaminerInstance{
			"ex-first": {ID: "ex-first", Label: origLabel, State: "starting", Price: 0.62, Created: clk.Now().Add(-30 * time.Second)},
		}
		exProv.mu.Unlock()
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err != nil {
			t.Fatalf("Poll 3 adoption: %v", err)
		}
		if len(exProv.insts) != 1 || len(exProv.rented) != 0 || len(exProv.ended) != 0 {
			t.Fatalf("want exactly 1 adopted instance (0 extra rents, 0 ended): insts=%d rented=%d ended=%d",
				len(exProv.insts), len(exProv.rented), len(exProv.ended))
		}
		st3 := readExaminerState(home)
		if st3 == nil || st3.InstanceID != "ex-first" || st3.PendingRent {
			t.Fatalf("expected adopted ex-first with PendingRent=false, got %+v", st3)
		}
	})

	t.Run("confirmed_rejection_clears_immediately_and_grace_expiry_allows_retry", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00036", Entries: 1, ExamAt: 0}}}

		// 1. Confirmed provider rejection (errRentRejected) clears PendingRent immediately.
		homeRej := t.TempDir()
		provRej := &fakeExaminerProv{
			offers:  []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			failIDs: map[string]error{"off-5090": errors.Join(errRentRejected, errors.New("400 bad request"))},
		}
		exRej := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, homeRej, provRej, clk.Now, nil, false)
		if err := exRej.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err == nil {
			t.Fatalf("expected error on confirmed rejection")
		}
		if st := readExaminerState(homeRej); st != nil {
			t.Fatalf("confirmed errRentRejected must clear PendingRent immediately, got %+v", st)
		}

		// 2. Review 19 P1 #1: an ambiguous create whose response was lost MUST NOT discard
		//    PendingRent and create a second contract after 3m01s (or even past timeout): a delayed
		//    successful first create stays within --max 1 / $0.70/h and is adopted once visible.
		homeExp := t.TempDir()
		provExp := &fakeExaminerProv{
			offers:  []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			failIDs: map[string]error{"off-5090": errors.New("504 Gateway Timeout")},
		}
		exExp := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, homeExp, provExp, clk.Now, nil, false)
		if err := exExp.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err == nil {
			t.Fatalf("expected 504 error")
		}
		stPend := readExaminerState(homeExp)
		if stPend == nil || !stPend.PendingRent || stPend.ReservedLabel == "" {
			t.Fatalf("expected PendingRent persisted after 504, got %+v", stPend)
		}
		origLabel := stPend.ReservedLabel
		provExp.mu.Lock()
		delete(provExp.failIDs, "off-5090")
		provExp.mu.Unlock()

		// 3m01s later with listing still empty -> MUST keep charging reservation and NOT create a 2nd GPU!
		clk.Advance(3*time.Minute + time.Second)
		if err := exExp.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err != nil {
			t.Fatalf("Reconcile at 3m01s with unresolved PendingRent: %v", err)
		}
		if len(provExp.rented) != 0 {
			t.Fatalf("MUST NOT rent a second examiner while first create outcome is unconfirmed! rented=%d", len(provExp.rented))
		}
		if live, hourly, _, err := exExp.ActiveSnapshot(clk.Now()); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
			t.Fatalf("unresolved PendingRent must keep holding 1 slot / $0.62/h: live=%d hourly=%.2f err=%v", live, hourly, err)
		}

		// When the delayed first contract finally appears at T0 + 5m, Reconcile adopts it cleanly (still 1 GPU total!).
		clk.Advance(2 * time.Minute)
		provExp.mu.Lock()
		provExp.insts = map[string]ExaminerInstance{
			"ex-delayed-1": {ID: "ex-delayed-1", Label: origLabel, State: "running", Price: 0.62, Created: clk.Now().Add(-5 * time.Minute)},
		}
		provExp.mu.Unlock()
		if err := exExp.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err != nil {
			t.Fatalf("adopt delayed first contract: %v", err)
		}
		if len(provExp.rented) != 0 || len(provExp.insts) != 1 {
			t.Fatalf("expected delayed first contract adopted with 0 extra rentals: rented=%d insts=%d", len(provExp.rented), len(provExp.insts))
		}
		if st := readExaminerState(homeExp); st == nil || st.InstanceID != "ex-delayed-1" || st.PendingRent {
			t.Fatalf("expected adopted ex-delayed-1 with PendingRent=false, got %+v", st)
		}
	})

	t.Run("failed_end_on_materialized_pending_rent_dedups_and_clears_on_vanish", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		lbl := examinerLabelPrefix + "-" + owner + "-s3-o00039-cafebabe"
		if err := writeExaminerState(home, &examinerState{
			PendingRent:   true,
			ReservedLabel: lbl,
			RoundID:       "s3-o00039",
			APIKey:        "k-mat",
			CertPEM:       "dummy-cert",
			Price:         0.62,
			Created:       clk.Now().Add(-30 * time.Second),
		}); err != nil {
			t.Fatalf("writeExaminerState: %v", err)
		}
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			insts: map[string]ExaminerInstance{
				"ex-mat": {ID: "ex-mat", Label: lbl, State: "stopped", Price: 0.62, DiskCostUnknown: true, Created: clk.Now().Add(-30 * time.Second)},
			},
			endErr: map[string]error{"ex-mat": errors.New("Vast 503")},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }

		// Case 2 sees stopped VM matching ReservedLabel; EndExaminer fails -> promotes to InstanceID
		// so both memory and disk snapshots count exact 1x GPU ($0.62/h), NOT 2x ($1.24/h)!
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00039", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err == nil {
			t.Fatalf("expected EndExaminer failure on stopped materialized VM")
		}
		if live, hourly, _, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
			t.Fatalf("in-memory snapshot double-counted materialized PendingRent: live=%d hourly=%.2f err=%v", live, hourly, err)
		}
		if live, hourly, _, err := activeExaminerFromDisk(home, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
			t.Fatalf("disk snapshot double-counted materialized PendingRent: live=%d hourly=%.2f err=%v", live, hourly, err)
		}
		st := readExaminerState(home)
		if st == nil || st.InstanceID != "ex-mat" || st.PendingRent {
			t.Fatalf("expected PendingRent promoted to InstanceID=ex-mat, got %+v", st)
		}

		// VM disappears from listing 30s later while provider still returns 503 on DELETE ->
		// termination is NOT confirmed yet, so ex-mat must remain tracked with zero terminal spend!
		clk.Advance(30 * time.Second)
		prov.mu.Lock()
		delete(prov.insts, "ex-mat")
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err == nil {
			t.Fatalf("expected error while DELETE still fails on missing ex-mat")
		}
		if live, _, _, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 {
			t.Fatalf("unconfirmed missing ex-mat must remain live=1, got live=%d err=%v", live, err)
		}

		// Once DELETE succeeds (e.g. Vast answers 404 confirming termination), must record spend
		// once, clear state cleanly (not strand PendingRent!), and allow renting!
		prov.mu.Lock()
		delete(prov.endErr, "ex-mat")
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err != nil {
			t.Fatalf("Case 1 reconcile after materialized VM confirmed terminated: %v", err)
		}
		if stAfter := readExaminerState(home); stAfter != nil {
			t.Fatalf("expected examiner.json cleared without stranding PendingRent, got %+v", stAfter)
		}
		if live, _, _, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 0 {
			t.Fatalf("expected 0 live examiners after vanished VM cleared, got live=%d err=%v", live, err)
		}
		f := &Fleet{o: &Options{Home: home}, now: clk.Now}
		spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
		if err != nil || spentToday < 0.009 || spentToday > 0.012 {
			t.Fatalf("expected 1m single spend (~$0.0103) recorded once, got $%.5f err=%v", spentToday, err)
		}
	})

	t.Run("vast_408_request_timeout_remains_ambiguous_not_rejected", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "PUT" {
				w.WriteHeader(http.StatusRequestTimeout)
				_, _ = w.Write([]byte(`{"msg":"request timeout"}`))
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"instances": []any{}})
		}))
		defer srv.Close()
		vm := newVast(srv.URL, "tok")
		vm.a.http = srv.Client()
		_, err := vm.RentExaminer(context.Background(), "123", ExaminerLaunch{
			Label: "stet-examiner-test", Image: "vllm/vllm-openai@sha256:0000", Model: "m", APIKey: "k", CertPEM: []byte("c"), KeyPEM: []byte("p"),
		})
		if err == nil {
			t.Fatalf("expected error on HTTP 408")
		}
		if errors.Is(err, errRentRejected) || errors.Is(err, errNoRoom) {
			t.Fatalf("HTTP 408 Request Timeout must stay ambiguous (not errRentRejected/errNoRoom): %v", err)
		}
	})
}

// Review 15 P2 #3: when an unresolved owned orphan disappears from the provider before the next
// poll (e.g. Vast finished deleting it after returning an error on the prior EndExaminer call),
// Reconcile and EnforceTimeout must record a bounded, idempotent terminal spend charge in
// spent.jsonl (preserving it in PendingSpends if spent.jsonl is temporarily unwritable) so its
// accrued daily spend never vanishes to $0.00.
func TestDisappearedUnresolvedOrphanRecordsBoundedSpend(t *testing.T) {
	t.Run("records_bounded_charge_when_unresolved_orphan_disappears", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		prov := &fakeExaminerProv{
			insts: map[string]ExaminerInstance{
				"orphan-30m": {
					ID: "orphan-30m", Label: examinerLabelPrefix + "-" + owner + "-s3-o00037-deadbeef",
					State: "running", Price: 0.62, Created: clk.Now().Add(-30 * time.Minute),
				},
			},
			endErr: map[string]error{"orphan-30m": errors.New("transient Vast 503")},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }

		// Poll 1: EndExaminer fails -> retained in Unresolved with $0.31 accrued.
		if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err == nil {
			t.Fatalf("expected EndExaminer failure on Poll 1")
		}
		if live, _, acc, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 || acc < 0.309 || acc > 0.311 {
			t.Fatalf("Poll 1 snapshot: live=%d acc=%.4f err=%v, want 1/$0.31", live, acc, err)
		}

		// Provider omits orphan-30m before Poll 2 while DELETE still errors -> retained in Unresolved!
		prov.mu.Lock()
		delete(prov.insts, "orphan-30m")
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err == nil {
			t.Fatalf("expected error when omitted orphan-30m DELETE still fails")
		}
		if live, _, _, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 {
			t.Fatalf("omitted orphan-30m with failing DELETE must stay live=1, got live=%d err=%v", live, err)
		}

		// Provider finishes deleting orphan-30m (DELETE now returns 404 -> nil).
		prov.mu.Lock()
		delete(prov.endErr, "orphan-30m")
		prov.mu.Unlock()

		// Poll 2: Unresolved clears AND $0.31 terminal charge is durably written to spent.jsonl!
		if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
			t.Fatalf("Poll 2 after orphan vanished: %v", err)
		}
		if readExaminerState(home) != nil {
			t.Fatalf("expected examiner.json cleared after vanished orphan spend recorded")
		}
		f := &Fleet{o: &Options{Home: home}, now: clk.Now}
		spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
		if err != nil {
			t.Fatalf("f.spent: %v", err)
		}
		if spentToday < 0.309 || spentToday > 0.311 {
			t.Fatalf("vanished unresolved orphan spend must remain $0.31 (not $0.00!), got $%.4f", spentToday)
		}
		// Idempotent on repeat reconciliation.
		if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
			t.Fatalf("Poll 3 idempotent check: %v", err)
		}
		spentAgain, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
		if err != nil || spentAgain < 0.309 || spentAgain > 0.311 {
			t.Fatalf("expected idempotent $0.31 spend, got $%.4f err=%v", spentAgain, err)
		}
	})

	t.Run("preserves_obligation_when_spent_jsonl_unwritable_and_respects_live_observation", func(t *testing.T) {
		// Part A: When the provider confirms an orphan is STILL listed live at T0+2h and refuses
		// deletion, accrual MUST keep counting through the live observation time ($1.24 at $0.62/h,
		// not capped at 45m / $0.465), preserve $1.24 in PendingSpends while spent.jsonl is blocked,
		// and flush $1.24 once unblocked.
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		spentPath := filepath.Join(home, "spent.jsonl")
		prov := &fakeExaminerProv{
			insts: map[string]ExaminerInstance{
				"orphan-2h": {
					ID: "orphan-2h", Label: examinerLabelPrefix + "-" + owner + "-s3-o00038-deadbeef",
					State: "running", Price: 0.62, Created: clk.Now().Add(-2 * time.Hour),
				},
			},
			endErr: map[string]error{"orphan-2h": errors.New("transient Vast 503")},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(spentPath, rec) }

		// EnforceTimeout sees orphan-2h live at T0+2h and fails delete -> stores orphan-2h with ObservedLiveAt=T0+2h.
		if err := ex.EnforceTimeout(context.Background()); err == nil {
			t.Fatalf("expected EnforceTimeout delete failure")
		}
		if live, _, acc, err := activeExaminerFromDisk(home, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 1 || acc < 1.239 || acc > 1.241 {
			t.Fatalf("live-observed orphan at T0+2h must accrue $1.24: live=%d acc=%.4f err=%v", live, acc, err)
		}
		// Block spent.jsonl, remove orphan-2h from provider, and clear transient 503 so DELETE confirms 404 -> nil.
		if err := os.Mkdir(spentPath, 0o700); err != nil {
			t.Fatalf("block spent.jsonl: %v", err)
		}
		prov.mu.Lock()
		delete(prov.insts, "orphan-2h")
		delete(prov.endErr, "orphan-2h")
		prov.mu.Unlock()

		// EnforceTimeout detects disappearance, fails writing spent.jsonl, and retains full observed 2h ($1.24) in PendingSpends!
		if err := ex.EnforceTimeout(context.Background()); err == nil {
			t.Fatalf("expected spent.jsonl write error to propagate")
		}
		if live, _, acc, err := activeExaminerFromDisk(home, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 0 || acc < 1.239 || acc > 1.241 {
			t.Fatalf("disk snapshot while PendingSpends retained: live=%d acc=%.4f err=%v, want 0/$1.240", live, acc, err)
		}
		// Unblock spent.jsonl -> flushes exact $1.24 charge and clears examiner.json.
		if err := os.Remove(spentPath); err != nil {
			t.Fatalf("unblock spent.jsonl: %v", err)
		}
		if err := ex.EnforceTimeout(context.Background()); err != nil {
			t.Fatalf("EnforceTimeout flush: %v", err)
		}
		f := &Fleet{o: &Options{Home: home}, now: clk.Now}
		spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
		if err != nil || spentToday < 1.239 || spentToday > 1.241 {
			t.Fatalf("expected flushed observed $1.24 spend, got $%.4f err=%v", spentToday, err)
		}

		// Part B: Unobserved offline orphan (persisted at T0, gone by T0+2h, end time uncertain
		// until confirmed via EndExaminer) accrues conservatively through confirmation time ($1.24).
		homeOff := t.TempDir()
		ownerOff := loadOrCreateExaminerOwner(homeOff)
		if err := writeExaminerState(homeOff, &examinerState{
			Unresolved: []ExaminerInstance{{
				ID: "orphan-offline", Label: examinerLabelPrefix + "-" + ownerOff + "-s3-o00038-cafebabe",
				State: "running", Price: 0.62, Created: clk.Now().Add(-2 * time.Hour),
			}},
		}); err != nil {
			t.Fatalf("write offline unresolved state: %v", err)
		}
		spentOff := filepath.Join(homeOff, "spent.jsonl")
		if err := os.Mkdir(spentOff, 0o700); err != nil {
			t.Fatalf("block offline spent.jsonl: %v", err)
		}
		exOff := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, homeOff, &fakeExaminerProv{}, clk.Now, nil, false)
		exOff.onSpent = func(rec podRecord) error { return appendExaminerSpend(spentOff, rec) }
		if err := exOff.EnforceTimeout(context.Background()); err == nil {
			t.Fatalf("expected spent.jsonl write error on offline orphan")
		}
		if live, _, acc, err := activeExaminerFromDisk(homeOff, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 0 || acc < 1.239 || acc > 1.241 {
			t.Fatalf("offline unobserved orphan must accrue conservatively through confirmation time ($1.24): live=%d acc=%.4f err=%v", live, acc, err)
		}
	})
}

// Review 16 P1 #1: once Vast acknowledges a contract ID, a subsequent listing that omits it (stale
// eventual-consistency listing or delayed label visibility) must NOT record terminal spend, clear
// credentials, or rent a second paid GPU. The acknowledged ID, credentials, slot, and hourly rate
// remain intact until it reappears (re-adopted) or EndExaminer confirms termination (on timeout or
// idle cleanup).
func TestOmittedAcknowledgedExaminerPreservesContractWithoutDoubleRental(t *testing.T) {
	t.Run("omitted_contract_re_adopted_without_replacement_or_terminal_charge", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
		}
		spentCalls := 0
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error {
			spentCalls++
			return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec)
		}
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00040", Entries: 1, ExamAt: 0}}}
		budget := ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}

		// Poll 1 (T0): create succeeds -> ex-1 acknowledged and persisted.
		if err := ex.Reconcile(context.Background(), openWork, budget); err != nil {
			t.Fatalf("Poll 1 rent: %v", err)
		}
		st1 := readExaminerState(home)
		if st1 == nil || st1.InstanceID != "ex-1" || st1.APIKey == "" || st1.CertPEM == "" {
			t.Fatalf("expected persisted ex-1 with credentials, got %+v", st1)
		}
		savedInst := prov.insts["ex-1"]

		// Poll 2 (T0 + 15s): hide ex-1 from provider listing (stale list / delayed label visibility).
		clk.Advance(15 * time.Second)
		prov.mu.Lock()
		delete(prov.insts, "ex-1")
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), openWork, budget); err != nil {
			t.Fatalf("Poll 2 stale omission: %v", err)
		}
		if len(prov.rented) != 1 || len(prov.ended) != 0 || spentCalls != 0 {
			t.Fatalf("stale omission must NOT rent a replacement, terminate, or write terminal spend: rented=%d ended=%d spentCalls=%d",
				len(prov.rented), len(prov.ended), spentCalls)
		}
		st2 := readExaminerState(home)
		if st2 == nil || st2.InstanceID != "ex-1" || st2.APIKey != st1.APIKey || st2.CertPEM != st1.CertPEM {
			t.Fatalf("expected ex-1 and credentials preserved across omission, got %+v", st2)
		}
		if live, hourly, _, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
			t.Fatalf("in-memory snapshot during omission: live=%d hourly=%.2f err=%v, want 1/$0.62", live, hourly, err)
		}
		if live, hourly, _, err := activeExaminerFromDisk(home, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
			t.Fatalf("disk snapshot during omission: live=%d hourly=%.2f err=%v, want 1/$0.62", live, hourly, err)
		}

		// EnforceTimeout while within TTL and still omitted must ALSO keep ex-1 untouched!
		if err := ex.EnforceTimeout(context.Background()); err != nil {
			t.Fatalf("EnforceTimeout within TTL during omission: %v", err)
		}
		if len(prov.ended) != 0 || spentCalls != 0 || readExaminerState(home) == nil {
			t.Fatalf("EnforceTimeout within TTL must keep omitted contract intact: ended=%d spentCalls=%d", len(prov.ended), spentCalls)
		}

		// Poll 3 (T0 + 30s): restore visibility -> ex-1 is re-adopted cleanly!
		clk.Advance(15 * time.Second)
		prov.mu.Lock()
		prov.insts["ex-1"] = savedInst
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), openWork, budget); err != nil {
			t.Fatalf("Poll 3 re-adoption: %v", err)
		}
		if len(prov.rented) != 1 || len(prov.insts) != 1 || len(prov.ended) != 0 || spentCalls != 0 {
			t.Fatalf("expected exact 1 live contract at $0.62/h, 0 terminations, 0 terminal spend: rented=%d insts=%d ended=%d spentCalls=%d",
				len(prov.rented), len(prov.insts), len(prov.ended), spentCalls)
		}
		st3 := readExaminerState(home)
		if st3 == nil || st3.InstanceID != "ex-1" || st3.APIKey != st1.APIKey {
			t.Fatalf("expected original ex-1 re-adopted with original credentials, got %+v", st3)
		}
	})

	t.Run("idle_and_timeout_cleanup_require_confirmed_termination_for_omitted_contract", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			endErr: map[string]error{"ex-1": errors.New("Vast 503")},
		}
		spentCalls := 0
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error {
			spentCalls++
			return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec)
		}
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00041", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err != nil {
			t.Fatalf("rent: %v", err)
		}
		// Hide ex-1 from listing; idle cleanup calls EndExaminer("ex-1") -> 503 -> must NOT clear or bill!
		clk.Advance(10 * time.Minute)
		prov.mu.Lock()
		delete(prov.insts, "ex-1")
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}); err == nil {
			t.Fatalf("expected idle cleanup error when EndExaminer fails on omitted ex-1")
		}
		if st := readExaminerState(home); st == nil || st.InstanceID != "ex-1" || spentCalls != 0 {
			t.Fatalf("unconfirmed idle cleanup must retain ex-1 without terminal spend: st=%+v spentCalls=%d", st, spentCalls)
		}
		// Past timeout, EnforceTimeout also calls EndExaminer("ex-1") -> still 503 -> must NOT clear or bill!
		clk.Advance(40 * time.Minute)
		if err := ex.EnforceTimeout(context.Background()); err == nil {
			t.Fatalf("expected EnforceTimeout error when EndExaminer fails on omitted timed-out ex-1")
		}
		if st := readExaminerState(home); st == nil || st.InstanceID != "ex-1" || spentCalls != 0 {
			t.Fatalf("unconfirmed timeout cleanup must retain ex-1 without terminal spend: st=%+v spentCalls=%d", st, spentCalls)
		}
		// Once EndExaminer succeeds (200/404 -> nil), EnforceTimeout confirms termination, bills conservatively through now (50m = $0.5167), and clears!
		prov.mu.Lock()
		delete(prov.endErr, "ex-1")
		prov.mu.Unlock()
		if err := ex.EnforceTimeout(context.Background()); err != nil {
			t.Fatalf("EnforceTimeout confirmed end: %v", err)
		}
		if readExaminerState(home) != nil || spentCalls != 1 {
			t.Fatalf("expected cleared state and 1 terminal spend after confirmed end: st=%+v spentCalls=%d", readExaminerState(home), spentCalls)
		}
		f := &Fleet{o: &Options{Home: home}, now: clk.Now}
		spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
		if err != nil || spentToday < 0.515 || spentToday > 0.518 {
			t.Fatalf("expected conservative 50m spend $0.5167 through confirmation time, got $%.4f err=%v", spentToday, err)
		}
	})

	t.Run("condemned_unresolved_saved_examiner_confirms_and_replaces_without_45m_stall", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
			endErr: map[string]error{"ex-1": errors.New("Vast 503")},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00042", Entries: 1, ExamAt: 0}}}
		budget := ExaminerBudget{MaxWorkers: 1, MaxHourly: 0.70}

		// Rent ex-1, then crash it to State="stopped" at T0+2m with transient DELETE 503 -> Unresolved=[ex-1].
		if err := ex.Reconcile(context.Background(), openWork, budget); err != nil {
			t.Fatalf("rent ex-1: %v", err)
		}
		clk.Advance(2 * time.Minute)
		prov.mu.Lock()
		inst := prov.insts["ex-1"]
		inst.State = "stopped"
		prov.insts["ex-1"] = inst
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), openWork, budget); err == nil {
			t.Fatalf("expected DELETE failure on stopped ex-1")
		}

		// At T0+3m (well within 45m TTL), ex-1 vanishes from ListExaminers while DELETE still returns 503 ->
		// must keep ex-1 in Unresolved (deduplicated live=1) and NOT rent replacement.
		clk.Advance(time.Minute)
		prov.mu.Lock()
		delete(prov.insts, "ex-1")
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), openWork, budget); err == nil {
			t.Fatalf("expected error while DELETE still fails on missing condemned ex-1")
		}
		stMid := readExaminerState(home)
		if stMid == nil || stMid.InstanceID != "ex-1" || len(stMid.Unresolved) != 1 || stMid.Unresolved[0].ID != "ex-1" {
			t.Fatalf("missing condemned ex-1 must stay in BOTH InstanceID and Unresolved, got %+v", stMid)
		}
		if live, hourly, _, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 || hourly < 0.619 || hourly > 0.621 {
			t.Fatalf("expected deduplicated live=1/$0.62, got live=%d hourly=%.2f err=%v", live, hourly, err)
		}

		// DELETE now succeeds (404 -> nil): Case 2 immediately confirms termination and rents replacement ex-2
		// without waiting out the remaining 42 minutes of TTL!
		prov.mu.Lock()
		delete(prov.endErr, "ex-1")
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), openWork, budget); err != nil {
			t.Fatalf("reconcile after condemned ex-1 confirmed terminated: %v", err)
		}
		stNew := readExaminerState(home)
		if stNew == nil || stNew.InstanceID != "ex-2" || len(stNew.Unresolved) != 0 {
			t.Fatalf("expected immediate replacement ex-2 with empty Unresolved, got %+v", stNew)
		}
		if len(prov.rented) != 2 || len(prov.insts) != 1 {
			t.Fatalf("expected clean replacement (2 total rents, 1 live), got rented=%d insts=%d", len(prov.rented), len(prov.insts))
		}
	})
}

// Review 17 P1 #3: two controllers sharing a fleet home under the fleet lock MUST reload durable
// examiner.json on every reconcile so controller B adopts controller A's active rental instead of
// destroying it as a stray, and a stale background ProbeIfBooting MUST NOT clobber examiner.json
// or revive a proxy after another controller has ended or replaced the instance.
func TestReview17SecondControllerAdoptsExaminerAndStaleProbeNeverClobbers(t *testing.T) {
	t.Run("second_controller_adopts_without_destroying_active_rental", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
		}
		cfgA := ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}
		cfgB := ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}
		exA := newExaminer(cfgA, home, prov, clk.Now, nil, false)
		exB := newExaminer(cfgB, home, prov, clk.Now, nil, false)
		f := &Fleet{o: &Options{Home: home}, now: clk.Now}

		// Both controllers reconcile while idle (loading empty examiner.json).
		for name, ex := range map[string]*Examiner{"A": exA, "B": exB} {
			unlock, err := f.lock(time.Minute)
			if err != nil {
				t.Fatalf("lock idle %s: %v", name, err)
			}
			err = ex.Reconcile(context.Background(), &Work{}, testExaminerBudget())
			unlock()
			if err != nil {
				t.Fatalf("idle reconcile %s: %v", name, err)
			}
		}

		// Round opens -> A rents ex-1 under lock.
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00050", Entries: 1, ExamAt: 0}}}
		unlock, err := f.lock(time.Minute)
		if err != nil {
			t.Fatalf("lock A rent: %v", err)
		}
		err = exA.Reconcile(context.Background(), openWork, testExaminerBudget())
		unlock()
		if err != nil {
			t.Fatalf("A rent reconcile: %v", err)
		}
		if len(prov.rented) != 1 || prov.insts["ex-1"].ID != "ex-1" {
			t.Fatalf("expected A to rent ex-1, rented=%d insts=%+v", len(prov.rented), prov.insts)
		}

		// B's next tick under lock MUST reload examiner.json and adopt ex-1 (0 ends, 0 extra rents).
		unlock, err = f.lock(time.Minute)
		if err != nil {
			t.Fatalf("lock B reconcile: %v", err)
		}
		err = exB.Reconcile(context.Background(), openWork, testExaminerBudget())
		unlock()
		if err != nil {
			t.Fatalf("B reconcile: %v", err)
		}
		if len(prov.ended) != 0 {
			t.Fatalf("B MUST NOT destroy A's healthy ex-1 as a stray! ended=%v", prov.ended)
		}
		if len(prov.rented) != 1 || len(prov.insts) != 1 {
			t.Fatalf("B MUST NOT rent a second examiner! rented=%d insts=%+v", len(prov.rented), prov.insts)
		}
		if live, _, _, err := exB.ActiveSnapshot(clk.Now()); err != nil || live != 1 {
			t.Fatalf("B ActiveSnapshot must see adopted ex-1: live=%d err=%v", live, err)
		}
	})

	t.Run("stale_background_probe_does_not_clobber_replacement_state", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
		}
		exA := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		exB := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		addrB, closeB, err := exB.Start(ctx)
		if err != nil {
			t.Fatalf("start B proxy: %v", err)
		}
		defer closeB()

		open1 := &Work{Rounds: []WorkRound{{ID: "s3-o00051", Entries: 1, ExamAt: 0}}}
		if err := exA.Reconcile(ctx, open1, testExaminerBudget()); err != nil {
			t.Fatalf("A rent ex-1: %v", err)
		}
		if err := exB.Reconcile(ctx, open1, testExaminerBudget()); err != nil {
			t.Fatalf("B adopt ex-1: %v", err)
		}
		launch1 := prov.rented[0]

		inProbe := make(chan struct{})
		releaseProbe := make(chan struct{})
		vllm1 := startTLSServerWithCert(t, launch1.CertPEM, launch1.KeyPEM, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				close(inProbe)
				<-releaseProbe
				_ = json.NewEncoder(w).Encode(map[string]any{
					"data": []map[string]any{{"id": defaultExaminerModel + "@" + defaultExaminerRevision}},
				})
				return
			}
			w.WriteHeader(http.StatusNotFound)
		}))
		defer vllm1.Close()
		vu, _ := url.Parse(vllm1.URL)
		prov.mu.Lock()
		inst1 := prov.insts["ex-1"]
		inst1.State, inst1.Status, inst1.PublicIP, inst1.HostPort = "running", "running", vu.Hostname(), vu.Port()
		prov.insts["ex-1"] = inst1
		prov.mu.Unlock()

		// Start B's ProbeIfBooting; pause it inside /v1/models while A tears down ex-1 and rents ex-2.
		probeDone := make(chan struct{})
		go func() {
			defer close(probeDone)
			exB.ProbeIfBooting(ctx)
		}()
		<-inProbe

		if err := exA.Reconcile(ctx, &Work{}, testExaminerBudget()); err != nil {
			t.Fatalf("A teardown ex-1: %v", err)
		}
		open2 := &Work{Rounds: []WorkRound{{ID: "s3-o00052", Entries: 1, ExamAt: 0}}}
		if err := exA.Reconcile(ctx, open2, testExaminerBudget()); err != nil {
			t.Fatalf("A rent ex-2: %v", err)
		}
		close(releaseProbe)
		<-probeDone

		st := readExaminerState(home)
		if st == nil || st.InstanceID != "ex-2" {
			t.Fatalf("stale B ProbeIfBooting MUST NOT clobber A's ex-2 examiner.json: got %+v", st)
		}
		resp, err := http.Get("http://" + addrB.String() + "/v1/models")
		if err != nil {
			t.Fatalf("GET B proxy: %v", err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("stale B ProbeIfBooting MUST NOT activate proxy for destroyed ex-1: got HTTP %d, want 503", resp.StatusCode)
		}
	})

	t.Run("transient_pre_rental_write_error_and_dirty_recovery_never_clobber_peer", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
		}
		exA := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		exB := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00053", Entries: 1, ExamAt: 0}}}

		// Ensure owner file exists while writable, then make home temporarily unwritable for A's pre-rental write.
		_ = exA.ownerID()
		if err := os.Chmod(home, 0o500); err != nil {
			t.Fatalf("chmod home 0500: %v", err)
		}
		if err := exA.Reconcile(context.Background(), openWork, testExaminerBudget()); err == nil {
			_ = os.Chmod(home, 0o700)
			t.Fatalf("expected pre-rental examiner.json write error on read-only home")
		}
		if err := os.Chmod(home, 0o700); err != nil {
			t.Fatalf("chmod home 0700: %v", err)
		}

		// Disk recovers -> Controller B rents ex-1 and persists it to examiner.json.
		if err := exB.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("B rent ex-1: %v", err)
		}
		if live, _, _, err := exA.ActiveSnapshot(clk.Now()); err != nil || live != 1 {
			t.Fatalf("A ActiveSnapshot MUST see B's ex-1 (not stale empty dirty state): live=%d err=%v", live, err)
		}
		// Controller A reconciles -> MUST adopt B's ex-1, NEVER delete examiner.json or kill ex-1!
		if err := exA.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("A reconcile after disk recovery: %v", err)
		}
		if len(prov.ended) != 0 || len(prov.rented) != 1 || readExaminerState(home) == nil || readExaminerState(home).InstanceID != "ex-1" {
			t.Fatalf("A clobbered B's ex-1 after pre-rental error! ended=%v rented=%d st=%+v", prov.ended, len(prov.rented), readExaminerState(home))
		}

		// Genuine dirty empty state on A after a failed clearState() on ex-1:
		//  (a) Single-controller: while disk STILL holds A's own stale ex-1, ActiveSnapshot MUST NOT
		//      resurrect destroyed ex-1 (live=0), and once writable Reconcile flushes the delete!
		//  (b) Multi-controller: if peer B moved examiner.json to a NEW ex-2 while A was dirty,
		//      A's reloadState MUST adopt B's ex-2 instead of deleting it!
		prov.mu.Lock()
		inst1 := prov.insts["ex-1"]
		inst1.State = "stopped"
		prov.insts["ex-1"] = inst1
		prov.mu.Unlock()
		if err := os.Chmod(home, 0o500); err != nil {
			t.Fatalf("chmod home 0500 before stopped teardown: %v", err)
		}
		// A ends stopped ex-1, clearState() fails os.Remove(examiner.json) -> A.dirty=true, disk still has ex-1!
		_ = exA.Reconcile(context.Background(), &Work{}, testExaminerBudget())
		if live, _, _, err := exA.ActiveSnapshot(clk.Now()); err != nil || live != 0 {
			_ = os.Chmod(home, 0o700)
			t.Fatalf("failed clearState MUST NOT resurrect destroyed ex-1 into ActiveSnapshot: live=%d err=%v", live, err)
		}
		if err := os.Chmod(home, 0o700); err != nil {
			t.Fatalf("chmod home 0700: %v", err)
		}
		// Peer B reconciles openWork -> sees stale ex-1 gone (Wait: B removes stale ex-1 via idle or rents ex-2).
		if err := exB.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
			t.Fatalf("B idle cleanup of stale ex-1: %v", err)
		}
		if err := exB.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("B rent ex-2: %v", err)
		}
		// Now disk moved from lastDisk={ex-1} to {ex-2}: A MUST adopt B's ex-2, NEVER delete examiner.json or kill ex-2!
		if err := exA.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("A dirty recovery after peer rented ex-2: %v", err)
		}
		if len(prov.rented) != 2 || readExaminerState(home) == nil || readExaminerState(home).InstanceID != "ex-2" {
			t.Fatalf("A dirty recovery clobbered peer B's ex-2! rented=%d ended=%v st=%+v", len(prov.rented), prov.ended, readExaminerState(home))
		}
		if prov.insts["ex-2"].ID != "ex-2" {
			t.Fatalf("peer B's ex-2 MUST remain alive on provider: insts=%+v", prov.insts)
		}

		// Single-controller flush after failed clearState: destroy ex-2 on read-only home, then
		// restore write permission and verify A flushes the removal of examiner.json (never stalls).
		prov.mu.Lock()
		inst2 := prov.insts["ex-2"]
		inst2.State = "stopped"
		prov.insts["ex-2"] = inst2
		prov.mu.Unlock()
		if err := os.Chmod(home, 0o500); err != nil {
			t.Fatalf("chmod home 0500 before ex-2 teardown: %v", err)
		}
		_ = exA.Reconcile(context.Background(), &Work{}, testExaminerBudget())
		if err := os.Chmod(home, 0o700); err != nil {
			t.Fatalf("chmod home 0700: %v", err)
		}
		if err := exA.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
			t.Fatalf("A single-controller dirty flush reconcile: %v", err)
		}
		if st := readExaminerState(home); st != nil {
			t.Fatalf("expected stale examiner.json removed on single-controller dirty flush, got %+v", st)
		}
	})
}

// Review 17 P2 #5: Vast ExaminerOffers MUST pass allocated_storage=80 and check the full 80 GB
// hourly rate (including storage) against maxPrice for both admission and accounting.
func TestReview17ExaminerOffersIncludesAllocatedStorageAndFullRate(t *testing.T) {
	var seenReq map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/v0/bundles/" && r.Method == "POST" {
			_ = json.NewDecoder(r.Body).Decode(&seenReq)
			// Offer 1: $0.48/h GPU + $0.72/GB-mo storage -> 8 GB default dph_total=$0.488,
			// but full 80 GB contract rate is $0.48 + 80*0.72/720 = $0.560/h (> $0.50 cap!).
			// Offer 2: $0.40/h GPU + $0.72/GB-mo storage -> full 80 GB rate is $0.480/h (<= $0.50 cap).
			_ = json.NewEncoder(w).Encode(map[string]any{
				"offers": []map[string]any{
					{"id": 101, "gpu_name": "RTX 5090", "num_gpus": 1, "dph_base": 0.48, "dph_total": 0.488, "storage_cost": 0.72, "cuda_max_good": 13.2, "inet_down": 2000},
					{"id": 102, "gpu_name": "RTX 5090", "num_gpus": 1, "dph_base": 0.40, "dph_total": 0.408, "storage_cost": 0.72, "cuda_max_good": 13.2, "inet_down": 2000},
				},
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	vm := newVast(srv.URL, "test-vast-key")
	offers, err := vm.ExaminerOffers(context.Background(), 0.50)
	if err != nil {
		t.Fatalf("ExaminerOffers: %v", err)
	}
	gotAlloc, _ := seenReq["allocated_storage"].(float64)
	if int(gotAlloc) != examinerDiskGB {
		t.Fatalf("Vast search query missing allocated_storage=%d: got %#v", examinerDiskGB, seenReq["allocated_storage"])
	}
	if len(offers) != 1 || offers[0].ID != "102" {
		t.Fatalf("expected offer 101 ($0.560/h at 80GB) rejected and only offer 102 accepted, got %+v", offers)
	}
	if offers[0].Price < 0.479 || offers[0].Price > 0.481 {
		t.Fatalf("expected full 80 GB rate $0.480/h on offer 102, got $%.4f/h", offers[0].Price)
	}
}

// Review 17 P2 #6: ending an untracked owner-labelled orphan during Reconcile records its spend to
// today's total; daily budget admission MUST recompute spend immediately before renting so an
// orphan that exhausts --daily-budget blocks renting a new examiner in the same tick.
func TestReview17RecoveringOrphanExhaustsDailyBudgetBeforeRent(t *testing.T) {
	t.Run("via_reconcileExaminerOnce_fleet_budget", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		st := newFakeStet(t)
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00060", Entries: 1, ExamAt: 0}}}
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.40}},
			insts: map[string]ExaminerInstance{
				"ex-stray": {
					ID: "ex-stray", Label: examinerLabelPrefix + "-" + owner + "-s3-o00059-abcd1234",
					State: "running", Price: 1.20, Created: clk.Now().Add(-30 * time.Minute),
				},
			},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
		opKey, err := newKey("op")
		if err != nil {
			t.Fatalf("newKey: %v", err)
		}
		f := &Fleet{
			o:        &Options{Home: home, Policy: Policy{MaxWorkers: 2, MaxHourly: 2.00, DailyBudget: 0.50}},
			st:       newStet(st.srv.URL),
			op:       opKey,
			out:      io.Discard,
			now:      clk.Now,
			examiner: ex,
		}
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce: %v", err)
		}
		if len(exProv.ended) != 1 || exProv.ended[0] != "ex-stray" {
			t.Fatalf("expected stray orphan ended, ended=%v", exProv.ended)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("MUST NOT rent new examiner after orphan spend ($0.60) exhausted $0.50 daily budget! rented=%d", len(exProv.rented))
		}
		spentToday, err := f.spent(&ledger{Pods: map[string]*podRecord{}}, startOfDay(clk.Now()))
		if err != nil || spentToday < 0.599 || spentToday > 0.601 {
			t.Fatalf("expected $0.60 logged to spent.jsonl, got $%.4f err=%v", spentToday, err)
		}
	})

	t.Run("direct_Reconcile_without_CurrentSpentToday_callback", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC))
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.40}},
			insts: map[string]ExaminerInstance{
				"ex-stray": {
					ID: "ex-stray", Label: examinerLabelPrefix + "-" + owner + "-s3-o00059-abcd1234",
					State: "running", Price: 1.20, Created: clk.Now().Add(-30 * time.Minute),
				},
			},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00060", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.00, SpentToday: 0.0, DailyBudget: 0.50}); err != nil {
			t.Fatalf("Reconcile: %v", err)
		}
		if len(exProv.ended) != 1 || exProv.ended[0] != "ex-stray" {
			t.Fatalf("expected stray ended, ended=%v", exProv.ended)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("direct Reconcile MUST also block rental after orphan exhausted $0.50 daily budget: rented=%d", len(exProv.rented))
		}
	})
}

// Review 17 P2 #7:
//
//	(a) A listing outage with a working delete endpoint MUST still attempt EndExaminer on known due
//	    instance IDs in both EnforceTimeout (past TTL) and Reconcile (no demand).
//	(b) When the provider confirms a contract is still live past TTL while refusing deletion,
//	    accrual MUST keep counting through the latest observation time ($2.00 at T0+2h, not $0.75).
func TestReview17ListingOutageTeardownAndLiveAccrualPastTTL(t *testing.T) {
	t.Run("listing_outage_still_ends_timed_out_and_idle_known_ids", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 1.00}},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00070", Entries: 1, ExamAt: 0}}}

		// 1. Timeout path under listing outage: rent ex-1, fail ListExaminers only, advance past 45m.
		if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("rent ex-1: %v", err)
		}
		prov.mu.Lock()
		prov.listErr = errors.New("Vast GET /instances 503")
		prov.mu.Unlock()

		// While within TTL and round still open, listing outage must NOT destroy healthy ex-1.
		clk.Advance(5 * time.Minute)
		if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err == nil {
			t.Fatalf("expected listing error")
		}
		if len(prov.ended) != 0 {
			t.Fatalf("must not destroy healthy in-TTL ex-1 during listing outage, ended=%v", prov.ended)
		}

		// Past 45m TTL, EnforceTimeout MUST call EndExaminer("ex-1") even though ListExaminers fails!
		clk.Advance(45 * time.Minute)
		if err := ex.EnforceTimeout(context.Background()); err == nil {
			t.Fatalf("expected listing error returned alongside direct teardown")
		}
		if len(prov.ended) != 1 || prov.ended[0] != "ex-1" {
			t.Fatalf("EnforceTimeout MUST end known timed-out ex-1 during listing outage! ended=%v", prov.ended)
		}
		if readExaminerState(home) != nil {
			t.Fatalf("examiner.json should be cleared once ex-1 ended, got %+v", readExaminerState(home))
		}

		// 2. Idle / no-demand path under listing outage: rent ex-2, fail listing, Reconcile idle.
		prov.mu.Lock()
		prov.listErr = nil
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("rent ex-2: %v", err)
		}
		clk.Advance(10 * time.Minute)
		prov.mu.Lock()
		prov.listErr = errors.New("Vast GET /instances 503")
		prov.mu.Unlock()
		if err := ex.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err == nil {
			t.Fatalf("expected listing error returned alongside direct idle teardown")
		}
		if len(prov.ended) != 2 || prov.ended[1] != "ex-2" {
			t.Fatalf("Reconcile idle MUST end known ex-2 during listing outage! ended=%v", prov.ended)
		}
		if readExaminerState(home) != nil {
			t.Fatalf("examiner.json should be cleared after idle teardown, got %+v", readExaminerState(home))
		}
	})

	t.Run("live_machine_refusing_delete_accrues_through_observation_time", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 1.00}},
			endErr: map[string]error{"ex-1": errors.New("Vast DELETE 500")},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00071", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("rent ex-1: %v", err)
		}
		// Two hours later, provider still lists $1/h ex-1 as running and refuses deletion.
		clk.Advance(2 * time.Hour)
		if err := ex.EnforceTimeout(context.Background()); err == nil {
			t.Fatalf("expected delete refusal error")
		}
		if live, hourly, acc, err := ex.ActiveSnapshot(clk.Now()); err != nil || live != 1 || hourly != 1.00 || acc < 1.999 || acc > 2.001 {
			t.Fatalf("ActiveSnapshot must accrue full $2.00 at T0+2h (not $0.75): live=%d hourly=%.2f acc=%.4f err=%v", live, hourly, acc, err)
		}
		if live, hourly, acc, err := activeExaminerFromDisk(home, clk.Now(), 45*time.Minute, 1.50); err != nil || live != 1 || hourly != 1.00 || acc < 1.999 || acc > 2.001 {
			t.Fatalf("activeExaminerFromDisk must accrue full $2.00 at T0+2h (not $0.75): live=%d hourly=%.2f acc=%.4f err=%v", live, hourly, acc, err)
		}
	})
}

// Review 18 P1 #1: when examiner.json is unreadable while a round still needs an exam, a newly
// started controller MUST NOT treat the active round's owned live examiner as a stray and destroy
// it; independently expired instances are still ended, and idle (no-demand) cleanup still runs.
func TestReview18UnreadableStateDefersStrayDeletionWhileDemandActive(t *testing.T) {
	clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
	home := t.TempDir()
	prov := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}
	exA := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
	openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00080", Entries: 1, ExamAt: 0}}}
	if err := exA.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
		t.Fatalf("A rent ex-1: %v", err)
	}
	owner := exA.ownerID()

	// Also add an independently expired owned instance (created 60m ago > 45m timeout).
	prov.mu.Lock()
	prov.insts["ex-old"] = ExaminerInstance{
		ID:      "ex-old",
		Label:   examinerLabelPrefix + "-" + owner + "-s3-o00079-deadbeef",
		State:   "running",
		Price:   0.62,
		Created: clk.Now().Add(-60 * time.Minute),
	}
	prov.mu.Unlock()

	// Make examiner.json unreadable (simulate permission/I/O error on restarted controller B).
	statePath := filepath.Join(home, "examiner.json")
	if err := os.Chmod(statePath, 0o000); err != nil {
		t.Fatalf("chmod examiner.json 0000: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(statePath, 0o600) })
	// Verify test user isn't running as root where chmod 0000 is still readable.
	if _, rerr := os.ReadFile(statePath); rerr == nil {
		// Fall back to corrupt JSON so readExaminerStateStrict deterministically returns loadErr.
		_ = os.Chmod(statePath, 0o600)
		if err := os.WriteFile(statePath, []byte("{corrupt"), 0o600); err != nil {
			t.Fatalf("write corrupt examiner.json: %v", err)
		}
	}

	exB := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
	err := exB.Reconcile(context.Background(), openWork, testExaminerBudget())
	if err == nil {
		t.Fatalf("expected non-nil load error from B.Reconcile when examiner.json is unreadable")
	}
	// Active in-TTL ex-1 MUST remain alive; expired ex-old MUST be destroyed; no replacement rented.
	if _, ok := prov.insts["ex-1"]; !ok {
		t.Fatalf("B destroyed active in-TTL ex-1 while examiner.json was unreadable! ended=%v", prov.ended)
	}
	if _, ok := prov.insts["ex-old"]; ok {
		t.Fatalf("B failed to destroy independently expired ex-old while examiner.json was unreadable")
	}
	if len(prov.ended) != 1 || prov.ended[0] != "ex-old" {
		t.Fatalf("expected only expired ex-old ended, got ended=%v", prov.ended)
	}
	if len(prov.rented) != 1 {
		t.Fatalf("B must not rent while examiner.json is unreadable: rented=%d", len(prov.rented))
	}

	// When no round needs an exam (idle / Case 1), B still destroys ex-1 even if examiner.json is unreadable.
	if err := exB.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err == nil {
		t.Fatalf("expected loadErr returned alongside idle cleanup")
	}
	if _, ok := prov.insts["ex-1"]; ok {
		t.Fatalf("idle Case 1 cleanup must still destroy ex-1 when no round needs an exam")
	}
}

// Review 18 Gate 4 regressions (P1-1, P2-1, P2-2):
//
//	(a) P1-1 Trace A & B: while examiner.json is unreadable (0000 / corrupt), updateUnresolved and
//	    queuePendingSpend MUST NOT overwrite or remove examiner.json on disk; when readability
//	    returns, both controllers recover the intact active ex-1 AND preserve pending obligations.
//	(b) P2-1: under loadErr != nil (e.g. dirty flush failure), a missing Unresolved orphan MUST
//	    still be confirmed via confirmMissingUnresolved / EndExaminer instead of silently dropped.
//	(c) P2-2: under loadErr != nil, ending own timed-out saved.InstanceID MUST take the proxy
//	    offline (HTTP 503), clear in-memory active state (ActiveSnapshot live=0), and bill using
//	    saved.Price / saved.RoundID.
func TestReview18Gate4UnreadableStatePreservesDiskAndHandlesUnresolvedAndOwnTimeout(t *testing.T) {
	t.Run("unreadable_disk_never_clobbered_by_updateUnresolved_or_queuePendingSpend", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
		}
		// Peer A runs an idle tick first so exA.loaded == true (Trace A).
		exA := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		if err := exA.Reconcile(context.Background(), &Work{}, testExaminerBudget()); err != nil {
			t.Fatalf("exA idle tick: %v", err)
		}
		// Peer B rents ex-1 and persists it to examiner.json.
		exB := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00082", Entries: 1, ExamAt: 0}}}
		if err := exB.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("exB rent ex-1: %v", err)
		}
		owner := exB.ownerID()
		statePath := filepath.Join(home, "examiner.json")
		origBytes, err := os.ReadFile(statePath)
		if err != nil {
			t.Fatalf("read original examiner.json: %v", err)
		}

		// Add two expired owned instances: ex-fail (delete fails -> updateUnresolved) and
		// ex-spent (delete succeeds but onSpent fails -> queuePendingSpend).
		prov.mu.Lock()
		prov.insts["ex-fail"] = ExaminerInstance{
			ID: "ex-fail", Label: examinerLabelPrefix + "-" + owner + "-s3-o00078-11111111",
			State: "running", Price: 0.62, Created: clk.Now().Add(-60 * time.Minute),
		}
		prov.insts["ex-spent"] = ExaminerInstance{
			ID: "ex-spent", Label: examinerLabelPrefix + "-" + owner + "-s3-o00077-22222222",
			State: "running", Price: 0.62, Created: clk.Now().Add(-60 * time.Minute),
		}
		prov.endErr = map[string]error{"ex-fail": errors.New("Vast DELETE 503")}
		prov.mu.Unlock()

		// Make examiner.json unreadable while home/ stays writable (0700).
		if err := os.Chmod(statePath, 0o000); err != nil {
			t.Fatalf("chmod examiner.json 0000: %v", err)
		}
		t.Cleanup(func() { _ = os.Chmod(statePath, 0o600) })
		usedCorrupt := false
		if _, rerr := os.ReadFile(statePath); rerr == nil {
			usedCorrupt = true
			_ = os.Chmod(statePath, 0o600)
			if err := os.WriteFile(statePath, []byte("{corrupt"), 0o600); err != nil {
				t.Fatalf("write corrupt examiner.json: %v", err)
			}
		}

		// Trace A: long-running exA (e.loaded == true) hits updateUnresolved on ex-fail -> MUST NOT overwrite examiner.json!
		if err := exA.Reconcile(context.Background(), openWork, testExaminerBudget()); err == nil {
			t.Fatalf("expected error from exA.Reconcile")
		}
		// Trace B: brand-new exC (e.loaded == false) with failing onSpent hits queuePendingSpend on ex-spent -> MUST NOT overwrite examiner.json!
		exC := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		exC.onSpent = func(podRecord) error { return errors.New("spent.jsonl disk full") }
		if err := exC.Reconcile(context.Background(), openWork, testExaminerBudget()); err == nil {
			t.Fatalf("expected error from exC.Reconcile")
		}

		// Restore readability of examiner.json and confirm original ex-1 file was NEVER overwritten or removed!
		if usedCorrupt {
			if err := os.WriteFile(statePath, origBytes, 0o600); err != nil {
				t.Fatalf("restore orig examiner.json: %v", err)
			}
		} else {
			if err := os.Chmod(statePath, 0o600); err != nil {
				t.Fatalf("chmod examiner.json 0600: %v", err)
			}
		}
		gotBytes, err := os.ReadFile(statePath)
		if err != nil {
			t.Fatalf("examiner.json was deleted while unreadable: %v", err)
		}
		if string(gotBytes) != string(origBytes) {
			t.Fatalf("examiner.json was OVERWRITTEN while unreadable!\ngot:  %s\nwant: %s", string(gotBytes), string(origBytes))
		}

		// Now exA reconciles with examiner.json readable again -> MUST adopt ex-1 intact AND keep ex-fail tracked!
		prov.mu.Lock()
		delete(prov.endErr, "ex-fail")
		prov.mu.Unlock()
		if err := exA.Reconcile(context.Background(), openWork, testExaminerBudget()); err != nil {
			t.Fatalf("exA recovery reconcile: %v", err)
		}
		if _, ok := prov.insts["ex-1"]; !ok {
			t.Fatalf("exA destroyed ex-1 after readability recovered! ended=%v", prov.ended)
		}
		st := readExaminerState(home)
		if st == nil || st.InstanceID != "ex-1" {
			t.Fatalf("ex-1 not preserved in examiner.json after recovery: %+v", st)
		}
	})

	t.Run("missing_unresolved_and_own_timed_out_instance_under_loadErr", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		var spendRecs []podRecord
		ex.onSpent = func(rec podRecord) error {
			spendRecs = append(spendRecs, rec)
			return nil
		}
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		addr, stop, err := ex.Start(ctx)
		if err != nil {
			t.Fatalf("Start: %v", err)
		}
		defer stop()

		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00083", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err != nil {
			t.Fatalf("rent ex-1: %v", err)
		}
		launch := prov.rented[0]
		vllm := startTLSServerWithCert(t, launch.CertPEM, launch.KeyPEM, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{"id": defaultExaminerModel + "@" + defaultExaminerRevision}},
			})
		}))
		defer vllm.Close()
		vu, _ := url.Parse(vllm.URL)
		prov.mu.Lock()
		inst1 := prov.insts["ex-1"]
		inst1.State, inst1.Status, inst1.PublicIP, inst1.HostPort = "running", "running", vu.Hostname(), vu.Port()
		prov.insts["ex-1"] = inst1
		prov.mu.Unlock()
		if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err != nil {
			t.Fatalf("activate proxy: %v", err)
		}
		// Seed a dirty Unresolved orphan ex-orphan that is omitted from ListExaminers and whose
		// EndExaminer fails, while home/ is read-only so reloadState(true) returns loadErr != nil.
		ex.mu.Lock()
		ex.dirty = true
		ex.state.Unresolved = []ExaminerInstance{{
			ID: "ex-orphan", State: "running", Price: 0.50,
			Created: clk.Now().Add(-10 * time.Minute), ObservedLiveAt: clk.Now(),
		}}
		ex.mu.Unlock()
		prov.mu.Lock()
		prov.endErr = map[string]error{"ex-orphan": errors.New("Vast DELETE 503")}
		prov.mu.Unlock()
		if err := os.Chmod(home, 0o500); err != nil {
			t.Fatalf("chmod home 0500: %v", err)
		}
		t.Cleanup(func() { _ = os.Chmod(home, 0o700) })

		// Advance past 45m TTL so own ex-1 expires while ex-orphan is missing and failing delete.
		clk.Advance(50 * time.Minute)
		if err := ex.Reconcile(ctx, openWork, testExaminerBudget()); err == nil {
			t.Fatalf("expected error from Reconcile under read-only home + unresolved orphan")
		}
		// P2-2: ex-1 must be ended, proxy must be offline (503), and ActiveSnapshot must NOT count ex-1!
		if _, ok := prov.insts["ex-1"]; ok {
			t.Fatalf("expired ex-1 was not ended under loadErr")
		}
		resp, err := http.Get("http://" + addr.String() + "/v1/models")
		if err != nil {
			t.Fatalf("GET proxy: %v", err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("proxy stayed online after own timed-out ex-1 ended under loadErr: HTTP %d, want 503", resp.StatusCode)
		}
		// P2-1: missing ex-orphan whose EndExaminer failed MUST remain in Unresolved (live=1 for ex-orphan only, hourly=0.50, NOT ex-1's 0.62!).
		live, hourly, _, err := ex.ActiveSnapshot(clk.Now())
		if err != nil || live != 1 || hourly < 0.499 || hourly > 0.501 {
			t.Fatalf("expected only ex-orphan ($0.50/h) remaining active after ex-1 ended: live=%d hourly=%.3f err=%v", live, hourly, err)
		}
		foundEx1Spend := false
		for _, r := range spendRecs {
			if r.ID == "ex-1" && r.Cost >= 0.619 && r.Cost <= 0.621 {
				foundEx1Spend = true
			}
		}
		if !foundEx1Spend {
			t.Fatalf("expected ex-1 spend billed at saved.Price ($0.62/h), got %+v", spendRecs)
		}
	})
}

// Review 19 P2 #3: standalone `stet-cloud examiner` (`reconcileExaminerOnce`) MUST reconcile owned
// worker rentals with the markets before admitting a new examiner so a running worker missing from
// `fleet.json` (e.g. after a failed ledger write) is counted against `--max` and `--max-hourly`,
// while teardown remains available when market accounting is unavailable.
func TestReview19StandaloneExaminerReconcilesUntrackedLiveWorker(t *testing.T) {
	clk := newTestClock(time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC))
	home := t.TempDir()
	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 1)
	f.o.Home = home
	f.now = clk.Now
	f.o.Policy.MaxWorkers = 1
	f.o.Policy.MaxHourly = 0.70
	f.o.Policy.DailyBudget = 10.0

	// Put a running $0.43/h worker under registered fleet handle `stet-rp-01` on RunPod while
	// local fleet.json is completely empty (simulating successful create + failed ledger write).
	rp.pods["pod-untracked"] = &Pod{
		ID: "pod-untracked", Name: "stet-rp-01",
		Status: "RUNNING", Cost: 0.43, CreatedAt: clk.Now().Add(-5 * time.Minute),
	}
	st.work = Work{Rounds: []WorkRound{{ID: "s3-o00090", Entries: 1, ExamAt: 0}}}
	exProv := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
	f.examiner = ex

	if err := reconcileExaminerOnce(context.Background(), f); err != nil {
		t.Fatalf("reconcileExaminerOnce: %v", err)
	}
	if len(exProv.rented) != 0 {
		t.Fatalf("standalone examiner exceeded --max 1 / $0.70/h alongside untracked $0.43/h worker! rented=%d", len(exProv.rented))
	}
	// Verify reconciliation also adopted the live worker into fleet.json.
	l, err := f.readLedger()
	if err != nil || l.Pods[ledgerKey("runpod", "pod-untracked")] == nil {
		t.Fatalf("expected untracked worker adopted into fleet.json: pods=%+v err=%v", l.Pods, err)
	}

	// Now verify teardown still runs when market listing fails (accounting unavailable):
	// remove the worker, rent an examiner, then fail RunPod Rentals() and publish ExamAt > 0.
	delete(rp.pods, "pod-untracked")
	if err := reconcileExaminerOnce(context.Background(), f); err != nil {
		t.Fatalf("reconcileExaminerOnce rent examiner: %v", err)
	}
	if len(exProv.rented) != 1 {
		t.Fatalf("expected examiner rented once worker ended, got rented=%d", len(exProv.rented))
	}
	f.markets = []Market{&probeSwapMarket{
		Market: f.market("runpod"),
		onRentals: func() ([]Rental, error) {
			return nil, errors.New("RunPod API 503")
		},
	}}
	st.work = Work{Rounds: []WorkRound{{ID: "s3-o00090", Entries: 1, ExamAt: clk.Now().Unix()}}}
	if err := reconcileExaminerOnce(context.Background(), f); err != nil {
		t.Fatalf("teardown under market accounting error: %v", err)
	}
	if len(exProv.ended) != 1 || len(exProv.insts) != 0 {
		t.Fatalf("expected live examiner torn down on ExamAt > 0 even when market Rentals() fails: ended=%v insts=%d", exProv.ended, len(exProv.insts))
	}

	// Gate 4 P2-1: a production standalone examiner daemon (f.fixed == false) whose initial
	// f.keys already has 1 key MUST reload newly added worker keys from <home>/workers/*.json
	// on subsequent ticks so a worker running under a newly added key is still counted!
	homeDyn := t.TempDir()
	rpDyn, stDyn := newFakeRunPod(t), newFakeStet(t)
	k1, err := newKey("stet-rp-01")
	if err != nil {
		t.Fatalf("newKey k1: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(homeDyn, "workers"), 0o700); err != nil {
		t.Fatalf("mkdir workers: %v", err)
	}
	if err := k1.save(filepath.Join(homeDyn, "workers", "stet-rp-01.json")); err != nil {
		t.Fatalf("save k1: %v", err)
	}
	opDyn, _ := newKey("op")
	exProvDyn := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}},
	}
	exDyn := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, homeDyn, exProvDyn, clk.Now, nil, false)
	fDyn, _ := testFleet(t, rpDyn, stDyn, 1)
	fDyn.fixed = false
	fDyn.o.Home = homeDyn
	fDyn.o.Credentials = ""
	fDyn.now = clk.Now
	fDyn.o.Policy.MaxWorkers = 1
	fDyn.o.Policy.MaxHourly = 0.70
	fDyn.o.Policy.DailyBudget = 10.0
	fDyn.keys = []*Key{k1}
	fDyn.examiner = exDyn
	_ = opDyn
	// Add a brand-new key `stet-rp-02` to disk AFTER daemon startup, and put a live worker under it!
	k2, _ := newKey("stet-rp-02")
	if err := k2.save(filepath.Join(homeDyn, "workers", "stet-rp-02.json")); err != nil {
		t.Fatalf("save k2: %v", err)
	}
	rpDyn.pods["pod-new-key"] = &Pod{
		ID: "pod-new-key", Name: "stet-rp-02",
		Status: "RUNNING", Cost: 0.43, CreatedAt: clk.Now().Add(-3 * time.Minute),
	}
	stDyn.work = Work{Rounds: []WorkRound{{ID: "s3-o00091", Entries: 1, ExamAt: 0}}}
	if err := reconcileExaminerOnce(context.Background(), fDyn); err != nil {
		t.Fatalf("reconcileExaminerOnce with newly added worker key: %v", err)
	}
	if len(exProvDyn.rented) != 0 {
		t.Fatalf("standalone examiner missed worker under newly added key stet-rp-02! rented=%d", len(exProvDyn.rented))
	}
}

// Review 19 P2 #4: examinerOnstartScript MUST:
//   - read STET_EXAMINER_EXPIRE_AT and STET_EXAMINER_TTL_SECONDS from /etc/environment (never
//     falling back to shell default 2700 when delivered via /etc/environment),
//   - arm the self-destruct watchdog BEFORE fallible TLS materialization, and
//   - compute remaining sleep from the absolute STET_EXAMINER_EXPIRE_AT deadline (even after a
//     slow image pull).
func TestReview19OnstartWatchdogUsesEtcEnvironmentAbsoluteExpiryAndArmsBeforeTLS(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not available")
	}
	cert, key, err := generateExaminerCert(time.Now(), 5*time.Minute)
	if err != nil {
		t.Fatalf("generateExaminerCert: %v", err)
	}
	// Helper that rewrites /etc/environment and /tmp/stet-* into an isolated temp dir, captures
	// the computed delay from /tmp/stet-selfdestruct.py without sleeping or calling Vast.
	runSandboxed := func(t *testing.T, launch ExaminerLaunch, etcEnv string) (rc int, watchdogDelay string, watchdogArmed bool, failArmed bool) {
		t.Helper()
		dir := t.TempDir()
		envPath := filepath.Join(dir, "environment")
		if err := os.WriteFile(envPath, []byte(etcEnv), 0o600); err != nil {
			t.Fatalf("write env file: %v", err)
		}
		onstart := examinerOnstartScript(launch, launch.Model+"@"+launch.Revision)
		if len(onstart) > vastMaxOnstartChars {
			t.Fatalf("onstart bootstrap length %d exceeds Vast limit %d", len(onstart), vastMaxOnstartChars)
		}
		script := examinerOnstartPayload(launch, launch.Model+"@"+launch.Revision)
		// Rewrite paths into temp dir and stub time.sleep + vllm so the script runs fast & safely.
		script = strings.ReplaceAll(script, "/etc/environment", envPath)
		script = strings.ReplaceAll(script, "/tmp/stet-", filepath.Join(dir, "stet-"))
		script = strings.ReplaceAll(script,
			`if delay > 0: time.sleep(delay)`,
			`open(`+strconv.Quote(filepath.Join(dir, "delays.log"))+`, "a").write(f"{sys.argv[1:]!r}:{delay}\n"); sys.exit(0)`)
		script = strings.ReplaceAll(script, "nohup sh "+filepath.Join(dir, "stet-vllm.sh"), "true # skip vllm")
		// Run watchdog synchronously in test so delays.log is guaranteed flushed before return.
		script = strings.ReplaceAll(script, "nohup python3 "+filepath.Join(dir, "stet-selfdestruct.py")+" >", "python3 "+filepath.Join(dir, "stet-selfdestruct.py")+" >")
		script = strings.ReplaceAll(script, "nohup python3 "+filepath.Join(dir, "stet-selfdestruct.py")+" 15 >", "python3 "+filepath.Join(dir, "stet-selfdestruct.py")+" 15 >")
		script = strings.ReplaceAll(script, "2>&1 &", "2>&1")

		cmd := exec.Command("sh", "-c", script)
		cmd.Env = []string{"PATH=" + os.Getenv("PATH")} // deliberately empty STET_EXAMINER_* in process env!
		out, runErr := cmd.CombinedOutput()
		if runErr != nil {
			var ee *exec.ExitError
			if errors.As(runErr, &ee) {
				rc = ee.ExitCode()
			} else {
				t.Fatalf("exec sh: %v (%s)", runErr, string(out))
			}
		}
		raw, _ := os.ReadFile(filepath.Join(dir, "delays.log"))
		for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
			if strings.HasPrefix(ln, "[]:") {
				watchdogArmed = true
				watchdogDelay = strings.TrimPrefix(ln, "[]:")
			}
			if strings.HasPrefix(ln, "['15']:") {
				failArmed = true
			}
		}
		return rc, watchdogDelay, watchdogArmed, failArmed
	}

	certHex := hex.EncodeToString(cert)
	keyHex := hex.EncodeToString(key)

	// 1. /etc/environment delivers STET_EXAMINER_TTL_SECONDS=300 (5m) with no exported shell vars:
	//    watchdog MUST compute 300s, NOT 2700s!
	rc, delayStr, armed, _ := runSandboxed(t,
		ExaminerLaunch{Model: defaultExaminerModel, Revision: defaultExaminerRevision, TTLSeconds: 2700},
		fmt.Sprintf("STET_EXAMINER_TTL_SECONDS=300\nSTET_EXAMINER_CERT_HEX=%s\nSTET_EXAMINER_KEY_HEX=%s\nSTET_EXAMINER_API_KEY=k\n", certHex, keyHex),
	)
	if rc != 0 || !armed || delayStr != "300" {
		t.Fatalf("/etc/environment TTL=300: rc=%d armed=%v delay=%q, want rc=0 armed=true delay=\"300\"", rc, armed, delayStr)
	}

	// 2. /etc/environment delivers absolute STET_EXAMINER_EXPIRE_AT = now+120 (e.g. 5m TTL after 3m pull):
	//    watchdog MUST sleep <= 120s (not 300s or 2700s)!
	exp := time.Now().Unix() + 120
	rc, delayStr, armed, _ = runSandboxed(t,
		ExaminerLaunch{Model: defaultExaminerModel, Revision: defaultExaminerRevision, TTLSeconds: 300, ExpireAt: exp},
		fmt.Sprintf("STET_EXAMINER_EXPIRE_AT=%d\nSTET_EXAMINER_TTL_SECONDS=300\nSTET_EXAMINER_CERT_HEX=%s\nSTET_EXAMINER_KEY_HEX=%s\nSTET_EXAMINER_API_KEY=k\n", exp, certHex, keyHex),
	)
	dVal, perr := strconv.Atoi(delayStr)
	if rc != 0 || !armed || perr != nil || dVal < 110 || dVal > 120 {
		t.Fatalf("absolute STET_EXAMINER_EXPIRE_AT: rc=%d armed=%v delay=%q (err=%v), want 110..120", rc, armed, delayStr, perr)
	}

	// 3. Missing TLS material causes setup to fail (rc != 0), YET watchdog MUST ALREADY BE ARMED
	//    AND prompt 15s self-destruct triggered!
	rc, delayStr, armed, failArmed := runSandboxed(t,
		ExaminerLaunch{Model: defaultExaminerModel, Revision: defaultExaminerRevision, TTLSeconds: 300},
		"STET_EXAMINER_TTL_SECONDS=300\n",
	)
	if rc == 0 || !armed || delayStr != "300" || !failArmed {
		t.Fatalf("missing TLS setup failure: rc=%d armed=%v delay=%q failArmed=%v, want rc!=0 armed=true delay=300 failArmed=true", rc, armed, delayStr, failArmed)
	}
}

// Review 18 P2 #3: an offer with missing/zero/non-positive price MUST be rejected by both
// vastMarket.ExaminerOffers and Examiner.Reconcile instead of passing --max-hourly as $0.00/h.
func TestReview18UnpricedOfferRejectedByVastAndReconcile(t *testing.T) {
	t.Run("vast_ExaminerOffers_rejects_unpriced_offers", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/api/v0/bundles/" && r.Method == "POST" {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"offers": []map[string]any{
						{"id": 201, "gpu_name": "RTX 5090", "num_gpus": 1, "cuda_max_good": 13.2, "inet_down": 2000},
						{"id": 202, "gpu_name": "RTX 5090", "num_gpus": 1, "dph_base": 0.0, "dph_total": 0.0, "cuda_max_good": 13.2, "inet_down": 2000},
						{"id": 203, "gpu_name": "RTX 5090", "num_gpus": 1, "dph_base": -0.5, "dph_total": -0.5, "cuda_max_good": 13.2, "inet_down": 2000},
					},
				})
				return
			}
			w.WriteHeader(http.StatusNotFound)
		}))
		defer srv.Close()

		vm := newVast(srv.URL, "test-vast-key")
		offers, err := vm.ExaminerOffers(context.Background(), 0.10)
		if err != nil {
			t.Fatalf("ExaminerOffers: %v", err)
		}
		if len(offers) != 0 {
			t.Fatalf("expected all unpriced/non-positive offers rejected, got %+v", offers)
		}
	})

	t.Run("Reconcile_rejects_non_positive_offer_price", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC))
		home := t.TempDir()
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{
				{ID: "off-zero", Card: "RTX 5090", Price: 0},
				{ID: "off-neg", Card: "RTX 5090", Price: -0.25},
				{ID: "off-over", Card: "RTX 5090", Price: 0.62},
			},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, clk.Now, nil, false)
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00081", Entries: 1, ExamAt: 0}}}
		budget := ExaminerBudget{MaxWorkers: 2, MaxHourly: 0.10, DailyBudget: 10.0}
		if err := ex.Reconcile(context.Background(), openWork, budget); err != nil {
			t.Fatalf("Reconcile: %v", err)
		}
		if len(prov.rented) != 0 {
			t.Fatalf("Reconcile MUST NOT rent $0/negative offer under $0.10/h cap! rented=%+v", prov.rented)
		}
	})
}

// Review 20 P1 #3: an incomplete worker listing (omitting a recorded live worker or reporting its
// price as 0) MUST NOT free its slot or erase its last known positive hourly rate; only a by-ID
// confirmation that the worker is gone (HTTP 404) or explicit non-live status / termination may
// release the slot.
func TestReview20IncompleteWorkerListingRetainsSlotAndPositiveRate(t *testing.T) {
	t.Run("omitted_worker_checked_by_id_retains_slot_and_rate_until_confirmed_gone", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 13, 0, 0, 0, time.UTC))
		home := t.TempDir()
		st := newFakeStet(t)
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00095", Entries: 1, ExamAt: 0}}}

		var mu sync.Mutex
		listOmit := true
		getStatus := 200 // 200 -> still live, 500 -> uncertain, 404 -> confirmed gone
		livePod := Pod{ID: "pod-live", Name: "stet-rp-01", Status: "RUNNING", Cost: 0.43, CreatedAt: clk.Now().Add(-10 * time.Minute)}

		rpSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			omit, gcode := listOmit, getStatus
			pod := livePod
			mu.Unlock()
			switch {
			case r.Method == "GET" && r.URL.Path == "/pods":
				pods := []Pod{}
				if !omit {
					pods = append(pods, pod)
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"pods": pods, "pagination": map[string]any{"hasNextPage": false}})
			case r.Method == "GET" && r.URL.Path == "/pods/pod-live":
				if gcode != 200 {
					w.WriteHeader(gcode)
					return
				}
				_ = json.NewEncoder(w).Encode(pod)
			default:
				w.WriteHeader(404)
			}
		}))
		defer rpSrv.Close()

		k1, _ := newKey("stet-rp-01")
		op, _ := newKey("op")
		cloudMode := "ANY"
		exProv := &fakeExaminerProv{offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}}}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)
		f := &Fleet{
			o:        &Options{Home: home, Every: time.Minute, Policy: Policy{MaxWorkers: 1, MaxHourly: 0.70, DailyBudget: 10.0}},
			markets:  []Market{newRunPodMarket(newRunPod(rpSrv.URL, "rp-key"), &cloudMode)},
			fixed:    true,
			st:       newStet(st.srv.URL),
			op:       op,
			out:      &bytes.Buffer{},
			now:      clk.Now,
			keys:     []*Key{k1},
			examiner: ex,
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("runpod", "pod-live"): {ID: "pod-live", Market: "runpod", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.43, Start: clk.Now().Add(-10 * time.Minute), Alive: clk.Now().Add(-time.Minute)},
		}}); err != nil {
			t.Fatalf("seed ledger: %v", err)
		}

		// 1. Listing omits pod-live, but GET /pods/pod-live returns 200 RUNNING -> MUST keep pod in ledger and NOT rent examiner!
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce (lookup 200): %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("examiner rented despite live worker confirmed by ID! rented=%d", len(exProv.rented))
		}
		if l, err := f.readLedger(); err != nil || l.Pods["pod-live"] == nil || l.Pods["pod-live"].Cost != 0.43 {
			t.Fatalf("expected pod-live retained at $0.43/h, got %+v err=%v", l, err)
		}

		// 2. Listing omits pod-live AND GET /pods/pod-live fails with 500 (uncertain) OR returns
		//    empty HTTP 200 {} (malformed) -> MUST STILL keep slot & rate and NOT rent!
		mu.Lock()
		getStatus = 500
		mu.Unlock()
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce (lookup 500): %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("examiner rented while omitted worker's status was uncertain (HTTP 500)! rented=%d", len(exProv.rented))
		}
		if l, err := f.readLedger(); err != nil || l.Pods["pod-live"] == nil || l.Pods["pod-live"].Cost != 0.43 {
			t.Fatalf("expected pod-live retained when lookup is uncertain, got %+v err=%v", l, err)
		}

		// Gate 4 P1-2: empty HTTP 200 {} from RunPod GET /pods/<id> MUST be treated as uncertain
		// error rather than retiring a live worker!
		mu.Lock()
		getStatus = 200
		livePod.ID = ""
		mu.Unlock()
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce (empty 200): %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("examiner rented after empty HTTP 200 lookup! rented=%d", len(exProv.rented))
		}
		if l, err := f.readLedger(); err != nil || l.Pods["pod-live"] == nil || l.Pods["pod-live"].Cost != 0.43 {
			t.Fatalf("empty 200 lookup MUST NOT retire pod-live, got %+v err=%v", l, err)
		}
		mu.Lock()
		livePod.ID = "pod-live"
		mu.Unlock()

		// Gate 4 P1-2: Vast.ai empty HTTP 200 {} without "instances" field MUST return an error,
		// NOT (nil, false, nil) ("confirmed gone")!
		vastEmptySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`{}`))
		}))
		defer vastEmptySrv.Close()
		if _, exists, lerr := newVast(vastEmptySrv.URL, "k").Lookup(context.Background(), "999"); lerr == nil || exists {
			t.Fatalf("Vast empty 200 {} Lookup MUST return error, got exists=%v err=%v", exists, lerr)
		}

		// 3. Listing omits pod-live on a market without rentalLookup -> MUST ALSO retain slot & rate!
		origMarkets := f.markets
		f.markets = []Market{&stubWorkerMarket{name: "runpod", rentals: nil}}
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce (no lookup): %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("examiner rented when omitted worker could not be verified by ID! rented=%d", len(exProv.rented))
		}
		f.markets = origMarkets

		// 4. Now GET /pods/pod-live returns HTTP 404 (provider confirms gone) -> worker IS retired and examiner IS rented!
		mu.Lock()
		getStatus = 404
		mu.Unlock()
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce (lookup 404): %v", err)
		}
		if len(exProv.rented) != 1 {
			t.Fatalf("expected examiner rented once worker confirmed 404 gone, got rented=%d", len(exProv.rented))
		}
		if l, err := f.readLedger(); err != nil || l.Pods["pod-live"] != nil {
			t.Fatalf("expected confirmed-gone pod-live retired from ledger, got %+v err=%v", l, err)
		}
	})

	t.Run("visible_worker_omitting_price_retains_last_known_positive_rate", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 13, 30, 0, 0, time.UTC))
		home := t.TempDir()
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.o.Home = home
		f.now = clk.Now
		f.o.Policy.MaxWorkers = 2 // slot available, ONLY hourly cap ($0.43 + $0.62 > $0.70) blocks!
		f.o.Policy.MaxHourly = 0.70
		f.o.Policy.DailyBudget = 10.0

		// Seed ledger with known $0.43/h rate, while RunPod listing omits Cost (0).
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			"pod-noprice": {ID: "pod-noprice", Market: "runpod", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.43, Start: clk.Now().Add(-5 * time.Minute), Alive: clk.Now().Add(-time.Minute)},
		}}); err != nil {
			t.Fatalf("seed ledger: %v", err)
		}
		rp.pods["pod-noprice"] = &Pod{ID: "pod-noprice", Name: "stet-rp-01", Status: "RUNNING", Cost: 0, CreatedAt: clk.Now().Add(-5 * time.Minute)}
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00096", Entries: 1, ExamAt: 0}}}
		exProv := &fakeExaminerProv{offers: []ExaminerOffer{{ID: "off-5090", Card: "RTX 5090", Price: 0.62}}}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, exProv, clk.Now, nil, false)

		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce: %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("omitted price overwrote $0.43/h with $0 and exceeded --max-hourly $0.70! rented=%d", len(exProv.rented))
		}
		if l, err := f.readLedger(); err != nil || l.Pods["pod-noprice"] == nil || math.Abs(l.Pods["pod-noprice"].Cost-0.43) > 1e-9 {
			t.Fatalf("expected retained positive rate $0.43/h in fleet.json, got %+v err=%v", l, err)
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look: %v", err)
		}
		if math.Abs(v.Hourly-0.43) > 1e-9 {
			t.Fatalf("expected look() Hourly=$0.43/h with omitted listing price, got $%.4f/h", v.Hourly)
		}
	})
}

// Review 20 P1 #4: production vastMarket receiving HTTP 200 {"success":true} without new_contract
// MUST NOT classify it as errRentRejected or clear the PendingRent reservation; a restarted
// controller MUST hold the reservation and reconcile by label instead of creating a second contract,
// while explicit {"success":false} still clears the reservation immediately.
func TestReview20VastIncompleteSuccessResponseKeepsReservationAcrossRestart(t *testing.T) {
	clk := newTestClock(time.Date(2026, 11, 27, 14, 0, 0, 0, time.UTC))
	home := t.TempDir()

	var mu sync.Mutex
	var createdLabels []string
	var visible bool
	var explicitRefuse bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		switch {
		case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"offers": []map[string]any{
					{"id": 50901, "gpu_name": "RTX 5090", "num_gpus": 1, "dph_base": 0.62, "dph_total": 0.62, "cuda_max_good": 13.2, "inet_down": 2000},
				},
			})
		case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
			if explicitRefuse {
				_ = json.NewEncoder(w).Encode(map[string]any{"success": false, "msg": "offer refused"})
				return
			}
			var body struct {
				Label string `json:"label"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			createdLabels = append(createdLabels, body.Label)
			// Return HTTP 200 {"success":true} WITHOUT new_contract!
			_ = json.NewEncoder(w).Encode(map[string]any{"success": true})
		case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
			insts := []map[string]any{}
			if visible && len(createdLabels) > 0 {
				insts = append(insts, map[string]any{
					"id": 9001, "label": createdLabels[0], "actual_status": "running",
					"intended_status": "running", "cur_state": "running",
					"gpu_name": "RTX 5090", "dph_total": 0.62, "start_date": float64(clk.Now().Unix()),
				})
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
		default:
			w.WriteHeader(404)
		}
	}))
	defer srv.Close()

	vm := newVast(srv.URL, "vast-key")
	cfg := ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}
	work := &Work{Rounds: []WorkRound{{ID: "s3-o00097", Entries: 1, ExamAt: 0}}}
	budget := ExaminerBudget{MaxWorkers: 1, MaxHourly: 1.00, DailyBudget: 10.0}

	// 1. First create returns {"success":true} with no new_contract while listing still omits it.
	ex1 := newExaminer(cfg, home, vm, clk.Now, nil, false)
	err := ex1.Reconcile(context.Background(), work, budget)
	if err == nil {
		t.Fatal("expected error on incomplete 200 response without new_contract")
	}
	if errors.Is(err, errRentRejected) {
		t.Fatalf("incomplete {\"success\":true} MUST NOT be classified as errRentRejected: %v", err)
	}
	diskSt, serr := readExaminerStateErr(home)
	if serr != nil || diskSt == nil || !diskSt.PendingRent || diskSt.ReservedLabel == "" {
		t.Fatalf("expected PendingRent reservation preserved on disk, got st=%+v err=%v", diskSt, serr)
	}

	// 2. Restart controller while instance is still absent from listing -> MUST NOT rent a second contract!
	clk.Advance(5 * time.Minute)
	ex2 := newExaminer(cfg, home, vm, clk.Now, nil, false)
	if err := ex2.Reconcile(context.Background(), work, budget); err != nil {
		t.Fatalf("restarted reconcile while reservation pending: %v", err)
	}
	mu.Lock()
	nCreated := len(createdLabels)
	mu.Unlock()
	if nCreated != 1 {
		t.Fatalf("restarted controller created a second contract under --max 1! total creates=%d", nCreated)
	}

	// 3. Instance now appears in listing -> reconciled & adopted by ReservedLabel cleanly!
	mu.Lock()
	visible = true
	mu.Unlock()
	if err := ex2.Reconcile(context.Background(), work, budget); err != nil {
		t.Fatalf("reconcile after contract becomes visible: %v", err)
	}
	diskSt, serr = readExaminerStateErr(home)
	if serr != nil || diskSt == nil || diskSt.InstanceID != "9001" || diskSt.PendingRent {
		t.Fatalf("expected contract 9001 adopted cleanly, got st=%+v err=%v", diskSt, serr)
	}

	// 4. Explicit {"success":false} on a fresh home MUST release reservation immediately.
	homeRefuse := t.TempDir()
	mu.Lock()
	explicitRefuse = true
	visible = false
	mu.Unlock()
	ex3 := newExaminer(cfg, homeRefuse, vm, clk.Now, nil, false)
	err = ex3.Reconcile(context.Background(), work, budget)
	if !errors.Is(err, errRentRejected) {
		t.Fatalf("explicit success=false should return errRentRejected, got %v", err)
	}
	if stRef, _ := readExaminerStateErr(homeRefuse); stRef != nil && stRef.PendingRent {
		t.Fatalf("explicit refusal should clear PendingRent immediately, got %+v", stRef)
	}
}

// Review 20 P1 #5:
//
//	(a) A proven pre-send TCP connection refused on PUT /api/v0/asks/ through the production Vast
//	    adapter MUST release the reservation immediately so later demand after recovery/restart
//	    proceeds without holding a phantom slot or accruing phantom spend.
//	(b) A genuinely ambiguous lost response (connection closed after server read the request) MUST
//	    keep the PendingRent reservation, and `stet-cloud examiner resolve` MUST verify with the
//	    provider before clearing an absent reservation (preserving PendingSpends) or adopting/ending
//	    a found instance.
func TestReview20PreSendConnectionRefusedClearsReservationAndOperatorResolve(t *testing.T) {
	t.Run("tcp_connection_refused_before_send_clears_reservation_and_allows_later_rent", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 15, 0, 0, 0, time.UTC))
		home := t.TempDir()

		// Serve initial ListExaminers + ExaminerOffers, then close the listener right before PUT
		// so the production vastMarket PUT hits a genuine TCP ECONNREFUSED pre-send error.
		var srv *httptest.Server
		srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_ = json.NewEncoder(w).Encode(map[string]any{"instances": []any{}, "next_token": nil})
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"offers": []map[string]any{
						{"id": 50902, "gpu_name": "RTX 5090", "num_gpus": 1, "dph_base": 0.62, "dph_total": 0.62, "cuda_max_good": 13.2, "inet_down": 2000},
					},
				})
				if fl, ok := w.(http.Flusher); ok {
					fl.Flush()
				}
				// Close server listener asynchronously after response completes? Even cleaner:
				// hijack/close isn't needed if we close via a second provider URL; let's shut down
				// a dedicated listener on PUT!
			default:
				w.WriteHeader(404)
			}
		}))
		// Grab a guaranteed-closed loopback port for ECONNREFUSED on PUT.
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen: %v", err)
		}
		closedAddr := ln.Addr().String()
		_ = ln.Close()
		defer srv.Close()

		// Use real vastMarket pointed at closedAddr for RentExaminer, and real vastMarket pointed at
		// srv for offers/list — exercising the exact production api.doWith + vastMarket.RentExaminer path!
		vmLive := newVast(srv.URL, "vast-key")
		vmClosed := newVast("http://"+closedAddr, "vast-key")
		prov := struct {
			*vastMarket
		}{vmLive}
		_ = prov
		splitProv := &splitVastExaminerProv{read: vmLive, rent: vmClosed}

		cfg := ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}
		work := &Work{Rounds: []WorkRound{{ID: "s3-o00098", Entries: 1, ExamAt: 0}}}
		budget := ExaminerBudget{MaxWorkers: 1, MaxHourly: 1.00, DailyBudget: 10.0}

		ex1 := newExaminer(cfg, home, splitProv, clk.Now, nil, false)
		rerr := ex1.Reconcile(context.Background(), work, budget)
		if !errors.Is(rerr, errRentNotSent) {
			t.Fatalf("expected errRentNotSent on TCP ECONNREFUSED, got %v", rerr)
		}

		// Reservation MUST be cleared immediately: 0 live, $0/h, $0 accrued even 12 hours later!
		clk.Advance(12 * time.Hour)
		live, hourly, accrued, serr := activeExaminerFromDisk(home, clk.Now(), cfg.Timeout, cfg.MaxPrice)
		if serr != nil || live != 0 || hourly != 0 || accrued != 0 {
			t.Fatalf("pre-send ECONNREFUSED MUST NOT hold slot/budget 12h later: live=%d hourly=%.2f accrued=%.2f err=%v", live, hourly, accrued, serr)
		}

		// After connectivity recovers and controller restarts, new demand MUST rent cleanly!
		recSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_ = json.NewEncoder(w).Encode(map[string]any{"instances": []any{}, "next_token": nil})
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"offers": []map[string]any{
						{"id": 50903, "gpu_name": "RTX 5090", "num_gpus": 1, "dph_base": 0.62, "dph_total": 0.62, "cuda_max_good": 13.2, "inet_down": 2000},
					},
				})
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/50903/":
				_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9002})
			default:
				w.WriteHeader(404)
			}
		}))
		defer recSrv.Close()

		ex2 := newExaminer(cfg, home, newVast(recSrv.URL, "vast-key"), clk.Now, nil, false)
		if err := ex2.Reconcile(context.Background(), work, budget); err != nil {
			t.Fatalf("reconcile after recovery: %v", err)
		}
		stDisk, err := readExaminerStateErr(home)
		if err != nil || stDisk == nil || stDisk.InstanceID != "9002" {
			t.Fatalf("expected recovered controller to rent instance 9002, got %+v err=%v", stDisk, err)
		}
	})

	t.Run("lost_response_keeps_reservation_and_examiner_resolve_clears_or_adopts", func(t *testing.T) {
		clk := newTestClock(time.Date(2026, 11, 27, 16, 0, 0, 0, time.UTC))
		home := t.TempDir()

		// Local Vast server that reads PUT and then drops the TCP connection without responding
		// (genuine lost response after send -> MUST NOT classify as errRentNotSent!).
		dropSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_ = json.NewEncoder(w).Encode(map[string]any{"instances": []any{}, "next_token": nil})
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"offers": []map[string]any{
						{"id": 50904, "gpu_name": "RTX 5090", "num_gpus": 1, "dph_base": 0.62, "dph_total": 0.62, "cuda_max_good": 13.2, "inet_down": 2000},
					},
				})
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/50904/":
				_, _ = io.ReadAll(r.Body)
				if hj, ok := w.(http.Hijacker); ok {
					if conn, _, err := hj.Hijack(); err == nil {
						_ = conn.Close()
						return
					}
				}
				w.WriteHeader(500)
			default:
				w.WriteHeader(404)
			}
		}))
		defer dropSrv.Close()

		// Pre-seed a PendingSpends record to verify resolvePendingExaminer preserves it!
		if err := writeExaminerState(home, &examinerState{
			PendingSpends: []podRecord{{ID: "old-spend-1", Market: "vast", Cost: 0.60, Start: clk.Now().Add(-time.Hour), End: clk.Now().Add(-30 * time.Minute)}},
		}); err != nil {
			t.Fatalf("seed pending spend: %v", err)
		}

		cfg := ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}
		work := &Work{Rounds: []WorkRound{{ID: "s3-o00099", Entries: 1, ExamAt: 0}}}
		budget := ExaminerBudget{MaxWorkers: 1, MaxHourly: 1.00, DailyBudget: 10.0}

		ex := newExaminer(cfg, home, newVast(dropSrv.URL, "vast-key"), clk.Now, nil, false)
		rerr := ex.Reconcile(context.Background(), work, budget)
		if rerr == nil || errors.Is(rerr, errRentNotSent) || errors.Is(rerr, errRentRejected) {
			t.Fatalf("lost response after send MUST be ambiguous (not errRentNotSent/errRentRejected), got %v", rerr)
		}
		st1, err := readExaminerStateErr(home)
		if err != nil || st1 == nil || !st1.PendingRent || st1.ReservedLabel == "" {
			t.Fatalf("expected PendingRent held after lost response, got %+v err=%v", st1, err)
		}

		// 1. Operator resolve fails closed if provider listing fails (keeps reservation!).
		failProv := &fakeExaminerProv{listErr: errors.New("Vast API 503")}
		if err := resolvePendingExaminer(context.Background(), home, failProv, clk.Now, nil, false, false, "", nil); err == nil {
			t.Fatal("expected resolvePendingExaminer to fail when provider listing fails")
		}
		if stStill, _ := readExaminerStateErr(home); stStill == nil || !stStill.PendingRent {
			t.Fatalf("reservation must stay held when provider check fails, got %+v", stStill)
		}

		// 2. Operator resolve on an empty listing without --clear MUST keep PendingRent intact,
		//    refuse mismatched --clear, and clear ONLY when explicitly scoped to st1.ReservedLabel
		//    while preserving PendingSpends!
		emptyProv := &fakeExaminerProv{}
		if err := resolvePendingExaminer(context.Background(), home, emptyProv, clk.Now, nil, false, false, "", nil); err == nil {
			t.Fatal("expected resolvePendingExaminer without --clear to keep PendingRent on inconclusive empty listing")
		}
		if stKept, _ := readExaminerStateErr(home); stKept == nil || !stKept.PendingRent {
			t.Fatalf("PendingRent MUST stay held on empty listing without --clear, got %+v", stKept)
		}
		if err := resolvePendingExaminer(context.Background(), home, emptyProv, clk.Now, nil, false, false, "wrong-label", nil); err == nil {
			t.Fatal("expected resolvePendingExaminer to refuse mismatched --clear label")
		}
		if err := resolvePendingExaminer(context.Background(), home, emptyProv, clk.Now, nil, false, false, st1.ReservedLabel, nil); err != nil {
			t.Fatalf("resolvePendingExaminer (--clear %s): %v", st1.ReservedLabel, err)
		}
		stCleared, err := readExaminerStateErr(home)
		if err != nil || stCleared == nil || stCleared.PendingRent || stCleared.InstanceID != "" || len(stCleared.PendingSpends) != 1 {
			t.Fatalf("expected PendingRent cleared and PendingSpends preserved, got %+v err=%v", stCleared, err)
		}

		// 3. Operator resolve when provider DOES list matching instance -> refuses --clear, adopts (end=false),
		//    or terminates + bills (end=true)!
		if err := writeExaminerState(home, &examinerState{
			PendingRent: true, ReservedLabel: "stet-examiner-abc-s3-o00099-12345678",
			RoundID: "s3-o00099", APIKey: "k", CertPEM: "c", Price: 0.62, Created: clk.Now().Add(-10 * time.Minute),
		}); err != nil {
			t.Fatalf("seed pending for adopt: %v", err)
		}
		foundProv := &fakeExaminerProv{
			insts: map[string]ExaminerInstance{
				"ex-found": {ID: "ex-found", Label: "stet-examiner-abc-s3-o00099-12345678", State: "running", Price: 0.62, Created: clk.Now().Add(-10 * time.Minute)},
			},
		}
		if err := resolvePendingExaminer(context.Background(), home, foundProv, clk.Now, nil, false, false, "stet-examiner-abc-s3-o00099-12345678", nil); err == nil {
			t.Fatal("expected --clear refused when Vast lists a matching examiner instance")
		}
		if err := resolvePendingExaminer(context.Background(), home, foundProv, clk.Now, nil, false, false, "", nil); err != nil {
			t.Fatalf("resolvePendingExaminer (adopt): %v", err)
		}
		stAdopted, err := readExaminerStateErr(home)
		if err != nil || stAdopted == nil || stAdopted.InstanceID != "ex-found" || stAdopted.PendingRent {
			t.Fatalf("expected ex-found adopted, got %+v err=%v", stAdopted, err)
		}

		// Re-seed pending and resolve with --end -> terminates on provider and logs spend!
		if err := writeExaminerState(home, &examinerState{
			PendingRent: true, ReservedLabel: "stet-examiner-abc-s3-o00099-12345678",
			RoundID: "s3-o00099", APIKey: "k", CertPEM: "c", Price: 0.62, Created: clk.Now().Add(-10 * time.Minute),
		}); err != nil {
			t.Fatalf("seed pending for end: %v", err)
		}
		var billed []podRecord
		if err := resolvePendingExaminer(context.Background(), home, foundProv, clk.Now, nil, false, true, "", func(rec podRecord) error {
			billed = append(billed, rec)
			return nil
		}); err != nil {
			t.Fatalf("resolvePendingExaminer (--end): %v", err)
		}
		if len(foundProv.ended) != 1 || foundProv.ended[0] != "ex-found" || len(billed) != 1 {
			t.Fatalf("expected ex-found ended and billed, ended=%v billed=%+v", foundProv.ended, billed)
		}
		if stAfterEnd, err := readExaminerStateErr(home); err != nil || stAfterEnd != nil {
			t.Fatalf("expected empty examiner.json after --end resolve, got %+v err=%v", stAfterEnd, err)
		}

		// Gate 4 P2-6: if --end fails EndExaminer transiently, examiner.json MUST clear InstanceID
		// and credentials and record the instance ONLY in Unresolved so the next Reconcile
		// unconditionally retries EndExaminer instead of re-adopting it as active!
		if err := writeExaminerState(home, &examinerState{
			PendingRent: true, ReservedLabel: "stet-examiner-abc-s3-o00099-12345678",
			RoundID: "s3-o00099", APIKey: "k", CertPEM: "c", Price: 0.62, Created: clk.Now().Add(-10 * time.Minute),
		}); err != nil {
			t.Fatalf("seed pending for end failure: %v", err)
		}
		failEndProv := &fakeExaminerProv{
			insts: map[string]ExaminerInstance{
				"ex-stuck": {ID: "ex-stuck", Label: "stet-examiner-abc-s3-o00099-12345678", State: "running", Price: 0.62, Created: clk.Now().Add(-10 * time.Minute)},
			},
			endErr: map[string]error{"ex-stuck": errors.New("Vast 503")},
		}
		if err := resolvePendingExaminer(context.Background(), home, failEndProv, clk.Now, nil, false, true, "", nil); err == nil {
			t.Fatal("expected error when --end EndExaminer fails")
		}
		stUnres, err := readExaminerStateErr(home)
		if err != nil || stUnres == nil || stUnres.InstanceID != "" || stUnres.PendingRent || len(stUnres.Unresolved) != 1 || stUnres.Unresolved[0].ID != "ex-stuck" {
			t.Fatalf("failed --end MUST store ex-stuck strictly in Unresolved (no InstanceID/creds), got %+v err=%v", stUnres, err)
		}
		// Next Reconcile with open round MUST still destroy ex-stuck once provider recovers!
		failEndProv.endErr = nil
		exRetry := newExaminer(cfg, home, failEndProv, clk.Now, nil, false)
		if err := exRetry.Reconcile(context.Background(), work, budget); err != nil {
			t.Fatalf("reconcile retrying unresolved --end: %v", err)
		}
		if len(failEndProv.ended) != 1 || failEndProv.ended[0] != "ex-stuck" {
			t.Fatalf("expected Reconcile to destroy ex-stuck after --end failure instead of adopting it! ended=%v", failEndProv.ended)
		}
	})
}

type splitVastExaminerProv struct {
	read *vastMarket
	rent *vastMarket
}

func (p *splitVastExaminerProv) ExaminerOffers(ctx context.Context, maxPrice float64) ([]ExaminerOffer, error) {
	return p.read.ExaminerOffers(ctx, maxPrice)
}
func (p *splitVastExaminerProv) ListExaminers(ctx context.Context) ([]ExaminerInstance, error) {
	return p.read.ListExaminers(ctx)
}
func (p *splitVastExaminerProv) EndExaminer(ctx context.Context, id string) error {
	return p.read.EndExaminer(ctx, id)
}
func (p *splitVastExaminerProv) RentExaminer(ctx context.Context, offerID string, l ExaminerLaunch) (string, error) {
	return p.rent.RentExaminer(ctx, offerID, l)
}

// Review 21 P1 #2: an ambiguous worker create (e.g. Vast HTTP 200 {"success":true} without
// new_contract and an eventually-consistent empty first listing) MUST keep a durable pending
// reservation in fleet.json, count its slot and hourly rate, NEVER fall through to a second
// market, auto-adopt when the listing later catches up, and support `workers resolve [--end]`.
func TestReview21AmbiguousWorkerCreateReservesSlotAndDoesNotFallThrough(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 2)
	f.o.MaxWorkers = 1
	f.o.MaxHourly = 0.30
	f.o.Cheapest = true
	f.o.Edits = false

	// fakeRunPod already lists a $0.18/h RTX 3080 Ti (12 GB community) and $0.27/h RTX 3090 Ti:
	// with Vast offering $0.15/h RTX 4090 and --max-hourly 0.30, an unreserved fallthrough to
	// RunPod would create two contracts ($0.15 + $0.18 = $0.33/h > $0.30 ceiling!).
	// Make Vast strictly cheaper ($0.15/h) so --cheapest picks Vast first.
	var vastListed atomic.Bool
	var vastCreated atomic.Int32
	var vastDeleted []string
	var mu sync.Mutex
	vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
			_, _ = w.Write([]byte(`{"offers":[{"id":7701,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.15,"dph_total":0.15,"storage_cost":0,"inet_down_cost":0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
		case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
			vastCreated.Add(1)
			// Ambiguous HTTP 200 {"success":true} missing new_contract!
			_, _ = w.Write([]byte(`{"success":true}`))
		case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
			if !vastListed.Load() {
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				return
			}
			_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99771,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_total":0.15,"start_date":%d}],"next_token":null}`, f.now().Unix())))
		case r.Method == "DELETE" && strings.HasPrefix(r.URL.Path, "/api/v0/instances/"):
			mu.Lock()
			vastDeleted = append(vastDeleted, strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/instances/"), "/"))
			mu.Unlock()
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{"success":true}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer vastSrv.Close()
	vm := newVast(vastSrv.URL, "vast-key")
	vm.a.sleep = func(context.Context, time.Duration) error { return nil }
	f.markets = append(f.markets, vm)
	if err := (&Arming{Armed: map[string]Armed{"runpod": {}, "vast": {At: 1}}}).save(f.o.Home); err != nil {
		t.Fatal(err)
	}

	// 1. up 1 hits ambiguous Vast create -> MUST return error, MUST NOT fall through to RunPod,
	//    and MUST persist durable pending reservation in fleet.json.
	err := cmdUp(context.Background(), f, 1)
	if err == nil {
		t.Fatal("expected error on ambiguous Vast worker create, got nil")
	}
	if vastCreated.Load() != 1 {
		t.Fatalf("expected 1 Vast create attempt, got %d", vastCreated.Load())
	}
	if len(rp.created) != 0 {
		t.Fatalf("ambiguous Vast create MUST NOT fall through to RunPod! RunPod created=%d", len(rp.created))
	}
	l, err := f.readLedger()
	if err != nil || len(l.Pending) != 1 {
		t.Fatalf("expected 1 durable pending reservation in fleet.json, got %+v err=%v", l, err)
	}

	// 2. Subsequent look() and second `up 1` MUST still count the pending reservation's slot & $0.15/h
	//    while Vast's listing still omits the new instance!
	v, err := f.look(context.Background())
	if err != nil {
		t.Fatalf("look with pending reservation: %v", err)
	}
	if v.liveWorkerCount() != 1 || math.Abs(v.Hourly-0.15) > 1e-6 {
		t.Fatalf("expected 1 live worker and $0.15/h from pending reservation, got live=%d hourly=%.4f", v.liveWorkerCount(), v.Hourly)
	}
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("second up 1 under --max 1 should admit 0 cleanly, got %v", err)
	}
	if len(rp.created) != 0 || vastCreated.Load() != 1 {
		t.Fatalf("second up 1 MUST NOT rent past pending slot: rp=%d vast=%d", len(rp.created), vastCreated.Load())
	}

	// 3. Even with --max 2 --max-hourly 0.30, RunPod ($0.18/h) is STILL blocked because
	//    $0.15 reserved + $0.18 = $0.33 > $0.30! (Hide Vast offers temporarily so only RunPod fits.)
	f.o.MaxWorkers = 2
	f.o.Market = "runpod"
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("up 1 under --max-hourly 0.30 should refuse $0.18 cleanly, got %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("hourly ceiling bypassed past pending reservation: rp=%d", len(rp.created))
	}
	f.o.Market = ""

	// 4. Once Vast's listing catches up and lists instance 99771, look() auto-adopts it into
	//    l.Pods and removes the pending reservation cleanly!
	vastListed.Store(true)
	v2, err := f.look(context.Background())
	if err != nil {
		t.Fatalf("look after Vast lists instance: %v", err)
	}
	if len(v2.PendingRents) != 0 || len(v2.Ledger.Pending) != 0 {
		t.Fatalf("expected pending reservation adopted and cleared, got pending=%+v", v2.Ledger.Pending)
	}
	if v2.Ledger.Pods[ledgerKey("vast", "99771")] == nil || v2.liveWorkerCount() != 1 || math.Abs(v2.Hourly-0.15) > 1e-6 {
		t.Fatalf("expected vast:99771 adopted at $0.15/h, got pods=%+v live=%d hourly=%.4f", v2.Ledger.Pods, v2.liveWorkerCount(), v2.Hourly)
	}

	// 5. Verify `stet-cloud workers resolve --end` destroys a matching provider contract ONCE
	//    without double-billing spent.jsonl, keeps unmatched/extra pending reservations intact
	//    without --clear, and releases ONLY the reservation IDs explicitly named via --clear!
	l2, _ := f.readLedger()
	delete(l2.Pods, ledgerKey("vast", "99771"))
	l2.Pending["p-absent"] = &pendingRent{ID: "p-absent", Market: "vast", Handle: "stet-rp-02", GPU: "RTX 4090", Cost: 0.15, Created: f.now()}
	l2.Pending["p-present-1"] = &pendingRent{ID: "p-present-1", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.15, Created: f.now()}
	l2.Pending["p-present-2"] = &pendingRent{ID: "p-present-2", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.15, Created: f.now()}
	if err := f.writeLedger(l2); err != nil {
		t.Fatal(err)
	}
	if err := cmdWorkersResolve(context.Background(), f, true); err == nil {
		t.Fatal("expected cmdWorkersResolve --end without --clear to error while unmatched reservations remain")
	}
	l3, _ := f.readLedger()
	if len(l3.Pods) != 0 || l3.Pending["p-present-1"] != nil || l3.Pending["p-absent"] == nil || l3.Pending["p-present-2"] == nil {
		t.Fatalf("expected p-present-1 resolved and unmatched p-absent/p-present-2 kept, got pending=%+v pods=%+v", l3.Pending, l3.Pods)
	}
	mu.Lock()
	delCount := len(vastDeleted)
	mu.Unlock()
	if delCount != 1 || vastDeleted[0] != "99771" {
		t.Fatalf("expected workers resolve --end to delete 99771 exactly ONCE, got %v", vastDeleted)
	}
	vastListed.Store(false) // contract 99771 was just deleted
	if err := cmdWorkersResolve(context.Background(), f, false, "p-absent", "p-present-2"); err != nil {
		t.Fatalf("cmdWorkersResolve --clear verified IDs: %v", err)
	}
	l4, _ := f.readLedger()
	if len(l4.Pending) != 0 || len(l4.Pods) != 0 {
		t.Fatalf("expected all pending reservations cleared via --clear, got pending=%+v pods=%+v", l4.Pending, l4.Pods)
	}

	// Gate 4 P1-3: Lium 2-try retry loop after try 0 returned 500 and try 1 returned 409 MUST
	// remain ambiguous (NOT downgrade to errNoRoom) so fleet.go retains the pending reservation!
	var liumRentTry atomic.Int32
	liumSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "POST" && r.URL.Path == "/templates":
			_, _ = w.Write([]byte(`{"id":"tpl-1"}`))
		case r.Method == "POST" && strings.HasSuffix(r.URL.Path, "/rent"):
			if liumRentTry.Add(1) == 1 {
				w.WriteHeader(500)
				_, _ = w.Write([]byte(`{"detail":"upstream timeout after create"}`))
				return
			}
			w.WriteHeader(409)
			_, _ = w.Write([]byte(`{"detail":"executor already rented"}`))
		case r.Method == "GET" && r.URL.Path == "/pods":
			_, _ = w.Write([]byte(`[]`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer liumSrv.Close()
	lm := newLium(liumSrv.URL, "lium-key")
	lm.a.sleep = func(context.Context, time.Duration) error { return nil }
	_, lerr := lm.Rent(context.Background(), Offer{Market: "lium", ID: "exec-1", Card: "RTX 4090", Price: 0.25}, Launch{
		Name: "stet-rp-01", Script: "echo hi", SSHKey: "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest test@example",
	})
	if lerr == nil || errors.Is(lerr, errNoRoom) || errors.Is(lerr, errRentRejected) || errors.Is(lerr, errRentNotSent) {
		t.Fatalf("Lium 500->409 retry MUST stay ambiguous (not errNoRoom/errRentRejected/errRentNotSent), got %v", lerr)
	}
}

// Review 21 P1 #3: two visible, ledgered contracts with different provider IDs sharing ONE worker
// handle MUST BOTH count toward capacity and hourly spend in look(), status, up, scale, and down.
func TestReview21DuplicateContractsSharingHandleCountIndividually(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 2)
	f.o.MaxWorkers = 2
	f.o.MaxHourly = 1.00
	f.o.Edits = false
	now := f.now()

	// Seed two running $0.43/h RunPod contracts under the SAME handle `stet-rp-01` (both visible
	// in provider listings and in fleet.json); fakeRunPod's cheapest fit GPU is $0.18/h
	// ($0.86 + $0.18 = $1.04 > $1.00 ceiling!).
	rp.pods["pod-dup-a"] = &Pod{ID: "pod-dup-a", Name: "stet-rp-01", Status: "RUNNING", Cost: 0.43, CreatedAt: now.Add(-10 * time.Minute)}
	rp.pods["pod-dup-b"] = &Pod{ID: "pod-dup-b", Name: "stet-rp-01", Status: "RUNNING", Cost: 0.43, CreatedAt: now.Add(-5 * time.Minute)}
	if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("runpod", "pod-dup-a"): {ID: "pod-dup-a", Market: "runpod", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.43, Start: now.Add(-10 * time.Minute), Alive: now},
		ledgerKey("runpod", "pod-dup-b"): {ID: "pod-dup-b", Market: "runpod", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.43, Start: now.Add(-5 * time.Minute), Alive: now},
	}}); err != nil {
		t.Fatal(err)
	}

	// 1. look() MUST report $0.86/h and 2 live contracts (while keeping newest pod-dup-b on Worker.Rental).
	v, err := f.look(context.Background())
	if err != nil {
		t.Fatalf("look: %v", err)
	}
	if math.Abs(v.Hourly-0.86) > 1e-6 {
		t.Fatalf("expected hourly $0.86 for two $0.43 contracts sharing a handle, got $%.4f", v.Hourly)
	}
	if v.liveWorkerCount() != 2 {
		t.Fatalf("expected liveWorkerCount=2, got %d", v.liveWorkerCount())
	}
	if v.Workers[0].Rental == nil || v.Workers[0].Rental.ID != "pod-dup-b" || len(v.Workers[0].ExtraRentals) != 1 || v.Workers[0].ExtraRentals[0].ID != "pod-dup-a" {
		t.Fatalf("expected newest pod-dup-b for dispatch + pod-dup-a in ExtraRentals, got rental=%+v extra=%+v", v.Workers[0].Rental, v.Workers[0].ExtraRentals)
	}

	// 2. Under --max 2 --max-hourly 1.00, `up 1` MUST admit 0 workers!
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("up 1 under --max 2: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("up 1 breached --max 2 with duplicate-handle contracts! created=%d", len(rp.created))
	}

	// 3. Even under --max 3 --max-hourly 1.00, a $0.20/h worker MUST be refused ($0.86 + $0.20 = $1.06 > $1.00)!
	f.o.MaxWorkers = 3
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("up 1 under --max-hourly 1.00: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("up 1 breached --max-hourly 1.00 ($0.86 + $0.20 = $1.06)! created=%d", len(rp.created))
	}

	// 4. `scale` (tick) under --max 2 with work waiting MUST also count both contracts and launch 0!
	f.o.MaxWorkers = 2
	f.o.MaxHourly = 5.00
	st.work = Work{
		Rounds:   []WorkRound{{ID: "s3-o00050", Entries: 1, GradesWanted: 12, ExamAt: now.Unix()}},
		Machines: []Machine{{Handle: "stet-rp-01", Worker: true, Busy: "grade", LastSeen: now.Unix()}},
	}
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("tick breached --max 2 with duplicate-handle contracts! created=%d", len(rp.created))
	}

	// 5. If the older duplicate stops, tick() ends ONLY the stopped duplicate without releasing
	//    stet-rp-01's active grading job or touching pod-dup-b!
	rp.pods["pod-dup-a"].Status = "EXITED"
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick cleaning stopped duplicate: %v", err)
	}
	if rp.pods["pod-dup-a"] != nil || rp.pods["pod-dup-b"] == nil {
		t.Fatalf("expected stopped duplicate pod-dup-a ended and live pod-dup-b preserved, pods=%+v", rp.pods)
	}
	if len(st.released) != 0 {
		t.Fatalf("ending stopped duplicate MUST NOT release active worker's job! released=%v", st.released)
	}
}

// Review 21 P2 #4: Vast worker offers MUST use conservative pricing (max of dph_total and
// component sum), preserve worker disk + download estimates, skip offers with no positive price,
// and NEVER rent a positive-priced offer under --max-hourly 0.
func TestReview21VastWorkerOfferUsesConservativePricingAndSkipsZero(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 1)
	f.o.Market = "vast"
	f.o.MaxHourly = 0
	f.o.Disk = 120
	f.o.Edits = false

	var rentCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
			// Offer 8001: dph_total=0.62 with NO dph_base (exact reviewer repro!).
			// Offer 8002: dph_base=0.40, dph_total=0.41, storage_cost=0.36, inet_down_cost=0.01 (components > dph_total).
			// Offer 8003: dph_total=0, dph_base=0 (unusable price -> must be skipped!).
			// Offer 8004: dph_total=-0.50, dph_base=0 (negative price -> must be skipped!).
			_, _ = w.Write([]byte(`{"offers":[
				{"id":8001,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_total":0.62,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"},
				{"id":8002,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.40,"dph_total":0.41,"storage_cost":0.36,"inet_down_cost":0.01,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"},
				{"id":8003,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_total":0,"dph_base":0,"storage_cost":0.20,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"},
				{"id":8004,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_total":-0.50,"dph_base":0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}
			]}`))
		case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
			_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
		case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
			rentCalls.Add(1)
			_, _ = w.Write([]byte(`{"success":true,"new_contract":9999}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	vm := newVast(srv.URL, "vast-key")
	vm.a.sleep = func(context.Context, time.Duration) error { return nil }

	offers, err := vm.Offers(context.Background(), Need{MinGPUMemGB: 12, DiskGB: 120})
	if err != nil {
		t.Fatalf("Offers: %v", err)
	}
	if len(offers) != 2 {
		t.Fatalf("expected 2 usable offers (skipping zero/negative), got %d: %+v", len(offers), offers)
	}
	byID := map[string]Offer{}
	for _, o := range offers {
		byID[o.ID] = o
	}
	if math.Abs(byID["8001"].Price-0.62) > 1e-6 {
		t.Fatalf("offer 8001 (dph_total=0.62, no dph_base): got price %.6f, want 0.62", byID["8001"].Price)
	}
	want8002 := 0.40 + 120*0.36/720.0 + workerGraderDownloadGB*0.01/expectedLife.Hours()
	if math.Abs(byID["8002"].Price-want8002) > 1e-6 {
		t.Fatalf("offer 8002 (component sum > dph_total): got price %.6f, want %.6f", byID["8002"].Price, want8002)
	}

	// Under --max-hourly 0, cmdUp MUST rent 0 contracts (NOT treat offer 8001 as $0.00/h!).
	f.markets = []Market{vm}
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("cmdUp under --max-hourly 0: %v", err)
	}
	if rentCalls.Load() != 0 {
		t.Fatalf("rented %d Vast contract(s) under --max-hourly 0!", rentCalls.Load())
	}
}

// Review 21 P2 #5: a tracked worker that appears as stopped in the normal provider listing MUST
// stay in fleet.json (with Stopped=true) if m.End() fails, so that if the next tick's listing
// omits it, the fleet verifies by ID via Lookup and retries m.End() until deletion succeeds or
// Lookup confirms absence (404).
func TestReview21StoppedWorkerRetainedAcrossFailedDeleteAndLaterOmission(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 1)
	f.o.MaxWorkers = 1
	f.o.Edits = false
	now := f.now()

	listMode := "stopped" // "stopped" -> "omitted" -> "omitted_404"
	endFail := true
	var lookupCalls, endCalls int
	mkt := &r21LookupMarket{
		name: "vast",
		rentalsFn: func() ([]Rental, error) {
			if listMode == "stopped" {
				return []Rental{{
					Market: "vast", ID: "v-stop-1", Name: "stet-rp-01", Card: "RTX 4090",
					Price: 0.42, State: "stopped", Status: "exited", Created: now.Add(-30 * time.Minute),
				}}, nil
			}
			return nil, nil // omitted on subsequent ticks!
		},
		lookupFn: func(id string) (*Rental, bool, error) {
			lookupCalls++
			if listMode == "omitted_404" {
				return nil, false, nil
			}
			return &Rental{
				Market: "vast", ID: id, Name: "stet-rp-01", Card: "RTX 4090",
				Price: 0.42, State: "stopped", Status: "exited", Created: now.Add(-30 * time.Minute),
			}, true, nil
		},
		endFn: func(id string) error {
			endCalls++
			if endFail {
				return errors.New("temporary 503 delete error")
			}
			return nil
		},
	}
	f.markets = []Market{mkt}
	if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("vast", "v-stop-1"): {
			ID: "v-stop-1", Market: "vast", Handle: "stet-rp-01",
			GPU: "RTX 4090", Cost: 0.42, Start: now.Add(-30 * time.Minute), Alive: now.Add(-10 * time.Minute),
		},
	}}); err != nil {
		t.Fatal(err)
	}

	// Tick 1: listed as stopped, m.End() fails transiently -> MUST keep ledger record (Stopped=true)!
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick 1: %v", err)
	}
	if endCalls != 1 {
		t.Fatalf("expected 1 delete attempt on tick 1, got %d", endCalls)
	}
	l1, err := f.readLedger()
	if err != nil {
		t.Fatal(err)
	}
	rec1 := l1.Pods[ledgerKey("vast", "v-stop-1")]
	if rec1 == nil || !rec1.Stopped {
		t.Fatalf("stopped worker MUST remain in fleet.json with Stopped=true after failed End(), got %+v", l1.Pods)
	}

	// Tick 2: provider listing OMITS the stopped worker, Lookup confirms it still exists stopped,
	// and m.End() succeeds -> MUST perform by-ID Lookup, retry m.End(), and retire ledger record!
	listMode = "omitted"
	endFail = false
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick 2: %v", err)
	}
	if lookupCalls != 1 {
		t.Fatalf("expected by-ID Lookup on tick 2 after listing omission, got %d", lookupCalls)
	}
	if endCalls != 2 {
		t.Fatalf("expected second m.End() retry on tick 2, got %d", endCalls)
	}
	l2, err := f.readLedger()
	if err != nil {
		t.Fatal(err)
	}
	if len(l2.Pods) != 0 {
		t.Fatalf("expected stopped worker retired from fleet.json after delete succeeded, got %+v", l2.Pods)
	}

	// Sub-check: if a stopped worker is omitted and Lookup explicitly confirms 404 absence, it IS retired cleanly.
	listMode = "omitted_404"
	if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("vast", "v-stop-2"): {
			ID: "v-stop-2", Market: "vast", Handle: "stet-rp-01",
			GPU: "RTX 4090", Cost: 0.42, Start: now.Add(-30 * time.Minute), Alive: now.Add(-10 * time.Minute), Stopped: true,
		},
	}}); err != nil {
		t.Fatal(err)
	}
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick 3 (404 absent): %v", err)
	}
	if lookupCalls != 2 {
		t.Fatalf("expected by-ID Lookup on tick 3, got %d", lookupCalls)
	}
	l3, _ := f.readLedger()
	if len(l3.Pods) != 0 {
		t.Fatalf("expected 404-confirmed absent stopped worker retired, got %+v", l3.Pods)
	}
}

type r21LookupMarket struct {
	name      string
	rentalsFn func() ([]Rental, error)
	lookupFn  func(id string) (*Rental, bool, error)
	endFn     func(id string) error
}

func (m *r21LookupMarket) Name() string                                  { return m.name }
func (m *r21LookupMarket) Caps() Caps                                    { return Caps{Rents: true} }
func (m *r21LookupMarket) Offers(context.Context, Need) ([]Offer, error) { return nil, nil }
func (m *r21LookupMarket) Rent(context.Context, Offer, Launch) (*Rental, error) {
	return nil, errNoRoom
}
func (m *r21LookupMarket) Check(context.Context) (Account, error)    { return Account{}, nil }
func (m *r21LookupMarket) Rentals(context.Context) ([]Rental, error) { return m.rentalsFn() }
func (m *r21LookupMarket) Lookup(_ context.Context, id string) (*Rental, bool, error) {
	return m.lookupFn(id)
}
func (m *r21LookupMarket) End(_ context.Context, id string) error { return m.endFn(id) }

// Review 22 P1 #2: Clore recovery MUST carry server ID `si` through Rentals() and match it against
// the pending reservation's OfferID/Host so an unrelated order on a shared account (different `si`)
// is NEVER adopted or canceled, and genuinely ambiguous matches (multiple untracked orders on the
// same server ID) remain pending without adopting or canceling any order.
func TestReview22CloreRecoveryMatchesServerIDAndLeavesAmbiguousPending(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	now := time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC)

	var ordersJSON atomic.Value
	var mu sync.Mutex
	var canceled []int64
	cloreSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/my_orders":
			_, _ = w.Write([]byte(ordersJSON.Load().(string)))
		case "/cancel_order":
			var req struct {
				ID int64 `json:"id"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			canceled = append(canceled, req.ID)
			mu.Unlock()
			_, _ = w.Write([]byte(`{"code":0}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer cloreSrv.Close()

	makeFleet := func() *Fleet {
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return now }
		cm := newClore(cloreSrv.URL, "clore-key")
		cm.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{cm}
		return f
	}

	// Order 701 on server 111 (ours) and order 702 created 1s later on server 222 (somebody else's!).
	ordersJSON.Store(fmt.Sprintf(`{"code":0,"orders":[
		{"id":701,"si":111,"ct":%d,"price":4.8,"currency":"USD-Blockchain","expired":false,"specs":{"gpu":"1x NVIDIA GeForce RTX 4090"}},
		{"id":702,"si":222,"ct":%d,"price":4.8,"currency":"USD-Blockchain","expired":false,"specs":{"gpu":"1x NVIDIA GeForce RTX 4090"}}
	]}`, now.Unix(), now.Unix()+1))

	// 1. Automatic reconciliation via f.look() MUST adopt ONLY 701 (never 702!).
	f1 := makeFleet()
	if err := f1.writeLedger(&ledger{Pending: map[string]*pendingRent{
		"p-clore-1": {ID: "p-clore-1", Market: "clore", Handle: "stet-rp-01", OfferID: "111", Host: "111", GPU: "RTX 4090", Cost: 0.25, Created: now},
	}}); err != nil {
		t.Fatal(err)
	}
	v1, err := f1.look(context.Background())
	if err != nil {
		t.Fatalf("look: %v", err)
	}
	if len(v1.Ledger.Pending) != 0 {
		t.Fatalf("expected pending Clore reservation adopted, got %+v", v1.Ledger.Pending)
	}
	if v1.Ledger.Pods[ledgerKey("clore", "701")] == nil || v1.Ledger.Pods[ledgerKey("clore", "702")] != nil {
		t.Fatalf("expected ONLY order 701 adopted (never 702 on server 222), got pods=%+v", v1.Ledger.Pods)
	}
	// Verify MarketKnownIDs captured unowned order 702 too so future creates exclude it.
	found702 := false
	for _, id := range v1.MarketKnownIDs["clore"] {
		if id == "702" {
			found702 = true
		}
	}
	if !found702 {
		t.Fatalf("expected MarketKnownIDs to capture pre-existing unowned Clore order 702, got %v", v1.MarketKnownIDs)
	}

	// 2. Starting fresh from the same reservation, `workers resolve --end` MUST cancel ONLY 701!
	f2 := makeFleet()
	if err := f2.writeLedger(&ledger{Pending: map[string]*pendingRent{
		"p-clore-2": {ID: "p-clore-2", Market: "clore", Handle: "stet-rp-01", OfferID: "111", Host: "111", GPU: "RTX 4090", Cost: 0.25, Created: now},
	}}); err != nil {
		t.Fatal(err)
	}
	if err := cmdWorkersResolve(context.Background(), f2, true); err != nil {
		t.Fatalf("cmdWorkersResolve --end: %v", err)
	}
	mu.Lock()
	gotCanceled := append([]int64(nil), canceled...)
	canceled = nil
	mu.Unlock()
	if len(gotCanceled) != 1 || gotCanceled[0] != 701 {
		t.Fatalf("expected workers resolve --end to cancel ONLY 701 (never 702!), got %v", gotCanceled)
	}

	// 3. Genuinely ambiguous match: TWO untracked orders (701 and 703) BOTH on server 111!
	ordersJSON.Store(fmt.Sprintf(`{"code":0,"orders":[
		{"id":701,"si":111,"ct":%d,"price":4.8,"currency":"USD-Blockchain","expired":false,"specs":{"gpu":"1x NVIDIA GeForce RTX 4090"}},
		{"id":703,"si":111,"ct":%d,"price":4.8,"currency":"USD-Blockchain","expired":false,"specs":{"gpu":"1x NVIDIA GeForce RTX 4090"}}
	]}`, now.Unix(), now.Unix()+2))
	f3 := makeFleet()
	if err := f3.writeLedger(&ledger{Pending: map[string]*pendingRent{
		"p-clore-ambig": {ID: "p-clore-ambig", Market: "clore", Handle: "stet-rp-01", OfferID: "111", Host: "111", GPU: "RTX 4090", Cost: 0.25, Created: now},
	}}); err != nil {
		t.Fatal(err)
	}
	v3, err := f3.look(context.Background())
	if err != nil {
		t.Fatalf("look ambiguous: %v", err)
	}
	if len(v3.Ledger.Pending) != 1 || len(v3.Ledger.Pods) != 0 {
		t.Fatalf("ambiguous Clore matches MUST remain pending without adopting either order, got pending=%+v pods=%+v", v3.Ledger.Pending, v3.Ledger.Pods)
	}
	if err := cmdWorkersResolve(context.Background(), f3, true); err == nil {
		t.Fatal("expected error from cmdWorkersResolve --end on ambiguous Clore matches")
	}
	mu.Lock()
	ambigCanceled := append([]int64(nil), canceled...)
	mu.Unlock()
	if len(ambigCanceled) != 0 {
		t.Fatalf("ambiguous cmdWorkersResolve --end MUST cancel 0 orders, got %v", ambigCanceled)
	}
	l3, _ := f3.readLedger()
	if len(l3.Pending) != 1 {
		t.Fatalf("expected ambiguous reservation still pending in fleet.json, got %+v", l3.Pending)
	}
}

// Review 22 P1 #3: a newly discovered live worker with an unknown hourly rate (e.g. Price==0 and
// empty ledger) MUST mark live hourly spend incomplete and defer new paid creates in BOTH worker
// admission (`up`, `scale`) and examiner admission (`reconcileExaminerOnce`, `tick`) until the
// provider reports a positive rate.
func TestReview22UnknownRateWorkerDefersPaidWorkerAndExaminerCreates(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 2)
	f.o.MaxWorkers = 2
	f.o.MaxHourly = 0.30
	f.o.Cheapest = true
	f.o.Edits = false
	now := f.now()

	// Empty ledger, two worker keys, and one live RunPod rental named stet-rp-01 returning Cost==0.
	rp.pods["pod-zero-rate"] = &Pod{ID: "pod-zero-rate", Name: "stet-rp-01", Status: "RUNNING", Cost: 0, CreatedAt: now.Add(-5 * time.Minute)}

	// 1. `up 1` MUST defer (0 new pods created even though $0.18/$0.20 offer is below $0.30!).
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("cmdUp with unknown-rate worker: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("cmdUp MUST defer new paid worker while live worker rate is unknown! created=%d", len(rp.created))
	}

	// 2. `tick` (with waiting work) MUST also defer new paid worker AND examiner creates!
	st.work.Rounds = []WorkRound{{ID: "s3-o00050", Entries: 1, GradesWanted: 4, ExamAt: 0}}
	exProv := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "ex-offer-1", Card: "RTX 5090", Price: 0.25}},
	}
	f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:8000", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, f.now, f.say, false)
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick with unknown-rate worker: %v", err)
	}
	if len(rp.created) != 0 || len(exProv.rented) != 0 {
		t.Fatalf("tick MUST defer paid worker & examiner creates while worker rate is unknown: rp=%d exRent=%d", len(rp.created), len(exProv.rented))
	}

	// 3. Standalone `reconcileExaminerOnce` MUST also defer renting a paid examiner!
	if err := reconcileExaminerOnce(context.Background(), f); err == nil {
		t.Fatal("expected reconcileExaminerOnce to report incomplete hourly spend error")
	}
	if len(exProv.rented) != 0 {
		t.Fatalf("reconcileExaminerOnce MUST NOT rent examiner while live worker rate is unknown: exRent=%d", len(exProv.rented))
	}

	// 4. Once provider reports $0.21/h for pod-zero-rate:
	//    - under --max-hourly 0.30, $0.21 + $0.18 = $0.39 > $0.30 -> STILL blocked!
	//    - under --max-hourly 0.50, $0.21 + $0.18 = $0.39 <= $0.50 -> admitted cleanly!
	rp.pods["pod-zero-rate"].Cost = 0.21
	f.examiner = nil
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("cmdUp after rate recovered ($0.21 + $0.18 > $0.30): %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("expected $0.21 + $0.18 > $0.30 to stay blocked after rate recovery, created=%d", len(rp.created))
	}
	f.o.MaxHourly = 0.50
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("cmdUp after raising --max-hourly to $0.50: %v", err)
	}
	if len(rp.created) != 1 {
		t.Fatalf("expected 1 new pod created once rate recovered and headroom allowed, created=%d", len(rp.created))
	}
}

// Review 22 P2 #4: when `workers resolve --end` (or `examiner resolve --end`) hits a transient
// deletion failure, the outstanding termination MUST stay persisted against the exact contract ID
// so retrying the identical command retries deletion (never reporting success while live!), and
// `scale` ticks keep tearing it down even while the fleet still wants workers.
func TestReview22WorkersResolveEndPersistsFailedTerminationAcrossRetryAndScale(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 2)
	now := f.now()

	var deleteAttempt atomic.Int32
	var deletedIDs []string
	var mu sync.Mutex
	var failDelete atomic.Bool
	failDelete.Store(true)
	var alive atomic.Bool
	alive.Store(true)

	vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
			if !alive.Load() {
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				return
			}
			_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99881,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_total":0.22,"start_date":%d}],"next_token":null}`, now.Add(-5*time.Minute).Unix())))
		case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99881/":
			if !alive.Load() {
				http.NotFound(w, r)
				return
			}
			_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":{"id":99881,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_total":0.22,"start_date":%d}}`, now.Add(-5*time.Minute).Unix())))
		case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99881/":
			n := deleteAttempt.Add(1)
			mu.Lock()
			deletedIDs = append(deletedIDs, fmt.Sprintf("try%d:99881", n))
			mu.Unlock()
			if failDelete.Load() {
				w.WriteHeader(503)
				_, _ = w.Write([]byte(`{"msg":"temporary Vast 503"}`))
				return
			}
			alive.Store(false)
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{"success":true}`))
		case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
			_, _ = w.Write([]byte(`{"offers":[]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer vastSrv.Close()
	vm := newVast(vastSrv.URL, "vast-key")
	vm.a.sleep = func(context.Context, time.Duration) error { return nil }
	f.markets = []Market{vm}
	if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
		t.Fatal(err)
	}
	if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
		"p-vast-end": {ID: "p-vast-end", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.22, Created: now.Add(-5 * time.Minute)},
	}}); err != nil {
		t.Fatal(err)
	}

	// 1. First `workers resolve --end` hits transient 503 -> returns error and persists Terminating=true on vast:99881.
	if err := cmdWorkersResolve(context.Background(), f, true); err == nil {
		t.Fatal("expected error on first workers resolve --end when Vast DELETE returns 503")
	}
	l1, err := f.readLedger()
	if err != nil {
		t.Fatal(err)
	}
	rec := l1.Pods[ledgerKey("vast", "99881")]
	if rec == nil || !rec.Terminating || len(l1.Pending) != 0 {
		t.Fatalf("expected vast:99881 persisted with Terminating=true and Pending cleared, got pods=%+v pending=%+v", l1.Pods, l1.Pending)
	}

	// 2. Non-`--end` resolve MUST also return an error (never report "no pending" while Terminating!).
	if err := cmdWorkersResolve(context.Background(), f, false); err == nil {
		t.Fatal("expected workers resolve (without --end) to error while vast:99881 has an outstanding termination")
	}

	// 3. Even while the fleet WANTS workers (GradesWanted=4), `tick()` MUST still attempt teardown of vast:99881!
	st.work.Rounds = []WorkRound{{ID: "s3-o00051", Entries: 1, GradesWanted: 4, ExamAt: now.Unix()}}
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick while terminating worker still failing delete: %v", err)
	}
	if deleteAttempt.Load() < 2 {
		t.Fatalf("expected tick() to retry DELETE on terminating vast:99881 even while work wants GPUs, attempts=%d", deleteAttempt.Load())
	}

	// 4. Provider recovers -> identical retry of `workers resolve --end` MUST send DELETE, retire vast:99881, and succeed!
	failDelete.Store(false)
	prevAttempts := deleteAttempt.Load()
	if err := cmdWorkersResolve(context.Background(), f, true); err != nil {
		t.Fatalf("retry workers resolve --end after provider recovery: %v", err)
	}
	if deleteAttempt.Load() != prevAttempts+1 || alive.Load() {
		t.Fatalf("expected retry workers resolve --end to issue DELETE and terminate 99881, attempts=%d->%d alive=%v", prevAttempts, deleteAttempt.Load(), alive.Load())
	}
	l2, _ := f.readLedger()
	if len(l2.Pods) != 0 || len(l2.Pending) != 0 {
		t.Fatalf("expected clean fleet.json after retry succeeded, got pods=%+v pending=%+v", l2.Pods, l2.Pending)
	}

	// 5. Parity check: retrying `resolvePendingExaminer(..., end=true)` after transient EndExaminer failure
	//    MUST also retry EndExaminer on persisted Unresolved and succeed cleanly once provider recovers!
	exHome := t.TempDir()
	nowFn := func() time.Time { return now }
	if err := writeExaminerState(exHome, &examinerState{
		PendingRent: true, ReservedLabel: "stet-examiner-abc-s3-o00051-12345678",
		RoundID: "s3-o00051", APIKey: "k", CertPEM: "c", Price: 0.62, Created: now.Add(-5 * time.Minute),
	}); err != nil {
		t.Fatal(err)
	}
	exProv := &fakeExaminerProv{
		insts:  map[string]ExaminerInstance{"ex-retry-1": {ID: "ex-retry-1", Label: "stet-examiner-abc-s3-o00051-12345678", State: "running", Price: 0.62, Created: now.Add(-5 * time.Minute)}},
		endErr: map[string]error{"ex-retry-1": errors.New("Vast 503")},
	}
	if err := resolvePendingExaminer(context.Background(), exHome, exProv, nowFn, nil, false, true, "", nil); err == nil {
		t.Fatal("expected first resolvePendingExaminer --end to fail on 503")
	}
	exProv.endErr = nil
	if err := resolvePendingExaminer(context.Background(), exHome, exProv, nowFn, nil, false, true, "", nil); err != nil {
		t.Fatalf("retry resolvePendingExaminer --end after provider recovery: %v", err)
	}
	if len(exProv.ended) != 1 || exProv.ended[0] != "ex-retry-1" {
		t.Fatalf("expected retry resolvePendingExaminer --end to terminate ex-retry-1, ended=%v", exProv.ended)
	}
	if stAfter, err := readExaminerStateErr(exHome); err != nil || stAfter != nil {
		t.Fatalf("expected examiner.json cleared after retry succeeded, got %+v err=%v", stAfter, err)
	}

	// 6. Gate 4 P1 #2 + P3: when examiner.json holds BOTH InstanceID AND matching Unresolved entry
	//    (after Reconcile/EnforceTimeout failed teardown), `resolvePendingExaminer --end` MUST:
	//    (a) persist updated ObservedLiveAt on failure, and
	//    (b) clear InstanceID/APIKey/CertPEM/Price when EndExaminer succeeds so no phantom GPU or
	//        double spend remains!
	exHome2 := t.TempDir()
	t0 := now.Add(-15 * time.Minute)
	if err := writeExaminerState(exHome2, &examinerState{
		InstanceID: "inst-stuck", RoundID: "s3-o00052", APIKey: "secret", CertPEM: "cert", Price: 1.50,
		Created: t0, ObservedLiveAt: t0,
		Unresolved: []ExaminerInstance{{ID: "inst-stuck", State: "running", Price: 1.50, Created: t0, ObservedLiveAt: t0}},
	}); err != nil {
		t.Fatal(err)
	}
	exProv2 := &fakeExaminerProv{endErr: map[string]error{"inst-stuck": errors.New("Vast 503")}}
	if err := resolvePendingExaminer(context.Background(), exHome2, exProv2, nowFn, nil, false, true, "", nil); err == nil {
		t.Fatal("expected error while inst-stuck EndExaminer returns 503")
	}
	stFail, err := readExaminerStateErr(exHome2)
	if err != nil || stFail == nil || len(stFail.Unresolved) != 1 || !stFail.Unresolved[0].ObservedLiveAt.Equal(now) {
		t.Fatalf("expected ObservedLiveAt updated to %v on failure, got %+v err=%v", now, stFail, err)
	}
	exProv2.endErr = nil
	if err := resolvePendingExaminer(context.Background(), exHome2, exProv2, nowFn, nil, false, true, "", nil); err != nil {
		t.Fatalf("resolvePendingExaminer --end on active+unresolved inst-stuck: %v", err)
	}
	if stClear, err := readExaminerStateErr(exHome2); err != nil || stClear != nil {
		t.Fatalf("expected examiner.json completely cleared after inst-stuck ended (no lingering InstanceID!), got %+v err=%v", stClear, err)
	}
	if live, hourly, _, err := activeExaminerFromDisk(exHome2, now, 45*time.Minute, 1.50); err != nil || live != 0 || hourly != 0 {
		t.Fatalf("expected 0 live / $0/h after inst-stuck cleared, got live=%d hourly=%.2f err=%v", live, hourly, err)
	}

	// 7. Gate 4 P2 #3: when a worker key has BOTH an older healthy grading contract and a newer
	//    Terminating duplicate, look() MUST place the healthy contract on w.Rental so `down`
	//    (without --force) destroys ONLY the Terminating duplicate and spares the grading machine!
	rp2, st2 := newFakeRunPod(t), newFakeStet(t)
	f2, _ := testFleet(t, rp2, st2, 1)
	f2.now = func() time.Time { return now }
	st2.work.Machines = []Machine{{Handle: "stet-rp-01", Busy: "grade", LastSeen: now.Unix()}}
	rp2.pods["pod-healthy"] = &Pod{ID: "pod-healthy", Name: "stet-rp-01", Status: "RUNNING", Cost: 0.25, CreatedAt: now.Add(-10 * time.Minute)}
	rp2.pods["pod-term-dup"] = &Pod{ID: "pod-term-dup", Name: "stet-rp-01", Status: "RUNNING", Cost: 0.25, CreatedAt: now.Add(-1 * time.Minute)}
	if err := f2.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("runpod", "pod-healthy"):  {ID: "pod-healthy", Market: "runpod", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.25, Start: now.Add(-10 * time.Minute), Alive: now},
		ledgerKey("runpod", "pod-term-dup"): {ID: "pod-term-dup", Market: "runpod", Handle: "stet-rp-01", GPU: "RTX 4090", Cost: 0.25, Start: now.Add(-1 * time.Minute), Alive: now, Terminating: true},
	}}); err != nil {
		t.Fatal(err)
	}
	v2, err := f2.look(context.Background())
	if err != nil {
		t.Fatalf("look with healthy + terminating dup: %v", err)
	}
	if v2.Workers[0].Rental == nil || v2.Workers[0].Rental.ID != "pod-healthy" || len(v2.Workers[0].ExtraRentals) != 1 || v2.Workers[0].ExtraRentals[0].ID != "pod-term-dup" {
		t.Fatalf("expected healthy pod-healthy on w.Rental and terminating dup in ExtraRentals, got rental=%+v extra=%+v", v2.Workers[0].Rental, v2.Workers[0].ExtraRentals)
	}
	if err := cmdDown(context.Background(), f2, false, nil); err != nil {
		t.Fatalf("cmdDown without --force: %v", err)
	}
	if rp2.pods["pod-term-dup"] != nil || rp2.pods["pod-healthy"] == nil {
		t.Fatalf("cmdDown without --force MUST end ONLY pod-term-dup and spare actively grading pod-healthy! remaining pods=%+v", rp2.pods)
	}
}

// Review 23 P1 #4: `workers resolve` MUST NOT release a pending reservation on an inconclusive
// empty provider listing (which would allow `up 1` to admit a second worker past --max and
// --max-hourly while Vast's listing catches up). Manual release requires explicit `--clear ID`
// scoped strictly to the verified reservation and is refused if the contract is now listed.
func TestReview23WorkersResolveKeepsUnmatchedOnEmptyListing(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 2)
	f.o.MaxWorkers = 1
	f.o.MaxHourly = 0.30
	f.o.Cheapest = true
	f.o.Edits = false

	var vastListed atomic.Bool
	vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
			_, _ = w.Write([]byte(`{"offers":[{"id":8801,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.15,"dph_total":0.15,"storage_cost":0,"inet_down_cost":0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
		case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
			_, _ = w.Write([]byte(`{"success":true}`)) // ambiguous 200 without new_contract
		case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
			if !vastListed.Load() {
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				return
			}
			_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99801,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_total":0.15,"start_date":%d}],"next_token":null}`, f.now().Unix())))
		default:
			http.NotFound(w, r)
		}
	}))
	defer vastSrv.Close()
	vm := newVast(vastSrv.URL, "vast-key")
	vm.a.sleep = func(context.Context, time.Duration) error { return nil }
	f.markets = append(f.markets, vm)
	if err := (&Arming{Armed: map[string]Armed{"runpod": {}, "vast": {At: 1}}}).save(f.o.Home); err != nil {
		t.Fatal(err)
	}

	// 1. Ambiguous Vast create reserves slot and $0.15/h.
	if err := cmdUp(context.Background(), f, 1); err == nil {
		t.Fatal("expected error from ambiguous Vast create")
	}
	l1, err := f.readLedger()
	if err != nil || len(l1.Pending) != 1 {
		t.Fatalf("expected 1 pending reservation, got %+v err=%v", l1, err)
	}
	var resID string
	for id := range l1.Pending {
		resID = id
	}

	// 2. Running `workers resolve` while Vast returns empty listing MUST keep the reservation!
	if err := cmdWorkersResolve(context.Background(), f, false); err == nil {
		t.Fatal("expected workers resolve to return error when pending reservation is unlisted")
	}
	l2, _ := f.readLedger()
	if l2.Pending[resID] == nil {
		t.Fatalf("workers resolve cleared pending reservation %s on inconclusive empty listing!", resID)
	}

	// 3. Subsequent `up 1` MUST still be blocked (0 RunPod rentals created under --max 1 --max-hourly 0.30).
	if err := cmdUp(context.Background(), f, 1); err != nil {
		t.Fatalf("up 1 while reservation held: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("up 1 admitted RunPod worker past held reservation! rp.created=%d", len(rp.created))
	}

	// 4. Once Vast lists contract 99801, `--clear resID` MUST refuse (live contract present!),
	//    while normal `workers resolve` adopts it cleanly at $0.15/h.
	vastListed.Store(true)
	if err := cmdWorkersResolve(context.Background(), f, false, resID); err == nil {
		t.Fatal("expected --clear refused once provider lists matching contract 99801")
	}
	if err := cmdWorkersResolve(context.Background(), f, false); err != nil {
		t.Fatalf("workers resolve adopting 99801: %v", err)
	}
	v, err := f.look(context.Background())
	if err != nil {
		t.Fatalf("look after adopt: %v", err)
	}
	if v.liveWorkerCount() != 1 || math.Abs(v.Hourly-0.15) > 1e-6 {
		t.Fatalf("expected exactly 1 live worker at $0.15/h, got live=%d hourly=%.4f", v.liveWorkerCount(), v.Hourly)
	}

	// 5. Explicit `--clear <id>` clears ONLY the named unlisted reservation and preserves others!
	l3, _ := f.readLedger()
	l3.Pending["p-keep"] = &pendingRent{ID: "p-keep", Market: "vast", Handle: "stet-rp-02", GPU: "RTX 4090", Cost: 0.15, Created: f.now()}
	l3.Pending["p-drop"] = &pendingRent{ID: "p-drop", Market: "vast", Handle: "stet-rp-02", GPU: "RTX 4090", Cost: 0.15, Created: f.now()}
	if err := f.writeLedger(l3); err != nil {
		t.Fatal(err)
	}
	if err := cmdWorkersResolve(context.Background(), f, false, "p-drop"); err == nil {
		t.Fatal("expected error because p-keep is still unlisted")
	}
	l4, _ := f.readLedger()
	if l4.Pending["p-drop"] != nil || l4.Pending["p-keep"] == nil {
		t.Fatalf("--clear p-drop MUST release ONLY p-drop and keep p-keep, got %+v", l4.Pending)
	}
}

// Review 23 P2 #5: when an active examiner reserved at $0.62/h is later reported by its provider
// at a higher rate ($0.80/h), Reconcile MUST persist $0.80/h to examiner.json and update
// ActiveSnapshot so BOTH `tick()` and `up 1` block a $0.20/h worker under a $0.85/h cap.
func TestReview23HigherObservedExaminerRateReachesWorkerAdmission(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	// fakeRunPod offers a $0.18/h RTX 3080 Ti (12 GB community): fits with $0.62/h ($0.80 <= $0.85)
	// but NOT with the higher observed $0.80/h ($0.98 > $0.85)!
	f, _ := testFleet(t, rp, st, 2)
	f.o.Cloud = "COMMUNITY"
	f.o.MaxWorkers = 2
	f.o.MaxHourly = 0.85
	f.o.DailyBudget = 50.0
	f.o.Edits = false
	now := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)
	f.now = func() time.Time { return now }
	st.work.Rounds = []WorkRound{{ID: "s3-o00077", Entries: 1, GradesWanted: 1, ExamAt: 0}}

	prov := &fakeExaminerProv{
		insts: map[string]ExaminerInstance{
			"ex-5090": {
				ID: "ex-5090", Label: "stet-examiner-test-s3-o00077-12345678",
				State: "running", Price: 0.80, Created: now.Add(-5 * time.Minute),
			},
		},
	}
	ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, prov, f.now, f.say, false)
	ex.owner = "test"
	if err := writeExaminerState(f.o.Home, &examinerState{
		InstanceID: "ex-5090", RoundID: "s3-o00077", APIKey: "secret-key", CertPEM: "cert-pem",
		Price: 0.62, Created: now.Add(-5 * time.Minute), ObservedLiveAt: now.Add(-5 * time.Minute),
	}); err != nil {
		t.Fatal(err)
	}
	f.examiner = ex

	// 1. tick() reconciles examiner (observing $0.80/h) BEFORE worker admission -> MUST persist $0.80/h
	//    and refuse to rent the $0.20/h worker under $0.85/h cap!
	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("tick() admitted $0.20/h worker past $0.80/h observed examiner under $0.85/h cap! created=%d", len(rp.created))
	}
	stDisk, err := readExaminerStateErr(f.o.Home)
	if err != nil || stDisk == nil || math.Abs(stDisk.Price-0.80) > 1e-6 {
		t.Fatalf("expected examiner.json persisted with higher observed rate $0.80/h, got %+v err=%v", stDisk, err)
	}
	if live, hourly, _, err := ex.ActiveSnapshot(now); err != nil || live != 1 || math.Abs(hourly-0.80) > 1e-6 {
		t.Fatalf("expected ActiveSnapshot live=1 hourly=$0.80, got live=%d hourly=%.4f err=%v", live, hourly, err)
	}

	// 2. A fresh CLI process (`up 1` with f.examiner == nil reading examiner.json from disk) MUST
	//    also see $0.80/h and refuse to admit the $0.20/h worker under $0.85/h cap!
	fCLI, _ := testFleet(t, rp, st, 2)
	fCLI.o.Home = f.o.Home
	fCLI.o.Cloud = "COMMUNITY"
	fCLI.o.MaxWorkers = 2
	fCLI.o.MaxHourly = 0.85
	fCLI.o.DailyBudget = 50.0
	fCLI.o.Edits = false
	fCLI.now = f.now
	if err := fCLI.loadKeys(); err != nil {
		t.Fatal(err)
	}
	if err := cmdUp(context.Background(), fCLI, 1); err != nil {
		t.Fatalf("up 1: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("CLI up 1 admitted $0.20/h worker past $0.80/h persisted examiner rate! created=%d", len(rp.created))
	}
	vCLI, err := fCLI.look(context.Background())
	if err != nil {
		t.Fatalf("look CLI: %v", err)
	}
	if vCLI.ExaminerLive != 1 || math.Abs(vCLI.ExaminerHourly-0.80) > 1e-6 || math.Abs(vCLI.Hourly-0.80) > 1e-6 {
		t.Fatalf("expected CLI view to show $0.80/h examiner, got live=%d exHourly=%.4f totalHourly=%.4f", vCLI.ExaminerLive, vCLI.ExaminerHourly, vCLI.Hourly)
	}
}

// Review 23 P2 #6: a Vast.ai offer with $0.40/h compute + $0.06/h disk + $0.03/h transfer ($0.49/h)
// MUST NOT lose its known storage/transfer cost components when Vast later returns a base-only
// listing (dph_base=0.40, dph_total=0), including across fresh Fleet / ledger reloads.
func TestReview23BaseOnlyVastListingPreservesWorkerStorageCostsAcrossReload(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	// fakeRunPod offers a $0.18/h RTX 3080 Ti: fits with eroded $0.40/h ($0.58 <= $0.62)
	// but NOT with preserved $0.49/h ($0.67 > $0.62)!

	now := time.Date(2026, 7, 1, 13, 0, 0, 0, time.UTC)
	var basePrice atomic.Value
	basePrice.Store(0.40)
	var rented atomic.Bool
	// 35 GB graderDisk * storage_cost / 720 = 0.06 => storage_cost = 0.06 * 720 / 35 = 1.2342857142857142
	// 6 GB grader download * inet_down_cost / 1h = 0.03 => inet_down_cost = 0.005
	vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
			_, _ = w.Write([]byte(`{"offers":[{"id":9101,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.40,"dph_total":0.46,"storage_cost":1.2342857142857142,"inet_down_cost":0.005,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
		case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
			rented.Store(true)
			_, _ = w.Write([]byte(`{"success":true,"new_contract":99101}`))
		case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
			if !rented.Load() {
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				return
			}
			bp := basePrice.Load().(float64)
			// Base-only listing: dph_total omitted (0), only dph_base supplied!
			_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99101,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":%.4f,"dph_total":0,"start_date":%d}],"next_token":null}`, bp, now.Unix())))
		default:
			http.NotFound(w, r)
		}
	}))
	defer vastSrv.Close()

	makeFleet := func(home string) *Fleet {
		f, _ := testFleet(t, rp, st, 0)
		f.o.Home = home
		f.o.Cloud = "COMMUNITY"
		f.o.MaxPrice = 1.00
		f.o.MinCUDA = "13.0"
		f.o.MinGPUMemory = 12
		f.o.MinCPU = 4
		f.o.MinRAM = 16
		f.o.Disk = 120
		f.o.Edits = false
		f.o.Cheapest = true
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 0.62
		f.o.DailyBudget = 50
		f.now = func() time.Time { return now }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		return f
	}

	home := t.TempDir()
	f1 := makeFleet(home)
	if _, err := f1.addKeys(2, "stet-rp"); err != nil {
		t.Fatal(err)
	}
	for _, k := range f1.keys {
		st.workers[k.Public] = true
		st.handles[k.Public] = k.Handle
	}
	if err := (&Arming{Armed: map[string]Armed{"runpod": {}, "vast": {At: 1}}}).save(home); err != nil {
		t.Fatal(err)
	}

	// 1. Rent the Vast offer ($0.40 base + $0.06 disk + $0.03 transfer = $0.49/h) explicitly on Vast.
	f1.o.Market = "vast"
	if err := cmdUp(context.Background(), f1, 1); err != nil {
		t.Fatalf("rent Vast offer: %v", err)
	}
	f1.o.Market = ""
	l1, err := f1.readLedger()
	if err != nil {
		t.Fatal(err)
	}
	rec1 := l1.Pods[ledgerKey("vast", "99101")]
	if rec1 == nil || math.Abs(rec1.Cost-0.49) > 1e-4 || math.Abs(rec1.DiskCost-0.06) > 1e-4 || math.Abs(rec1.TransferCost-0.03) > 1e-4 {
		t.Fatalf("expected persisted Cost=0.49 DiskCost=0.06 TransferCost=0.03, got %+v", rec1)
	}

	// 2. Reload a FRESH Fleet from disk (simulating restart / new CLI command) while Vast returns
	//    ONLY dph_base=0.40 (dph_total=0) -> MUST preserve $0.49/h and block $0.20/h RunPod worker!
	f2 := makeFleet(home)
	if err := f2.loadKeys(); err != nil {
		t.Fatal(err)
	}
	v2, err := f2.look(context.Background())
	if err != nil {
		t.Fatalf("look after reload on base-only Vast listing: %v", err)
	}
	if v2.hourlyUnknown() || math.Abs(v2.Hourly-0.49) > 1e-4 {
		t.Fatalf("expected $0.49/h preserved across reload on base-only listing, got hourly=%.4f unknown=%v", v2.Hourly, v2.UnknownRateKeys)
	}
	if err := cmdUp(context.Background(), f2, 1); err != nil {
		t.Fatalf("up 1 under $0.62/h cap: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("base-only Vast listing eroded worker cost and admitted $0.20/h worker under $0.62/h cap! rp.created=%d", len(rp.created))
	}

	// 3. If base-only listing later reports a HIGHER dph_base ($0.50), known disk + transfer ($0.09)
	//    still add cleanly -> $0.59/h!
	basePrice.Store(0.50)
	v3, err := f2.look(context.Background())
	if err != nil {
		t.Fatalf("look with raised base-only rate: %v", err)
	}
	if math.Abs(v3.Hourly-0.59) > 1e-4 {
		t.Fatalf("expected $0.50 base + $0.06 disk + $0.03 transfer = $0.59/h, got %.4f", v3.Hourly)
	}

	// 4. An untracked Vast worker discovered on an EMPTY ledger with ONLY dph_base=0.40 (dph_total=0,
	//    unknown disk cost) MUST fail closed as incomplete hourly spend and refuse new paid rentals!
	emptyHome := t.TempDir()
	f3 := makeFleet(emptyHome)
	if _, err := f3.addKeys(2, "stet-rp"); err != nil {
		t.Fatal(err)
	}
	for _, k := range f3.keys {
		st.workers[k.Public] = true
		st.handles[k.Public] = k.Handle
	}
	if err := (&Arming{Armed: map[string]Armed{"runpod": {}, "vast": {At: 1}}}).save(emptyHome); err != nil {
		t.Fatal(err)
	}
	basePrice.Store(0.40)
	vEmpty, err := f3.look(context.Background())
	if err != nil {
		t.Fatalf("look on empty ledger with base-only listing: %v", err)
	}
	if !vEmpty.hourlyUnknown() {
		t.Fatalf("untracked base-only Vast worker with unknown disk cost MUST mark hourlyUnknown(), got hourly=%.4f", vEmpty.Hourly)
	}
	f3.o.MaxHourly = 1.00
	if err := cmdUp(context.Background(), f3, 1); err != nil {
		t.Fatalf("up 1 with untracked partial rate: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("untracked base-only Vast worker MUST fail closed and block new paid rentals! rp.created=%d", len(rp.created))
	}
}

// Gate 4 P1 #1, P2 #3, P2 #6, P2 #7:
//  1. A stopped Vast worker reporting disk-only dph_total=0.06 MUST NOT overwrite historical GPU
//     rate ($1.50/h) downward and wipe accrued daily spend.
//  2. Compute-only dph_total without dph_base MUST NOT lower a known worker rate or oscillate
//     across full vs base-only listings.
//  3. ProbeIfBooting raising in-memory examiner price MUST survive ActiveSnapshot / reloadState.
//  4. Examiner DiskCost ($0.20/h for 80 GB) MUST be added when Vast later reports a higher
//     base-only dph_base listing ($1.10/h -> $1.30/h).
func TestReview23Gate4SpendAndRatePreservation(t *testing.T) {
	now := time.Date(2026, 7, 1, 16, 0, 0, 0, time.UTC)

	t.Run("stopped_worker_disk_only_listing_preserves_historical_gpu_spend", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":77701,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, now.Add(-4*time.Hour).Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer vastSrv.Close()
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return now }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "77701"): {
				ID: "77701", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Start: now.Add(-4 * time.Hour), Alive: now, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look on stopped worker: %v", err)
		}
		rec := v.Ledger.Pods[ledgerKey("vast", "77701")]
		if rec == nil || math.Abs(rec.Cost-1.50) > 1e-6 {
			t.Fatalf("stopped disk-only listing MUST preserve historical $1.50/h Cost, got %+v", rec)
		}
		if math.Abs(v.Today-6.00) > 0.01 {
			t.Fatalf("expected 4h * $1.50/h = $6.00 daily spend preserved, got $%.2f", v.Today)
		}
	})

	t.Run("compute_only_dph_total_does_not_lower_or_oscillate_rate", func(t *testing.T) {
		r := &podRecord{Cost: 0.49, DiskCost: 0.06, TransferCost: 0.03}
		p1 := &Rental{Market: "vast", ID: "1", Price: 0.40, PartialRate: false}
		reconcileRentalRate(r, p1)
		if math.Abs(r.Cost-0.49) > 1e-6 || math.Abs(p1.Price-0.49) > 1e-6 {
			t.Fatalf("compute-only dph_total=0.40 lowered rate: r.Cost=%.4f p.Price=%.4f, want 0.49", r.Cost, p1.Price)
		}
		p2 := &Rental{Market: "vast", ID: "1", Price: 0.46, BasePrice: 0.40, DiskCost: 0.06, PartialRate: false}
		reconcileRentalRate(r, p2)
		if math.Abs(r.Cost-0.49) > 1e-6 || math.Abs(p2.Price-0.49) > 1e-6 {
			t.Fatalf("dph_total=0.46 omitting transfer lowered rate: r.Cost=%.4f p.Price=%.4f, want 0.49", r.Cost, p2.Price)
		}
	})

	t.Run("probe_if_booting_higher_price_survives_active_snapshot_reload", func(t *testing.T) {
		home := t.TempDir()
		prov := &fakeExaminerProv{
			insts: map[string]ExaminerInstance{
				"ex-boot": {ID: "ex-boot", Label: "stet-examiner-test-s3-o00088-12345678", State: "starting", Price: 1.40, Created: now.Add(-2 * time.Minute)},
			},
		}
		if err := writeExaminerState(home, &examinerState{
			InstanceID: "ex-boot", RoundID: "s3-o00088", APIKey: "k", CertPEM: "c",
			Price: 0.80, Created: now.Add(-2 * time.Minute), ObservedLiveAt: now.Add(-2 * time.Minute),
		}); err != nil {
			t.Fatal(err)
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, prov, func() time.Time { return now }, nil, false)
		ex.owner = "test"
		if err := ex.ensureLoaded(); err != nil {
			t.Fatal(err)
		}
		ex.ProbeIfBooting(context.Background())
		live, hourly, _, err := ex.ActiveSnapshot(now)
		if err != nil || live != 1 || math.Abs(hourly-1.40) > 1e-6 {
			t.Fatalf("ActiveSnapshot after ProbeIfBooting MUST retain raised $1.40/h (not wipe back to disk $0.80/h), got live=%d hourly=%.4f err=%v", live, hourly, err)
		}
		// ActiveSnapshot MUST NOT set e.dirty = true on a ProbeIfBooting price raise (so peer
		// teardown detection via diskMatchesSaved stays active!).
		ex.mu.RLock()
		isDirty := ex.dirty
		ex.mu.RUnlock()
		if isDirty {
			t.Fatal("ActiveSnapshot/reloadState(false) MUST leave e.dirty=false on in-memory ProbeIfBooting price raise")
		}
		// Subsequent Reconcile MUST flush the raised $1.40/h to examiner.json on disk so CLI processes see it too!
		work := &Work{Rounds: []WorkRound{{ID: "s3-o00088", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(context.Background(), work, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50}); err != nil {
			t.Fatalf("Reconcile after ProbeIfBooting: %v", err)
		}
		stDisk, err := readExaminerStateErr(home)
		if err != nil || stDisk == nil || math.Abs(stDisk.Price-1.40) > 1e-6 {
			t.Fatalf("Reconcile after ProbeIfBooting MUST flush $1.40/h to examiner.json on disk, got %+v err=%v", stDisk, err)
		}
	})

	t.Run("examiner_vast_storage_cost_added_on_higher_base_only_listing", func(t *testing.T) {
		home := t.TempDir()
		// Offer: dph_base=$0.80 + 80 GB * $1.80/GB-mo / 720 ($0.20/h) = $1.00/h.
		// Listing later returns higher base-only dph_base=$1.10, dph_total=0 -> MUST compute $1.30/h!
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":601,"gpu_name":"RTX 5090","num_gpus":1,"dph_base":0.80,"dph_total":1.00,"storage_cost":1.80,"cuda_max_good":13.2,"inet_down":2000}]}`))
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":60101,"label":"stet-examiner-test-s3-o00089-12345678","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":1.10,"dph_total":0,"start_date":%d}],"next_token":null}`, now.Add(-5*time.Minute).Unix())))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		offers, err := vm.ExaminerOffers(context.Background(), 1.50)
		if err != nil || len(offers) != 1 || math.Abs(offers[0].Price-1.00) > 1e-6 || math.Abs(offers[0].DiskCost-0.20) > 1e-6 {
			t.Fatalf("expected offer Price=1.00 DiskCost=0.20, got %+v err=%v", offers, err)
		}
		if err := writeExaminerState(home, &examinerState{
			InstanceID: "60101", RoundID: "s3-o00089", APIKey: "k", CertPEM: "c",
			Price: offers[0].Price, DiskCost: offers[0].DiskCost, Created: now.Add(-5 * time.Minute),
		}); err != nil {
			t.Fatal(err)
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return now }, nil, false)
		ex.owner = "test"
		work := &Work{Rounds: []WorkRound{{ID: "s3-o00089", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(context.Background(), work, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50}); err != nil {
			t.Fatalf("Reconcile: %v", err)
		}
		stDisk, err := readExaminerStateErr(home)
		if err != nil || stDisk == nil || math.Abs(stDisk.Price-1.30) > 1e-4 {
			t.Fatalf("expected examiner.json raised to $1.10 base + $0.20 disk = $1.30/h, got %+v err=%v", stDisk, err)
		}
	})
}

// Review 24 P1 #2: when Clore /cancel_order fails (e.g. HTTP 503) and /my_orders temporarily omits
// the order, cloreMarket.End MUST NOT treat omission as proof of cancellation. The terminating
// record MUST remain in fleet.json across ledger reload so when order 701 reappears active, the
// fleet still tracks ownership, enforces worker/hourly caps, and retires it only after /cancel_order
// succeeds or /my_orders positively lists order 701 as expired.
func TestReview24FailedCloreCancelKeepsRecordAcrossOmissionAndReload(t *testing.T) {
	rp, st := newFakeRunPod(t), newFakeStet(t)
	now := time.Date(2026, 7, 1, 14, 0, 0, 0, time.UTC)

	var cancelStatus atomic.Int32
	cancelStatus.Store(503)
	var ordersJSON atomic.Value
	ordersJSON.Store(`{"code":0,"orders":[]}`)

	cloreSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/my_orders":
			_, _ = w.Write([]byte(ordersJSON.Load().(string)))
		case "/cancel_order":
			if st := cancelStatus.Load(); st != 200 {
				http.Error(w, "service unavailable", int(st))
				return
			}
			_, _ = w.Write([]byte(`{"code":0}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer cloreSrv.Close()

	home := t.TempDir()
	makeFleet := func() *Fleet {
		f, _ := testFleet(t, rp, st, 0)
		f.o.Home = home
		f.o.MaxWorkers = 1
		f.o.MaxHourly = 1.00
		f.o.DailyBudget = 50
		f.o.Edits = false
		f.now = func() time.Time { return now }
		cm := newClore(cloreSrv.URL, "clore-key")
		cm.sleep = func(context.Context, time.Duration) error { return nil }
		cm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{cm}
		return f
	}

	f1 := makeFleet()
	if _, err := f1.addKeys(2, "stet-rp"); err != nil {
		t.Fatal(err)
	}
	for _, k := range f1.keys {
		st.workers[k.Public] = true
		st.handles[k.Public] = k.Handle
	}
	if err := f1.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("clore", "701"): {
			ID: "701", Market: "clore", Handle: "stet-rp-01", Host: "111", GPU: "RTX 4090",
			Cost: 0.25, Start: now.Add(-30 * time.Minute), Alive: now.Add(-1 * time.Minute),
			Tracked: true, Terminating: true, Why: "idle",
		},
	}}); err != nil {
		t.Fatal(err)
	}

	// 1. /cancel_order 503 + empty /my_orders MUST return an error and keep clore:701 persisted.
	if err := cmdWorkersResolve(context.Background(), f1, true); err == nil {
		t.Fatal("expected cmdWorkersResolve --end to fail when /cancel_order returns 503 and /my_orders omits 701")
	}
	l1, err := f1.readLedger()
	if err != nil {
		t.Fatal(err)
	}
	if rec := l1.Pods[ledgerKey("clore", "701")]; rec == nil || !rec.Terminating {
		t.Fatalf("clore:701 MUST remain persisted and terminating in fleet.json, got %+v", l1.Pods)
	}

	// 2. Reload a FRESH Fleet from disk and have order 701 reappear active in /my_orders.
	ordersJSON.Store(fmt.Sprintf(`{"code":0,"orders":[
		{"id":701,"si":111,"ct":%d,"price":4.8,"currency":"USD-Blockchain","expired":false,"specs":{"gpu":"1x NVIDIA GeForce RTX 4090"}}
	]}`, now.Add(-30*time.Minute).Unix()))
	f2 := makeFleet()
	if err := f2.loadKeys(); err != nil {
		t.Fatal(err)
	}
	v2, err := f2.look(context.Background())
	if err != nil {
		t.Fatalf("look after reload: %v", err)
	}
	if v2.liveWorkerCount() != 1 || v2.Hourly < 0.20 {
		t.Fatalf("reappeared Clore order 701 MUST remain owned and counted (1 worker, >=$0.21/h), got live=%d hourly=%.4f", v2.liveWorkerCount(), v2.Hourly)
	}
	if v2.Ledger.Pods[ledgerKey("clore", "701")] == nil {
		t.Fatalf("expected clore:701 still in ledger after reload, got %+v", v2.Ledger.Pods)
	}
	// Under MaxWorkers=1, up MUST NOT rent a replacement while clore:701 is still tracked.
	f2.markets = append(f2.markets, newRunPodMarket(newRunPod(rp.srv.URL, "rp-key"), &f2.o.Cloud))
	if err := (&Arming{Armed: map[string]Armed{"runpod": {}, "clore": {At: 1}}}).save(home); err != nil {
		t.Fatal(err)
	}
	if err := cmdUp(context.Background(), f2, 1); err != nil {
		t.Fatalf("cmdUp under MaxWorkers=1: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("reappeared clore:701 MUST block replacement rental under --max 1, got rp.created=%d", len(rp.created))
	}

	// 3. Positive confirmation: /cancel_order still 503, but /my_orders explicitly lists 701 as expired:true -> retires cleanly!
	ordersJSON.Store(fmt.Sprintf(`{"code":0,"orders":[
		{"id":701,"si":111,"ct":%d,"price":4.8,"currency":"USD-Blockchain","expired":true,"specs":{"gpu":"1x NVIDIA GeForce RTX 4090"}}
	]}`, now.Add(-30*time.Minute).Unix()))
	if err := cmdWorkersResolve(context.Background(), f2, true); err != nil {
		t.Fatalf("expected positive expired:true confirmation to retire clore:701, got %v", err)
	}
	l3, err := f2.readLedger()
	if err != nil {
		t.Fatal(err)
	}
	if len(l3.Pods) != 0 {
		t.Fatalf("expected clore:701 retired after positive expired:true confirmation, got %+v", l3.Pods)
	}

	// 4. Successful /cancel_order (code 0) retires cleanly as well.
	if err := f2.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("clore", "702"): {
			ID: "702", Market: "clore", Handle: "stet-rp-01", Host: "112", GPU: "RTX 4090",
			Cost: 0.25, Start: now.Add(-10 * time.Minute), Alive: now, Tracked: true, Terminating: true, Why: "idle",
		},
	}}); err != nil {
		t.Fatal(err)
	}
	cancelStatus.Store(200)
	if err := cmdWorkersResolve(context.Background(), f2, true); err != nil {
		t.Fatalf("expected successful /cancel_order to retire clore:702, got %v", err)
	}
	l4, _ := f2.readLedger()
	if len(l4.Pods) != 0 {
		t.Fatalf("expected clore:702 retired after /cancel_order code 0, got %+v", l4.Pods)
	}
}

// Review 24 P2 #3: a stopped Vast worker with an attached disk MUST release its GPU slot
// immediately while continuing to accrue its storage rate in BOTH daily spend and hourly rate,
// across restarts, UTC midnight boundaries, examiner budget reconciliation, and after deletion in
// spent.jsonl.
func TestReview24StoppedVastWorkerDiskBillingInBothLimits(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)
	stopAt := t0.Add(4 * time.Hour)     // 16:00 UTC (ran 4h @ $1.50/h = $6.00)
	curNow := stopAt.Add(1 * time.Hour) // 17:00 UTC (stopped 1h @ $0.06/h = $0.06)

	rp, st := newFakeRunPod(t), newFakeStet(t)

	var deleted atomic.Bool
	var listingMode atomic.Value
	listingMode.Store("full_stopped") // "full_stopped" | "dph_only_stopped"
	vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
			if deleted.Load() {
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				return
			}
			if listingMode.Load().(string) == "dph_only_stopped" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":88001,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"start_date":%d}],"next_token":null}`, t0.Unix())))
				return
			}
			_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":88001,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
		case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/88001/":
			deleted.Store(true)
			_, _ = w.Write([]byte(`{"success":true}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer vastSrv.Close()

	home := t.TempDir()
	makeFleet := func(clock func() time.Time) *Fleet {
		f, _ := testFleet(t, rp, st, 0)
		f.o.Home = home
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 0.22 // cheapest fake RunPod offer is $0.18/h: $0.06 + $0.18 = $0.24 > $0.22
		f.o.DailyBudget = 50
		f.o.Edits = false
		f.o.Cheapest = true
		f.o.Cloud = "COMMUNITY"
		f.o.MaxPrice = 1.00
		f.now = clock
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		return f
	}

	// Observe the stop at stopAt (16:00 UTC) so the 4h running segment ($6.00) closes at first
	// confirmed stop, then advance 1h to curNow (17:00 UTC) for 1h of stopped disk ($0.06).
	fStop := makeFleet(func() time.Time { return stopAt })
	if _, err := fStop.addKeys(2, "stet-rp"); err != nil {
		t.Fatal(err)
	}
	for _, k := range fStop.keys {
		st.workers[k.Public] = true
		st.handles[k.Public] = k.Handle
	}
	if err := (&Arming{Armed: map[string]Armed{"runpod": {}, "vast": {At: 1}}}).save(home); err != nil {
		t.Fatal(err)
	}
	if err := fStop.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("vast", "88001"): {
			ID: "88001", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
			Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: stopAt, Tracked: true,
		},
	}}); err != nil {
		t.Fatal(err)
	}
	if _, err := fStop.look(context.Background()); err != nil {
		t.Fatalf("look at stopAt: %v", err)
	}

	f1 := makeFleet(func() time.Time { return curNow })
	if err := f1.loadKeys(); err != nil {
		t.Fatal(err)
	}

	// 1. After 4h live ($6.00) + 1h stopped ($0.06): liveWorkerCount==0 (GPU slot released!),
	//    Hourly==$0.06/h, Today==$6.06!
	v1, err := f1.look(context.Background())
	if err != nil {
		t.Fatalf("look: %v", err)
	}
	if v1.liveWorkerCount() != 0 {
		t.Fatalf("stopped worker MUST release its GPU slot immediately, got live=%d", v1.liveWorkerCount())
	}
	if math.Abs(v1.Hourly-0.06) > 1e-6 {
		t.Fatalf("expected stopped worker disk rate $0.06/h in v.Hourly, got %.6f", v1.Hourly)
	}
	if math.Abs(v1.Today-6.06) > 1e-4 {
		t.Fatalf("expected 4h*$1.50 + 1h*$0.06 = $6.06 today, got %.4f", v1.Today)
	}

	// 2. Hourly cap ($0.22) blocks a $0.18/h worker while stopped disk ($0.06/h) is attached ($0.24 > $0.22).
	if err := cmdUp(context.Background(), f1, 1); err != nil {
		t.Fatalf("cmdUp hourly cap check: %v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("stopped worker disk rate ($0.06/h) + $0.18/h MUST exceed $0.22/h cap, got rp.created=%d", len(rp.created))
	}

	// 3. Daily cap ($6.05) blocks a new worker because $6.06 >= $6.05.
	f1.o.MaxHourly = 5.00
	f1.o.DailyBudget = 6.05
	if err := cmdUp(context.Background(), f1, 1); err == nil || !strings.Contains(err.Error(), "$6.06") {
		t.Fatalf("expected cmdUp daily budget refusal mentioning $6.06, got err=%v", err)
	}
	if len(rp.created) != 0 {
		t.Fatalf("stopped worker accrued spend ($6.06) MUST block under $6.05 daily budget, got rp.created=%d", len(rp.created))
	}

	// 4. Examiner budget reconciliation includes stopped disk rate ($0.06/h) and spend ($6.06),
	//    while releasing the GPU worker slot (LiveWorkers == 0).
	st.work.Rounds = []WorkRound{{ID: "s3-o00090", Entries: 1, ExamAt: 0}}
	exProv := &fakeExaminerProv{
		offers: []ExaminerOffer{{ID: "off-ex", Card: "RTX 5090", Price: 0.46, DiskCost: 0.05}},
	}
	f1.o.MaxHourly = 0.50
	f1.o.DailyBudget = 50
	f1.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.00}, home, exProv, func() time.Time { return curNow }, nil, false)
	f1.examiner.owner = "test"
	if err := reconcileExaminerOnce(context.Background(), f1); err != nil {
		t.Fatalf("reconcileExaminerOnce: %v", err)
	}
	if len(exProv.rented) != 0 {
		t.Fatalf("reconcileExaminerOnce MUST include stopped disk $0.06/h and block $0.46/h examiner under $0.50/h cap, got rented=%d", len(exProv.rented))
	}

	// 5. Across a fresh Fleet reload 1h later (18:00 UTC, 2h stopped): Today=$6.12, Hourly=$0.06.
	f2 := makeFleet(func() time.Time { return stopAt.Add(2 * time.Hour) })
	if err := f2.loadKeys(); err != nil {
		t.Fatal(err)
	}
	v2, err := f2.look(context.Background())
	if err != nil {
		t.Fatalf("look after reload: %v", err)
	}
	if math.Abs(v2.Hourly-0.06) > 1e-6 || math.Abs(v2.Today-6.12) > 1e-4 {
		t.Fatalf("after reload (2h stopped): want hourly=0.06 today=6.12, got hourly=%.4f today=%.4f", v2.Hourly, v2.Today)
	}

	// 6. Across a UTC midnight boundary (2026-07-02 02:00 UTC): Day 2 accrues ONLY the 2h of
	//    stopped disk ($0.12), not Day 1's GPU compute, and Hourly stays $0.06/h.
	day2 := time.Date(2026, 7, 2, 2, 0, 0, 0, time.UTC)
	f3 := makeFleet(func() time.Time { return day2 })
	if err := f3.loadKeys(); err != nil {
		t.Fatal(err)
	}
	v3, err := f3.look(context.Background())
	if err != nil {
		t.Fatalf("look across UTC midnight: %v", err)
	}
	if math.Abs(v3.Hourly-0.06) > 1e-6 || math.Abs(v3.Today-0.12) > 1e-4 {
		t.Fatalf("across UTC midnight (2h stopped on day 2): want hourly=0.06 today=0.12, got hourly=%.4f today=%.4f", v3.Hourly, v3.Today)
	}

	// 7. Successful deletion at T0+5h (17:00 UTC) drops v.Hourly to $0.00 AND persists full $6.06
	//    (4h GPU + 1h disk) into spent.jsonl!
	f4 := makeFleet(func() time.Time { return curNow })
	if err := f4.loadKeys(); err != nil {
		t.Fatal(err)
	}
	v4, err := f4.look(context.Background())
	if err != nil {
		t.Fatalf("look before delete: %v", err)
	}
	if err := f4.end(context.Background(), v4, []Ending{{Worker: v4.Workers[0], Rental: v4.Workers[0].Rental, Why: "stopped"}}); err != nil {
		t.Fatalf("f.end stopped worker: %v", err)
	}
	if v4.Hourly > 1e-6 {
		t.Fatalf("deleting stopped worker MUST subtract its $0.06/h disk rate from v.Hourly, got %.6f", v4.Hourly)
	}
	lAfter, err := f4.readLedger()
	if err != nil {
		t.Fatal(err)
	}
	spentAfter, err := f4.spent(lAfter, startOfDay(curNow))
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(spentAfter-6.06) > 1e-4 {
		t.Fatalf("spent.jsonl after deleting stopped worker MUST preserve full $6.06 (4h GPU + 1h disk), got %.4f", spentAfter)
	}

	// 8. Even when Vast omits storage_cost/disk_space and reports only stopped dph_total=0.06
	//    on a legacy record with DiskCost=0, vastInstanceRental captures $0.06/h disk billing.
	deleted.Store(false)
	listingMode.Store("dph_only_stopped")
	home2 := t.TempDir()
	f5, _ := testFleet(t, rp, st, 1)
	f5.o.Home = home2
	f5.now = func() time.Time { return stopAt }
	vm5 := newVast(vastSrv.URL, "vast-key")
	vm5.a.sleep = func(context.Context, time.Duration) error { return nil }
	f5.markets = []Market{vm5}
	if err := f5.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("vast", "88001"): {
			ID: "88001", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
			Cost: 1.50, DiskCost: 0, Start: t0, Alive: stopAt, Tracked: true,
		},
	}}); err != nil {
		t.Fatal(err)
	}
	if _, err := f5.look(context.Background()); err != nil {
		t.Fatalf("look dph-only stopped at stopAt: %v", err)
	}
	f5.now = func() time.Time { return curNow }
	v5, err := f5.look(context.Background())
	if err != nil {
		t.Fatalf("look dph-only stopped: %v", err)
	}
	if math.Abs(v5.Hourly-0.06) > 1e-6 || math.Abs(v5.Today-6.06) > 1e-4 {
		t.Fatalf("dph-only stopped Vast listing MUST capture $0.06/h disk rate and $6.06 today, got hourly=%.4f today=%.4f", v5.Hourly, v5.Today)
	}
}

// Review 24 Gate 4 regressions:
//  1. A worker originally tracked with PartialCost=true ($1.50/h) that later stops with a disk-only
//     listing ($0.06/h) MUST preserve its historical $1.50/h GPU rate and $6.06 daily spend.
//  2. Resolving a stopped pending worker create via `workers resolve --end` MUST record stopped
//     disk spend from start through now in spent.jsonl (not zero it out with endAt=start).
//  3. A stopped Vast listing that retains static dph_base ($1.44) while reporting lowered
//     dph_total ($0.06) or dph_total=dph_base+disk ($1.50) without storage_cost/disk_space MUST
//     still extract the $0.06/h DiskCost.
func TestReview24Gate4StoppedBillingEdgeCases(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 10, 0, 0, 0, time.UTC)
	stopAt := t0.Add(4 * time.Hour)
	now := stopAt.Add(1 * time.Hour) // 15:00 UTC

	t.Run("partial_cost_worker_stopping_preserves_historical_gpu_rate", func(t *testing.T) {
		r := &podRecord{
			ID: "99101", Market: "vast", Handle: "stet-rp-01",
			Cost: 1.50, DiskCost: 0.06, PartialCost: true,
			Start: t0, Alive: stopAt, Tracked: true,
		}
		p := &Rental{Market: "vast", ID: "99101", State: "stopped", Price: 0.06, DiskCost: 0.06, PartialRate: false}
		reconcileRentalRate(r, p)
		r.markStopped(stopAt)
		r.End = now
		if math.Abs(r.Cost-1.50) > 1e-6 || !r.PartialCost {
			t.Fatalf("stopped disk-only listing MUST preserve Cost=1.50 and PartialCost=true, got %+v", r)
		}
		if got := r.dollarsBetween(startOfDay(now), now); math.Abs(got-6.06) > 1e-4 {
			t.Fatalf("expected 4h*$1.50 + 1h*$0.06 = $6.06, got %.4f", got)
		}
	})

	t.Run("workers_resolve_end_on_stopped_pending_create_records_disk_spend", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":88501,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/88501/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return stopAt } // 4h after t0
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-stopped-vast": {
				ID: "p-stopped-vast", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Created: t0,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if err := cmdWorkersResolve(context.Background(), f, true); err != nil {
			t.Fatalf("cmdWorkersResolve --end: %v", err)
		}
		if !deleted.Load() {
			t.Fatal("expected stopped pending Vast instance deleted")
		}
		l, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		spent, err := f.spent(l, startOfDay(stopAt))
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(spent-6.00) > 1e-4 {
			t.Fatalf("expected 4h * $1.50/h = $6.00 conservative accrual preserved through first confirmed stop in spent.jsonl, got %.4f", spent)
		}
	})

	t.Run("stopped_vast_with_retained_dph_base_extracts_disk_cost", func(t *testing.T) {
		exited := "exited"
		// 1. Retained static dph_base=1.44 while dph_total lowered to disk-only 0.06 (no storage_cost/disk_space).
		r1 := vastInstanceRental(vastInstance{
			ID: 88601, ActualStatus: &exited, IntendedStatus: "stopped", CurState: "stopped",
			DPHBase: 1.44, DPHTotal: 0.06, StartDate: float64(t0.Unix()),
		})
		if math.Abs(r1.DiskCost-0.06) > 1e-6 {
			t.Fatalf("expected DiskCost=0.06 when dph_total(0.06) < dph_base(1.44), got %.6f", r1.DiskCost)
		}
		// 2. Retained static dph_base=1.44 while dph_total=1.50 carries 0.06 storage delta.
		r2 := vastInstanceRental(vastInstance{
			ID: 88602, ActualStatus: &exited, IntendedStatus: "stopped", CurState: "stopped",
			DPHBase: 1.44, DPHTotal: 1.50, StartDate: float64(t0.Unix()),
		})
		if math.Abs(r2.DiskCost-0.06) > 1e-6 {
			t.Fatalf("expected DiskCost=0.06 from dph_total(1.50)-dph_base(1.44), got %.6f", r2.DiskCost)
		}
		// 3. Free storage (dph_total == dph_base == 1.44) keeps DiskCost=0.
		r3 := vastInstanceRental(vastInstance{
			ID: 88603, ActualStatus: &exited, IntendedStatus: "stopped", CurState: "stopped",
			DPHBase: 1.44, DPHTotal: 1.44, StartDate: float64(t0.Unix()),
		})
		if r3.DiskCost != 0 {
			t.Fatalf("expected DiskCost=0 when dph_total == dph_base, got %.6f", r3.DiskCost)
		}
	})

	t.Run("reconcile_rental_rate_idempotent_with_transfer_and_partial_cost", func(t *testing.T) {
		// 1. Stopped worker with PartialCost=true and TransferCost=0.03 reconciled repeatedly on
		//    the same *Rental (as f.note + f.look do) MUST NOT inflate r.Cost beyond 1.50!
		rStopped := &podRecord{
			ID: "99201", Market: "vast", Handle: "stet-rp-01",
			Cost: 1.50, DiskCost: 0.06, TransferCost: 0.03, PartialCost: true, Stopped: true,
			Start: t0, Alive: stopAt, StoppedAt: stopAt,
		}
		pStopped := &Rental{Market: "vast", ID: "99201", State: "stopped", Price: 0.06, DiskCost: 0.06, PartialRate: false}
		for range 5 {
			reconcileRentalRate(rStopped, pStopped)
		}
		if math.Abs(rStopped.Cost-1.50) > 1e-6 || math.Abs(pStopped.Price-1.50) > 1e-6 {
			t.Fatalf("stopped partial+transfer reconcile inflated cost: r.Cost=%.6f p.Price=%.6f, want 1.50", rStopped.Cost, pStopped.Price)
		}

		// 2. Live worker with PartialCost=true and TransferCost=0.03 seeing base-only listing
		//    (1.44 + 0.06 disk + 0.03 transfer = 1.53) MUST stay 1.53 across repeated calls and
		//    across recordedRental round-trips!
		rLive := &podRecord{
			ID: "99202", Market: "vast", Handle: "stet-rp-01",
			Cost: 0, DiskCost: 0.06, TransferCost: 0.03, PartialCost: true,
			Start: t0, Alive: now,
		}
		pLive := &Rental{Market: "vast", ID: "99202", State: "running", Price: 1.44, BasePrice: 1.44, PartialRate: true}
		for range 5 {
			reconcileRentalRate(rLive, pLive)
		}
		recCopy := recordedRental(rLive, "as recorded")
		for range 3 {
			reconcileRentalRate(rLive, &recCopy)
		}
		if math.Abs(rLive.Cost-1.53) > 1e-6 || math.Abs(pLive.Price-1.53) > 1e-6 || math.Abs(recCopy.Price-1.53) > 1e-6 {
			t.Fatalf("live partial+transfer reconcile inflated cost: r.Cost=%.6f p.Price=%.6f rec.Price=%.6f, want 1.53", rLive.Cost, pLive.Price, recCopy.Price)
		}
	})
}

// Review 25 P1 #1: adopting or resolving a pending worker create whose first observed provider
// listing is stopped (with no provider stop time) MUST preserve the conservative compute-rate
// accrual reserved while pending up through the first confirmed stop, then accrue disk storage
// from that observation forward, so recovering a stopped worker can never reopen an exhausted
// daily budget. Covers both automatic adoption (f.look) and manual adoption / teardown
// (`workers resolve` / `workers resolve --end`).
func TestReview25StoppedPendingAdoptionPreservesDailyBudget(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)
	obsAt := t0.Add(2 * time.Hour)  // 14:00 UTC: 2h reserved @ $1.50/h = $3.00
	laterAt := obsAt.Add(time.Hour) // 15:00 UTC: +1h confirmed stopped @ $0.06/h = $3.06

	newVastStoppedServer := func(t *testing.T, deleted *atomic.Bool) *httptest.Server {
		t.Helper()
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99301,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99301/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
	}

	t.Run("automatic_adoption_via_look_does_not_reopen_daily_budget", func(t *testing.T) {
		var deleted atomic.Bool
		vastSrv := newVastStoppedServer(t, &deleted)
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		curNow := obsAt
		f, _ := testFleet(t, rp, st, 2)
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 5.00
		f.o.DailyBudget = 2.95 // already exhausted by $3.00 pending accrual
		f.o.Edits = false
		f.now = func() time.Time { return curNow }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		if err := (&Arming{Armed: map[string]Armed{"runpod": {}, "vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}
		if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-vast-stopped": {
				ID: "p-vast-stopped", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Created: t0,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		// Automatic adoption at 14:00 MUST keep Today == $3.00 (not $0.12!) and Hourly == $0.06/h.
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look: %v", err)
		}
		if len(v.Ledger.Pending) != 0 || v.Ledger.Pods[ledgerKey("vast", "99301")] == nil {
			t.Fatalf("expected pending Vast worker adopted into l.Pods, got pending=%+v pods=%+v", v.Ledger.Pending, v.Ledger.Pods)
		}
		if math.Abs(v.Today-3.00) > 1e-4 {
			t.Fatalf("automatic adoption reopened daily budget: got Today=$%.4f, want $3.00", v.Today)
		}
		if math.Abs(v.Hourly-0.06) > 1e-6 || v.liveWorkerCount() != 0 {
			t.Fatalf("expected Hourly=$0.06/h and 0 GPU slots after stopped adoption, got hourly=%.4f live=%d", v.Hourly, v.liveWorkerCount())
		}
		// Budget gate MUST still refuse new paid workers under $2.95 daily budget.
		if err := cmdUp(context.Background(), f, 1); err == nil || !strings.Contains(err.Error(), "$3.00") {
			t.Fatalf("expected daily budget refusal mentioning $3.00, got err=%v", err)
		}
		if len(rp.created) != 0 {
			t.Fatalf("daily budget gate admitted new worker after stopped adoption: rp.created=%d", len(rp.created))
		}
		// One hour later (15:00), disk billing adds $0.06 -> $3.06 total.
		curNow = laterAt
		v2, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look +1h: %v", err)
		}
		if math.Abs(v2.Today-3.06) > 1e-4 {
			t.Fatalf("expected $3.00 + 1h*$0.06 = $3.06 after 1h stopped, got $%.4f", v2.Today)
		}
	})

	t.Run("manual_workers_resolve_adopt_and_end_preserve_accrual", func(t *testing.T) {
		// 1. Manual adoption (`workers resolve` without --end) preserves $3.00 at 14:00 and $3.06 at 15:00.
		var deleted1 atomic.Bool
		vastSrv1 := newVastStoppedServer(t, &deleted1)
		defer vastSrv1.Close()

		rp1, st1 := newFakeRunPod(t), newFakeStet(t)
		curNow := obsAt
		f1, _ := testFleet(t, rp1, st1, 1)
		f1.now = func() time.Time { return curNow }
		vm1 := newVast(vastSrv1.URL, "vast-key")
		vm1.a.sleep = func(context.Context, time.Duration) error { return nil }
		f1.markets = []Market{vm1}
		if err := f1.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-resolve-adopt": {
				ID: "p-resolve-adopt", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Created: t0,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if err := cmdWorkersResolve(context.Background(), f1, false); err != nil {
			t.Fatalf("workers resolve (adopt): %v", err)
		}
		l1, err := f1.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if sp, err := f1.spent(l1, startOfDay(curNow)); err != nil || math.Abs(sp-3.00) > 1e-4 {
			t.Fatalf("manual adoption spend: want $3.00, got $%.4f (err=%v)", sp, err)
		}
		curNow = laterAt
		if sp, err := f1.spent(l1, startOfDay(curNow)); err != nil || math.Abs(sp-3.06) > 1e-4 {
			t.Fatalf("manual adoption +1h stopped spend: want $3.06, got $%.4f (err=%v)", sp, err)
		}

		// 2. Manual teardown (`workers resolve --end`) records $3.00 in spent.jsonl (not $0.12!).
		var deleted2 atomic.Bool
		vastSrv2 := newVastStoppedServer(t, &deleted2)
		defer vastSrv2.Close()

		rp2, st2 := newFakeRunPod(t), newFakeStet(t)
		f2, _ := testFleet(t, rp2, st2, 1)
		f2.now = func() time.Time { return obsAt }
		vm2 := newVast(vastSrv2.URL, "vast-key")
		vm2.a.sleep = func(context.Context, time.Duration) error { return nil }
		f2.markets = []Market{vm2}
		if err := f2.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-resolve-end": {
				ID: "p-resolve-end", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Created: t0,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if err := cmdWorkersResolve(context.Background(), f2, true); err != nil {
			t.Fatalf("workers resolve --end: %v", err)
		}
		if !deleted2.Load() {
			t.Fatal("expected stopped Vast instance deleted")
		}
		l2, err := f2.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if sp, err := f2.spent(l2, startOfDay(obsAt)); err != nil || math.Abs(sp-3.00) > 1e-4 {
			t.Fatalf("workers resolve --end spend: want $3.00, got $%.4f (err=%v)", sp, err)
		}
	})
}

// Review 25 P2 #2: interrupting the fleet.json write AFTER a terminal row was appended to
// spent.jsonl MUST NOT double-count spend either on restart before retry OR after retrying
// retirement (both via `workers resolve --end` and via scale reconciliation `f.note`), and MUST
// preserve the first confirmed end time and emit only one terminal row per contract ID.
func TestReview25IdempotentRetirementAcrossFailedLedgerWrite(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)
	endAt := t0.Add(2 * time.Hour)  // 14:00 UTC: 2h * $1.50/h = $3.00
	retryAt := endAt.Add(time.Hour) // 15:00 UTC: 1h later on retry

	countSpentLines := func(t *testing.T, path string) []podRecord {
		t.Helper()
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read spent.jsonl: %v", err)
		}
		var out []podRecord
		for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
			if strings.TrimSpace(line) == "" {
				continue
			}
			var r podRecord
			if err := json.Unmarshal([]byte(line), &r); err != nil {
				t.Fatalf("unmarshal spent line %q: %v", line, err)
			}
			out = append(out, r)
		}
		return out
	}

	t.Run("workers_resolve_end_interrupted_ledger_write", func(t *testing.T) {
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99401/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99401/":
				if deleted.Load() {
					http.NotFound(w, r)
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":{"id":99401,"label":"stet-rp-01","actual_status":"running","dph_total":1.50,"start_date":%d}}`, t0.Unix())))
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		home := t.TempDir()
		makeFleet := func(now time.Time) *Fleet {
			f, _ := testFleet(t, rp, st, 0)
			f.o.Home = home
			f.now = func() time.Time { return now }
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			return f
		}

		f1 := makeFleet(endAt)
		if _, err := f1.addKeys(1, "stet-rp"); err != nil {
			t.Fatal(err)
		}
		if err := f1.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99401"): {
				ID: "99401", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, Start: t0, Alive: endAt, Tracked: true, Terminating: true, Why: "idle",
			},
		}}); err != nil {
			t.Fatal(err)
		}
		// Block only fleet.json atomic write (by placing a directory at fleet.json.tmp) while
		// lock and spent.jsonl remain writable, simulating a ledger-commit failure right after
		// provider deletion and spent.jsonl append succeed.
		ledgerTmp := filepath.Join(home, "fleet.json.tmp")
		if err := os.Mkdir(ledgerTmp, 0o700); err != nil {
			t.Fatal(err)
		}

		err := cmdWorkersResolve(context.Background(), f1, true)
		if err == nil {
			t.Fatal("expected cmdWorkersResolve --end to fail when fleet.json write is blocked")
		}
		if err := os.Remove(ledgerTmp); err != nil {
			t.Fatal(err)
		}
		if !deleted.Load() {
			t.Fatal("expected provider delete to have completed before failed ledger write")
		}

		// Restart from saved fleet.json 1h later (before retry): ledger STILL has 99401, yet
		// restart daily spend MUST stay $3.00 (no double-count, no extra 1h drift!).
		f2 := makeFleet(retryAt)
		if err := f2.loadKeys(); err != nil {
			t.Fatal(err)
		}
		lBefore, err := f2.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if lBefore.Pods[ledgerKey("vast", "99401")] == nil {
			t.Fatal("expected stale fleet.json to still hold vast:99401 before retry")
		}
		if sp, err := f2.spent(lBefore, startOfDay(retryAt)); err != nil || math.Abs(sp-3.00) > 1e-4 {
			t.Fatalf("restart total before retry: want $3.00, got $%.4f (err=%v)", sp, err)
		}

		// Retry `workers resolve --end` at 15:00: provider returns 404 (absent), retirement clears
		// fleet.json WITHOUT appending a duplicate row and preserving first confirmed End (14:00)!
		if err := cmdWorkersResolve(context.Background(), f2, true); err != nil {
			t.Fatalf("retry cmdWorkersResolve --end: %v", err)
		}
		lAfter, err := f2.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if len(lAfter.Pods) != 0 {
			t.Fatalf("expected fleet.json cleared after retry, got %+v", lAfter.Pods)
		}
		if sp, err := f2.spent(lAfter, startOfDay(retryAt)); err != nil || math.Abs(sp-3.00) > 1e-4 {
			t.Fatalf("total after retry: want $3.00, got $%.4f (err=%v)", sp, err)
		}
		rows := countSpentLines(t, f2.spentLog())
		if len(rows) != 1 || !rows[0].End.Equal(endAt) {
			t.Fatalf("expected exactly 1 terminal row preserving first End=%v, got %d rows: %+v", endAt, len(rows), rows)
		}
	})

	t.Run("scale_reconciliation_interrupted_ledger_write", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99402/":
				http.NotFound(w, r)
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		home := t.TempDir()
		makeFleet := func(now time.Time) *Fleet {
			f, _ := testFleet(t, rp, st, 0)
			f.o.Home = home
			f.now = func() time.Time { return now }
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			return f
		}

		f1 := makeFleet(endAt)
		if _, err := f1.addKeys(1, "stet-rp"); err != nil {
			t.Fatal(err)
		}
		if err := f1.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99402"): {
				ID: "99402", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, Start: t0, Alive: endAt, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		ledgerTmp := filepath.Join(home, "fleet.json.tmp")
		if err := os.Mkdir(ledgerTmp, 0o700); err != nil {
			t.Fatal(err)
		}

		if _, err := f1.look(context.Background()); err == nil {
			t.Fatal("expected f.look to fail when fleet.json write is blocked after retireGone")
		}
		if err := os.Remove(ledgerTmp); err != nil {
			t.Fatal(err)
		}

		// Restart at 15:00: check restart total before retry, then run f.look (scale reconciliation).
		f2 := makeFleet(retryAt)
		if err := f2.loadKeys(); err != nil {
			t.Fatal(err)
		}
		lBefore, err := f2.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if sp, err := f2.spent(lBefore, startOfDay(retryAt)); err != nil || math.Abs(sp-3.00) > 1e-4 {
			t.Fatalf("scale restart total before retry: want $3.00, got $%.4f (err=%v)", sp, err)
		}
		v2, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("retry f.look: %v", err)
		}
		if len(v2.Ledger.Pods) != 0 || math.Abs(v2.Today-3.00) > 1e-4 {
			t.Fatalf("scale retry: want 0 pods and Today=$3.00, got pods=%+v today=%.4f", v2.Ledger.Pods, v2.Today)
		}
		rows := countSpentLines(t, f2.spentLog())
		if len(rows) != 1 || !rows[0].End.Equal(endAt) {
			t.Fatalf("scale retry: expected 1 terminal row with End=%v, got %d rows: %+v", endAt, len(rows), rows)
		}
	})
}

// Review 25 P2 #3: resuming a previously stopped worker (including after a controller restart and
// across a UTC midnight boundary) MUST preserve earlier completed running and stopped billing
// intervals instead of repricing earlier stopped hours at the compute rate.
func TestReview25ResumedWorkerPreservesStoppedSegmentsAcrossReloadAndMidnight(t *testing.T) {
	t.Run("same_day_stop_reload_resume_retire", func(t *testing.T) {
		t0 := time.Date(2026, 7, 1, 10, 0, 0, 0, time.UTC)
		tStop := t0.Add(1 * time.Hour)   // 11:00: 1h running @ $1.50 = $1.50
		tResume := t0.Add(3 * time.Hour) // 13:00: 2h stopped @ $0.06 = $0.12 -> $1.62
		tEnd := t0.Add(4 * time.Hour)    // 14:00: +1h running @ $1.50 = $1.50 -> $3.12

		var mode atomic.Value
		mode.Store("stopped")
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				if mode.Load().(string) == "stopped" {
					_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99501,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99501,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99501/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		home := t.TempDir()
		makeFleet := func(now time.Time) *Fleet {
			f, _ := testFleet(t, rp, st, 0)
			f.o.Home = home
			f.now = func() time.Time { return now }
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			return f
		}

		// 1. Observe stopped at tStop (11:00 -> $1.50), then still stopped at 13:00 (+2h*$0.06 = $1.62).
		f0 := makeFleet(tStop)
		if _, err := f0.addKeys(1, "stet-rp"); err != nil {
			t.Fatal(err)
		}
		if err := f0.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99501"): {
				ID: "99501", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: tStop, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if _, err := f0.look(context.Background()); err != nil {
			t.Fatalf("look stopped at tStop: %v", err)
		}
		f1 := makeFleet(tResume)
		if err := f1.loadKeys(); err != nil {
			t.Fatal(err)
		}
		v1, err := f1.look(context.Background())
		if err != nil {
			t.Fatalf("look stopped: %v", err)
		}
		if math.Abs(v1.Today-1.62) > 1e-4 {
			t.Fatalf("stopped total at 13:00: want $1.62, got $%.4f", v1.Today)
		}

		// 2. Restart controller from disk at 13:00; instance is now running -> MUST stay $1.62 (NOT $4.50!).
		mode.Store("running")
		f2 := makeFleet(tResume)
		if err := f2.loadKeys(); err != nil {
			t.Fatal(err)
		}
		v2, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("look resumed at 13:00: %v", err)
		}
		if math.Abs(v2.Today-1.62) > 1e-4 {
			t.Fatalf("resumed total at 13:00 repriced stopped hours: want $1.62, got $%.4f", v2.Today)
		}

		// 3. One hour later (14:00): +1h running @ $1.50 = $3.12 (NOT $6.00!).
		f3 := makeFleet(tEnd)
		if err := f3.loadKeys(); err != nil {
			t.Fatal(err)
		}
		v3, err := f3.look(context.Background())
		if err != nil {
			t.Fatalf("look resumed +1h at 14:00: %v", err)
		}
		if math.Abs(v3.Today-3.12) > 1e-4 {
			t.Fatalf("resumed +1h total at 14:00: want $3.12, got $%.4f", v3.Today)
		}

		// 4. Retire at 14:00 -> spent.jsonl preserves $3.12!
		if err := f3.end(context.Background(), v3, []Ending{{Worker: v3.Workers[0], Rental: v3.Workers[0].Rental, Why: "idle"}}); err != nil {
			t.Fatalf("end resumed worker: %v", err)
		}
		lAfter, err := f3.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if sp, err := f3.spent(lAfter, startOfDay(tEnd)); err != nil || math.Abs(sp-3.12) > 1e-4 {
			t.Fatalf("retired resumed spend: want $3.12, got $%.4f (err=%v)", sp, err)
		}
	})

	t.Run("across_utc_midnight_stop_reload_resume_retire", func(t *testing.T) {
		// Day 1: 21:00-22:00 running ($1.50), 22:00-24:00 stopped ($0.12) -> Day 1 = $1.62.
		// Day 2: 00:00-01:00 stopped ($0.06), 01:00-02:00 running ($1.50) -> Day 2 = $1.56.
		t0 := time.Date(2026, 7, 1, 21, 0, 0, 0, time.UTC)
		tStop := time.Date(2026, 7, 1, 22, 0, 0, 0, time.UTC)
		tObsStop := time.Date(2026, 7, 1, 23, 0, 0, 0, time.UTC)
		tResume := time.Date(2026, 7, 2, 1, 0, 0, 0, time.UTC)
		tEnd := time.Date(2026, 7, 2, 2, 0, 0, 0, time.UTC)

		var mode atomic.Value
		mode.Store("stopped")
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				if mode.Load().(string) == "stopped" {
					_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99502,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99502,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99502/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		home := t.TempDir()
		makeFleet := func(now time.Time) *Fleet {
			f, _ := testFleet(t, rp, st, 0)
			f.o.Home = home
			f.now = func() time.Time { return now }
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			return f
		}

		f0 := makeFleet(tStop)
		if _, err := f0.addKeys(1, "stet-rp"); err != nil {
			t.Fatal(err)
		}
		if err := f0.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99502"): {
				ID: "99502", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: tStop, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if _, err := f0.look(context.Background()); err != nil {
			t.Fatalf("look stopped at tStop: %v", err)
		}
		f1 := makeFleet(tObsStop)
		if err := f1.loadKeys(); err != nil {
			t.Fatal(err)
		}
		if _, err := f1.look(context.Background()); err != nil {
			t.Fatalf("look stopped day 1: %v", err)
		}

		// Confirm stopped through 01:00 UTC on Day 2 (so 22:00..01:00 is confirmed storage), then
		// reload on Day 2 at 01:00 UTC when worker resumes: Day 2 spend MUST be 1h * $0.06 = $0.06!
		f1b := makeFleet(tResume)
		if err := f1b.loadKeys(); err != nil {
			t.Fatal(err)
		}
		if _, err := f1b.look(context.Background()); err != nil {
			t.Fatalf("look confirmed stopped day 2 01:00: %v", err)
		}
		mode.Store("running")
		f2 := makeFleet(tResume)
		if err := f2.loadKeys(); err != nil {
			t.Fatal(err)
		}
		v2, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("look resumed day 2 01:00: %v", err)
		}
		if math.Abs(v2.Today-0.06) > 1e-4 {
			t.Fatalf("day 2 spend on resume at 01:00: want $0.06, got $%.4f", v2.Today)
		}

		// At Day 2 02:00 UTC (+1h running @ $1.50) -> Day 2 spend = $0.06 + $1.50 = $1.56!
		f3 := makeFleet(tEnd)
		if err := f3.loadKeys(); err != nil {
			t.Fatal(err)
		}
		v3, err := f3.look(context.Background())
		if err != nil {
			t.Fatalf("look resumed day 2 02:00: %v", err)
		}
		if math.Abs(v3.Today-1.56) > 1e-4 {
			t.Fatalf("day 2 spend at 02:00: want $1.56, got $%.4f", v3.Today)
		}
		if err := f3.end(context.Background(), v3, []Ending{{Worker: v3.Workers[0], Rental: v3.Workers[0].Rental, Why: "idle"}}); err != nil {
			t.Fatalf("retire across midnight: %v", err)
		}
		lAfter, err := f3.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if spDay2, err := f3.spent(lAfter, startOfDay(tEnd)); err != nil || math.Abs(spDay2-1.56) > 1e-4 {
			t.Fatalf("retired day 2 spend: want $1.56, got $%.4f (err=%v)", spDay2, err)
		}
		if spBoth, err := f3.spent(lAfter, startOfDay(t0)); err != nil || math.Abs(spBoth-3.18) > 1e-4 {
			t.Fatalf("retired 2-day total spend: want $3.18 (2h*$1.50 + 3h*$0.06), got $%.4f (err=%v)", spBoth, err)
		}
	})
}

// Review 25 Gate 4 regressions:
//  1. Already-retired l.Pods (e.g. Clore order after post-spent.jsonl ledger write failure) MUST
//     clear cleanly in f.note / cmdWorkersResolve / reconcileExaminerOnce without permanent zombie
//     lockout, bogus "gone" events, or re-cancellation errors.
//  2. Examiner snapshotFromState MUST skip InstanceID/Unresolved already present in spent.jsonl
//     so a failed examiner.json clear cannot double-count spend, GPU slots, or hourly rate.
//  3. Pending adoption MUST keep earlier pr.Created when p.Created > pr.Created, and Vast
//     start_date==0 MUST yield zero time.Time{} (not 1970-01-01).
//  4. cmdWorkersResolve --dry-run and real run MUST prune already-retired pending reservations
//     without double-processing them or demanding credentials for unneeded markets.
func TestReview25Gate4ConvergenceEdgeCases(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 10, 0, 0, 0, time.UTC)
	tEnd := t0.Add(2 * time.Hour) // 12:00 UTC

	t.Run("clore_already_retired_pod_clears_without_zombie_lockout", func(t *testing.T) {
		cloreSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/my_orders":
				_, _ = w.Write([]byte(`{"code":0,"orders":[]}`))
			case "/cancel_order":
				http.Error(w, "gone", http.StatusServiceUnavailable)
			default:
				http.NotFound(w, r)
			}
		}))
		defer cloreSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return tEnd.Add(time.Hour) }
		cm := newClore(cloreSrv.URL, "clore-key")
		cm.sleep = func(context.Context, time.Duration) error { return nil }
		cm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{cm}

		// Simulate state after spent.jsonl succeeded and writeLedger failed: clore:701 in BOTH.
		retiredRec := podRecord{
			ID: "701", Market: "clore", Handle: "stet-rp-01", Host: "111", GPU: "RTX 4090",
			Cost: 1.50, Start: t0, Alive: tEnd, End: tEnd, Tracked: true, Terminating: true,
		}
		rawLine, _ := json.Marshal(retiredRec)
		if err := os.WriteFile(f.spentLog(), append(rawLine, '\n'), 0o600); err != nil {
			t.Fatal(err)
		}
		staleCopy := retiredRec
		staleCopy.End = time.Time{}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{ledgerKey("clore", "701"): &staleCopy}}); err != nil {
			t.Fatal(err)
		}

		// 1. cmdWorkersResolve --end MUST clear stale clore:701 cleanly without failing on 503 cancel.
		if err := cmdWorkersResolve(context.Background(), f, true); err != nil {
			t.Fatalf("cmdWorkersResolve --end on already-retired Clore order: %v", err)
		}
		l1, _ := f.readLedger()
		if len(l1.Pods) != 0 {
			t.Fatalf("expected stale clore:701 cleared from fleet.json, got %+v", l1.Pods)
		}

		// 2. Same via f.look() (scale path): clears stale clore:701 with 0 live workers, $0/h, $3.00 today!
		staleCopy2 := staleCopy
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{ledgerKey("clore", "701"): &staleCopy2}}); err != nil {
			t.Fatal(err)
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("f.look on already-retired Clore order: %v", err)
		}
		if v.liveWorkerCount() != 0 || v.Hourly > 1e-6 || math.Abs(v.Today-3.00) > 1e-4 || len(v.Ledger.Pods) != 0 {
			t.Fatalf("expected stale Clore order cleared cleanly (0 live, $0/h, $3.00 today), got live=%d hourly=%.4f today=%.4f pods=%+v",
				v.liveWorkerCount(), v.Hourly, v.Today, v.Ledger.Pods)
		}
	})

	t.Run("examiner_snapshot_skips_instances_already_in_spent_jsonl", func(t *testing.T) {
		home := t.TempDir()
		r1 := podRecord{ID: "ex-ret-1", Market: "vast", For: "examiner", Cost: 1.50, Start: t0, End: tEnd}
		r2 := podRecord{ID: "ex-ret-2", Market: "vast", For: "examiner", Cost: 1.00, Start: t0, End: tEnd}
		if err := appendExaminerSpend(filepath.Join(home, "spent.jsonl"), r1); err != nil {
			t.Fatal(err)
		}
		if err := appendExaminerSpend(filepath.Join(home, "spent.jsonl"), r2); err != nil {
			t.Fatal(err)
		}
		if err := writeExaminerState(home, &examinerState{
			InstanceID: "ex-ret-1", RoundID: "s3-o00099", Price: 1.50, Created: t0, ObservedLiveAt: tEnd,
			Unresolved: []ExaminerInstance{{ID: "ex-ret-2", Price: 1.00, Created: t0, ObservedLiveAt: tEnd}},
		}); err != nil {
			t.Fatal(err)
		}
		live, hourly, accrued, err := activeExaminerFromDisk(home, tEnd.Add(time.Hour), 45*time.Minute, 1.50)
		if err != nil {
			t.Fatalf("activeExaminerFromDisk: %v", err)
		}
		if live != 0 || hourly != 0 || accrued != 0 {
			t.Fatalf("expected already-retired examiner instances skipped (0, 0, 0), got live=%d hourly=%.4f accrued=%.4f", live, hourly, accrued)
		}
	})

	t.Run("pending_adoption_keeps_earlier_created_and_vast_zero_start_date_is_zero_time", func(t *testing.T) {
		exited := "exited"
		rZero := vastInstanceRental(vastInstance{ID: 77, ActualStatus: &exited, CurState: "stopped", StartDate: 0})
		if !rZero.Created.IsZero() {
			t.Fatalf("Vast start_date==0 MUST yield zero Created time, got %v", rZero.Created)
		}

		// Provider reports p.Created = 11:30 (1.5h later than pr.Created = 10:00) while now = 12:00.
		lateStart := t0.Add(90 * time.Minute)
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99601,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, lateStart.Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer vastSrv.Close()
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return tEnd }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-late-start": {ID: "p-late-start", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090", Cost: 1.50, DiskCost: 0.06, Created: t0},
		}}); err != nil {
			t.Fatal(err)
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look: %v", err)
		}
		if math.Abs(v.Today-3.00) > 1e-4 {
			t.Fatalf("late p.Created must not reopen reserved daily spend: want $3.00, got $%.4f", v.Today)
		}
	})

	t.Run("workers_resolve_dry_run_and_clear_skip_unneeded_markets_for_retired_pending", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return tEnd }
		f.markets = nil // NO credentials for Clore!
		f.off = map[string]string{"clore": "no key"}

		retired := podRecord{
			ID: "709", Market: "clore", Handle: "stet-rp-01", PendingID: "p-clore-ret",
			Cost: 1.50, Start: t0, Alive: tEnd, End: tEnd, Tracked: true,
		}
		raw, _ := json.Marshal(retired)
		if err := os.WriteFile(f.spentLog(), append(raw, '\n'), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-clore-ret": {ID: "p-clore-ret", Market: "clore", Handle: "stet-rp-01", Cost: 1.50, Created: t0},
		}}); err != nil {
			t.Fatal(err)
		}
		// Dry-run MUST succeed without re-processing p-clore-ret or demanding Clore credentials.
		f.o.DryRun = true
		if err := cmdWorkersResolve(context.Background(), f, true); err != nil {
			t.Fatalf("dry-run on already-retired pending create failed: %v", err)
		}
		// Real run MUST clear p-clore-ret cleanly without demanding Clore credentials.
		f.o.DryRun = false
		if err := cmdWorkersResolve(context.Background(), f, true); err != nil {
			t.Fatalf("real run on already-retired pending create failed: %v", err)
		}
		l, _ := f.readLedger()
		if len(l.Pending) != 0 {
			t.Fatalf("expected p-clore-ret cleared, got %+v", l.Pending)
		}
	})
}

// Review 26 P1 #1: an interrupted partial write at the tail of spent.jsonl MUST be recovered under
// lock and the complete terminal record made durable before clearing fleet.json, while
// unrecoverable malformed history surfaces an explicit error instead of silently erasing spend.
func TestReview26PartialSpendLogRecoveryAndCorruptHistory(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 10, 0, 0, 0, time.UTC)
	endAt := t0.Add(2 * time.Hour) // 2h @ $1.50/h = $3.00

	t.Run("partial_tail_recovered_across_restart_and_workers_resolve_retry", func(t *testing.T) {
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99401,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99401/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		home := t.TempDir()
		makeFleet := func() *Fleet {
			f, _ := testFleet(t, rp, st, 0)
			f.o.Home = home
			f.now = func() time.Time { return endAt }
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			return f
		}

		f0 := makeFleet()
		if _, err := f0.addKeys(1, "stet-rp"); err != nil {
			t.Fatal(err)
		}
		if err := f0.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99401"): {
				ID: "99401", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: endAt, Tracked: true, Terminating: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		// Simulate a short/crashed write leaving a partial unterminated JSON fragment in spent.jsonl.
		if err := os.WriteFile(f0.spentLog(), []byte(`{"id":"99401","market":"vast","cost":1.5`), 0o600); err != nil {
			t.Fatal(err)
		}

		// Restart BEFORE retry: daily total MUST still be $3.00 (counted from fleet.json).
		f1 := makeFleet()
		if err := f1.loadKeys(); err != nil {
			t.Fatal(err)
		}
		l1, err := f1.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if pre, err := f1.spent(l1, startOfDay(endAt)); err != nil || math.Abs(pre-3.00) > 1e-4 {
			t.Fatalf("before retry with partial tail: want $3.00, got $%.4f (err=%v)", pre, err)
		}

		// Retry retirement via `workers resolve --end`: MUST truncate partial tail, write one valid
		// durable $3.00 record, and clear fleet.json.
		if err := cmdWorkersResolve(context.Background(), f1, true); err != nil {
			t.Fatalf("cmdWorkersResolve --end retry: %v", err)
		}
		if !deleted.Load() {
			t.Fatal("expected provider delete on retry")
		}

		// Reload from disk: 0 pods in fleet.json, exactly 1 valid $3.00 record in spent.jsonl, total=$3.00!
		f2 := makeFleet()
		if err := f2.loadKeys(); err != nil {
			t.Fatal(err)
		}
		l2, err := f2.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if len(l2.Pods) != 0 {
			t.Fatalf("expected fleet.json cleared after durable retirement, got %+v", l2.Pods)
		}
		raw, err := os.ReadFile(f2.spentLog())
		if err != nil {
			t.Fatal(err)
		}
		lines := strings.Split(strings.TrimRight(string(raw), "\n"), "\n")
		if len(lines) != 1 {
			t.Fatalf("expected exactly 1 clean JSONL row in spent.jsonl, got %d: %q", len(lines), string(raw))
		}
		var rec podRecord
		if err := json.Unmarshal([]byte(lines[0]), &rec); err != nil {
			t.Fatalf("spent.jsonl row invalid JSON: %v (%q)", err, lines[0])
		}
		if post, err := f2.spent(l2, startOfDay(endAt)); err != nil || math.Abs(post-3.00) > 1e-4 {
			t.Fatalf("after reload: want exact $3.00 charge, got $%.4f (err=%v)", post, err)
		}
	})

	t.Run("partial_tail_after_prior_record_and_missing_newline_both_preserve_all_spend", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return endAt }

		prior := podRecord{
			ID: "99400", Market: "vast", Handle: "stet-rp-01", Cost: 1.50,
			Start: t0, Alive: t0.Add(time.Hour), End: t0.Add(time.Hour), Tracked: true,
		}
		priorRaw, _ := json.Marshal(prior)
		// Prior valid line + unterminated partial tail from interrupted second write.
		content := append(append([]byte(nil), priorRaw...), '\n')
		content = append(content, []byte(`{"id":"99402","market":"vast","cost":1.5`)...)
		if err := os.WriteFile(f.spentLog(), content, 0o600); err != nil {
			t.Fatal(err)
		}
		l := &ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99402"): {
				ID: "99402", Market: "vast", Handle: "stet-rp-01", Cost: 1.50,
				Start: t0, Alive: endAt, Tracked: true,
			},
		}}
		if err := f.retire(l, ledgerKey("vast", "99402"), endAt); err != nil {
			t.Fatalf("retire over partial tail: %v", err)
		}
		if len(l.Pods) != 0 {
			t.Fatalf("expected pod cleared after durable retire, got %+v", l.Pods)
		}
		if got, err := f.spent(l, startOfDay(endAt)); err != nil || math.Abs(got-4.50) > 1e-4 {
			t.Fatalf("want $1.50 + $3.00 = $4.50, got $%.4f (err=%v)", got, err)
		}

		// Also verify a valid final JSON object lacking a trailing '\n' is separated cleanly on next append.
		if err := os.WriteFile(f.spentLog(), priorRaw, 0o600); err != nil {
			t.Fatal(err)
		}
		l2 := &ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99403"): {
				ID: "99403", Market: "vast", Handle: "stet-rp-01", Cost: 1.50,
				Start: t0, Alive: endAt, Tracked: true,
			},
		}}
		if err := f.retire(l2, ledgerKey("vast", "99403"), endAt); err != nil {
			t.Fatalf("retire after valid line without trailing newline: %v", err)
		}
		if got, err := f.spent(l2, startOfDay(endAt)); err != nil || math.Abs(got-4.50) > 1e-4 {
			t.Fatalf("want $4.50 after newline separation, got $%.4f (err=%v)", got, err)
		}
	})

	t.Run("unrecoverable_corrupt_history_surfaces_error_and_keeps_worker", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return endAt }

		// A newline-terminated malformed line cannot be recovered and MUST fail closed.
		if err := os.WriteFile(f.spentLog(), []byte(`{"id":"99405","cost":1.5}{"id":"99405","cost":1.5}`+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		l := &ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99405"): {
				ID: "99405", Market: "vast", Handle: "stet-rp-01", Cost: 1.50,
				Start: t0, Alive: endAt, Tracked: true,
			},
		}}
		if _, err := f.spent(l, startOfDay(endAt)); err == nil || !strings.Contains(err.Error(), "corrupt spend log") {
			t.Fatalf("f.spent MUST surface corrupt newline-terminated line, got err=%v", err)
		}
		if err := f.retire(l, ledgerKey("vast", "99405"), endAt); err == nil || !strings.Contains(err.Error(), "corrupt spend log") {
			t.Fatalf("f.retire MUST surface corrupt spend log error, got err=%v", err)
		}
		if l.Pods[ledgerKey("vast", "99405")] == nil {
			t.Fatal("f.retire MUST NOT delete worker from ledger when spent.jsonl is corrupt")
		}
		// Examiner spend append MUST also surface corrupt history and recover incomplete tails.
		exRec := podRecord{ID: "ex-1", Market: "vast", For: "examiner", Cost: 0.62, Start: t0, End: endAt}
		if err := appendExaminerSpend(f.spentLog(), exRec); err == nil || !strings.Contains(err.Error(), "corrupt spend log") {
			t.Fatalf("appendExaminerSpend MUST surface corrupt spend log, got err=%v", err)
		}
		if err := os.WriteFile(f.spentLog(), []byte(`{"id":"ex-1","market":"vast","for":"exam`), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := appendExaminerSpend(f.spentLog(), exRec); err != nil {
			t.Fatalf("appendExaminerSpend MUST recover incomplete tail: %v", err)
		}
		if !spentHasExaminer(f.o.Home, "ex-1") {
			t.Fatal("expected examiner spend durable after tail recovery")
		}
	})

	t.Run("every_byte_prefix_recovers_while_corrupt_unterminated_tails_fail_closed", func(t *testing.T) {
		sample := podRecord{
			ID: "99499", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
			Cost: 1.5, DiskCost: 0.06, Start: t0, Alive: endAt, End: endAt,
			Tracked: true, Why: "ended by fleet: idle",
			Segments: []billingSegment{{Start: t0, End: endAt, Rate: 1.5}},
		}
		full, err := json.Marshal(sample)
		if err != nil {
			t.Fatal(err)
		}
		// Every strict non-empty byte prefix of a real JSON-marshaled podRecord MUST parse as a
		// recoverable incomplete tail (never misclassified as corrupt!).
		for k := 1; k < len(full); k++ {
			sum, err := parseSpentBytes("spent.jsonl", full[:k])
			if err != nil {
				t.Fatalf("prefix len %d (%q) MUST be recoverable incomplete tail, got err=%v", k, string(full[:k]), err)
			}
			if !sum.incompleteTail || sum.tailOffset != 0 {
				t.Fatalf("prefix len %d (%q): want incompleteTail=true tailOffset=0, got %+v", k, string(full[:k]), sum)
			}
		}
		// Corrupt unterminated tails (glued records, bad field types, mid-line syntax errors) MUST
		// fail closed instead of being silently dropped or truncated!
		for _, bad := range []string{
			`{"id":"w1","cost":1.5}{"id":"w2","cost":2.0}`,
			`{"id":"w1","cost":1.5}{`,
			`{"id":"w1","cost":"corrupt"}`,
			`{"id":"w1","cost":1.x`,
			`{corrupt`,
			`{x`,
			`{"id":"w1"} junk`,
		} {
			if _, err := parseSpentBytes("spent.jsonl", []byte(bad)); err == nil {
				t.Fatalf("corrupt unterminated tail %q MUST fail closed, got nil error", bad)
			}
		}
	})
}

// Review 26 P1 #2: a delayed stop observation on a tracked worker without a trustworthy provider
// stop timestamp MUST keep the compute reservation through the first confirmed stop instead of
// retroactively refunding compute back to the previous poll timestamp (r.Alive).
func TestReview26DelayedStopObservationKeepsComputeThroughFirstStop(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 10, 0, 0, 0, time.UTC)
	obsStop := t0.Add(2 * time.Hour)   // 12:00 UTC (first observation after restart)
	laterStop := t0.Add(3 * time.Hour) // 13:00 UTC (+1h stopped @ $0.06/h)

	t.Run("delayed_stop_observation_preserves_compute_until_first_stop", func(t *testing.T) {
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":88901,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/88901/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		home := t.TempDir()
		makeFleet := func(now time.Time) *Fleet {
			f, _ := testFleet(t, rp, st, 0)
			f.o.Home = home
			f.now = func() time.Time { return now }
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			return f
		}

		// Worker last seen running at 10:00 ($1.50/h). First post-restart observation at 12:00 says
		// only "stopped" ($0.06/h disk) with no provider stop timestamp.
		f1 := makeFleet(obsStop)
		if _, err := f1.addKeys(1, "stet-rp"); err != nil {
			t.Fatal(err)
		}
		if err := f1.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "88901"): {
				ID: "88901", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: t0, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		lPre, _ := f1.readLedger()
		preTotal, err := f1.spent(lPre, startOfDay(obsStop))
		if err != nil || math.Abs(preTotal-3.00) > 1e-4 {
			t.Fatalf("pre-observation total at 12:00: want $3.00, got $%.4f (err=%v)", preTotal, err)
		}

		v1, err := f1.look(context.Background())
		if err != nil {
			t.Fatalf("look at 12:00: %v", err)
		}
		if math.Abs(v1.Today-3.00) > 1e-4 {
			t.Fatalf("delayed stop observation MUST NOT refund compute at 12:00: want $3.00, got $%.4f", v1.Today)
		}
		if v1.liveWorkerCount() != 0 || math.Abs(v1.Hourly-0.06) > 1e-6 {
			t.Fatalf("stopped worker must release GPU slot and bill $0.06/h disk, got live=%d hourly=%.4f", v1.liveWorkerCount(), v1.Hourly)
		}

		// 1h later (13:00): accrues 1h of disk storage -> $3.06; deleting persists $3.06.
		f2 := makeFleet(laterStop)
		if err := f2.loadKeys(); err != nil {
			t.Fatal(err)
		}
		v2, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("look at 13:00: %v", err)
		}
		if math.Abs(v2.Today-3.06) > 1e-4 {
			t.Fatalf("at 13:00 (2h compute + 1h disk): want $3.06, got $%.4f", v2.Today)
		}
		if err := f2.end(context.Background(), v2, []Ending{{Worker: v2.Workers[0], Rental: v2.Workers[0].Rental, Why: "stopped"}}); err != nil {
			t.Fatalf("end stopped worker: %v", err)
		}
		lAfter, _ := f2.readLedger()
		if sp, err := f2.spent(lAfter, startOfDay(laterStop)); err != nil || math.Abs(sp-3.06) > 1e-4 {
			t.Fatalf("retired spend: want $3.06, got $%.4f (err=%v)", sp, err)
		}
	})

	t.Run("trustworthy_provider_stop_time_used_and_out_of_range_ignored", func(t *testing.T) {
		alive := t0.Add(30 * time.Minute) // 10:30
		// Trustworthy provider stop timestamp at 11:00 (within [10:30, 12:00]) -> 1h*$1.50 + 1h*$0.06 = $1.56.
		rGood := &podRecord{ID: "1", Market: "vast", Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: alive, Tracked: true}
		rGood.markStoppedAt(obsStop, t0.Add(time.Hour))
		rGood.End = obsStop
		if got := rGood.dollarsBetween(startOfDay(obsStop), obsStop); math.Abs(got-1.56) > 1e-4 {
			t.Fatalf("trustworthy provider stop time 11:00: want $1.56, got $%.4f", got)
		}
		// Untrustworthy provider stop timestamp before Alive (10:15 < 10:30) -> falls back to obsStop (12:00 -> $3.00).
		rEarly := &podRecord{ID: "2", Market: "vast", Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: alive, Tracked: true}
		rEarly.markStoppedAt(obsStop, t0.Add(15*time.Minute))
		rEarly.End = obsStop
		if got := rEarly.dollarsBetween(startOfDay(obsStop), obsStop); math.Abs(got-3.00) > 1e-4 {
			t.Fatalf("provider stop time before Alive must fall back to now: want $3.00, got $%.4f", got)
		}
		// Untrustworthy future provider stop timestamp (12:30 > 12:00) -> falls back to obsStop (12:00 -> $3.00).
		rFuture := &podRecord{ID: "3", Market: "vast", Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: alive, Tracked: true}
		rFuture.markStoppedAt(obsStop, obsStop.Add(30*time.Minute))
		rFuture.End = obsStop
		if got := rFuture.dollarsBetween(startOfDay(obsStop), obsStop); math.Abs(got-3.00) > 1e-4 {
			t.Fatalf("future provider stop time must fall back to now: want $3.00, got $%.4f", got)
		}
	})
}

// Review 26 P2 #3: a temporary examiner stockout MUST preserve hourly headroom (and existing idle
// workers MUST be reclaimable when an examiner offer needs headroom) so a required examiner is
// never stranded under --max-hourly regardless of offer arrival order.
func TestReview26TemporaryExaminerStockoutPreservesAndReclaimsHourlyBudget(t *testing.T) {
	now := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)

	setupFleet := func(t *testing.T, exOffers []ExaminerOffer) (*Fleet, *fakeRunPod, *fakeStet, *fakeExaminerProv) {
		t.Helper()
		rp, st := newFakeRunPod(t), newFakeStet(t)
		rp.noRoom["NVIDIA RTX A5000"] = true
		rp.noRoom["NVIDIA GeForce RTX 3080"] = true
		f, _ := testFleet(t, rp, st, 6)
		f.now = func() time.Time { return now }
		f.o.MaxWorkers = 6
		f.o.MaxHourly = 3.00
		f.o.DailyBudget = 50.0
		f.o.Edits = true
		f.o.Cheapest = true
		f.o.Cloud = "SECURE"
		f.o.Examiner.MaxPrice = 1.50
		st.work.Rounds = []WorkRound{{ID: "s3-o00095", Entries: 12, RunsWanted: 12, ExamAt: 0}}
		exProv := &fakeExaminerProv{offers: exOffers}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return now }, f.say, false)
		f.examiner.owner = "test"
		return f, rp, st, exProv
	}

	t.Run("control_examiner_offered_on_first_tick", func(t *testing.T) {
		f, rp, _, exProv := setupFleet(t, []ExaminerOffer{{ID: "ex-5090", Card: "RTX 5090", Price: 0.62, DiskCost: 0.05}})
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("control tick: %v", err)
		}
		if len(exProv.rented) != 1 || len(rp.pods) != 4 {
			t.Fatalf("control: want 4 workers + 1 examiner, got workers=%d examiners=%d", len(rp.pods), len(exProv.rented))
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("control look: %v", err)
		}
		if math.Abs(v.Hourly-2.90) > 1e-4 {
			t.Fatalf("control hourly: want $2.90/h, got $%.4f/h", v.Hourly)
		}
	})

	t.Run("stockout_tick1_then_examiner_returns_tick2_matches_control", func(t *testing.T) {
		f, rp, _, exProv := setupFleet(t, nil) // empty examiner offer list on tick 1
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("stockout tick 1: %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("tick 1 stockout: expected 0 examiners, got %d", len(exProv.rented))
		}
		if len(rp.pods) >= 5 {
			t.Fatalf("tick 1 stockout MUST reserve hourly headroom instead of renting 5 workers ($2.85/h), got %d workers", len(rp.pods))
		}

		// Examiner $0.62/h offer returns on tick 2: MUST rent examiner and fill to 4 workers + 1 examiner at $2.90/h!
		exProv.mu.Lock()
		exProv.offers = []ExaminerOffer{{ID: "ex-5090", Card: "RTX 5090", Price: 0.62, DiskCost: 0.05}}
		exProv.mu.Unlock()
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("recovery tick 2: %v", err)
		}
		if len(exProv.rented) != 1 || len(rp.pods) != 4 {
			t.Fatalf("after stockout recovery: want 4 workers + 1 examiner, got workers=%d examiners=%d", len(rp.pods), len(exProv.rented))
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("recovery look: %v", err)
		}
		if math.Abs(v.Hourly-2.90) > 1e-4 {
			t.Fatalf("after recovery hourly: want $2.90/h, got $%.4f/h", v.Hourly)
		}
	})

	t.Run("preexisting_idle_workers_reclaimed_without_killing_busy_workers", func(t *testing.T) {
		f, rp, st, exProv := setupFleet(t, []ExaminerOffer{{ID: "ex-5090", Card: "RTX 5090", Price: 0.62, DiskCost: 0.05}})
		// Seed 5 existing $0.57/h workers ($2.85/h, leaving only $0.15/h under $3.00/h), all BUSY first.
		pods := map[string]*podRecord{}
		for i := 0; i < 5; i++ {
			id := fmt.Sprintf("pre-pod-%d", i+1)
			handle := f.keys[i].Handle
			rp.pods[id] = &Pod{ID: id, Name: handle, Status: "RUNNING", Cost: 0.57, CreatedAt: now.Add(-10 * time.Minute)}
			pods[ledgerKey("runpod", id)] = &podRecord{
				ID: id, Market: "runpod", Handle: handle, GPU: "RTX 4090", Cost: 0.57,
				Start: now.Add(-10 * time.Minute), Alive: now.Add(-1 * time.Minute), Tracked: true,
			}
			st.work.Machines = append(st.work.Machines, Machine{Handle: handle, LastSeen: now.Unix(), Busy: "edit"})
		}
		if err := f.writeLedger(&ledger{Pods: pods}); err != nil {
			t.Fatal(err)
		}
		// While all 5 workers are busy running curators, MUST NOT kill any mid-job!
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick while all busy: %v", err)
		}
		if len(rp.pods) != 5 || len(exProv.rented) != 0 {
			t.Fatalf("must not kill busy workers mid-job: got workers=%d examiners=%d", len(rp.pods), len(exProv.rented))
		}
		// Once one worker finishes its job and becomes idle ("waiting"), scaler reclaims it and rents examiner!
		st.work.Machines[0].Busy = ""
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick once one worker is idle: %v", err)
		}
		if len(rp.pods) != 4 || len(exProv.rented) != 1 {
			t.Fatalf("reclaim idle worker for examiner: want 4 workers + 1 examiner, got workers=%d examiners=%d", len(rp.pods), len(exProv.rented))
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("post-reclaim look: %v", err)
		}
		if math.Abs(v.Hourly-2.90) > 1e-4 {
			t.Fatalf("post-reclaim hourly: want $2.90/h, got $%.4f/h", v.Hourly)
		}
	})
}

// Review 27 P1 #1: confirming that a tracked worker is gone after controller downtime MUST NOT
// erase hours of accrued spend by backdating End to r.Alive + 2*every; without a trustworthy
// provider end timestamp, retirement keeps the budget charged through the first confirmed absence.
func TestReview27GoneWorkerRetirementPreservesAccruedSpend(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 10, 0, 0, 0, time.UTC)
	noon := t0.Add(2 * time.Hour) // 12:00 UTC -> 2h @ $1.50/h = $3.00

	t.Run("lookup_absent_after_downtime_keeps_full_3_00_spend", func(t *testing.T) {
		var lookupCalls atomic.Int32
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99701/":
				lookupCalls.Add(1)
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"detail":"not found"}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.o.Every = time.Minute
		f.now = func() time.Time { return noon }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}

		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99701"): {
				ID: "99701", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, Start: t0, Alive: t0, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		lPre, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		preSpend, err := f.spent(lPre, startOfDay(noon))
		if err != nil || math.Abs(preSpend-3.00) > 1e-4 {
			t.Fatalf("spend immediately before lookup: want $3.00, got $%.4f (err=%v)", preSpend, err)
		}

		// Successful empty listing + by-ID lookup 404 confirms gone at noon -> MUST keep $3.00!
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look confirming gone: %v", err)
		}
		if lookupCalls.Load() == 0 {
			t.Fatal("expected by-ID lookup to confirm absence")
		}
		if len(v.Ledger.Pods) != 0 {
			t.Fatalf("expected retired pod removed from fleet.json, got %+v", v.Ledger.Pods)
		}
		if math.Abs(v.Today-3.00) > 1e-4 {
			t.Fatalf("spend immediately after gone lookup MUST keep $3.00 (not $0.05), got $%.4f", v.Today)
		}
		lPost, _ := f.readLedger()
		if postSpend, err := f.spent(lPost, startOfDay(noon)); err != nil || math.Abs(postSpend-3.00) > 1e-4 {
			t.Fatalf("reloaded spend after gone lookup: want $3.00, got $%.4f (err=%v)", postSpend, err)
		}
	})

	t.Run("trustworthy_provider_end_time_honored_and_out_of_range_ignored", func(t *testing.T) {
		alive := t0.Add(30 * time.Minute)
		// Trustworthy EndedAt=11:00 in [10:30, 12:00] -> 11:00.
		if got := resolveStopTime(alive, noon, t0.Add(time.Hour)); !got.Equal(t0.Add(time.Hour)) {
			t.Fatalf("trustworthy EndedAt 11:00: got %v", got)
		}
		// Untrustworthy EndedAt before Alive (10:15) -> noon.
		if got := resolveStopTime(alive, noon, t0.Add(15*time.Minute)); !got.Equal(noon) {
			t.Fatalf("EndedAt before Alive must fall back to now: got %v", got)
		}
		// Untrustworthy future EndedAt (12:30) -> noon.
		if got := resolveStopTime(alive, noon, noon.Add(30*time.Minute)); !got.Equal(noon) {
			t.Fatalf("future EndedAt must fall back to now: got %v", got)
		}

		// Gate 4 P2: stopped worker with trustworthy EndedAt=11:00 in [StoppedSeen=10:01, noon=12:00]
		// MUST honor EndedAt=11:00 (not clobber StoppedSeen=noon before computing minEnd!).
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return noon }
		endedAt := t0.Add(time.Hour) // 11:00
		f.markets = []Market{&staticRentalMarket{
			Market: f.markets[0],
			name:   "vast",
			rentals: []Rental{{
				Market: "vast", ID: "99709", Name: "stet-rp-01", Card: "RTX 5090",
				State: "terminated", Status: "terminated", EndedAt: endedAt,
			}},
		}}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99709"): {
				ID: "99709", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: t0,
				Stopped: true, StoppedAt: t0, StoppedSeen: t0.Add(time.Minute), Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look stopped worker with trustworthy EndedAt: %v", err)
		}
		// 1h storage [10:00, 11:00] @ $0.06/h = $0.06 (NOT 2h = $0.12!).
		if math.Abs(v.Today-0.06) > 1e-4 {
			t.Fatalf("stopped worker with trustworthy EndedAt=11:00: want $0.06, got $%.4f", v.Today)
		}
	})
}

type staticRentalMarket struct {
	Market
	name    string
	rentals []Rental
}

func (m *staticRentalMarket) Name() string { return m.name }
func (m *staticRentalMarket) Rentals(context.Context) ([]Rental, error) {
	return m.rentals, nil
}

// Review 27 P1 #2: repeated stopped observations MUST persist the last confirmed stopped timestamp
// (StoppedSeen) across restarts so confirmed storage time is preserved while any unobserved
// downtime before a later running observation is conservatively budgeted at the compute rate
// unless a trustworthy provider resume timestamp is supplied.
func TestReview27ResumeAfterDowntimeBillsUnobservedGapAtComputeRate(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 10, 0, 0, 0, time.UTC)
	t1 := t0.Add(1 * time.Minute) // 10:01 UTC (second confirmed stopped observation)
	noon := t0.Add(2 * time.Hour) // 12:00 UTC (rediscovered running after downtime)

	t.Run("stopped_10_00_and_10_01_restart_running_at_noon_conservatively_bills_unobserved_gap", func(t *testing.T) {
		var mode atomic.Value
		mode.Store("stopped")
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
				if mode.Load().(string) == "stopped" {
					_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99702,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":0,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99702,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		home := t.TempDir()
		makeFleet := func(now time.Time) *Fleet {
			f, _ := testFleet(t, rp, st, 0)
			f.o.Home = home
			f.now = func() time.Time { return now }
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			return f
		}

		// 1. Observe stopped at 10:00, then confirm stopped again at 10:01 (persisting StoppedSeen=10:01).
		f0 := makeFleet(t0)
		if _, err := f0.addKeys(1, "stet-rp"); err != nil {
			t.Fatal(err)
		}
		if err := f0.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99702"): {
				ID: "99702", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: t0, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if _, err := f0.look(context.Background()); err != nil {
			t.Fatalf("look stopped at 10:00: %v", err)
		}
		f0.now = func() time.Time { return t1 }
		if _, err := f0.look(context.Background()); err != nil {
			t.Fatalf("look stopped at 10:01: %v", err)
		}
		// Verify StoppedSeen persisted on disk across restart.
		lMid, err := f0.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		recMid := lMid.Pods[ledgerKey("vast", "99702")]
		if recMid == nil || !recMid.StoppedSeen.Equal(t1) {
			t.Fatalf("expected StoppedSeen=%v persisted in fleet.json, got %+v", t1, recMid)
		}

		// 2. Controller restarts at noon; provider now reports running without a resume timestamp.
		// Confirmed storage [10:00, 10:01] = 1m * $0.06/h = $0.001;
		// Unobserved gap [10:01, 12:00] = 119m * $1.50/h = $2.975 -> total $2.976 (NOT $0.12!).
		mode.Store("running")
		fRestart := makeFleet(noon)
		if err := fRestart.loadKeys(); err != nil {
			t.Fatal(err)
		}
		v, err := fRestart.look(context.Background())
		if err != nil {
			t.Fatalf("look resumed at noon: %v", err)
		}
		want := (1.0/60.0)*0.06 + (119.0/60.0)*1.50 // $2.976
		if math.Abs(v.Today-want) > 1e-4 {
			t.Fatalf("resumed after downtime: want $%.4f (confirmed 1m storage + 119m compute), got $%.4f", want, v.Today)
		}
	})

	t.Run("confirmed_storage_preserved_across_restart_and_provider_resumed_at_honored", func(t *testing.T) {
		// Confirmed stopped at 10:00 and again at 11:00 -> 1h confirmed storage ($0.06) +
		// 1h unobserved gap [11:00, 12:00] at compute ($1.50) = $1.56.
		r := &podRecord{ID: "1", Market: "vast", Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: t0, Tracked: true}
		r.markStopped(t0)
		r.markStopped(t0.Add(time.Hour)) // StoppedSeen = 11:00
		r.markLiveAt(noon, time.Time{})
		r.End = noon
		if got := r.dollarsBetween(startOfDay(noon), noon); math.Abs(got-1.56) > 1e-4 {
			t.Fatalf("1h confirmed storage + 1h unobserved compute: want $1.56, got $%.4f", got)
		}

		// Trustworthy provider ResumedAt at 11:30 (in [10:01, 12:00]) -> 1.5h storage ($0.09) + 0.5h compute ($0.75) = $0.84.
		rProv := &podRecord{ID: "2", Market: "vast", Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: t0, Tracked: true}
		rProv.markStopped(t0)
		rProv.markStopped(t1)
		rProv.markLiveAt(noon, t0.Add(90*time.Minute))
		rProv.End = noon
		if got := rProv.dollarsBetween(startOfDay(noon), noon); math.Abs(got-0.84) > 1e-4 {
			t.Fatalf("trustworthy ResumedAt 11:30: want $0.84, got $%.4f", got)
		}

		// Untrustworthy provider ResumedAt before StoppedSeen (10:00:30 < 10:01) -> falls back to StoppedSeen (10:01 -> $2.976).
		rBad := &podRecord{ID: "3", Market: "vast", Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: t0, Tracked: true}
		rBad.markStopped(t0)
		rBad.markStopped(t1)
		rBad.markLiveAt(noon, t0.Add(30*time.Second))
		rBad.End = noon
		wantBad := (1.0/60.0)*0.06 + (119.0/60.0)*1.50
		if got := rBad.dollarsBetween(startOfDay(noon), noon); math.Abs(got-wantBad) > 1e-4 {
			t.Fatalf("ResumedAt before StoppedSeen must fall back to StoppedSeen: want $%.4f, got $%.4f", wantBad, got)
		}
	})

	t.Run("workers_resolve_without_delete_does_not_fabricate_stopped_seen", func(t *testing.T) {
		// Gate 4 P1/P2: a read-only `workers resolve` (or failed delete) on a terminating stopped
		// worker MUST NOT bump StoppedSeen to now even when another ledger entry commits changes.
		rp, st := newFakeRunPod(t), newFakeStet(t)
		var failDelete atomic.Bool
		failDelete.Store(true)
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99703,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99703/":
				if failDelete.Load() {
					w.WriteHeader(http.StatusInternalServerError)
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":{"id":99703,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99703/":
				if failDelete.Load() {
					w.WriteHeader(http.StatusInternalServerError)
					return
				}
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99704/":
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return noon }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99703"): {
				ID: "99703", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Start: t0, Alive: t0,
				Stopped: true, StoppedAt: t0, StoppedSeen: t1, Tracked: true, Terminating: true,
			},
			ledgerKey("vast", "99704"): {
				ID: "99704", Market: "vast", Handle: "stet-rp-02", GPU: "RTX 5090",
				Cost: 1.50, Start: t0, Alive: t0, Tracked: true, Terminating: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		// 99704 deletes (setting changed=true and saving fleet.json), while 99703 delete fails.
		_ = cmdWorkersResolve(context.Background(), f, true)
		lAfter, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		rec := lAfter.Pods[ledgerKey("vast", "99703")]
		if rec == nil || !rec.StoppedSeen.Equal(t1) {
			t.Fatalf("failed delete MUST preserve original StoppedSeen=%v, got %+v", t1, rec)
		}
		// Next f.look sees 99703 running at noon -> MUST bill [10:01, 12:00] at compute ($2.976, plus 99704's $3.00 = $5.976)!
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look after failed resolve: %v", err)
		}
		want := 3.00 + (1.0/60.0)*0.06 + (119.0/60.0)*1.50
		if math.Abs(v.Today-want) > 1e-4 {
			t.Fatalf("resumed 99703 after failed resolve MUST NOT refund compute: want $%.4f, got $%.4f", want, v.Today)
		}
	})
}

// Review 27 P2 #3: worker rental batches (`up N` and `scale`) MUST recalculate live UTC-day spend
// (including live workers and examiner spend) immediately before EACH paid provider create so a
// batch cannot launch another contract once --daily-budget has been reached.
func TestReview27WorkerBatchRechecksDailyBudgetBeforeEachCreate(t *testing.T) {
	t0 := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)

	t.Run("up_2_stops_after_first_create_when_clock_advances_past_daily_budget", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		rp.noRoom["NVIDIA RTX A5000"] = true // force $0.20/h RTX 3080 on SECURE cloud
		var cur atomic.Int64
		cur.Store(t0.UnixNano())
		var creates atomic.Int32
		// Wrap RunPod market so creating the first pod advances the clock by 2 minutes before create #2.
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return time.Unix(0, cur.Load()).UTC() }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.00
		f.o.DailyBudget = 1.00
		f.o.Edits = false
		f.o.Cheapest = true
		f.o.Cloud = "SECURE"
		baseMarket := f.markets[0]
		f.markets = []Market{&clockAdvancingMarket{
			Market: baseMarket,
			onRent: func() {
				creates.Add(1)
				// First $0.20/h pod accrues 2 minutes ($0.00667) -> $0.995 + $0.00667 = $1.00167 >= $1.00.
				cur.Store(t0.Add(2 * time.Minute).UnixNano())
			},
		}}

		// Seed $0.995 already spent today in spent.jsonl (1.99h @ $0.50/h).
		prior := podRecord{
			ID: "prior-1", Market: "runpod", Handle: "stet-rp-old", Cost: 0.50,
			Start: t0.Add(-119*time.Minute - 24*time.Second), Alive: t0, End: t0, Tracked: true,
		}
		raw, _ := json.Marshal(prior)
		if err := os.WriteFile(f.spentLog(), append(raw, '\n'), 0o600); err != nil {
			t.Fatal(err)
		}

		if err := cmdUp(context.Background(), f, 2); err != nil {
			t.Fatalf("cmdUp 2: %v", err)
		}
		if creates.Load() != 1 || len(rp.created) != 1 {
			t.Fatalf("provider MUST receive only the first create once daily budget ($1.00) is crossed, got creates=%d rp.created=%d", creates.Load(), len(rp.created))
		}
	})

	t.Run("scale_tick_batch_rechecks_daily_budget_including_examiner_accrual", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		rp.noRoom["NVIDIA RTX A5000"] = true // force $0.20/h RTX 3080 on SECURE cloud
		var cur atomic.Int64
		cur.Store(t0.UnixNano())
		var creates atomic.Int32
		f, _ := testFleet(t, rp, st, 3)
		f.now = func() time.Time { return time.Unix(0, cur.Load()).UTC() }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.00
		f.o.DailyBudget = 1.00
		f.o.Edits = false
		f.o.Cheapest = true
		f.o.Cloud = "SECURE"
		st.work.Rounds = []WorkRound{{ID: "s3-o00097", Entries: 12, GradesWanted: 12, ExamAt: t0.Unix()}}
		baseMarket := f.markets[0]
		f.markets = []Market{&clockAdvancingMarket{
			Market: baseMarket,
			onRent: func() {
				creates.Add(1)
				cur.Store(t0.Add(2 * time.Minute).UnixNano())
			},
		}}
		// Seed $0.995 spent today in spent.jsonl.
		prior := podRecord{
			ID: "prior-2", Market: "runpod", Handle: "stet-rp-old", Cost: 0.50,
			Start: t0.Add(-119*time.Minute - 24*time.Second), Alive: t0, End: t0, Tracked: true,
		}
		raw, _ := json.Marshal(prior)
		if err := os.WriteFile(f.spentLog(), append(raw, '\n'), 0o600); err != nil {
			t.Fatal(err)
		}

		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		if creates.Load() != 1 || len(rp.created) != 1 {
			t.Fatalf("scale tick batch MUST stop after first create once daily budget is crossed, got creates=%d rp.created=%d", creates.Load(), len(rp.created))
		}
	})
}

type clockAdvancingMarket struct {
	Market
	onRent func()
}

func (m *clockAdvancingMarket) Rent(ctx context.Context, o Offer, l Launch) (*Rental, error) {
	r, err := m.Market.Rent(ctx, o, l)
	if err == nil && m.onRent != nil {
		m.onRent()
	}
	return r, err
}

// Review 27 P2 #4: a warm idle worker kept under nearExam/nearDraw MUST be capped by remaining
// worker slots (p.MaxWorkers minus busy/pending workers) so it never occupies the examiner's
// reserved slot and the same tick releases the idle worker and launches the examiner.
func TestReview27WarmIdleWorkerReleasesSlotForReservedExaminer(t *testing.T) {
	now := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)

	t.Run("max_1_warm_idle_near_exam_released_and_examiner_rented_same_tick", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return now }
		f.o.MaxWorkers = 1
		f.o.MaxHourly = 3.00
		f.o.DailyBudget = 50.0
		f.o.Edits = true
		f.o.Examiner.MaxPrice = 1.50
		// One grade already under way elsewhere (waiting == 0), exam due in 4 minutes (nearExam == true!), ExamAt == 0!
		st.work.Rounds = []WorkRound{{
			ID: "s3-o00098", Entries: 1, GradesUnderWay: 1, GradesWanted: 0,
			ExamAt: 0, ExamDue: now.Add(4 * time.Minute).Unix(),
		}}
		handle := f.keys[0].Handle
		rp.pods["warm-pod-1"] = &Pod{ID: "warm-pod-1", Name: handle, Status: "RUNNING", Cost: 0.45, CreatedAt: now.Add(-15 * time.Minute)}
		st.work.Machines = []Machine{{Handle: handle, LastSeen: now.Unix(), Busy: ""}}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("runpod", "warm-pod-1"): {
				ID: "warm-pod-1", Market: "runpod", Handle: handle, GPU: "RTX 4090", Cost: 0.45,
				Start: now.Add(-15 * time.Minute), Alive: now.Add(-1 * time.Minute), Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "ex-5090", Card: "RTX 5090", Price: 0.62, DiskCost: 0.05}},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return now }, f.say, false)
		f.examiner.owner = "test"

		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		if len(rp.pods) != 0 {
			t.Fatalf("warm idle worker MUST be released to free reserved examiner slot, got %d pods left", len(rp.pods))
		}
		if len(exProv.rented) != 1 {
			t.Fatalf("same tick MUST rent the examiner once warm idle worker is released, got %d examiners", len(exProv.rented))
		}
	})

	t.Run("max_2_one_busy_and_one_warm_idle_releases_idle_and_rents_examiner", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return now }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 3.00
		f.o.DailyBudget = 50.0
		f.o.Edits = true
		f.o.Examiner.MaxPrice = 1.50
		st.work.Rounds = []WorkRound{{
			ID: "s3-o00099", Entries: 1, GradesUnderWay: 1, GradesWanted: 0,
			ExamAt: 0, ExamDue: now.Add(4 * time.Minute).Unix(),
		}}
		hBusy, hIdle := f.keys[0].Handle, f.keys[1].Handle
		rp.pods["busy-pod"] = &Pod{ID: "busy-pod", Name: hBusy, Status: "RUNNING", Cost: 0.45, CreatedAt: now.Add(-15 * time.Minute)}
		rp.pods["idle-pod"] = &Pod{ID: "idle-pod", Name: hIdle, Status: "RUNNING", Cost: 0.45, CreatedAt: now.Add(-15 * time.Minute)}
		st.work.Machines = []Machine{
			{Handle: hBusy, LastSeen: now.Unix(), Busy: "grade"},
			{Handle: hIdle, LastSeen: now.Unix(), Busy: ""},
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("runpod", "busy-pod"): {
				ID: "busy-pod", Market: "runpod", Handle: hBusy, GPU: "RTX 4090", Cost: 0.45,
				Start: now.Add(-15 * time.Minute), Alive: now.Add(-1 * time.Minute), Tracked: true,
			},
			ledgerKey("runpod", "idle-pod"): {
				ID: "idle-pod", Market: "runpod", Handle: hIdle, GPU: "RTX 4090", Cost: 0.45,
				Start: now.Add(-15 * time.Minute), Alive: now.Add(-1 * time.Minute), Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "ex-5090", Card: "RTX 5090", Price: 0.62, DiskCost: 0.05}},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return now }, f.say, false)
		f.examiner.owner = "test"

		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		if len(rp.pods) != 1 || rp.pods["busy-pod"] == nil {
			t.Fatalf("must keep busy worker and release idle warm worker, got pods=%+v", rp.pods)
		}
		if len(exProv.rented) != 1 {
			t.Fatalf("same tick MUST rent examiner after releasing warm idle worker, got %d", len(exProv.rented))
		}
	})
}

// Review 28 P1 #1: `workers resolve --end` MUST reconcile a terminating worker against the
// provider BEFORE deleting it so a stopped worker that resumed during controller downtime applies
// the ordinary transition/rate logic ($2.976) on a successful first delete instead of retiring the
// stale stopped record at storage rates ($0.120). If lookup fails before a successful delete, any
// unobserved [StoppedSeen, now] interval MUST be conservatively budgeted at the compute rate.
func TestReview28WorkersResolveEndReconcilesResumedWorkerBeforeDelete(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC)
	t1 := t0.Add(time.Minute)
	tEnd := t0.Add(2 * time.Hour)

	seedStoppedTerminating := func(t *testing.T, f *Fleet, id string) {
		t.Helper()
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", id): {
				ID: id, Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true, Terminating: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
			},
		}}); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("resumed_worker_successful_first_delete_records_compute_not_storage", func(t *testing.T) {
		var lookupCalls, deleteCalls atomic.Int32
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/98101/":
				lookupCalls.Add(1)
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":{"id":98101,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/98101/":
				deleteCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return tEnd }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		seedStoppedTerminating(t, f, "98101")

		if err := cmdWorkersResolve(context.Background(), f, true, ""); err != nil {
			t.Fatalf("cmdWorkersResolve(--end): %v", err)
		}
		if lookupCalls.Load() != 1 || deleteCalls.Load() != 1 {
			t.Fatalf("want 1 lookup before 1 delete, got lookup=%d delete=%d", lookupCalls.Load(), deleteCalls.Load())
		}
		l, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if len(l.Pods) != 0 {
			t.Fatalf("expected retired pod removed from ledger, got %+v", l.Pods)
		}
		spent, err := f.spent(l, startOfDay(tEnd))
		if err != nil {
			t.Fatal(err)
		}
		want := (1.0/60.0)*0.06 + (119.0/60.0)*1.50 // $2.976
		if math.Abs(spent-want) > 1e-4 {
			t.Fatalf("successful first delete of resumed worker recorded $%.4f, want $%.4f (1m storage + 119m compute)", spent, want)
		}
	})

	t.Run("lookup_failure_before_successful_delete_retains_conservative_gap", func(t *testing.T) {
		var deleteCalls atomic.Int32
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/98102/":
				http.Error(w, "upstream error", http.StatusInternalServerError)
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/98102/":
				deleteCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return tEnd }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		seedStoppedTerminating(t, f, "98102")

		if err := cmdWorkersResolve(context.Background(), f, true, ""); err != nil {
			t.Fatalf("cmdWorkersResolve(--end): %v", err)
		}
		if deleteCalls.Load() != 1 {
			t.Fatalf("want 1 delete, got %d", deleteCalls.Load())
		}
		l, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		spent, err := f.spent(l, startOfDay(tEnd))
		if err != nil {
			t.Fatal(err)
		}
		want := (1.0/60.0)*0.06 + (119.0/60.0)*1.50 // $2.976 conservative estimate across unobserved [10:01, 12:00]
		if math.Abs(spent-want) > 1e-4 {
			t.Fatalf("lookup-failed first delete recorded $%.4f, want conservative $%.4f", spent, want)
		}
	})

	t.Run("confirmed_still_stopped_before_delete_bills_storage", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/98103/":
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":{"id":98103,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/98103/":
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return tEnd }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		seedStoppedTerminating(t, f, "98103")

		if err := cmdWorkersResolve(context.Background(), f, true, ""); err != nil {
			t.Fatalf("cmdWorkersResolve(--end): %v", err)
		}
		l, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		spent, err := f.spent(l, startOfDay(tEnd))
		if err != nil {
			t.Fatal(err)
		}
		want := 2.0 * 0.06 // $0.120 confirmed stopped storage
		if math.Abs(spent-want) > 1e-4 {
			t.Fatalf("confirmed-stopped delete recorded $%.4f, want $%.4f", spent, want)
		}
	})
}

// Review 28 P2 #2: A stopped Vast.ai instance with attached disk whose storage price is omitted
// (no storage_cost and no positive dph_total) MUST be marked DiskCostUnknown=true and defer new
// paid worker/examiner rentals under --max-hourly rather than assuming $0.00/h, while an explicit
// zero storage_cost (or dph_total == dph_base) is recognized as known $0.00/h free storage.
func TestReview28StoppedDiskUnknownPriceDefersNewRentals(t *testing.T) {
	now := time.Date(2026, 11, 27, 15, 0, 0, 0, time.UTC)

	t.Run("omitted_storage_cost_and_dph_total_blocks_worker_and_examiner", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":98201,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","disk_space":100,"dph_base":1.44,"start_date":%d}],"next_token":null}`, now.Add(-time.Hour).Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return now }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 0.28
		f.o.DailyBudget = 50
		f.o.Cloud = "SECURE"
		f.o.MinGPUMemory = 12
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00028", GradesWanted: 2, ExamAt: 0}}}

		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look: %v", err)
		}
		if !v.hourlyUnknown() {
			t.Fatalf("stopped Vast contract with disk_space=100 and omitted storage_cost/dph_total MUST mark hourlyUnknown()=true")
		}
		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp: %v", err)
		}
		if len(rp.created) != 0 {
			t.Fatalf("cmdUp MUST defer renting $0.27/h A5000 while stopped disk price is unknown, rented %d", len(rp.created))
		}

		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "ex-5090", Card: "RTX 5090", Price: 0.25, DiskCost: 0.02}},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return now }, f.say, false)
		f.examiner.owner = "test"
		err = reconcileExaminerOnce(context.Background(), f)
		if err == nil || !strings.Contains(err.Error(), "hourly spend is incomplete") {
			t.Fatalf("reconcileExaminerOnce MUST fail closed on unknown stopped disk rate, got err=%v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("reconcileExaminerOnce MUST NOT rent examiner while stopped disk price is unknown, rented %d", len(exProv.rented))
		}
	})

	t.Run("explicit_zero_storage_cost_admits_worker_under_cap", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":98202,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","disk_space":100,"storage_cost":0,"dph_base":1.44,"start_date":%d}],"next_token":null}`, now.Add(-time.Hour).Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return now }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 0.28
		f.o.DailyBudget = 50
		f.o.Cloud = "SECURE"
		f.o.MinGPUMemory = 12
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00028", GradesWanted: 2}}}

		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look: %v", err)
		}
		if v.hourlyUnknown() {
			t.Fatalf("explicit storage_cost: 0 MUST be treated as known $0.00/h, got unknown=%s", v.unknownRateSummary())
		}
		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp: %v", err)
		}
		if len(rp.created) != 1 {
			t.Fatalf("explicit free stopped storage MUST allow renting $0.27/h A5000 under $0.28/h cap, rented %d", len(rp.created))
		}
	})

	t.Run("explicit_dph_total_equal_dph_base_is_known_free_storage", func(t *testing.T) {
		var inst vastInstance
		raw := fmt.Sprintf(`{"id":98203,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","disk_space":100,"dph_base":1.44,"dph_total":1.44,"start_date":%d}`, now.Unix())
		if err := json.Unmarshal([]byte(raw), &inst); err != nil {
			t.Fatal(err)
		}
		r := vastInstanceRental(inst)
		if r.DiskCost != 0 || r.DiskCostUnknown {
			t.Fatalf("dph_total==dph_base should be known $0 storage, got DiskCost=%.4f DiskCostUnknown=%v", r.DiskCost, r.DiskCostUnknown)
		}
	})
}

type review28HookExaminerProv struct {
	onOffers func(ctx context.Context, maxPrice float64) ([]ExaminerOffer, error)
	onRent   func(ctx context.Context, offerID string, l ExaminerLaunch) (string, error)
	insts    []ExaminerInstance
	launches []ExaminerLaunch
}

func (p *review28HookExaminerProv) ExaminerOffers(ctx context.Context, maxPrice float64) ([]ExaminerOffer, error) {
	return p.onOffers(ctx, maxPrice)
}
func (p *review28HookExaminerProv) RentExaminer(ctx context.Context, offerID string, l ExaminerLaunch) (string, error) {
	p.launches = append(p.launches, l)
	return p.onRent(ctx, offerID, l)
}
func (p *review28HookExaminerProv) ListExaminers(context.Context) ([]ExaminerInstance, error) {
	return append([]ExaminerInstance(nil), p.insts...), nil
}
func (p *review28HookExaminerProv) EndExaminer(context.Context, string) error { return nil }

// Review 28 P2 #3: Examiner.Reconcile MUST refresh daily spend, attempt timestamp, TLS cert
// validity, and watchdog ExpireAt immediately before EACH paid create (after ExaminerOffers and
// after any errNoRoom fallback), clearing any failed errNoRoom reservation immediately.
func TestReview28ExaminerRefreshesDailySpendAndDeadlineBeforeEachCreate(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 14, 0, 0, 0, time.UTC)

	seedDailySpendAndWorker := func(t *testing.T, f *Fleet, spentBefore float64, workerCost float64) {
		t.Helper()
		// Seed $spentBefore from an earlier ended pod today + a live worker accruing workerCost/h starting at t0.
		if spentBefore > 0 {
			priorStart := t0.Add(-2 * time.Hour)
			priorEnd := t0.Add(-1 * time.Hour)
			if _, err := appendSpendRecord(f.spentLog(), podRecord{
				ID: "prior-pod", Market: "runpod", Handle: "prior", GPU: "RTX 4090",
				Cost: spentBefore, Start: priorStart, Alive: priorEnd, End: priorEnd,
			}, true); err != nil {
				t.Fatal(err)
			}
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("runpod", "live-w1"): {
				ID: "live-w1", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090",
				Cost: workerCost, Start: t0, Alive: t0, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("clock_advances_during_offer_search_blocks_create", func(t *testing.T) {
		cur := t0
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 4.0
		f.o.DailyBudget = 1.00
		f.o.Examiner.MaxPrice = 1.50
		rp.pods["live-w1"] = &Pod{ID: "live-w1", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.20, CreatedAt: t0}
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00028", ExamAt: 0}}}
		seedDailySpendAndWorker(t, f, 0.995, 0.20)

		prov := &review28HookExaminerProv{
			onOffers: func(context.Context, float64) ([]ExaminerOffer, error) {
				// 2 minutes elapse during slow offer search -> live worker adds $0.00667 -> $1.00167 >= $1.00.
				cur = cur.Add(2 * time.Minute)
				return []ExaminerOffer{{ID: "off-1", Card: "RTX 5090", Price: 0.60, DiskCost: 0.05}}, nil
			},
			onRent: func(context.Context, string, ExaminerLaunch) (string, error) {
				t.Fatal("RentExaminer MUST NOT be called once refreshed daily spend reached --daily-budget")
				return "", nil
			},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, prov, func() time.Time { return cur }, f.say, false)
		f.examiner.owner = "test"

		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce: %v", err)
		}
		if len(prov.launches) != 0 {
			t.Fatalf("expected 0 examiner creates after search crossed daily budget, got %d", len(prov.launches))
		}
	})

	t.Run("clock_advances_after_errNoRoom_blocks_second_offer_and_clears_pending", func(t *testing.T) {
		cur := t0
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 4.0
		f.o.DailyBudget = 1.00
		f.o.Examiner.MaxPrice = 1.50
		rp.pods["live-w1"] = &Pod{ID: "live-w1", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.20, CreatedAt: t0}
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00028", ExamAt: 0}}}
		seedDailySpendAndWorker(t, f, 0.995, 0.20)

		var attempts []string
		prov := &review28HookExaminerProv{
			onOffers: func(context.Context, float64) ([]ExaminerOffer, error) {
				return []ExaminerOffer{
					{ID: "off-1", Card: "RTX 5090", Price: 0.60, DiskCost: 0.05},
					{ID: "off-2", Card: "RTX 5090", Price: 0.65, DiskCost: 0.05},
				}, nil
			},
			onRent: func(_ context.Context, offerID string, _ ExaminerLaunch) (string, error) {
				attempts = append(attempts, offerID)
				if offerID == "off-1" {
					cur = cur.Add(2 * time.Minute) // crosses $1.00 daily budget before off-2
					return "", errNoRoom
				}
				t.Fatalf("offer %s MUST NOT be tried after daily budget was reached", offerID)
				return "", nil
			},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, prov, func() time.Time { return cur }, f.say, false)
		f.examiner.owner = "test"

		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce: %v", err)
		}
		if len(attempts) != 1 || attempts[0] != "off-1" {
			t.Fatalf("expected only off-1 attempted before budget stop, got %v", attempts)
		}
		if stDisk := readExaminerState(f.o.Home); stDisk != nil {
			t.Fatalf("expected clean examiner.json after errNoRoom + budget stop, got %+v", stDisk)
		}
	})

	t.Run("refreshes_watchdog_deadline_and_created_timestamp_after_slow_search", func(t *testing.T) {
		cur := t0
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 4.0
		f.o.DailyBudget = 50.0
		f.o.Examiner.MaxPrice = 1.50
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00028", ExamAt: 0}}}

		prov := &review28HookExaminerProv{
			onOffers: func(context.Context, float64) ([]ExaminerOffer, error) {
				cur = cur.Add(3 * time.Minute)
				return []ExaminerOffer{{ID: "off-fresh", Card: "RTX 5090", Price: 0.60, DiskCost: 0.05}}, nil
			},
			onRent: func(_ context.Context, _ string, _ ExaminerLaunch) (string, error) {
				return "ex-98301", nil
			},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, prov, func() time.Time { return cur }, f.say, false)
		f.examiner.owner = "test"

		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce: %v", err)
		}
		if len(prov.launches) != 1 {
			t.Fatalf("expected 1 examiner create, got %d", len(prov.launches))
		}
		wantCreated := t0.Add(3 * time.Minute)
		wantExpire := wantCreated.Add(45 * time.Minute).Unix()
		if prov.launches[0].ExpireAt != wantExpire {
			t.Fatalf("ExpireAt=%d, want post-search %d (full 45m from attemptNow)", prov.launches[0].ExpireAt, wantExpire)
		}
		stDisk := readExaminerState(f.o.Home)
		if stDisk == nil || !stDisk.Created.Equal(wantCreated) {
			t.Fatalf("examiner.json Created=%v, want post-search %v", stDisk, wantCreated)
		}
	})
}

// Review 28 P2 #4: Vast examiner offer selection and daily spend accounting MUST include the
// one-time 18 GB cold-start model download charge on metered-ingress hosts (`inet_down_cost`).
func TestReview28ExaminerIncludesColdDownloadTransferInSelectionAndSpend(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC)

	t.Run("vast_offer_selection_filters_and_ranks_metered_ingress", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "POST" && r.URL.Path == "/api/v0/bundles/" {
				// Offer 202 has lower base ($0.58) than Offer 201 ($0.60), but $0.02/GB ingress
				// adds $0.36 for 18 GB -> effective first-hour cost $0.94 vs $0.60.
				// Offer 203 is $0.60 + $0.02/GB = $0.96.
				_, _ = w.Write([]byte(`{"offers":[
					{"id":202,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.58,"dph_base":0.53,"storage_cost":0.45,"inet_down_cost":0.02,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"},
					{"id":201,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"},
					{"id":203,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.02,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}
				]}`))
				return
			}
			http.NotFound(w, r)
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }

		// Under $0.61/h cap, ONLY free-ingress offer 201 fits; metered offers 202 ($0.94) & 203 ($0.96) are excluded.
		capped, err := vm.ExaminerOffers(context.Background(), 0.61)
		if err != nil {
			t.Fatalf("ExaminerOffers(0.61): %v", err)
		}
		if len(capped) != 1 || capped[0].ID != "201" || capped[0].TransferDollars != 0 {
			t.Fatalf("under $0.61 cap want only free-ingress offer 201, got %+v", capped)
		}

		// Under $1.50/h cap, all 3 fit and free-ingress 201 ($0.60) ranks ahead of metered 202 ($0.94) & 203 ($0.96).
		all, err := vm.ExaminerOffers(context.Background(), 1.50)
		if err != nil {
			t.Fatalf("ExaminerOffers(1.50): %v", err)
		}
		if len(all) != 3 || all[0].ID != "201" || all[1].ID != "202" || all[2].ID != "203" {
			t.Fatalf("expected ranking [201, 202, 203] by price+transfer, got %+v", all)
		}
		if math.Abs(all[2].TransferDollars-0.36) > 1e-6 {
			t.Fatalf("expected 18 GB * $0.02/GB = $0.36 transfer on offer 203, got %.6f", all[2].TransferDollars)
		}
	})

	t.Run("fifteen_minute_metered_examiner_bills_rental_plus_transfer_without_day2_double_charge", func(t *testing.T) {
		cur := t0
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 2.00
		f.o.DailyBudget = 10.00
		f.o.Examiner.MaxPrice = 1.50

		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "ex-metered", Card: "RTX 5090", Price: 0.60, DiskCost: 0.05, TransferDollars: 0.36}},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return cur }, f.say, false)
		f.examiner.owner = "test"
		f.examiner.onSpent = func(rec podRecord) error { return appendExaminerSpend(f.spentLog(), rec) }

		// 1. Rent metered examiner at 12:00.
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00028", ExamAt: 0}}}
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("rent reconcile: %v", err)
		}
		if len(exProv.rented) != 1 {
			t.Fatalf("expected 1 examiner rented, got %d", len(exProv.rented))
		}

		// 2. Advance 15 minutes (12:15): live snapshot MUST report hourly=$0.96 ($0.60+$0.36) and accrued=$0.51 ($0.15+$0.36).
		cur = t0.Add(15 * time.Minute)
		live, hourly, accrued, err := f.examiner.ActiveSnapshot(cur)
		if err != nil {
			t.Fatal(err)
		}
		if live != 1 || math.Abs(hourly-0.96) > 1e-4 || math.Abs(accrued-0.51) > 1e-4 {
			t.Fatalf("at +15m want live=1 hourly=$0.96 accrued=$0.51, got live=%d hourly=$%.4f accrued=$%.4f", live, hourly, accrued)
		}

		// 3. Exam posted at 12:15 -> tear down and retire to spent.jsonl with FixedCost=$0.36 -> Day 1 total == $0.51.
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00028", ExamAt: cur.Unix()}}}
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("teardown reconcile: %v", err)
		}
		l, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		day1Spent, err := f.spent(l, startOfDay(cur))
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(day1Spent-0.51) > 1e-4 {
			t.Fatalf("retired 15m metered examiner Day 1 spend = $%.4f, want $0.51 ($0.15 rental + $0.36 transfer)", day1Spent)
		}

		// 4. On UTC Day 2, Day 1's cold-start transfer MUST NOT be double-charged.
		day2 := time.Date(2026, 11, 28, 0, 10, 0, 0, time.UTC)
		cur = day2
		day2Spent, err := f.spent(l, startOfDay(day2))
		if err != nil {
			t.Fatal(err)
		}
		if day2Spent != 0 {
			t.Fatalf("UTC Day 2 spend must not re-bill Day 1 FixedCost, got $%.4f", day2Spent)
		}
	})

	t.Run("daily_budget_blocks_metered_offer_exceeding_remaining_budget", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 2.00
		f.o.DailyBudget = 1.00
		f.o.Examiner.MaxPrice = 1.50
		if _, err := appendSpendRecord(f.spentLog(), podRecord{
			ID: "prior-today", Market: "runpod", Handle: "prior", GPU: "RTX 4090",
			Cost: 0.80, Start: t0.Add(-2 * time.Hour), Alive: t0.Add(-1 * time.Hour), End: t0.Add(-1 * time.Hour),
		}, true); err != nil {
			t.Fatal(err)
		}
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00028", ExamAt: 0}}}
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "ex-metered", Card: "RTX 5090", Price: 0.60, DiskCost: 0.05, TransferDollars: 0.36}},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return t0 }, f.say, false)
		f.examiner.owner = "test"

		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce: %v", err)
		}
		if len(exProv.rented) != 0 {
			t.Fatalf("metered offer with $0.36 transfer exceeding $0.20 remaining daily budget MUST NOT rent, rented %d", len(exProv.rented))
		}
	})
}

// Review 28 P2 #5: Explicit `--gpu` names MUST still pass `fits()` (CUDA maker, VRAM floor,
// unfitGPU architecture/bf16 filter, and two-pass lease speed check) before being ordered.
func TestReview28NamedGPUsEnforceEligibilityAndLeaseChecks(t *testing.T) {
	t.Run("gpu_v100_rejected_by_up", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, logs := testFleet(t, rp, st, 2)
		f.o.Cloud = "COMMUNITY"
		f.o.MinGPUMemory = 12
		f.o.GPUs = []string{"V100"}
		rp.extraCommunity = []map[string]any{
			{"id": "Tesla V100-PCIE-16GB", "name": "V100", "manufacturer": "NVIDIA", "memory": 16, "price": map[string]any{"community": 0.30}, "availability": "HIGH"},
		}
		rp.extraPrices = map[string]float64{"Tesla V100-PCIE-16GB": 0.30}
		st.work = Work{LeaseSeconds: int((5 * time.Hour).Seconds()), Rounds: []WorkRound{{ID: "s3-o00028", GradesWanted: 2}}}

		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp: %v", err)
		}
		if len(rp.created) != 0 {
			t.Fatalf("--gpu V100 MUST NOT rent an unfit non-bf16 V100, rented %+v", rp.created)
		}
		if !strings.Contains(logs.String(), "ignoring ineligible --gpu V100") {
			t.Fatalf("expected log explaining why --gpu V100 was ignored, got:\n%s", logs.String())
		}
	})

	t.Run("gpu_a5000_rejected_under_one_hour_lease", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, logs := testFleet(t, rp, st, 2)
		f.o.Cloud = "SECURE"
		f.o.MinGPUMemory = 12
		f.o.GPUs = []string{"RTX A5000"}
		st.work = Work{LeaseSeconds: int(time.Hour.Seconds()), Rounds: []WorkRound{{ID: "s3-o00028", GradesWanted: 2}}}

		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp: %v", err)
		}
		if len(rp.created) != 0 {
			t.Fatalf("--gpu RTX A5000 MUST NOT rent under a 1h lease (2*pass+margin > 1h), rented %+v", rp.created)
		}
		if !strings.Contains(logs.String(), "too slow for 1h0m0s job lease") {
			t.Fatalf("expected lease-speed rejection log for --gpu RTX A5000, got:\n%s", logs.String())
		}
	})

	t.Run("gpu_mixed_skips_ineligible_and_preserves_order", func(t *testing.T) {
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.o.Cloud = "COMMUNITY"
		f.o.MinGPUMemory = 12
		f.o.GPUs = []string{"V100", "RTX A5000", "RTX 4090"}
		rp.extraCommunity = []map[string]any{
			{"id": "Tesla V100-PCIE-16GB", "name": "V100", "manufacturer": "NVIDIA", "memory": 16, "price": map[string]any{"community": 0.30}, "availability": "HIGH"},
			{"id": "NVIDIA RTX A5000", "name": "RTX A5000", "manufacturer": "NVIDIA", "memory": 24, "price": map[string]any{"community": 0.27}, "availability": "HIGH"},
		}
		rp.extraPrices = map[string]float64{
			"Tesla V100-PCIE-16GB": 0.30,
			"NVIDIA RTX A5000":     0.27,
		}
		// 2h lease excludes RTX A5000 (~2h32m) while allowing RTX 4090 (~1h32m).
		st.work = Work{LeaseSeconds: int((2 * time.Hour).Seconds()), Rounds: []WorkRound{{ID: "s3-o00028", GradesWanted: 2}}}

		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp: %v", err)
		}
		if len(rp.created) != 1 || rp.created[0].GPU.ID != "NVIDIA GeForce RTX 4090" {
			t.Fatalf("expected ineligible V100 & A5000 skipped and RTX 4090 rented, got %+v", rp.created)
		}
	})
}

// Review 28 Gate 4 edge cases:
//  1. 404 (!exists) on a stopped worker with unobserved [StoppedSeen, now] gap bills conservative
//     compute across workers resolve (--end and read-only) and Fleet.note (retireGone).
//  2. Positive storage_cost with missing disk_space and omitted dph_total is marked DiskCostUnknown=true.
//  3. betterRental never lets an unknown-disk-cost stopped duplicate overwrite a known-disk-cost one.
//  4. Fleet.end subtracts the pre-lookup disk rate from v.Hourly rather than post-lookup mutated rec.DiskCost.
//  5. Reconcile & EnforceTimeout merge Unresolved TransferDollars/Price/Created before recording ended spend.
func TestReview28Gate4EdgeCases(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC)
	t1 := t0.Add(time.Minute)
	tEnd := t0.Add(2 * time.Hour)
	wantConservative := (1.0/60.0)*0.06 + (119.0/60.0)*1.50 // $2.976

	t.Run("stopped_worker_404_bills_conservative_gap_across_resolve_and_note", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			run  func(ctx context.Context, f *Fleet) error
		}{
			{"workers_resolve_end", func(ctx context.Context, f *Fleet) error { return cmdWorkersResolve(ctx, f, true, "") }},
			{"workers_resolve_readonly", func(ctx context.Context, f *Fleet) error { return cmdWorkersResolve(ctx, f, false, "") }},
			{"fleet_look_retire_gone", func(ctx context.Context, f *Fleet) error { _, err := f.look(ctx); return err }},
		} {
			t.Run(tc.name, func(t *testing.T) {
				vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					http.NotFound(w, r) // Lookup & DELETE return 404
				}))
				defer vastSrv.Close()

				rp, st := newFakeRunPod(t), newFakeStet(t)
				f, _ := testFleet(t, rp, st, 1)
				f.now = func() time.Time { return tEnd }
				vm := newVast(vastSrv.URL, "vast-key")
				vm.a.sleep = func(context.Context, time.Duration) error { return nil }
				f.markets = []Market{vm}
				if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
					ledgerKey("vast", "98401"): {
						ID: "98401", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
						Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true, Terminating: true,
						Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
					},
				}}); err != nil {
					t.Fatal(err)
				}
				if err := tc.run(context.Background(), f); err != nil {
					t.Fatalf("%s: %v", tc.name, err)
				}
				l, err := f.readLedger()
				if err != nil {
					t.Fatal(err)
				}
				spent, err := f.spent(l, startOfDay(tEnd))
				if err != nil {
					t.Fatal(err)
				}
				if math.Abs(spent-wantConservative) > 1e-4 {
					t.Fatalf("%s on 404 stopped worker: spent=$%.4f, want conservative $%.4f", tc.name, spent, wantConservative)
				}
			})
		}
	})

	t.Run("positive_storage_cost_without_disk_space_is_unknown_and_better_rental_symmetric", func(t *testing.T) {
		var inst vastInstance
		raw := fmt.Sprintf(`{"id":98402,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_base":1.44,"storage_cost":0.432,"start_date":%d}`, t0.Unix())
		if err := json.Unmarshal([]byte(raw), &inst); err != nil {
			t.Fatal(err)
		}
		r := vastInstanceRental(inst)
		if !r.DiskCostUnknown {
			t.Fatalf("positive storage_cost with omitted disk_space MUST set DiskCostUnknown=true, got %+v", r)
		}

		known := &Rental{Market: "vast", ID: "98402", State: "stopped", DiskCost: 0.06, DiskCostUnknown: false, PartialRate: true}
		unk := &Rental{Market: "vast", ID: "98402", State: "stopped", DiskCost: 0, DiskCostUnknown: true, Price: 1.44, PartialRate: false}
		if betterRental(known, unk) {
			t.Fatal("betterRental MUST NOT let DiskCostUnknown=true overwrite known DiskCost")
		}
		if !betterRental(unk, known) {
			t.Fatal("betterRental MUST prefer known DiskCost over DiskCostUnknown=true")
		}
	})

	t.Run("fleet_end_subtracts_pre_lookup_disk_rate_from_view_hourly", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/98403/":
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":{"id":98403,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.40,"dph_base":1.44,"start_date":%d}}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/98403/":
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return tEnd }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}

		rec := &podRecord{
			ID: "98403", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
			Cost: 1.50, DiskCost: 0, DiskCostUnknown: true, Tracked: true, Stopped: true,
			Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
		}
		v := &View{
			Ledger:          &ledger{Pods: map[string]*podRecord{ledgerKey("vast", "98403"): rec}},
			Hourly:          1.50, // Worker A's live $1.50/h; stopped B contributed $0 before lookup
			UnknownRateKeys: map[string]string{ledgerKey("vast", "98403"): "stet-rp-01"},
		}
		r := &Rental{Market: "vast", ID: "98403", Name: f.keys[0].Handle, State: "stopped", Status: "as recorded", DiskCostUnknown: true}
		if err := f.end(context.Background(), v, []Ending{{Rental: r, Why: "stopped worker"}}); err != nil {
			t.Fatalf("f.end: %v", err)
		}
		if math.Abs(v.Hourly-1.50) > 1e-6 {
			t.Fatalf("f.end subtracted post-lookup rate from v.Hourly: got $%.4f, want $1.5000", v.Hourly)
		}
	})

	t.Run("unresolved_orphan_preserves_transfer_dollars_on_later_reconcile_teardown", func(t *testing.T) {
		endAt := t0.Add(15 * time.Minute)
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return endAt }
		owner := "abcdef012345"
		if err := os.WriteFile(examinerOwnerPath(f.o.Home), []byte(owner+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		// Seed examiner.json with ONLY an Unresolved metered orphan (InstanceID == "").
		if err := writeExaminerState(f.o.Home, &examinerState{
			Unresolved: []ExaminerInstance{{
				ID: "ex-orphan-1", Label: examinerLabelPrefix + "-" + owner + "-s3-o00028-abcd1234",
				State: "running", Price: 0.60, DiskCost: 0.05, TransferDollars: 0.36, Created: t0, ObservedLiveAt: t0,
			}},
		}); err != nil {
			t.Fatal(err)
		}
		// Provider lists the orphan WITHOUT inet_down_cost (TransferDollars == 0) and WITHOUT Price/Created.
		exProv := &fakeExaminerProv{
			insts: map[string]ExaminerInstance{
				"ex-orphan-1": {
					ID: "ex-orphan-1", Label: examinerLabelPrefix + "-" + owner + "-s3-o00028-abcd1234",
					State: "running",
				},
			},
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return endAt }, f.say, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(f.spentLog(), rec) }

		// Idle reconcile tears down ex-orphan-1 and MUST preserve TransferDollars=$0.36, Price=$0.60, Created=t0 -> $0.51!
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 4}); err != nil {
			t.Fatalf("Reconcile: %v", err)
		}
		l, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		spent, err := f.spent(l, startOfDay(endAt))
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(spent-0.51) > 1e-4 {
			t.Fatalf("ended Unresolved orphan lost TransferDollars/Price/Created: spent=$%.4f, want $0.51", spent)
		}
	})
}

// Review 29 P1 #2: When a stopped Vast worker is omitted from the listing and Lookup returns 503
// (or the market listing itself fails), the controller MUST NOT free its slot, hourly compute
// budget, or conservative daily spend during the outage: it reserves 1 live slot, the known
// running rate ($1.50/h), and conservative spend since StoppedSeen ($2.976) without mutating
// fleet.json on disk, blocking both worker and examiner admission during the outage.
func TestReview29InconclusiveLookupReservesSlotRateAndSpendDuringOutage(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC)
	t1 := t0.Add(time.Minute)
	noon := t0.Add(2 * time.Hour)
	wantConservative := (1.0/60.0)*0.06 + (119.0/60.0)*1.50 // $2.976

	t.Run("omitted_stopped_worker_with_503_lookup_blocks_up_during_outage", func(t *testing.T) {
		var mode atomic.Value
		mode.Store("outage")
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch mode.Load().(string) {
			case "outage":
				if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				if (r.Method == "GET" || r.Method == "DELETE") && r.URL.Path == "/api/v0/instances/99101/" {
					http.Error(w, "service unavailable", http.StatusServiceUnavailable)
					return
				}
			case "running":
				if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
					_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99101,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
					return
				}
			case "stopped":
				if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
					_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":99101,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_total":0.06,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}],"next_token":null}`, t0.Unix())))
					return
				}
			}
			http.NotFound(w, r)
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return noon }
		f.o.Cloud = "SECURE"
		f.o.MinGPUMemory = 12
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00029", GradesWanted: 2}}}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99101"): {
				ID: "99101", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		// 1. During the 503 outage, f.look MUST report 1 live, $1.50/h, $2.976 today.
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look during outage: %v", err)
		}
		if v.liveWorkerCount() != 1 || math.Abs(v.Hourly-1.50) > 1e-4 || math.Abs(v.Today-wantConservative) > 1e-4 {
			t.Fatalf("during 503 lookup want 1 live / $1.50/h / $%.4f today, got %d live / $%.4f/h / $%.4f today",
				wantConservative, v.liveWorkerCount(), v.Hourly, v.Today)
		}

		// 2. Each limit individually (--max 1, --max-hourly 1.50, --daily-budget 2) MUST block cmdUp during the outage!
		for _, tc := range []struct {
			name         string
			maxWorkers   int
			maxHourly    float64
			dailyBudget  float64
			wantDailyErr bool
		}{
			{"combined_caps", 1, 1.50, 2.00, true},
			{"max_workers_only", 1, 10.0, 50.0, false},
			{"max_hourly_only", 4, 1.50, 50.0, false},
			{"daily_budget_only", 4, 10.0, 2.00, true},
		} {
			f.o.MaxWorkers, f.o.MaxHourly, f.o.DailyBudget = tc.maxWorkers, tc.maxHourly, tc.dailyBudget
			err := cmdUp(context.Background(), f, 1)
			if tc.wantDailyErr {
				if err == nil || !strings.Contains(err.Error(), "$2.98") {
					t.Fatalf("cmdUp (%s) expected daily budget error mentioning $2.98, got %v", tc.name, err)
				}
			} else if err != nil {
				t.Fatalf("cmdUp (%s): %v", tc.name, err)
			}
			if len(rp.created) != 0 {
				t.Fatalf("cmdUp (%s) MUST NOT create a rental during inconclusive lookup, created %d", tc.name, len(rp.created))
			}
			// Also verify tick() (scale) blocks under each cap during the outage (when DELETE also 503s).
			if err := tick(context.Background(), f); err != nil {
				t.Fatalf("tick (%s): %v", tc.name, err)
			}
			if len(rp.created) != 0 {
				t.Fatalf("tick (%s) MUST NOT create a rental during inconclusive lookup, created %d", tc.name, len(rp.created))
			}
		}

		// 3. fleet.json on disk must stay unmutated (Stopped=true, StoppedSeen=10:01) so recovery is exact.
		lDisk, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		rec := lDisk.Pods[ledgerKey("vast", "99101")]
		if rec == nil || !rec.Stopped || !rec.StoppedSeen.Equal(t1) {
			t.Fatalf("inconclusive lookup must preserve Stopped=true & StoppedSeen=%v on disk, got %+v", t1, rec)
		}

		// 4. If provider recovers confirming still stopped -> returns to 0 live, $0.06/h, $0.12 today!
		mode.Store("stopped")
		vStopped, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look after stopped recovery: %v", err)
		}
		if vStopped.liveWorkerCount() != 0 || math.Abs(vStopped.Hourly-0.06) > 1e-4 || math.Abs(vStopped.Today-0.12) > 1e-4 {
			t.Fatalf("after confirmed stopped recovery want 0 live / $0.06/h / $0.12 today, got %d / $%.4f / $%.4f",
				vStopped.liveWorkerCount(), vStopped.Hourly, vStopped.Today)
		}

		// 5. Re-seed outage then recover as running -> 1 live (never 2!), $1.50/h, $2.976 today.
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99101"): {
				ID: "99101", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		mode.Store("running")
		vRun, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look after running recovery: %v", err)
		}
		if vRun.liveWorkerCount() != 1 || math.Abs(vRun.Hourly-1.50) > 1e-4 || math.Abs(vRun.Today-wantConservative) > 1e-4 {
			t.Fatalf("after running recovery want 1 live / $1.50/h / $%.4f today, got %d / $%.4f / $%.4f",
				wantConservative, vRun.liveWorkerCount(), vRun.Hourly, vRun.Today)
		}
	})

	t.Run("omitted_stopped_worker_with_503_lookup_blocks_examiner_during_outage", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				return
			}
			if r.Method == "GET" && r.URL.Path == "/api/v0/instances/99102/" {
				http.Error(w, "service unavailable", http.StatusServiceUnavailable)
				return
			}
			http.NotFound(w, r)
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return noon }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00029", ExamAt: 0}}}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99102"): {
				ID: "99102", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "ex-5090", Card: "RTX 5090", Price: 0.60, DiskCost: 0.05}},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return noon }, f.say, false)
		f.examiner.owner = "abcdef012345"

		for _, tc := range []struct {
			name        string
			maxWorkers  int
			maxHourly   float64
			dailyBudget float64
		}{
			{"max_workers_only", 1, 10.0, 50.0},
			{"max_hourly_only", 4, 1.50, 50.0},
			{"daily_budget_only", 4, 10.0, 2.00},
		} {
			f.o.MaxWorkers, f.o.MaxHourly, f.o.DailyBudget = tc.maxWorkers, tc.maxHourly, tc.dailyBudget
			if err := reconcileExaminerOnce(context.Background(), f); err != nil {
				t.Fatalf("reconcileExaminerOnce (%s): %v", tc.name, err)
			}
			if len(exProv.rented) != 0 {
				t.Fatalf("reconcileExaminerOnce (%s) MUST NOT rent examiner during inconclusive lookup, rented %d", tc.name, len(exProv.rented))
			}
		}
	})

	t.Run("listing_outage_on_stopped_worker_also_reserves_slot_rate_and_spend", func(t *testing.T) {
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "service unavailable", http.StatusServiceUnavailable)
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return noon }
		f.o.Cloud = "SECURE"
		f.o.MinGPUMemory = 12
		f.o.MaxWorkers = 1
		f.o.MaxHourly = 1.50
		f.o.DailyBudget = 2.00
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00029", GradesWanted: 2}}}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99103"): {
				ID: "99103", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look during listing outage: %v", err)
		}
		if v.liveWorkerCount() != 1 || math.Abs(v.Hourly-1.50) > 1e-4 || math.Abs(v.Today-wantConservative) > 1e-4 {
			t.Fatalf("during listing outage want 1 live / $1.50/h / $%.4f today, got %d / $%.4f / $%.4f",
				wantConservative, v.liveWorkerCount(), v.Hourly, v.Today)
		}
		if err := cmdUp(context.Background(), f, 1); err == nil || !strings.Contains(err.Error(), "$2.98") {
			t.Fatalf("cmdUp during listing outage expected daily budget error mentioning $2.98, got %v", err)
		}
		if len(rp.created) != 0 {
			t.Fatalf("cmdUp MUST NOT create a rental during Vast listing outage, created %d", len(rp.created))
		}
		f.o.DailyBudget = 50.0
		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp (--max 1 during listing outage): %v", err)
		}
		if len(rp.created) != 0 {
			t.Fatalf("cmdUp MUST NOT bypass --max 1 during Vast listing outage, created %d", len(rp.created))
		}
		f.o.MaxWorkers = 4
		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp (--max-hourly 1.50 during listing outage): %v", err)
		}
		if len(rp.created) != 0 {
			t.Fatalf("cmdUp MUST NOT bypass --max-hourly 1.50 during Vast listing outage, created %d", len(rp.created))
		}
	})

	t.Run("unconfirmed_stopped_worker_not_destroyed_by_tick_or_down_and_reserves_slot_in_status_and_policy", func(t *testing.T) {
		var deletes atomic.Int32
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99104/":
				http.Error(w, "service unavailable", http.StatusServiceUnavailable)
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99104/":
				deletes.Add(1)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, buf := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return noon }
		f.o.MaxWorkers = 1
		f.o.MaxHourly = 10.0
		f.o.DailyBudget = 50.0
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00029", GradesWanted: 2}}}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99104"): {
				ID: "99104", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		// 1. cmdStatus must show unconfirmed and MUST NOT claim `would rent 1` or `would end 1`.
		buf.Reset()
		if err := cmdStatus(context.Background(), f); err != nil {
			t.Fatalf("cmdStatus: %v", err)
		}
		if got := buf.String(); !strings.Contains(got, "unconfirmed") || strings.Contains(got, "would rent") || strings.Contains(got, "would end") {
			t.Fatalf("cmdStatus during unconfirmed stopped worker should show unconfirmed without renting/ending:\n%s", got)
		}

		// 2. tick() MUST NOT call DELETE on the unconfirmed stopped worker even when DELETE would 200,
		//    and MUST NOT launch a replacement past --max 1!
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		if deletes.Load() != 0 || len(rp.created) != 0 {
			t.Fatalf("tick MUST NOT destroy unconfirmed stopped worker or launch past --max 1: deletes=%d created=%d", deletes.Load(), len(rp.created))
		}

		// 3. cmdDown without --force MUST leave the unconfirmed worker alone; --force ends it.
		if err := cmdDown(context.Background(), f, false, nil); err != nil {
			t.Fatalf("cmdDown (no force): %v", err)
		}
		if deletes.Load() != 0 {
			t.Fatalf("cmdDown without --force MUST NOT destroy unconfirmed worker: deletes=%d", deletes.Load())
		}
		if err := cmdDown(context.Background(), f, true, nil); err != nil {
			t.Fatalf("cmdDown (--force): %v", err)
		}
		if deletes.Load() != 1 {
			t.Fatalf("cmdDown --force should destroy unconfirmed worker once, got deletes=%d", deletes.Load())
		}
	})

	t.Run("unconfirmed_stopped_worker_counts_in_dLive_so_idle_worker_evicts_for_examiner_and_unknown_rate_end_keeps_hourly", func(t *testing.T) {
		var termResumedDeletes atomic.Int32
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99105/":
				http.Error(w, "service unavailable", http.StatusServiceUnavailable)
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99106/":
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":{"id":99106,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99106/":
				t.Error("non-forced f.end MUST NOT DELETE a worker that pre-delete Lookup confirmed resumed running")
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/99108/":
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":{"id":99108,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_total":1.50,"dph_base":1.44,"disk_space":100,"storage_cost":0.432,"start_date":%d}}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99108/":
				termResumedDeletes.Add(1)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/99107/":
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return noon }
		f.o.MaxWorkers = 2 // 1 unconfirmed Vast worker + 1 idle RunPod worker + 1 required examiner -> idle RunPod MUST evict!
		f.o.MaxHourly = 10.0
		f.o.DailyBudget = 50.0
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)

		rp.pods["rp-idle"] = &Pod{ID: "rp-idle", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.40, CreatedAt: t0}
		st.work = Work{
			Rounds:   []WorkRound{{ID: "s3-o00029", GradesWanted: 1, ExamAt: 0}},
			Machines: []Machine{{Handle: f.keys[1].Handle, LastSeen: noon.Add(-10 * time.Second).Unix()}},
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "99105"): {
				ID: "99105", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
			},
			ledgerKey("runpod", "rp-idle"): {
				ID: "rp-idle", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 4090",
				Cost: 0.40, Start: t0, Alive: noon,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "ex-5090", Card: "RTX 5090", Price: 0.60, DiskCost: 0.05}},
		}
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, func() time.Time { return noon }, f.say, false)
		f.examiner.owner = "abcdef012345"

		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		rp.mu.Lock()
		_, stillAlive := rp.pods["rp-idle"]
		rp.mu.Unlock()
		if stillAlive {
			t.Fatalf("expected idle RunPod worker evicted to free slot for examiner alongside unconfirmed worker, but rp-idle is still alive")
		}
		if len(exProv.rented) != 1 {
			t.Fatalf("expected examiner rented once idle RunPod worker evicted, rented=%d", len(exProv.rented))
		}

		// Gate 4 P1 #1 & P2 #2: non-forced f.end skips DELETE when pre-delete Lookup confirms resumed;
		// forced f.end on unconfirmed stopped rental with Price==0 & DiskCost==0.06 MUST NOT subtract DiskCost from v.Hourly.
		recResumed := &podRecord{
			ID: "99106", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
			Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true,
			Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
		}
		recUnknown := &podRecord{
			ID: "99107", Market: "vast", Handle: f.keys[1].Handle, GPU: "RTX 5090",
			Cost: 0, DiskCost: 0.06, Tracked: true, Stopped: true,
			Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
		}
		recTermResumed := &podRecord{
			ID: "99108", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
			Cost: 1.50, DiskCost: 0.06, Tracked: true, Stopped: true, Terminating: true,
			Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t1,
		}
		v := &View{
			Ledger: &ledger{Pods: map[string]*podRecord{
				ledgerKey("vast", "99106"): recResumed,
				ledgerKey("vast", "99107"): recUnknown,
				ledgerKey("vast", "99108"): recTermResumed,
			}},
			UnconfirmedKeys: map[string]bool{
				ledgerKey("vast", "99106"): true,
				ledgerKey("vast", "99107"): true,
				ledgerKey("vast", "99108"): true,
			},
			Hourly: 3.00, // 99106 ($1.50) + 99108 ($1.50); 99107 contributed $0 because Price==0
		}
		rResumed := &Rental{Market: "vast", ID: "99106", Name: f.keys[0].Handle, State: "stopped", Unconfirmed: true, Price: 1.50, DiskCost: 0.06}
		rUnknown := &Rental{Market: "vast", ID: "99107", Name: f.keys[1].Handle, State: "stopped", Unconfirmed: true, Price: 0, DiskCost: 0.06}
		rTermResumed := &Rental{Market: "vast", ID: "99108", Name: f.keys[0].Handle, State: "stopped", Terminating: true, Unconfirmed: true, Price: 1.50, DiskCost: 0.06}
		if err := f.end(context.Background(), v, []Ending{
			{Rental: rResumed, Why: "stopped worker"},
			{Rental: rUnknown, Why: "ended by hand", Forced: true},
			{Rental: rTermResumed, Why: "outstanding termination"},
		}); err != nil {
			t.Fatalf("f.end: %v", err)
		}
		if recResumed.Stopped || rResumed.Unconfirmed || rResumed.State != "running" || v.UnconfirmedKeys[ledgerKey("vast", "99106")] {
			t.Fatalf("resumed worker 99106 should sync in-memory View + ledger to confirmed running: rec=%+v r=%+v unconfirmed=%v", recResumed, rResumed, v.UnconfirmedKeys)
		}
		if termResumedDeletes.Load() != 1 {
			t.Fatalf("already-Terminating worker 99108 MUST still be deleted even if Lookup sees resumed running, deletes=%d", termResumedDeletes.Load())
		}
		if math.Abs(v.Hourly-1.50) > 1e-6 {
			t.Fatalf("after ending 99108 ($1.50) and unknown-rate 99107 ($0), v.Hourly MUST remain $1.5000 (99106 only): got $%.4f", v.Hourly)
		}
	})
}

// Review 29 P2 #3: When a fast bandwidth tier (>=1500 Mbps) has only metered-ingress offers whose
// cold-start download charge exceeds the remaining daily budget, examiner offer search MUST fall
// through to slower tiers (>=500 / >=200 Mbps) to rent an affordable/free-ingress host, while
// still re-checking live daily spend immediately before each create.
func TestReview29ExaminerFallsBackToAffordableTierWhenFastTierExceedsDailyTransfer(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 14, 0, 0, 0, time.UTC)

	t.Run("vast_falls_through_from_1500_metered_tier_to_500_free_ingress_tier", func(t *testing.T) {
		var queriedMinDown []int
		var rentedOffer string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				minDown := 0
				if idm, ok := q["inet_down"].(map[string]any); ok {
					if gte, ok := idm["gte"].(float64); ok {
						minDown = int(gte)
					}
				}
				queriedMinDown = append(queriedMinDown, minDown)
				if minDown >= 1500 {
					// Fast tier: $0.60/h + $0.02/GB ($0.36 transfer > $0.20 remaining today).
					_, _ = w.Write([]byte(`{"offers":[{"id":2901,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.02,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
					return
				}
				// 500 Mbps tier: $0.50/h with free ingress ($0 transfer <= $0.20 remaining today).
				_, _ = w.Write([]byte(`{"offers":[
					{"id":2901,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.02,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"},
					{"id":2902,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.50,"dph_base":0.45,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":600,"geolocation":"US"}
				]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentedOffer = strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/asks/"), "/")
				_, _ = w.Write([]byte(`{"success":true,"new_contract":992902}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		home := t.TempDir()
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return t0 }, nil, false)
		ex.owner = "abcdef012345"

		w := &Work{Rounds: []WorkRound{{ID: "s3-o00029", ExamAt: 0}}}
		budget := ExaminerBudget{
			LiveWorkers: 0, MaxWorkers: 2,
			HourlyNow: 0, MaxHourly: 1.50,
			SpentToday: 0.80, DailyBudget: 1.00, // $0.20 remaining today
			CurrentSpentToday: func() (float64, error) { return 0.80, nil },
		}
		if err := ex.Reconcile(context.Background(), w, budget); err != nil {
			t.Fatalf("Reconcile: %v", err)
		}
		if len(queriedMinDown) != 2 || queriedMinDown[0] != 1500 || queriedMinDown[1] != 500 {
			t.Fatalf("expected Vast search to fall through [1500, 500], got %v", queriedMinDown)
		}
		if rentedOffer != "2902" {
			t.Fatalf("expected free-ingress 600 Mbps offer 2902 rented, got %q", rentedOffer)
		}
	})

	t.Run("mid_search_spend_growth_requeries_tighter_tier_and_keeps_pre_create_recheck", func(t *testing.T) {
		spent := 0.80 // $0.20 remaining initially
		var queriedCaps []float64
		var rentedOffer string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				minDown := 0
				if idm, ok := q["inet_down"].(map[string]any); ok {
					if gte, ok := idm["gte"].(float64); ok {
						minDown = int(gte)
					}
				}
				if minDown >= 1500 {
					queriedCaps = append(queriedCaps, spent)
					// First search sees $0.18 transfer offer ($0.01/GB * 18 GB <= $0.20), then spend grows to $0.90 ($0.10 left).
					if spent < 0.85 {
						spent = 0.90
					}
					_, _ = w.Write([]byte(`{"offers":[{"id":2911,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.01,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
					return
				}
				_, _ = w.Write([]byte(`{"offers":[{"id":2912,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.50,"dph_base":0.45,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":600,"geolocation":"US"}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentedOffer = strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/asks/"), "/")
				_, _ = w.Write([]byte(`{"success":true,"new_contract":992912}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		home := t.TempDir()
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return t0 }, nil, false)
		ex.owner = "abcdef012345"

		w := &Work{Rounds: []WorkRound{{ID: "s3-o00029", ExamAt: 0}}}
		budget := ExaminerBudget{
			LiveWorkers: 0, MaxWorkers: 2,
			HourlyNow: 0, MaxHourly: 1.50,
			SpentToday: 0.80, DailyBudget: 1.00,
			CurrentSpentToday: func() (float64, error) { return spent, nil },
		}
		if err := ex.Reconcile(context.Background(), w, budget); err != nil {
			t.Fatalf("Reconcile: %v", err)
		}
		if rentedOffer != "2912" {
			t.Fatalf("after mid-search budget drop to $0.10 remaining, expected requery to rent free-ingress offer 2912, got %q (queried=%v)", rentedOffer, queriedCaps)
		}
	})

	t.Run("dry_run_requery_propagates_search_error_instead_of_claiming_budget_exceeded", func(t *testing.T) {
		calls := 0
		spent := 0.80
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				calls++
				if calls == 1 {
					spent = 0.90 // shrinks remaining budget below offer 2921's $0.18 transfer
					_, _ = w.Write([]byte(`{"offers":[{"id":2921,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.01,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
					return
				}
				http.Error(w, "vast unavailable", http.StatusServiceUnavailable)
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, t.TempDir(), vm, func() time.Time { return t0 }, nil, true)
		ex.owner = "abcdef012345"

		err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00029", ExamAt: 0}}}, ExaminerBudget{
			MaxWorkers: 2, MaxHourly: 1.50, SpentToday: 0.80, DailyBudget: 1.00,
			CurrentSpentToday: func() (float64, error) { return spent, nil },
		})
		if err == nil || !strings.Contains(err.Error(), "searching Vast.ai") {
			t.Fatalf("expected dry-run requery error propagated, got %v", err)
		}
	})
}

// Review 30 P2 #2: When a fast bandwidth tier (>=1500 Mbps) lists an offer that returns a
// definitive stockout (404 / errNoRoom) on create, Examiner.Reconcile MUST advance to slower
// bandwidth tiers (>=500 -> >=200 Mbps) on the same tick while skipping offer IDs already tried,
// and MUST still preserve PendingRent on ambiguous create errors (e.g. 500) without advancing.
func TestReview30ExaminerAdvancesBandwidthTierOnStockout(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 15, 0, 0, 0, time.UTC)

	t.Run("404_on_1500_tier_advances_to_500_tier_and_rents_on_same_tick", func(t *testing.T) {
		var queriedFloors []int
		var attemptedOffers []string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				minDown := 0
				if idm, ok := q["inet_down"].(map[string]any); ok {
					if gte, ok := idm["gte"].(float64); ok {
						minDown = int(gte)
					}
				}
				queriedFloors = append(queriedFloors, minDown)
				if minDown >= 1500 {
					_, _ = w.Write([]byte(`{"offers":[{"id":3001,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
					return
				}
				// 500 Mbps query returns both the stale 2000 Mbps offer AND the rentable 600 Mbps offer.
				_, _ = w.Write([]byte(`{"offers":[{"id":3001,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"},{"id":3002,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.65,"dph_base":0.60,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":600,"geolocation":"US"}]}`))
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/3001/":
				attemptedOffers = append(attemptedOffers, "3001")
				http.Error(w, "not found", http.StatusNotFound)
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/3002/":
				attemptedOffers = append(attemptedOffers, "3002")
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993002}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		home := t.TempDir()
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return t0 }, nil, false)
		ex.owner = "abcdef012345"

		if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00030", ExamAt: 0}}}, ExaminerBudget{
			MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 10.0,
		}); err != nil {
			t.Fatalf("Reconcile: %v", err)
		}
		if !slices.Equal(queriedFloors, []int{1500, 500}) {
			t.Fatalf("expected queried bandwidth floors [1500 500], got %v", queriedFloors)
		}
		if !slices.Equal(attemptedOffers, []string{"3001", "3002"}) {
			t.Fatalf("expected offers [3001 3002] attempted once each (no duplicate 3001 retry), got %v", attemptedOffers)
		}
		if st := readExaminerState(home); st == nil || st.InstanceID != "993002" {
			t.Fatalf("expected examiner rented on 600 Mbps host 993002, got %+v", st)
		}
	})

	t.Run("404_on_1500_and_500_advances_to_200_tier_skipping_tried_ids", func(t *testing.T) {
		var queriedFloors []int
		var attemptedOffers []string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				minDown := 0
				if idm, ok := q["inet_down"].(map[string]any); ok {
					if gte, ok := idm["gte"].(float64); ok {
						minDown = int(gte)
					}
				}
				queriedFloors = append(queriedFloors, minDown)
				switch minDown {
				case 1500:
					_, _ = w.Write([]byte(`{"offers":[{"id":3011,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
				case 500:
					_, _ = w.Write([]byte(`{"offers":[{"id":3011,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"},{"id":3012,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.62,"dph_base":0.57,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":600,"geolocation":"US"}]}`))
				default:
					_, _ = w.Write([]byte(`{"offers":[{"id":3011,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"},{"id":3012,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.62,"dph_base":0.57,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":600,"geolocation":"US"},{"id":3013,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.65,"dph_base":0.60,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":250,"geolocation":"US"}]}`))
				}
			case r.Method == "PUT" && (r.URL.Path == "/api/v0/asks/3011/" || r.URL.Path == "/api/v0/asks/3012/"):
				attemptedOffers = append(attemptedOffers, strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/asks/"), "/"))
				http.Error(w, "gone", http.StatusGone)
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/3013/":
				attemptedOffers = append(attemptedOffers, "3013")
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993013}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		home := t.TempDir()
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return t0 }, nil, false)
		ex.owner = "abcdef012345"

		if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00030", ExamAt: 0}}}, ExaminerBudget{
			MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 10.0,
		}); err != nil {
			t.Fatalf("Reconcile: %v", err)
		}
		if !slices.Equal(queriedFloors, []int{1500, 500, 200}) {
			t.Fatalf("expected queried bandwidth floors [1500 500 200], got %v", queriedFloors)
		}
		if !slices.Equal(attemptedOffers, []string{"3011", "3012", "3013"}) {
			t.Fatalf("expected offers [3011 3012 3013] tried once each, got %v", attemptedOffers)
		}
		if st := readExaminerState(home); st == nil || st.InstanceID != "993013" {
			t.Fatalf("expected examiner rented on 250 Mbps host 993013, got %+v", st)
		}
	})

	t.Run("ambiguous_500_keeps_pending_reservation_and_does_not_advance_tier", func(t *testing.T) {
		var queriedFloors []int
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				if idm, ok := q["inet_down"].(map[string]any); ok {
					if gte, ok := idm["gte"].(float64); ok {
						queriedFloors = append(queriedFloors, int(gte))
					}
				}
				_, _ = w.Write([]byte(`{"offers":[{"id":3021,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.60,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/3021/":
				http.Error(w, "internal error", http.StatusInternalServerError)
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		home := t.TempDir()
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return t0 }, nil, false)
		ex.owner = "abcdef012345"

		err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00030", ExamAt: 0}}}, ExaminerBudget{
			MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 10.0,
		})
		if err == nil {
			t.Fatal("expected ambiguous 500 error from Reconcile")
		}
		if !slices.Equal(queriedFloors, []int{1500}) {
			t.Fatalf("ambiguous 500 MUST NOT advance to slower bandwidth tiers, queried=%v", queriedFloors)
		}
		if st := readExaminerState(home); st == nil || !st.PendingRent {
			t.Fatalf("ambiguous 500 MUST preserve PendingRent reservation on disk, got %+v", st)
		}
	})

	t.Run("stockout_under_headroom_probes_maxBudget_and_reclaims_idle_worker_in_tick", func(t *testing.T) {
		var rentedOffer string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				maxP := 999.0
				if dp, ok := q["dph_total"].(map[string]any); ok {
					if lte, ok := dp["lte"].(float64); ok {
						maxP = lte
					}
				}
				// Offer 3031 ($0.38/h) is stale (404 on PUT); Offer 3032 ($0.55/h) is live and > $0.40 headroom!
				if maxP < 0.55 {
					_, _ = w.Write([]byte(`{"offers":[{"id":3031,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.38,"dph_base":0.33,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
					return
				}
				_, _ = w.Write([]byte(`{"offers":[{"id":3031,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.38,"dph_base":0.33,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"},{"id":3032,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.55,"dph_base":0.50,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/3031/":
				http.Error(w, "not found", http.StatusNotFound)
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/3032/":
				rentedOffer = "3032"
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993032}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 1.00
		f.o.DailyBudget = 50.0
		f.o.Examiner.MaxPrice = 0.80
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 0.80}, f.o.Home, vm, func() time.Time { return t0 }, f.say, false)
		f.examiner.owner = "abcdef012345"

		// Two idle RunPod workers at $0.30/h each ($0.60/h live -> $0.40/h headroom).
		rp.pods["rp-w1"] = &Pod{ID: "rp-w1", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-5 * time.Minute)}
		rp.pods["rp-w2"] = &Pod{ID: "rp-w2", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-5 * time.Minute)}
		st.work = Work{
			Rounds: []WorkRound{{ID: "s3-o00030", GradesWanted: 1, ExamAt: 0}},
			Machines: []Machine{
				{Handle: f.keys[0].Handle, LastSeen: t0.Add(-10 * time.Second).Unix()},
				{Handle: f.keys[1].Handle, LastSeen: t0.Add(-10 * time.Second).Unix()},
			},
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("runpod", "rp-w1"): {ID: "rp-w1", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-5 * time.Minute), Alive: t0},
			ledgerKey("runpod", "rp-w2"): {ID: "rp-w2", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-5 * time.Minute), Alive: t0},
		}}); err != nil {
			t.Fatal(err)
		}

		// tick() hits 404 on 3031, probes maxBudget ($0.80) excluding 3031 -> sets blockedHourly=$0.55 ->
		// evicts one $0.30/h idle worker -> immediately rents 3032 ($0.55/h) on the same tick!
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		if rentedOffer != "3032" {
			t.Fatalf("expected tick() to reclaim idle worker after 3031 stockout and rent 3032, got rentedOffer=%q", rentedOffer)
		}
	})

	t.Run("dry_run_advances_across_multiple_tiers_when_spend_grows_repeatedly", func(t *testing.T) {
		var queriedFloors []int
		spent := 0.20 // $0.80 remaining initially
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				minDown := 0
				if idm, ok := q["inet_down"].(map[string]any); ok {
					if gte, ok := idm["gte"].(float64); ok {
						minDown = int(gte)
					}
				}
				queriedFloors = append(queriedFloors, minDown)
				switch minDown {
				case 1500:
					spent = 0.50 // shrinks remaining to $0.50 -> eliminates $0.54 transfer ($0.03/GB * 18 GB)
					_, _ = w.Write([]byte(`{"offers":[{"id":3041,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.50,"dph_base":0.45,"storage_cost":0.45,"inet_down_cost":0.03,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
				case 500:
					spent = 0.70 // shrinks remaining to $0.30 -> eliminates $0.36 transfer ($0.02/GB * 18 GB)
					_, _ = w.Write([]byte(`{"offers":[{"id":3042,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.50,"dph_base":0.45,"storage_cost":0.45,"inet_down_cost":0.02,"cuda_max_good":13.3,"inet_down":600,"geolocation":"US"}]}`))
				default:
					_, _ = w.Write([]byte(`{"offers":[{"id":3043,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.50,"dph_base":0.45,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":250,"geolocation":"US"}]}`))
				}
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		var logs bytes.Buffer
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, t.TempDir(), vm, func() time.Time { return t0 }, func(format string, args ...any) {
			fmt.Fprintf(&logs, format+"\n", args...)
		}, true)
		ex.owner = "abcdef012345"

		if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00030", ExamAt: 0}}}, ExaminerBudget{
			MaxWorkers: 2, MaxHourly: 2.0, SpentToday: 0.20, DailyBudget: 1.00,
			CurrentSpentToday: func() (float64, error) { return spent, nil },
		}); err != nil {
			t.Fatalf("dryRun Reconcile: %v", err)
		}
		if !slices.Equal(queriedFloors, []int{1500, 500, 200}) {
			t.Fatalf("expected dryRun to advance [1500 500 200], got %v\nlogs:\n%s", queriedFloors, logs.String())
		}
		if !strings.Contains(logs.String(), "offer 3043") {
			t.Fatalf("expected dryRun to pick free-ingress 200 Mbps offer 3043, logs:\n%s", logs.String())
		}
	})
}

// Review 31 P2 #1: Metered worker cold-start download charges ($0.10/GB * 3 GB = $0.30) MUST be
// checked against remaining --daily-budget immediately before create and carried as a one-time
// FixedCost through pending, adopted, and retired worker records so short rentals (e.g. 15m)
// attribute $0.30 + 0.25*$0.50 = $0.425 rather than under-billing $0.20.
func TestReview31MeteredWorkerColdStartTransferBudgetAndShortRentalAccounting(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC)

	t.Run("metered_vast_transfer_blocked_when_exceeding_remaining_daily_budget", func(t *testing.T) {
		var includeFree atomic.Bool
		var rentedOffer string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				if includeFree.Load() {
					_, _ = w.Write([]byte(`{"offers":[{"id":3101,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"},{"id":3102,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
					return
				}
				_, _ = w.Write([]byte(`{"offers":[{"id":3101,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentedOffer = strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/asks/"), "/")
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993102}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 4.0
		f.o.MaxPrice = 2.0
		f.o.DailyBudget = 1.00
		f.o.MinCUDA = "13.0"
		f.o.MinGPUMemory = 12
		f.o.Edits = false
		f.o.Market = "vast"
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}
		// Seed $0.95 already spent today -> only $0.05 remaining against $1.00 budget.
		if _, err := appendSpendRecord(f.spentLog(), podRecord{
			ID: "prev-1", Market: "runpod", Cost: 0.95, Start: t0.Add(-time.Hour), Alive: t0, End: t0,
		}, true); err != nil {
			t.Fatal(err)
		}

		// 1. Metered Vast offer ($0.50/h + $0.30 cold transfer) MUST be blocked ($0.95 + $0.30 > $1.00)!
		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp metered-only: %v", err)
		}
		if rentedOffer != "" {
			t.Fatalf("metered Vast worker ($0.30 transfer) MUST NOT be rented with $0.05 remaining, rented %q", rentedOffer)
		}

		// 2. When a free-ingress offer ($0.00 transfer) is also listed, cmdUp skips metered 3101 and rents 3102.
		includeFree.Store(true)
		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp with free-ingress fallback: %v", err)
		}
		if rentedOffer != "3102" {
			t.Fatalf("expected cmdUp to skip metered 3101 and rent free-ingress 3102, got %q", rentedOffer)
		}
	})

	t.Run("short_15min_metered_worker_accrues_one_time_transfer_plus_compute_through_pending_adopted_retired", func(t *testing.T) {
		cur := t0
		var created atomic.Bool
		var failCreate atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if !created.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":993111,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.05,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":3111,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.05,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
			case r.Method == "PUT" && r.URL.Path == "/api/v0/asks/3111/":
				if failCreate.Load() {
					http.Error(w, "upstream timeout", http.StatusGatewayTimeout)
					return
				}
				created.Store(true)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993111}`))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993111/":
				created.Store(false)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 4.0
		f.o.MaxPrice = 2.0
		f.o.DailyBudget = 50.0
		f.o.MinCUDA = "13.0"
		f.o.MinGPUMemory = 12
		f.o.Edits = false
		f.o.Market = "vast"
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		// 1. Ambiguous 504 on create -> pendingRent carries FixedCost=$0.30!
		failCreate.Store(true)
		if err := cmdUp(context.Background(), f, 1); err == nil {
			t.Fatal("expected ambiguous 504 error from cmdUp")
		}
		cur = t0.Add(15 * time.Minute)
		vPend, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look while pending: %v", err)
		}
		// 15 min pending: $0.30 one-time download + 0.25h * $0.50/h = $0.425!
		if math.Abs(vPend.Today-0.425) > 1e-4 {
			t.Fatalf("pending 15m metered worker spend = $%.4f, want $0.4250", vPend.Today)
		}

		// 2. Contract appears on Vast -> adopted from pending with FixedCost=$0.30 preserved!
		created.Store(true)
		vAdopt, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look after adoption: %v", err)
		}
		if math.Abs(vAdopt.Today-0.425) > 1e-4 {
			t.Fatalf("adopted 15m metered worker spend = $%.4f, want $0.4250", vAdopt.Today)
		}

		// 3. Tear down at 15 min -> retired spent.jsonl preserves $0.425 on Day 1 and $0.00 on Day 2!
		if err := cmdDown(context.Background(), f, true, nil); err != nil {
			t.Fatalf("cmdDown: %v", err)
		}
		vRetired, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look after teardown: %v", err)
		}
		if math.Abs(vRetired.Today-0.425) > 1e-4 {
			t.Fatalf("retired 15m metered worker Day 1 spend = $%.4f, want $0.4250", vRetired.Today)
		}
		cur = t0.Add(24 * time.Hour)
		vDay2, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look on Day 2: %v", err)
		}
		if vDay2.Today > 1e-6 {
			t.Fatalf("retired Day 1 FixedCost must not bleed into Day 2: got $%.4f", vDay2.Today)
		}
	})

	t.Run("dry_run_multi_worker_up_enforces_daily_budget_across_metered_cold_starts", func(t *testing.T) {
		var includeFree atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				if includeFree.Load() {
					_, _ = w.Write([]byte(`{"offers":[{"id":3151,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.05,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"},{"id":3152,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.90,"dph_total":0.90,"storage_cost":0,"inet_down_cost":0.0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
					return
				}
				_, _ = w.Write([]byte(`{"offers":[{"id":3151,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.05,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		newDryFleet := func(priorSpend float64) (*Fleet, *bytes.Buffer) {
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			var out bytes.Buffer
			f.out = &out
			f.now = func() time.Time { return t0 }
			f.o.DryRun = true
			f.o.MaxWorkers = 4
			f.o.MaxHourly = 10.0
			f.o.MaxPrice = 2.0
			f.o.DailyBudget = 1.00
			f.o.MinCUDA = "13.0"
			f.o.MinGPUMemory = 12
			f.o.Edits = false
			f.o.Market = "vast"
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}
			if _, err := appendSpendRecord(f.spentLog(), podRecord{
				ID: "prev-dry", Market: "runpod", Cost: priorSpend, Start: t0.Add(-time.Hour), Alive: t0, End: t0,
			}, true); err != nil {
				t.Fatal(err)
			}
			return f, &out
		}

		// 1. $0.60 spent today + $0.30 metered transfer: Worker 1 fits ($0.90 <= $1.00), Worker 2 ($1.20 > $1.00) MUST NOT dry-run rent.
		f1, out1 := newDryFleet(0.60)
		if err := cmdUp(context.Background(), f1, 2); err != nil {
			t.Fatalf("cmdUp 2 dry-run ($0.60 prior): %v", err)
		}
		if got := strings.Count(out1.String(), "would rent "); got != 1 {
			t.Fatalf("expected exactly 1 dry-run rental with $0.60 prior + $0.30 transfer under $1.00 budget, got %d:\n%s", got, out1.String())
		}

		// 2. $0.70 spent today + $0.30 metered transfer exhausts budget ($1.00): Worker 2 MUST NOT dry-run rent even a free-ingress offer!
		includeFree.Store(true)
		f2, out2 := newDryFleet(0.70)
		if err := cmdUp(context.Background(), f2, 2); err != nil {
			t.Fatalf("cmdUp 2 dry-run ($0.70 prior): %v", err)
		}
		if got := strings.Count(out2.String(), "would rent "); got != 1 {
			t.Fatalf("expected Worker 1 ($0.70+$0.30=$1.00) to exhaust dry-run daily budget before Worker 2, got %d:\n%s", got, out2.String())
		}
	})

	t.Run("reconcile_higher_full_dph_total_without_dph_base_preserves_running_spend_rate", func(t *testing.T) {
		r := &podRecord{Cost: 0.80, TransferCost: 0.30, FixedCost: 0.30}
		// Full Vast listing reports higher dph_total=$0.90 with omitted dph_base and TransferCost=0.
		p := &Rental{Market: "vast", ID: "993155", State: "running", Price: 0.90, BasePrice: 0, TransferCost: 0, FixedCost: 0.30, PartialRate: false}
		for range 3 {
			reconcileRentalRate(r, p)
		}
		if math.Abs(r.Cost-1.20) > 1e-6 || math.Abs(p.Price-1.20) > 1e-6 {
			t.Fatalf("reconcileRentalRate with higher dph_total must preserve missingTransfer: r.Cost=%.4f p.Price=%.4f, want 1.20", r.Cost, p.Price)
		}
		if got := r.runningSpendRate(); math.Abs(got-0.90) > 1e-6 {
			t.Fatalf("runningSpendRate = %.4f, want 0.90 (not under-billed by TransferCost)", got)
		}
		// Repeated poll with a fresh provider Rental at the same $0.90 dph_total stays 1.20 (no drift).
		pNext := &Rental{Market: "vast", ID: "993155", State: "running", Price: 0.90, BasePrice: 0, TransferCost: 0, FixedCost: 0.30, PartialRate: false}
		reconcileRentalRate(r, pNext)
		if math.Abs(r.Cost-1.20) > 1e-6 || math.Abs(r.runningSpendRate()-0.90) > 1e-6 {
			t.Fatalf("repeated poll drifted: r.Cost=%.4f runRate=%.4f, want 1.20 / 0.90", r.Cost, r.runningSpendRate())
		}
	})
}

// Review 31 P2 #2: Examiner admission MUST compute the minimum feasible hourly requirement across
// all eligible bandwidth tiers (1500 -> 500 -> 200 Mbps) AND stage the complete idle-worker
// eviction plan before deleting any worker, avoiding both over-eviction and futile eviction.
func TestReview31ExaminerAdmissionMinimumTierProbeAndStagedEviction(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 16, 0, 0, 0, time.UTC)

	t.Run("two_idle_one_busy_evicts_only_one_for_cheaper_slower_tier_examiner", func(t *testing.T) {
		var rentedOffer string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				minDown := 0
				if idm, ok := q["inet_down"].(map[string]any); ok {
					if gte, ok := idm["gte"].(float64); ok {
						minDown = int(gte)
					}
				}
				maxP := 999.0
				if dp, ok := q["dph_total"].(map[string]any); ok {
					if lte, ok := dp["lte"].(float64); ok {
						maxP = lte
					}
				}
				var offs []string
				if minDown <= 2000 && 0.69 <= maxP+1e-9 {
					offs = append(offs, `{"id":3121,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.69,"dph_base":0.64,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}`)
				}
				if minDown <= 600 && 0.39 <= maxP+1e-9 {
					offs = append(offs, `{"id":3122,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.39,"dph_base":0.34,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":600,"geolocation":"US"}`)
				}
				_, _ = w.Write([]byte(`{"offers":[` + strings.Join(offs, ",") + `]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentedOffer = strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/asks/"), "/")
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993122}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 3)
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 1.00
		f.o.DailyBudget = 50.0
		f.o.Examiner.MaxPrice = 1.00
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.00}, f.o.Home, vm, func() time.Time { return t0 }, f.say, false)
		f.examiner.owner = "abcdef012345"

		// 1 busy + 2 idle workers, each $0.30/h ($0.90/h total).
		rp.pods["rp-busy"] = &Pod{ID: "rp-busy", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-10 * time.Minute)}
		rp.pods["rp-idle1"] = &Pod{ID: "rp-idle1", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-10 * time.Minute)}
		rp.pods["rp-idle2"] = &Pod{ID: "rp-idle2", Name: f.keys[2].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-10 * time.Minute)}
		st.work = Work{
			Rounds: []WorkRound{{ID: "s3-o00031", GradesWanted: 2, ExamAt: 0}},
			Machines: []Machine{
				{Handle: f.keys[0].Handle, Busy: "grade", LastSeen: t0.Add(-5 * time.Second).Unix()},
				{Handle: f.keys[1].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
				{Handle: f.keys[2].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
			},
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("runpod", "rp-busy"):  {ID: "rp-busy", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-10 * time.Minute), Alive: t0},
			ledgerKey("runpod", "rp-idle1"): {ID: "rp-idle1", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-10 * time.Minute), Alive: t0},
			ledgerKey("runpod", "rp-idle2"): {ID: "rp-idle2", Market: "runpod", Handle: f.keys[2].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-10 * time.Minute), Alive: t0},
		}}); err != nil {
			t.Fatal(err)
		}

		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		rp.mu.Lock()
		aliveCount := len(rp.pods)
		_, busyAlive := rp.pods["rp-busy"]
		rp.mu.Unlock()
		if !busyAlive || aliveCount != 2 {
			t.Fatalf("expected ONLY 1 idle worker evicted (leaving busy + 1 warm idle = 2 pods), got aliveCount=%d busyAlive=%v", aliveCount, busyAlive)
		}
		if rentedOffer != "3122" {
			t.Fatalf("expected $0.39/h 600 Mbps examiner offer 3122 rented, got %q", rentedOffer)
		}
	})

	t.Run("infeasible_hourly_eviction_keeps_warm_idle_worker_alive", func(t *testing.T) {
		var rentedOffer string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				maxP := 999.0
				if dp, ok := q["dph_total"].(map[string]any); ok {
					if lte, ok := dp["lte"].(float64); ok {
						maxP = lte
					}
				}
				if 0.69 <= maxP+1e-9 {
					_, _ = w.Write([]byte(`{"offers":[{"id":3131,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.69,"dph_base":0.64,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
					return
				}
				_, _ = w.Write([]byte(`{"offers":[]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentedOffer = strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/asks/"), "/")
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993131}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 1.00
		f.o.DailyBudget = 50.0
		f.o.Examiner.MaxPrice = 1.00
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.00}, f.o.Home, vm, func() time.Time { return t0 }, f.say, false)
		f.examiner.owner = "abcdef012345"

		// 1 busy ($0.80/h) + 1 idle ($0.10/h) vs $0.69/h examiner under $1.00/h cap:
		// evicting $0.10/h leaves $0.80 + $0.69 = $1.49 > $1.00 -> infeasible -> MUST keep idle alive!
		rp.pods["rp-busy"] = &Pod{ID: "rp-busy", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.80, CreatedAt: t0.Add(-10 * time.Minute)}
		rp.pods["rp-idle"] = &Pod{ID: "rp-idle", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.10, CreatedAt: t0.Add(-10 * time.Minute)}
		st.work = Work{
			Rounds: []WorkRound{{ID: "s3-o00031", GradesWanted: 2, ExamAt: 0}},
			Machines: []Machine{
				{Handle: f.keys[0].Handle, Busy: "grade", LastSeen: t0.Add(-5 * time.Second).Unix()},
				{Handle: f.keys[1].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
			},
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("runpod", "rp-busy"): {ID: "rp-busy", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090", Cost: 0.80, Start: t0.Add(-10 * time.Minute), Alive: t0},
			ledgerKey("runpod", "rp-idle"): {ID: "rp-idle", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 3060", Cost: 0.10, Start: t0.Add(-10 * time.Minute), Alive: t0},
		}}); err != nil {
			t.Fatal(err)
		}

		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		rp.mu.Lock()
		_, idleAlive := rp.pods["rp-idle"]
		_, busyAlive := rp.pods["rp-busy"]
		rp.mu.Unlock()
		if !idleAlive || !busyAlive || rentedOffer != "" {
			t.Fatalf("infeasible eviction MUST keep warm idle worker alive and rent 0 examiners: idleAlive=%v busyAlive=%v rented=%q", idleAlive, busyAlive, rentedOffer)
		}
	})
}

// Review 31 P2 #3: Deleting a Vast worker confirmed stopped with an attached disk and omitted
// storage rate (DiskCostUnknown=true) stops future billing and clears hourlyUnknown(), while
// preserving a conservative historical charge for the affected UTC day(s) in spent.jsonl; an
// explicitly free-storage stopped worker (storage_cost: 0, DiskCostUnknown=false) contributes $0.
func TestReview31UnknownStoppedStorageRetainsConservativeHistoricalSpendAfterDeletion(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC)
	tEnd := t0.Add(2 * time.Hour) // 2h stopped

	t.Run("omitted_storage_rate_preserved_after_deletion_without_blocking_future_days", func(t *testing.T) {
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":993141,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","disk_space":100,"dph_base":1.50,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993141/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		cur := tEnd
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 4.0
		f.o.DailyBudget = 2.00
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "993141"): {
				ID: "993141", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0, DiskCostUnknown: true, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: tEnd,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		// 1. Before deletion: flagged unknown rate AND conservatively charges 2h * $1.50 = $3.00.
		vPre, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look before delete: %v", err)
		}
		if !vPre.hourlyUnknown() || math.Abs(vPre.Today-3.00) > 1e-4 {
			t.Fatalf("before deletion want hourlyUnknown=true & Today=$3.00, got unknown=%v Today=$%.4f", vPre.hourlyUnknown(), vPre.Today)
		}

		// 2. Delete immediately: clears hourlyUnknown() and stops future billing, while retaining $3.00 on Day 1!
		if err := cmdDown(context.Background(), f, false, nil); err != nil {
			t.Fatalf("cmdDown: %v", err)
		}
		vPost, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look after delete: %v", err)
		}
		if vPost.hourlyUnknown() || vPost.Hourly != 0 || math.Abs(vPost.Today-3.00) > 1e-4 {
			t.Fatalf("after deletion want hourlyUnknown=false, Hourly=0, Today=$3.00; got unknown=%v Hourly=$%.4f Today=$%.4f",
				vPost.hourlyUnknown(), vPost.Hourly, vPost.Today)
		}
		// Daily budget ($2.00) MUST still block new rentals on Day 1 because $3.00 >= $2.00!
		if err := cmdUp(context.Background(), f, 1); err == nil || !strings.Contains(err.Error(), "$3.00") {
			t.Fatalf("expected Day 1 daily budget refusal mentioning $3.00 after unknown-storage deletion, got %v", err)
		}

		// 3. Even when both storage and compute rate were omitted (Cost=0, DiskCostUnknown=true),
		//    a retired 2h stopped interval contributes conservative fallback (2h * $0.50 = $1.00), NOT $0!
		zeroCostRec := podRecord{
			ID: "993142", Market: "vast", Cost: 0, DiskCost: 0, DiskCostUnknown: true, Stopped: true,
			Start: t0, Alive: t0, StoppedAt: t0, End: tEnd,
		}
		if got := zeroCostRec.dollarsBetween(startOfDay(tEnd), tEnd); math.Abs(got-1.00) > 1e-4 {
			t.Fatalf("Cost=0 DiskCostUnknown=true 2h stopped interval = $%.4f, want $1.00", got)
		}

		// 4. Next UTC day: historical Day 1 unknown storage charge does not carry into Day 2.
		cur = tEnd.Add(24 * time.Hour)
		vDay2, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look Day 2: %v", err)
		}
		if vDay2.Today > 1e-6 {
			t.Fatalf("Day 2 spend should be $0.00, got $%.4f", vDay2.Today)
		}
	})

	t.Run("explicit_free_storage_contributes_zero_before_and_after_deletion", func(t *testing.T) {
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":993143,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","disk_space":100,"storage_cost":0,"dph_base":1.50,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993143/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return tEnd }
		f.o.MaxWorkers = 2
		f.o.MaxHourly = 4.0
		f.o.DailyBudget = 2.00
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "993143"): {
				ID: "993143", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 1.50, DiskCost: 0, DiskCostUnknown: false, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: tEnd,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		vPre, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look before delete: %v", err)
		}
		if vPre.hourlyUnknown() || vPre.Today > 1e-6 {
			t.Fatalf("explicitly free stopped storage want unknown=false Today=$0.00, got unknown=%v Today=$%.4f", vPre.hourlyUnknown(), vPre.Today)
		}
		if err := cmdDown(context.Background(), f, false, nil); err != nil {
			t.Fatalf("cmdDown: %v", err)
		}
		vPost, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look after delete: %v", err)
		}
		if vPost.hourlyUnknown() || vPost.Today > 1e-6 {
			t.Fatalf("after deleting explicitly free stopped worker want Today=$0.00, got unknown=%v Today=$%.4f", vPost.hourlyUnknown(), vPost.Today)
		}
	})

	t.Run("zero_cost_unknown_stopped_worker_retains_fallback_spend_on_404_and_unconfirmed_markLive", func(t *testing.T) {
		// 1. StoppedSeen == StoppedAt + markLiveAt (e.g. 404 retirement or unconfirmed teardown)
		//    MUST retain 2h * $0.50 = $1.00 instead of dropping to $0.00!
		rNoSeg := podRecord{
			ID: "993144", Market: "vast", Cost: 0, DiskCost: 0, DiskCostUnknown: true, Stopped: true,
			Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t0, End: tEnd,
		}
		rNoSeg.markLiveAt(tEnd, time.Time{})
		if got := rNoSeg.dollarsBetween(startOfDay(tEnd), tEnd); math.Abs(got-1.00) > 1e-4 {
			t.Fatalf("Cost=0 DiskCostUnknown=true after markLiveAt (no segments) = $%.4f, want $1.00", got)
		}

		// 2. StoppedSeen == t0 + 1h + markLiveAt(t0 + 2h) creates 1h closed RateUnknown segment +
		//    1h unobserved running tail -> MUST retain $0.50 + $0.50 = $1.00!
		rWithSeg := podRecord{
			ID: "993145", Market: "vast", Cost: 0, DiskCost: 0, DiskCostUnknown: true, Stopped: true,
			Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t0.Add(time.Hour), End: tEnd,
		}
		rWithSeg.markLiveAt(tEnd, time.Time{})
		if got := rWithSeg.dollarsBetween(startOfDay(tEnd), tEnd); math.Abs(got-1.00) > 1e-4 {
			t.Fatalf("Cost=0 DiskCostUnknown=true after markLiveAt (with segment) = $%.4f, want $1.00", got)
		}

		// 3. End-to-end 404 retirement via f.look() retains $1.00 in spent.jsonl on Day 1 and $0 on Day 2!
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/993146/":
				http.NotFound(w, r)
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		cur := tEnd
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return cur }
		f.o.DailyBudget = 0.75
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "993146"): {
				ID: "993146", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 5090",
				Cost: 0, DiskCost: 0, DiskCostUnknown: true, Tracked: true, Stopped: true,
				Start: t0, Alive: t0, StoppedAt: t0, StoppedSeen: t0,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		v404, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look after 404 retirement: %v", err)
		}
		if v404.hourlyUnknown() || math.Abs(v404.Today-1.00) > 1e-4 {
			t.Fatalf("404-retired Cost=0 DiskCostUnknown=true worker want unknown=false Today=$1.00, got unknown=%v Today=$%.4f", v404.hourlyUnknown(), v404.Today)
		}
		cur = tEnd.Add(24 * time.Hour)
		vDay2, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look Day 2: %v", err)
		}
		if vDay2.Today > 1e-6 {
			t.Fatalf("Day 2 spend after 404 retirement should be $0.00, got $%.4f", vDay2.Today)
		}
	})
}

// Review 32 P2 #3: At full capacity (MaxWorkers == live workers), examiner admission MUST probe
// across bandwidth tiers and apply the same staged feasibility check to BOTH slot reclamation and
// hourly reclamation before committing any idle-worker eviction.
func TestReview32ExaminerAdmissionAtFullCapacityDoesNotEvictForUnaffordableOffer(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 17, 0, 0, 0, time.UTC)

	makeFixture := func(t *testing.T, busyPrice, idlePrice, dailyBudget, priorSpend float64) (*Fleet, *fakeRunPod, *string) {
		t.Helper()
		var rentedOffer string
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				var q map[string]any
				_ = json.NewDecoder(r.Body).Decode(&q)
				maxP := 999.0
				if dp, ok := q["dph_total"].(map[string]any); ok {
					if lte, ok := dp["lte"].(float64); ok {
						maxP = lte
					}
				}
				if 0.69 <= maxP+1e-9 {
					_, _ = w.Write([]byte(`{"offers":[{"id":3201,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.69,"dph_base":0.64,"storage_cost":0.45,"inet_down_cost":0.0,"cuda_max_good":13.3,"inet_down":2000,"geolocation":"US"}]}`))
					return
				}
				_, _ = w.Write([]byte(`{"offers":[]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentedOffer = strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/v0/asks/"), "/")
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993201}`))
			default:
				http.NotFound(w, r)
			}
		}))
		t.Cleanup(vastSrv.Close)

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 2 // exact reviewer repro: full capacity!
		f.o.MaxHourly = 1.00
		f.o.DailyBudget = dailyBudget
		f.o.Examiner.MaxPrice = 1.00
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.00}, f.o.Home, vm, func() time.Time { return t0 }, f.say, false)
		f.examiner.owner = "abcdef012345"

		if priorSpend > 0 {
			if _, err := appendSpendRecord(f.spentLog(), podRecord{
				ID: "prior-r32", Market: "runpod", Cost: priorSpend, Start: t0.Add(-time.Hour), Alive: t0, End: t0,
			}, true); err != nil {
				t.Fatal(err)
			}
		}

		rp.pods["rp-busy"] = &Pod{ID: "rp-busy", Name: f.keys[0].Handle, Status: "RUNNING", Cost: busyPrice, CreatedAt: t0.Add(-10 * time.Minute)}
		rp.pods["rp-idle"] = &Pod{ID: "rp-idle", Name: f.keys[1].Handle, Status: "RUNNING", Cost: idlePrice, CreatedAt: t0.Add(-10 * time.Minute)}
		st.work = Work{
			Rounds: []WorkRound{{ID: "s3-o00032", GradesWanted: 2, ExamAt: 0}},
			Machines: []Machine{
				{Handle: f.keys[0].Handle, Busy: "grade", LastSeen: t0.Add(-5 * time.Second).Unix()},
				{Handle: f.keys[1].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
			},
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("runpod", "rp-busy"): {ID: "rp-busy", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090", Cost: busyPrice, Start: t0.Add(-10 * time.Minute), Alive: t0},
			ledgerKey("runpod", "rp-idle"): {ID: "rp-idle", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 3060", Cost: idlePrice, Start: t0.Add(-10 * time.Minute), Alive: t0},
		}}); err != nil {
			t.Fatal(err)
		}
		return f, rp, &rentedOffer
	}

	t.Run("max_workers_2_unaffordable_examiner_keeps_warm_idle_alive", func(t *testing.T) {
		f, rp, rented := makeFixture(t, 0.80, 0.10, 50.0, 0)
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		rp.mu.Lock()
		_, idleAlive := rp.pods["rp-idle"]
		_, busyAlive := rp.pods["rp-busy"]
		rp.mu.Unlock()
		if !idleAlive || !busyAlive || *rented != "" {
			t.Fatalf("at MaxWorkers=2 with unaffordable $0.69/h examiner ($0.80+$0.69>$1.00), warm idle worker MUST NOT be evicted: idleAlive=%v busyAlive=%v rented=%q", idleAlive, busyAlive, *rented)
		}
	})

	t.Run("max_workers_2_affordable_examiner_evicts_idle_and_rents_same_tick", func(t *testing.T) {
		f, rp, rented := makeFixture(t, 0.30, 0.30, 50.0, 0)
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		rp.mu.Lock()
		_, idleAlive := rp.pods["rp-idle"]
		_, busyAlive := rp.pods["rp-busy"]
		rp.mu.Unlock()
		if idleAlive || !busyAlive || *rented != "3201" {
			t.Fatalf("at MaxWorkers=2 with affordable $0.69/h examiner ($0.30+$0.69<=$1.00), want idle evicted and examiner rented: idleAlive=%v busyAlive=%v rented=%q", idleAlive, busyAlive, *rented)
		}
	})

	t.Run("max_workers_2_exhausted_daily_budget_keeps_warm_idle_alive", func(t *testing.T) {
		f, rp, rented := makeFixture(t, 0.30, 0.30, 1.00, 1.00)
		if err := tick(context.Background(), f); err != nil {
			t.Fatalf("tick: %v", err)
		}
		rp.mu.Lock()
		_, idleAlive := rp.pods["rp-idle"]
		_, busyAlive := rp.pods["rp-busy"]
		rp.mu.Unlock()
		if !idleAlive || !busyAlive || *rented != "" {
			t.Fatalf("with exhausted daily budget at MaxWorkers=2, warm idle worker MUST NOT be evicted: idleAlive=%v busyAlive=%v rented=%q", idleAlive, busyAlive, *rented)
		}
	})
}

// Review 32 P2 #4 (controller path): Even when daily spend is slightly below DailyBudget, if the
// replacement grader for a disputed baseline cannot pass offer admission (e.g. metered startup
// transfer exceeds remaining daily budget or hourly ceiling), tick() MUST NOT evict a warm worker.
func TestReview32DisputedBaselineTickDoesNotEvictWhenReplacementFailsAdmission(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 17, 30, 0, 0, time.UTC)
	vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
			_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
		case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
			// Only available grader offer has $0.10/GB * 6 GB = $0.60 cold-start transfer (> $0.10 remaining!).
			_, _ = w.Write([]byte(`{"offers":[{"id":3211,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.40,"dph_total":0.40,"storage_cost":0,"inet_down_cost":0.10,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer vastSrv.Close()

	rp, st := newFakeRunPod(t), newFakeStet(t)
	f, _ := testFleet(t, rp, st, 4)
	f.now = func() time.Time { return t0 }
	f.o.MaxWorkers = 2
	f.o.MaxHourly = 4.00
	f.o.MaxPrice = 2.00
	f.o.DailyBudget = 1.00
	f.o.MinCUDA = "13.0"
	f.o.MinGPUMemory = 12
	f.o.Edits = true
	vm := newVast(vastSrv.URL, "vast-key")
	vm.a.sleep = func(context.Context, time.Duration) error { return nil }
	// RunPod unarmed, Vast armed (only metered offer available).
	f.markets = append(f.markets, vm)
	if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
		t.Fatal(err)
	}
	// Seed $0.90 already spent today -> $0.10 left (< $0.60 Vast grader transfer).
	if _, err := appendSpendRecord(f.spentLog(), podRecord{
		ID: "prev-r32-disp", Market: "runpod", Cost: 0.90, Start: t0.Add(-time.Hour), Alive: t0, End: t0,
	}, true); err != nil {
		t.Fatal(err)
	}
	rp.pods["rp-w1"] = &Pod{ID: "rp-w1", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-5 * time.Minute)}
	rp.pods["rp-w2"] = &Pod{ID: "rp-w2", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-5 * time.Minute)}
	one := 1
	st.work = Work{
		Rounds: []WorkRound{{
			ID: "s3-o00033", Entries: 2, RunsWanted: 2, GradesWanted: 1, BaselinesWanted: &one,
			BaselineDisputed: true, FreshGradersWanted: &one, ExamAt: t0.Add(-5 * time.Minute).Unix(),
		}},
		Machines: []Machine{
			{Handle: f.keys[0].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
			{Handle: f.keys[1].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
		},
	}
	if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
		ledgerKey("runpod", "rp-w1"): {ID: "rp-w1", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-5 * time.Minute), Alive: t0},
		ledgerKey("runpod", "rp-w2"): {ID: "rp-w2", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-5 * time.Minute), Alive: t0},
	}}); err != nil {
		t.Fatal(err)
	}

	if err := tick(context.Background(), f); err != nil {
		t.Fatalf("tick: %v", err)
	}
	rp.mu.Lock()
	aliveCount := len(rp.pods)
	rp.mu.Unlock()
	if aliveCount != 2 {
		t.Fatalf("when disputed-baseline replacement fails offer admission, tick() MUST keep both warm workers alive; got %d alive", aliveCount)
	}
}

// Review 32 P2 #5: An ambiguous Clore create whose first observed matching order is already
// expired (`State == "gone"`) MUST retire cleanly once, preserving spend through the conservatively
// observed end time instead of growing forever or being zeroed by --clear; genuinely ambiguous
// matches (2+ expired orders) MUST remain pending.
func TestReview32AmbiguousCloreCreateReconcilesUniquelyAttributableExpiredOrder(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC)
	tObs := t0.Add(3 * time.Hour) // 13:00 UTC: $0.50/h * 3h = $1.50 (+ $0.10 order fee)
	tNext := tObs.Add(time.Hour)  // 14:00 UTC: spend must stay frozen after retirement!

	t.Run("single_expired_clore_order_retires_once_and_freezes_spend", func(t *testing.T) {
		cloreSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/my_orders" {
				// 1 matching expired order for server 77001 created at t0; price $10.909/day * 1.1 / 24 ≈ $0.50/h.
				_, _ = w.Write([]byte(fmt.Sprintf(`{"code":0,"orders":[{"id":88001,"si":77001,"ct":%d,"expired":true,"currency":"USD-Blockchain","price":10.909090909090908,"specs":{"gpu":"1x NVIDIA RTX 4090"}}]}`, t0.Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer cloreSrv.Close()

		cur := tObs
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return cur }
		cm := newClore(cloreSrv.URL, "clore-key")
		f.markets = []Market{cm}
		if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-clore-exp": {
				ID: "p-clore-exp", Market: "clore", Handle: f.keys[0].Handle, OfferID: "77001", Host: "77001", GPU: "RTX 4090",
				Cost: 0.60, TransferCost: 0.10, FixedCost: 0.10, Created: t0,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		// 1. cmdWorkersResolve reconciles the single expired Clore order without needing --clear!
		if err := cmdWorkersResolve(context.Background(), f, false); err != nil {
			t.Fatalf("cmdWorkersResolve on single expired Clore order: %v", err)
		}
		l, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if len(l.Pending) != 0 || len(l.Pods) != 0 {
			t.Fatalf("expected expired pending Clore order retired cleanly, got Pending=%d Pods=%d", len(l.Pending), len(l.Pods))
		}
		spentObs, err := f.spent(l, startOfDay(tObs))
		if err != nil {
			t.Fatal(err)
		}
		// $0.10 fixed order fee + 3h * $0.50/h = $1.60!
		if math.Abs(spentObs-1.60) > 1e-3 {
			t.Fatalf("expected retired expired Clore order spend $1.60 ($0.10 fee + 3h*$0.50/h), got $%.4f", spentObs)
		}

		// 2. Advancing clock +1h MUST NOT grow spend past $1.60!
		cur = tNext
		vNext, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look +1h after retirement: %v", err)
		}
		if math.Abs(vNext.Today-1.60) > 1e-3 {
			t.Fatalf("retired expired Clore order spend must stay frozen at $1.60 (+1h), got $%.4f", vNext.Today)
		}

		// 3. A later ambiguous create on the SAME server 77001 MUST NOT falsely re-match already-retired order 88001!
		if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-clore-later": {
				ID: "p-clore-later", Market: "clore", Handle: f.keys[0].Handle, OfferID: "77001", Host: "77001", GPU: "RTX 4090",
				Cost: 0.60, TransferCost: 0.10, FixedCost: 0.10, Created: t0.Add(1 * time.Minute),
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if err := cmdWorkersResolve(context.Background(), f, false); err == nil {
			t.Fatal("expected already-retired order 88001 to be ignored for a later pending reservation")
		}
		l2, _ := f.readLedger()
		if len(l2.Pending) != 1 {
			t.Fatalf("expected second reservation to remain pending rather than reusing retired 88001, got %+v", l2.Pending)
		}
	})

	t.Run("two_expired_clore_orders_stay_ambiguous_and_pending", func(t *testing.T) {
		cloreSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/my_orders" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"code":0,"orders":[{"id":88011,"si":77002,"ct":%d,"expired":true,"currency":"USD-Blockchain","price":10.909090909090908,"specs":{"gpu":"1x NVIDIA RTX 4090"}},{"id":88012,"si":77002,"ct":%d,"expired":true,"currency":"USD-Blockchain","price":10.909090909090908,"specs":{"gpu":"1x NVIDIA RTX 4090"}}]}`, t0.Unix(), t0.Add(10*time.Second).Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer cloreSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return tObs }
		f.markets = []Market{newClore(cloreSrv.URL, "clore-key")}
		if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-clore-ambig": {
				ID: "p-clore-ambig", Market: "clore", Handle: f.keys[0].Handle, OfferID: "77002", Host: "77002", GPU: "RTX 4090",
				Cost: 0.60, TransferCost: 0.10, FixedCost: 0.10, Created: t0,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if err := cmdWorkersResolve(context.Background(), f, false); err == nil {
			t.Fatal("expected ambiguous error for two matching expired Clore orders")
		}
		l, _ := f.readLedger()
		if len(l.Pending) != 1 {
			t.Fatalf("ambiguous expired Clore match MUST remain pending, got %+v", l.Pending)
		}
	})
}

// Review 32 P2 #6: A closed stopped billingSegment recorded with an explicitly free storage rate
// (Rate=0, RateUnknown=false) MUST NOT be retroactively repriced when a later stop has missing
// storage pricing (DiskCostUnknown=true) or reports a positive DiskCost.
func TestReview32ClosedExplicitlyFreeStoppedSegmentNotRewrittenByLaterUnknownStop(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 10, 0, 0, 0, time.UTC)
	tStop1 := t0.Add(1 * time.Hour)  // 10:00..11:00 running @ $0.60/h = $0.60
	tResume := t0.Add(2 * time.Hour) // 11:00..12:00 stopped @ KNOWN $0.00/h = $0.00
	tStop2 := t0.Add(3 * time.Hour)  // 12:00..13:00 running @ $0.60/h = $0.60
	tEnd := t0.Add(4 * time.Hour)    // 13:00..14:00 stopped @ UNKNOWN rate -> conservative $0.60/h = $0.60

	r := podRecord{
		ID: "993261", Market: "vast", Handle: "stet-rp-01",
		Cost: 0.60, DiskCost: 0, DiskCostUnknown: false,
		Start: t0, Alive: tStop1,
	}
	// Stop #1 at known $0.00 storage rate, then resume at 12:00.
	r.markStoppedAt(tStop1, time.Time{})
	r.markStoppedAt(tResume, time.Time{})
	r.markLiveAt(tResume, time.Time{})
	if len(r.Segments) != 2 || !r.Segments[1].Stopped || r.Segments[1].Rate != 0 || r.Segments[1].RateUnknown {
		t.Fatalf("expected closed explicitly-free stopped segment (Rate=0, RateUnknown=false), got %+v", r.Segments)
	}
	// Run until 13:00, then Stop #2 with missing storage pricing (DiskCostUnknown=true).
	r.markLiveAt(tStop2, time.Time{})
	r.DiskCostUnknown = true
	r.markStoppedAt(tStop2, time.Time{})
	r.markStoppedAt(tEnd, time.Time{})
	r.End = tEnd

	// Total MUST be: 1h*$0.60 (run1) + 1h*$0.00 (free stop1) + 1h*$0.60 (run2) + 1h*$0.60 (unknown stop2) = $1.80 (NOT $2.40!).
	if got := r.dollarsBetween(startOfDay(tEnd), tEnd); math.Abs(got-1.80) > 1e-4 {
		t.Fatalf("later unknown-rate stop rewrote finished explicitly-free stopped segment: got $%.4f, want $1.80", got)
	}

	// Even if a later provider reading supplies a positive DiskCost ($0.05/h), the finished
	// explicitly-free segment from Stop #1 MUST still remain $0.00!
	r.DiskCost = 0.05
	r.DiskCostUnknown = false
	// 1h*$0.60 + 1h*$0.00 + 1h*$0.60 + 1h*$0.05 = $1.25 (NOT $1.30!).
	if got := r.dollarsBetween(startOfDay(tEnd), tEnd); math.Abs(got-1.25) > 1e-4 {
		t.Fatalf("later positive DiskCost rewrote finished explicitly-free stopped segment: got $%.4f, want $1.25", got)
	}
}

// Review 32 P2 #7: Vast worker transfer allowance MUST account for worker role (6 GB grader-only
// vs 16 GB curator-capable covering DCLM's 3.56 GB assets + other shipped curators + corpus +
// student) AND distinguish estimated transfer from observed transfer spend when provider usage is
// reported.
func TestReview32VastRoleBasedTransferAllowanceAndObservedSpendDistinction(t *testing.T) {
	t0 := time.Date(2026, 11, 27, 14, 0, 0, 0, time.UTC)

	t.Run("role_based_allowance_blocks_dclm_curator_and_grader_when_budget_too_small", func(t *testing.T) {
		var rented atomic.Int32
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":3271,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rented.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993271}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }

		graderOffers, err := vm.Offers(context.Background(), Need{MinGPUMemGB: 12, DiskGB: 35, Curators: false})
		if err != nil || len(graderOffers) != 1 {
			t.Fatalf("grader Offers: err=%v len=%d", err, len(graderOffers))
		}
		curatorOffers, err := vm.Offers(context.Background(), Need{MinGPUMemGB: 24, DiskGB: 120, Curators: true})
		if err != nil || len(curatorOffers) != 1 {
			t.Fatalf("curator Offers: err=%v len=%d", err, len(curatorOffers))
		}
		if math.Abs(graderOffers[0].FixedCost-0.60) > 1e-6 || !graderOffers[0].FixedCostEstimated {
			t.Fatalf("grader-only FixedCost = $%.4f (est=%v), want $0.60 (est=true)", graderOffers[0].FixedCost, graderOffers[0].FixedCostEstimated)
		}
		if math.Abs(curatorOffers[0].FixedCost-1.60) > 1e-6 || !curatorOffers[0].FixedCostEstimated {
			t.Fatalf("curator-capable FixedCost = $%.4f (est=%v), want $1.60 (est=true)", curatorOffers[0].FixedCost, curatorOffers[0].FixedCostEstimated)
		}

		// Exact reviewer repro: $0.33 remaining ($0.67 spent of $1.00 budget) at $0.10/GB MUST block!
		newBudgetFleet := func(edits bool, priorSpend, budget float64) *Fleet {
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 1)
			f.now = func() time.Time { return t0 }
			f.o.MaxWorkers = 2
			f.o.MaxHourly = 5.0
			f.o.MaxPrice = 3.0
			f.o.DailyBudget = budget
			f.o.MinCUDA = "13.0"
			f.o.MinGPUMemory = 12
			f.o.MinCuratorGPUMemory = 24
			f.o.Edits = edits
			f.o.Market = "vast"
			f.markets = []Market{vm}
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}, Curators: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}
			if priorSpend > 0 {
				if _, err := appendSpendRecord(f.spentLog(), podRecord{
					ID: "prior-r32-dl", Market: "runpod", Cost: priorSpend, Start: t0.Add(-time.Hour), Alive: t0, End: t0,
				}, true); err != nil {
					t.Fatal(err)
				}
			}
			if edits {
				st.work = Work{Rounds: []WorkRound{{ID: "s3-o00032", RunsWanted: 1}}}
			}
			return f
		}

		// With $0.33 left, BOTH curator ($1.60) and grader ($0.60) are rejected!
		if err := cmdUp(context.Background(), newBudgetFleet(true, 0.67, 1.00), 1); err != nil {
			t.Fatalf("cmdUp curator $0.33 left: %v", err)
		}
		if err := cmdUp(context.Background(), newBudgetFleet(false, 0.67, 1.00), 1); err != nil {
			t.Fatalf("cmdUp grader $0.33 left: %v", err)
		}
		if rented.Load() != 0 {
			t.Fatalf("expected 0 rentals with $0.33 left at $0.10/GB, got %d", rented.Load())
		}

		// With $1.00 left, curator ($1.60) is STILL rejected while grader ($0.60) IS admitted!
		if err := cmdUp(context.Background(), newBudgetFleet(true, 0.0, 1.00), 1); err != nil {
			t.Fatalf("cmdUp curator $1.00 left: %v", err)
		}
		if rented.Load() != 0 {
			t.Fatalf("curator worker ($1.60 estimated transfer) must be blocked with $1.00 left, got %d", rented.Load())
		}
		if err := cmdUp(context.Background(), newBudgetFleet(false, 0.0, 1.00), 1); err != nil {
			t.Fatalf("cmdUp grader $1.00 left: %v", err)
		}
		if rented.Load() != 1 {
			t.Fatalf("grader worker ($0.60 estimated transfer) should be admitted with $1.00 left, got %d", rented.Load())
		}
	})

	t.Run("observed_transfer_spend_distinguished_from_estimated_transfer_across_live_and_retired", func(t *testing.T) {
		var downBilled atomic.Value
		downBilled.Store(4.2) // 4.2 GB * $0.10/GB = $0.42 observed vs $0.60 pre-launch estimate
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				gb := downBilled.Load().(float64)
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":993272,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"inet_down_billed":%.2f,"start_date":%d}],"next_token":null}`, gb, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993272/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		cur := t0.Add(30 * time.Minute) // 0.5h * $0.50/h = $0.25 compute
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return cur }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "993272"): {
				ID: "993272", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 4090",
				Cost: 1.10, TransferCost: 0.60, FixedCost: 0.60, FixedCostEstimated: true,
				Start: t0, Alive: t0, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		// 1. Live with observed $0.42 < estimated $0.60: keeps conservative max($0.60, $0.42) + $0.25 = $0.85!
		vLive, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look live: %v", err)
		}
		if math.Abs(vLive.Today-0.85) > 1e-4 {
			t.Fatalf("live spend with $0.42 observed < $0.60 estimate want $0.85, got $%.4f", vLive.Today)
		}

		// 2. Live overrun: observed jumps to 11.0 GB ($1.10 > $0.60 estimate) -> live spend immediately reflects $1.10 + $0.25 = $1.35!
		downBilled.Store(11.0)
		vOver, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look live overrun: %v", err)
		}
		if math.Abs(vOver.Today-1.35) > 1e-4 {
			t.Fatalf("live overrun spend with $1.10 observed > $0.60 estimate want $1.35, got $%.4f", vOver.Today)
		}

		// 3. Retired with lower observed transfer ($0.42): once ended, spent.jsonl records BOTH
		//    FixedCost=$0.60 (estimated) and ObservedTransferCost=$0.42 (observed) and bills observed $0.42 + $0.25 = $0.67!
		downBilled.Store(4.2)
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "993272"): {
				ID: "993272", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 4090",
				Cost: 1.10, TransferCost: 0.60, FixedCost: 0.60, FixedCostEstimated: true,
				Start: t0, Alive: cur, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if err := cmdDown(context.Background(), f, true, nil); err != nil {
			t.Fatalf("cmdDown: %v", err)
		}
		vRet, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look retired: %v", err)
		}
		if math.Abs(vRet.Today-0.67) > 1e-4 {
			t.Fatalf("retired spend with observed $0.42 transfer + $0.25 compute want $0.67, got $%.4f", vRet.Today)
		}
		sum, err := f.readSpentSummary()
		if err != nil {
			t.Fatal(err)
		}
		rec := sum.byContract[ledgerKey("vast", "993272")]
		if !rec.FixedCostEstimated || !rec.TransferObserved || math.Abs(rec.FixedCost-0.60) > 1e-4 || math.Abs(rec.ObservedTransferCost-0.42) > 1e-4 {
			t.Fatalf("spent.jsonl must distinguish estimated vs observed transfer: got %+v", rec)
		}
	})
}

// Review 32 Gate 4 regressions (Findings 2, 3, 4, 5, 6, 8):
//   - MarketKnownIDs includes pre-existing State=="gone" contracts, and non-Clore gone contracts
//     require credible post-reservation Created timestamps before retiring a pending reservation.
//   - Dispute eviction respects MaxHourly==0, Stock==1 single-host offers, and pre-existing free slots.
//   - Partial f.retire failure cleans up l.Pods[key] so fleet.json never keeps both pod & pending.
//   - vastInstanceObservedTransfer rejects positive billed GB with omitted unit rate, and startup/
//     unconfirmed-vanish zero transfer never erases a pre-launch transfer estimate.
func TestReview32Gate4Regressions(t *testing.T) {
	t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)

	t.Run("market_known_ids_captures_gone_orders_and_stale_lium_deleting_pod_ignored", func(t *testing.T) {
		cloreSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/my_orders" {
				// Pre-existing expired order 700 on server 77099 created 1m before t0.
				_, _ = w.Write([]byte(fmt.Sprintf(`{"code":0,"orders":[{"id":700,"si":77099,"ct":%d,"expired":true,"currency":"USD-Blockchain","price":10.909090909090908,"specs":{"gpu":"1x NVIDIA RTX 4090"}}]}`, t0.Add(-1*time.Minute).Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer cloreSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return t0 }
		f.markets = []Market{newClore(cloreSrv.URL, "clore-key")}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look: %v", err)
		}
		found700 := false
		for _, id := range v.MarketKnownIDs["clore"] {
			if id == "700" {
				found700 = true
			}
		}
		if !found700 {
			t.Fatalf("MarketKnownIDs must include pre-existing expired/gone Clore order 700, got %v", v.MarketKnownIDs)
		}

		// Non-Clore (Lium) pre-existing DELETING pod (State=="gone") with missing or stale Created
		// MUST NOT match a new pending reservation even if absent from KnownIDs.
		pr := &pendingRent{ID: "p-lium", Market: "lium", Handle: "stet-rp-01", Created: t0}
		l := &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{"p-lium": pr}}
		staleRentals := []Rental{
			{Market: "lium", ID: "old-nodate", Name: "stet-rp-01", State: "gone"},
			{Market: "lium", ID: "old-stale", Name: "stet-rp-01", State: "gone", Created: t0.Add(-10 * time.Minute)},
		}
		if got := matchPendingRentals(pr, l, nil, staleRentals); len(got) != 0 {
			t.Fatalf("stale/undated non-Clore gone pods MUST NOT match new pending reservation, got %+v", got)
		}
	})

	t.Run("dispute_eviction_respects_max_hourly_zero_stock_one_and_free_slots", func(t *testing.T) {
		one, two := 1, 2
		// Sub-case A: MaxHourly == 0 MUST keep both warm idle workers alive (no eviction).
		{
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 4)
			f.now = func() time.Time { return t0 }
			f.o.MaxWorkers = 2
			f.o.MaxHourly = 0
			f.o.DailyBudget = 50.0
			rp.pods["rp-1"] = &Pod{ID: "rp-1", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-5 * time.Minute)}
			rp.pods["rp-2"] = &Pod{ID: "rp-2", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-5 * time.Minute)}
			st.work = Work{
				Rounds: []WorkRound{{ID: "s3-o00040", Entries: 2, GradesWanted: 1, BaselinesWanted: &one, BaselineDisputed: true, FreshGradersWanted: &one, ExamAt: t0.Add(-5 * time.Minute).Unix()}},
				Machines: []Machine{
					{Handle: f.keys[0].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
					{Handle: f.keys[1].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
				},
			}
			if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
				ledgerKey("runpod", "rp-1"): {ID: "rp-1", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-5 * time.Minute), Alive: t0},
				ledgerKey("runpod", "rp-2"): {ID: "rp-2", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 4090", Cost: 0.30, Start: t0.Add(-5 * time.Minute), Alive: t0},
			}}); err != nil {
				t.Fatal(err)
			}
			if err := tick(context.Background(), f); err != nil {
				t.Fatalf("tick MaxHourly=0: %v", err)
			}
			rp.mu.Lock()
			n := len(rp.pods)
			rp.mu.Unlock()
			if n != 2 {
				t.Fatalf("MaxHourly=0 MUST NOT evict warm idle workers for a dispute; got %d alive", n)
			}
		}

		// Sub-case B: Stock==1 affordable offer + unaffordable offer -> evict ONLY 1 warm worker, NOT 2!
		{
			var rented atomic.Int32
			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[` +
						`{"id":3401,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.30,"dph_total":0.30,"storage_cost":0,"inet_down_cost":0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"},` +
						`{"id":3402,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.90,"dph_total":0.90,"storage_cost":0,"inet_down_cost":0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}` +
						`]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rented.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":993401}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 4)
			f.now = func() time.Time { return t0 }
			f.o.MaxWorkers = 2
			f.o.MaxHourly = 0.80
			f.o.MaxPrice = 2.00
			f.o.DailyBudget = 50.0
			f.o.MinCUDA = "13.0"
			f.o.MinGPUMemory = 12
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = append(f.markets, vm)
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}
			rp.pods["rp-1"] = &Pod{ID: "rp-1", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.20, CreatedAt: t0.Add(-5 * time.Minute)}
			rp.pods["rp-2"] = &Pod{ID: "rp-2", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.20, CreatedAt: t0.Add(-5 * time.Minute)}
			st.work = Work{
				Rounds: []WorkRound{{ID: "s3-o00041", Entries: 2, GradesWanted: 2, BaselinesWanted: &two, BaselineDisputed: true, FreshGradersWanted: &two, ExamAt: t0.Add(-5 * time.Minute).Unix()}},
				Machines: []Machine{
					{Handle: f.keys[0].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
					{Handle: f.keys[1].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
				},
			}
			if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
				ledgerKey("runpod", "rp-1"): {ID: "rp-1", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090", Cost: 0.20, Start: t0.Add(-5 * time.Minute), Alive: t0},
				ledgerKey("runpod", "rp-2"): {ID: "rp-2", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 4090", Cost: 0.20, Start: t0.Add(-5 * time.Minute), Alive: t0},
			}}); err != nil {
				t.Fatal(err)
			}
			if err := tick(context.Background(), f); err != nil {
				t.Fatalf("tick Stock==1: %v", err)
			}
			rp.mu.Lock()
			rpAlive := len(rp.pods)
			rp.mu.Unlock()
			if rpAlive != 1 || rented.Load() != 1 {
				t.Fatalf("with one Stock==1 affordable offer, want 1 warm worker kept and 1 replacement rented; got rpAlive=%d rented=%d", rpAlive, rented.Load())
			}
		}

		// Sub-case C: Pre-existing free slot already consumes hourly budget -> evict 0 warm workers!
		{
			var vastRented atomic.Int32
			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[` +
						`{"id":3421,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.40,"dph_total":0.40,"storage_cost":0,"inet_down_cost":0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"},` +
						`{"id":3422,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.40,"dph_total":0.40,"storage_cost":0,"inet_down_cost":0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}` +
						`]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					n := vastRented.Add(1)
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"new_contract":%d}`, 993420+n)))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 5)
			f.now = func() time.Time { return t0 }
			f.o.MaxWorkers = 4
			f.o.MaxHourly = 1.00
			f.o.MaxPrice = 2.00
			f.o.DailyBudget = 50.0
			f.o.MinCUDA = "13.0"
			f.o.MinGPUMemory = 12
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = append(f.markets, vm)
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}
			rp.pods["rp-busy"] = &Pod{ID: "rp-busy", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.20, CreatedAt: t0.Add(-5 * time.Minute)}
			rp.pods["rp-w1"] = &Pod{ID: "rp-w1", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.20, CreatedAt: t0.Add(-5 * time.Minute)}
			rp.pods["rp-w2"] = &Pod{ID: "rp-w2", Name: f.keys[2].Handle, Status: "RUNNING", Cost: 0.20, CreatedAt: t0.Add(-5 * time.Minute)}
			st.work = Work{
				Rounds: []WorkRound{{ID: "s3-o00042", Entries: 2, GradesWanted: 2, BaselinesWanted: &two, BaselineDisputed: true, FreshGradersWanted: &two, ExamAt: t0.Add(-5 * time.Minute).Unix()}},
				Machines: []Machine{
					{Handle: f.keys[0].Handle, Busy: "grade", LastSeen: t0.Add(-5 * time.Second).Unix()},
					{Handle: f.keys[1].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
					{Handle: f.keys[2].Handle, LastSeen: t0.Add(-5 * time.Second).Unix()},
				},
			}
			if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
				ledgerKey("runpod", "rp-busy"): {ID: "rp-busy", Market: "runpod", Handle: f.keys[0].Handle, GPU: "RTX 4090", Cost: 0.20, Start: t0.Add(-5 * time.Minute), Alive: t0},
				ledgerKey("runpod", "rp-w1"):   {ID: "rp-w1", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 4090", Cost: 0.20, Start: t0.Add(-5 * time.Minute), Alive: t0},
				ledgerKey("runpod", "rp-w2"):   {ID: "rp-w2", Market: "runpod", Handle: f.keys[2].Handle, GPU: "RTX 4090", Cost: 0.20, Start: t0.Add(-5 * time.Minute), Alive: t0},
			}}); err != nil {
				t.Fatal(err)
			}
			if err := tick(context.Background(), f); err != nil {
				t.Fatalf("tick free-slot baseline: %v", err)
			}
			rp.mu.Lock()
			_, w1Alive := rp.pods["rp-w1"]
			_, w2Alive := rp.pods["rp-w2"]
			rpAlive := len(rp.pods)
			rp.mu.Unlock()
			if !w1Alive || !w2Alive || rpAlive != 3 || vastRented.Load() != 1 {
				t.Fatalf("evicting a warm worker unlocks 0 extra replacements (hourly $1.00 fits 1 $0.40/h either way); want both warm workers kept and 1 Vast replacement rented, got w1=%v w2=%v rpAlive=%d vastRented=%d", w1Alive, w2Alive, rpAlive, vastRented.Load())
			}
		}
	})

	t.Run("partial_retire_failure_cleans_up_transient_pod_in_ledger", func(t *testing.T) {
		cloreSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/my_orders" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"code":0,"orders":[{"id":88051,"si":77051,"ct":%d,"expired":true,"currency":"USD-Blockchain","price":10.909090909090908,"specs":{"gpu":"1x NVIDIA RTX 4090"}}]}`, t0.Unix())))
				return
			}
			http.NotFound(w, r)
		}))
		defer cloreSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return t0.Add(time.Hour) }
		f.markets = append(f.markets, newClore(cloreSrv.URL, "clore-key"))
		// Also include a live RunPod contract matched by a second pending entry so `changed` becomes true.
		rp.pods["rp-ok"] = &Pod{ID: "rp-ok", Name: f.keys[1].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0}
		if err := f.writeLedger(&ledger{Pending: map[string]*pendingRent{
			"p-1-ok":   {ID: "p-1-ok", Market: "runpod", Handle: f.keys[1].Handle, GPU: "RTX 4090", Cost: 0.30, Created: t0},
			"p-2-fail": {ID: "p-2-fail", Market: "clore", Handle: f.keys[0].Handle, OfferID: "77051", Host: "77051", GPU: "RTX 4090", Cost: 0.60, Created: t0},
		}}); err != nil {
			t.Fatal(err)
		}
		// Make spent.jsonl unwritable (replace with a directory) so f.retire fails on p-2-fail.
		if err := os.MkdirAll(f.spentLog(), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := cmdWorkersResolve(context.Background(), f, false); err == nil {
			t.Fatal("expected cmdWorkersResolve error when spent.jsonl is unwritable")
		}
		l, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		if l.Pods[ledgerKey("clore", "88051")] != nil {
			t.Fatalf("failed f.retire MUST NOT leave transient clore:88051 in l.Pods alongside l.Pending: Pods=%+v Pending=%+v", l.Pods, l.Pending)
		}
		if l.Pending["p-2-fail"] == nil {
			t.Fatalf("failed f.retire must preserve l.Pending[p-2-fail] for retry")
		}
	})

	t.Run("vast_observed_transfer_requires_unit_rate_and_guards_startup_zero_vanish", func(t *testing.T) {
		// 1. Positive inet_down_billed WITHOUT inet_down_cost MUST return (0, false).
		var instMissingRate vastInstance
		if err := json.Unmarshal([]byte(`{"id":1,"inet_down_billed":12.0}`), &instMissingRate); err != nil {
			t.Fatal(err)
		}
		if got, ok := vastInstanceObservedTransfer(instMissingRate); ok || got != 0 {
			t.Fatalf("positive inet_down_billed with omitted inet_down_cost MUST return (0,false), got (%v,%v)", got, ok)
		}
		// 2. Explicit inet_down_cost: 0.0 with positive inet_down_billed returns (0, true).
		var instFreeRate vastInstance
		if err := json.Unmarshal([]byte(`{"id":2,"inet_down_billed":12.0,"inet_down_cost":0.0}`), &instFreeRate); err != nil {
			t.Fatal(err)
		}
		if got, ok := vastInstanceObservedTransfer(instFreeRate); !ok || got != 0 {
			t.Fatalf("explicit free inet_down_cost:0 with billed GB want (0,true), got (%v,%v)", got, ok)
		}
		// 3. Starting state reporting $0.00 observed MUST NOT latch TransferObserved on estimated contract.
		r := &podRecord{ID: "99", Market: "vast", Cost: 2.10, TransferCost: 1.60, FixedCost: 1.60, FixedCostEstimated: true, Start: t0, Alive: t0}
		pStart := &Rental{Market: "vast", ID: "99", State: "starting", Price: 0.50, TransferObserved: true, ObservedTransferCost: 0}
		reconcileRentalRate(r, pStart)
		if r.TransferObserved {
			t.Fatalf("starting state with $0.00 transfer must not latch TransferObserved=true")
		}
		// 4. Running state reporting $0.00 followed by unconfirmed vanish (p == nil) MUST retain $1.60 estimate!
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			switch {
			case req.Method == "GET" && req.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case req.Method == "GET" && req.URL.Path == "/api/v0/instances/993499/":
				http.NotFound(w, req)
			default:
				http.NotFound(w, req)
			}
		}))
		defer vastSrv.Close()
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return t0.Add(time.Hour) }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "993499"): {
				ID: "993499", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 4090",
				Cost: 2.10, TransferCost: 1.60, FixedCost: 1.60, FixedCostEstimated: true,
				TransferObserved: true, ObservedTransferCost: 0.0,
				Start: t0, Alive: t0.Add(time.Hour), Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		vVanish, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look vanish: %v", err)
		}
		// 1h * $0.50 compute + $1.60 pre-launch estimate = $2.10 (NOT $0.50!).
		if math.Abs(vVanish.Today-2.10) > 1e-4 {
			t.Fatalf("unconfirmed vanished instance with prior $0.00 snapshot must retain $1.60 estimate ($2.10 total), got $%.4f", vVanish.Today)
		}
	})
}

// Review 33 P1 #2, P2 #3, P2 #4:
//   - P1 #2: Overnight worker observed transfer increases MUST be attributed to the UTC day in
//     which they are accounted for, block new rentals under --daily-budget, survive reload &
//     retirement, and charge each increase only once across repeated polls.
//   - P2 #3: Examiner ListExaminers, reconciliation, live snapshot, and retirement MUST preserve
//     both estimated and explicit provider observed transfer charges (both above and below estimate).
//   - P2 #4: Alternating partial directional bandwidth polls (down-only then up-only, and reverse)
//     MUST merge cumulatively without losing a direction or double-counting repeated/combined polls.
func TestReview33OvernightTransferDirectionalMergeAndExaminerObservedTransfer(t *testing.T) {
	t.Run("p1_2_overnight_observed_transfer_charges_new_utc_day_and_blocks_rental", func(t *testing.T) {
		day1Start := time.Date(2026, 11, 27, 23, 55, 0, 0, time.UTC)
		midnight := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
		day2OneAM := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)

		var obsTransfer atomic.Value
		obsTransfer.Store(0.70)
		var deleted atomic.Bool
		var creates atomic.Int32
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				tc := obsTransfer.Load().(float64)
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993301,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"transfer_cost":%.2f,"start_date":%d}],"next_token":null}`,
					tc, day1Start.Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":3302,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.40,"dph_total":0.40,"storage_cost":0,"inet_down_cost":0,"cuda_max_good":13.2,"verification":"verified","hosting_type":1,"geolocation":"US"}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				creates.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993302}`))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993301/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		cur := midnight
		newTestFleet := func(home string) *Fleet {
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			if home != "" {
				f.o.Home = home
			}
			f.now = func() time.Time { return cur }
			f.o.MaxWorkers = 4
			f.o.MaxHourly = 4.00
			f.o.MaxPrice = 2.00
			f.o.DailyBudget = 1.00
			f.o.MinCUDA = "13.0"
			f.o.MinGPUMemory = 12
			f.o.Market = "vast"
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			return f
		}

		f := newTestFleet("")
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}
		if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "993301"): {
				ID: "993301", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 4090",
				Cost: 1.10, TransferCost: 0.60, FixedCost: 0.60, FixedCostEstimated: true,
				Start: day1Start, Alive: day1Start, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}

		// 1. Poll at 00:00 UTC with cumulative transfer $0.70 (incurred 23:55..00:00 on Day 1).
		vMid, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look at midnight: %v", err)
		}
		if vMid.Today > 1e-4 {
			t.Fatalf("at 00:00 UTC Day 2 spend should be $0.00, got $%.4f", vMid.Today)
		}

		// 2. Advance to 01:00 UTC with cumulative transfer $2.70 (+$2.00 on Day 2) + 1h*$0.50 = $2.50!
		cur = day2OneAM
		obsTransfer.Store(2.70)
		vOneAM, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look at 01:00 UTC: %v", err)
		}
		if math.Abs(vOneAM.Today-2.50) > 1e-4 {
			t.Fatalf("at 01:00 UTC Day 2 spend want $2.50 ($2.00 transfer + $0.50 compute), got $%.4f", vOneAM.Today)
		}
		// Repeated poll at 01:00 UTC with same $2.70 reading MUST NOT double-count!
		vOneAMRepeat, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("repeat look at 01:00 UTC: %v", err)
		}
		if math.Abs(vOneAMRepeat.Today-2.50) > 1e-4 {
			t.Fatalf("repeated poll double-counted transfer: want $2.50, got $%.4f", vOneAMRepeat.Today)
		}

		// 3. Under --daily-budget 1.00, cmdUp MUST block (reporting $2.50 spent) and send 0 create requests!
		if err := cmdUp(context.Background(), f, 1); err == nil || !strings.Contains(err.Error(), "$2.50") {
			t.Fatalf("expected cmdUp daily-budget refusal mentioning $2.50, got %v", err)
		}
		if creates.Load() != 0 {
			t.Fatalf("expected 0 create requests after Day 2 incurred $2.50 under $1.00 budget, got %d", creates.Load())
		}

		// 4. Reload fleet.json into a fresh Fleet instance: Day 2 MUST still report $2.50!
		fReload := newTestFleet(f.o.Home)
		vReload, err := fReload.look(context.Background())
		if err != nil {
			t.Fatalf("reload look: %v", err)
		}
		if math.Abs(vReload.Today-2.50) > 1e-4 {
			t.Fatalf("reloaded fleet Day 2 spend want $2.50, got $%.4f", vReload.Today)
		}

		// 5. Retire worker at 01:00 UTC -> spent.jsonl MUST preserve Day 2 = $2.50 AND Day 1 = $0.70 + 5m compute!
		if err := cmdDown(context.Background(), fReload, true, nil); err != nil {
			t.Fatalf("cmdDown: %v", err)
		}
		vRet, err := fReload.look(context.Background())
		if err != nil {
			t.Fatalf("look after retire: %v", err)
		}
		if math.Abs(vRet.Today-2.50) > 1e-4 {
			t.Fatalf("retired Day 2 spend want $2.50, got $%.4f", vRet.Today)
		}
		sum, err := fReload.readSpentSummary()
		if err != nil {
			t.Fatal(err)
		}
		rec := sum.byContract[ledgerKey("vast", "993301")]
		wantDay1 := 0.70 + (5.0/60.0)*0.50
		if gotDay1 := rec.dollarsBetween(startOfDay(day1Start), midnight); math.Abs(gotDay1-wantDay1) > 1e-4 {
			t.Fatalf("retired Day 1 spend want $%.4f ($0.70 transfer + 5m compute), got $%.4f", wantDay1, gotDay1)
		}
	})

	t.Run("p2_3_examiner_preserves_explicit_observed_transfer_above_and_below_estimate", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 10, 0, 0, 0, time.UTC)
		tEnd := t0.Add(30 * time.Minute) // 0.5h * $0.60/h = $0.30 compute

		runCase := func(t *testing.T, observedCost, wantLiveAccrued, wantRetiredTotal float64) {
			t.Helper()
			var deleted atomic.Bool
			var listedInsts atomic.Value
			listedInsts.Store(true)
			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					if deleted.Load() || !listedInsts.Load().(bool) {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":993310,"label":"stet-examiner-owner1234567-s3-o00033","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"storage_cost":0,"inet_down_cost":0.02,"transfer_cost":%.2f,"start_date":%d,"public_ipaddr":"1.2.3.4","ports":{"8000/tcp":[{"HostPort":"18000"}]}}],"next_token":null}`,
						observedCost, t0.Unix(),
					)))
				case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993310/":
					deleted.Store(true)
					_, _ = w.Write([]byte(`{"success":true}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }

			// 1. Direct ListExaminers check: keeps BOTH $0.36 estimate AND observedCost!
			insts, err := vm.ListExaminers(context.Background())
			if err != nil || len(insts) != 1 {
				t.Fatalf("ListExaminers: err=%v len=%d", err, len(insts))
			}
			if math.Abs(insts[0].TransferDollars-0.36) > 1e-6 || !insts[0].TransferEstimated {
				t.Fatalf("ListExaminers estimate want $0.36 (est=true), got $%.4f (est=%v)", insts[0].TransferDollars, insts[0].TransferEstimated)
			}
			if !insts[0].TransferObserved || math.Abs(insts[0].ObservedTransferCost-observedCost) > 1e-6 {
				t.Fatalf("ListExaminers observed transfer want $%.2f (obs=true), got $%.4f (obs=%v)", observedCost, insts[0].ObservedTransferCost, insts[0].TransferObserved)
			}

			// 2. Full Examiner.Reconcile -> live snapshot -> ExamAt > 0 retirement -> spent.jsonl!
			home := t.TempDir()
			cur := tEnd
			ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return cur }, func(string, ...any) {}, false)
			ex.owner = "owner1234567"
			ex.onSpent = func(rec podRecord) error {
				_, err := appendSpendRecord(filepath.Join(home, "spent.jsonl"), rec, true)
				return err
			}
			// Seed active examiner state created at t0 with pre-launch $0.36 estimate.
			initState := examinerState{
				InstanceID: "993310", ReservedLabel: "stet-examiner-owner1234567-s3-o00033", RoundID: "s3-o00033",
				APIKey: "k", CertPEM: "c", Price: 0.60, TransferDollars: 0.36, TransferEstimated: true,
				Created: t0, ObservedLiveAt: t0,
			}
			if err := writeExaminerState(home, &initState); err != nil {
				t.Fatal(err)
			}

			// Reconcile while exam still needed: observes provider transfer_cost and persists it.
			needWork := &Work{Rounds: []WorkRound{{ID: "s3-o00033", ExamAt: 0}}}
			if err := ex.Reconcile(context.Background(), needWork, ExaminerBudget{MaxWorkers: 2, MaxHourly: 4.0, DailyBudget: 50.0}); err != nil {
				t.Fatalf("Reconcile live: %v", err)
			}
			_, _, liveAccrued, err := activeExaminerFromDisk(home, cur, 45*time.Minute, 1.50)
			if err != nil {
				t.Fatalf("activeExaminerFromDisk: %v", err)
			}
			if math.Abs(liveAccrued-wantLiveAccrued) > 1e-4 {
				t.Fatalf("live examiner accrued (obs=$%.2f) want $%.4f, got $%.4f", observedCost, wantLiveAccrued, liveAccrued)
			}

			// Reconcile once exam posted: tears down and writes terminal spent.jsonl with observed charge!
			postedWork := &Work{Rounds: []WorkRound{{ID: "s3-o00033", ExamAt: tEnd.Unix()}}}
			if err := ex.Reconcile(context.Background(), postedWork, ExaminerBudget{MaxWorkers: 2, MaxHourly: 4.0, DailyBudget: 50.0}); err != nil {
				t.Fatalf("Reconcile posted: %v", err)
			}
			sum, err := readSpentFile(filepath.Join(home, "spent.jsonl"))
			if err != nil {
				t.Fatal(err)
			}
			rec, ok := sum.byContract[ledgerKey("vast", "993310")]
			if !ok {
				t.Fatalf("expected retired examiner 993310 in spent.jsonl")
			}
			gotRetired := rec.dollarsBetween(startOfDay(tEnd), tEnd)
			if math.Abs(gotRetired-wantRetiredTotal) > 1e-4 {
				t.Fatalf("retired examiner total (obs=$%.2f) want $%.4f, got $%.4f (rec=%+v)", observedCost, wantRetiredTotal, gotRetired, rec)
			}
		}

		// Above estimate ($1.80 > $0.36): live = $0.30 + $1.80 = $2.10, retired = $0.30 + $1.80 = $2.10.
		runCase(t, 1.80, 2.10, 2.10)
		// Below estimate ($0.20 < $0.36): live conservative floor = $0.30 + $0.36 = $0.66, retired = $0.30 + $0.20 = $0.50.
		runCase(t, 0.20, 0.66, 0.50)
	})

	t.Run("p2_4_alternating_partial_directional_bandwidth_readings_merge_without_loss_or_double_count", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		tEnd := t0.Add(time.Hour) // 1h * $0.50/h = $0.50 compute

		runOrder := func(t *testing.T, payloads []string, wantTransfer float64) {
			t.Helper()
			var pollIdx atomic.Int32
			var deleted atomic.Bool
			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					if deleted.Load() {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					idx := int(pollIdx.Load())
					if idx >= len(payloads) {
						idx = len(payloads) - 1
					}
					_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[%s],"next_token":null}`, payloads[idx])))
				case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993320/":
					deleted.Store(true)
					_, _ = w.Write([]byte(`{"success":true}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 1)
			f.now = func() time.Time { return tEnd }
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
				ledgerKey("vast", "993320"): {
					ID: "993320", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 4090",
					Cost: 1.10, TransferCost: 0.60, FixedCost: 0.60, FixedCostEstimated: true,
					Start: t0, Alive: t0, Tracked: true,
				},
			}}); err != nil {
				t.Fatal(err)
			}
			for i := range payloads {
				pollIdx.Store(int32(i))
				if _, err := f.look(context.Background()); err != nil {
					t.Fatalf("look %d: %v", i, err)
				}
			}
			// Retire and check total = $0.50 compute + wantTransfer!
			if err := cmdDown(context.Background(), f, true, nil); err != nil {
				t.Fatalf("cmdDown: %v", err)
			}
			vRet, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("look retired: %v", err)
			}
			wantTotal := 0.50 + wantTransfer
			if math.Abs(vRet.Today-wantTotal) > 1e-4 {
				t.Fatalf("retired total want $%.2f ($0.50 compute + $%.2f transfer), got $%.4f", wantTotal, wantTransfer, vRet.Today)
			}
		}

		downOnly := fmt.Sprintf(`{"id":993320,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"inet_down_billed":10.0,"start_date":%d}`, t0.Unix())
		upOnly := fmt.Sprintf(`{"id":993320,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_up_cost":0.10,"inet_up_billed":20.0,"start_date":%d}`, t0.Unix())
		combined := fmt.Sprintf(`{"id":993320,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"transfer_cost":3.50,"start_date":%d}`, t0.Unix())

		// Order A: down ($1) -> up ($2) -> repeat up ($2) = $3.00 (NOT $2.00, NOT $5.00)!
		runOrder(t, []string{downOnly, upOnly, upOnly}, 3.00)
		// Order B: up ($2) -> down ($1) -> repeat down ($1) = $3.00!
		runOrder(t, []string{upOnly, downOnly, downOnly}, 3.00)
		// Authoritative combined total ($3.50) after partial directional ($1 + $2) = $3.50 (NOT $6.50)!
		runOrder(t, []string{downOnly, upOnly, combined, combined}, 3.50)
	})

	t.Run("gate4_examiner_unresolved_day2_stray_and_merge_state_edge_cases", func(t *testing.T) {
		day1Start := time.Date(2026, 11, 27, 23, 50, 0, 0, time.UTC)
		day1End := time.Date(2026, 11, 27, 23, 55, 0, 0, time.UTC)
		day2Check := time.Date(2026, 11, 28, 0, 10, 0, 0, time.UTC)

		// 1. P1 Finding 1: Unresolved examiner from Day 1 ($0.40) increases to $1.20 on Day 2 ->
		//    +$0.80 MUST be attributed to Day 2 (NOT backdated to Day 1)!
		var failEnd atomic.Bool
		failEnd.Store(true)
		var transfer atomic.Value
		transfer.Store(0.40)
		var deleted atomic.Bool
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993350,"label":"stet-examiner-owner1234567-s3-o00033","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"storage_cost":0,"inet_down_cost":0.02,"transfer_cost":%.2f,"start_date":%d}],"next_token":null}`,
					transfer.Load().(float64), day1Start.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993350/":
				if failEnd.Load() {
					w.WriteHeader(500)
					return
				}
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		home := t.TempDir()
		cur := day1End
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return cur }, func(string, ...any) {}, false)
		ex.owner = "owner1234567"
		ex.onSpent = func(rec podRecord) error {
			_, err := appendSpendRecord(filepath.Join(home, "spent.jsonl"), rec, true)
			return err
		}
		// Day 1 23:55Z: non-saved stray fails EndExaminer with $0.40 transfer -> persisted with Day-1 charge.
		_ = ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 4.0, DailyBudget: 50.0})

		// Day 2 00:10Z: transfer increases to $1.20 (+$0.80 on Day 2), still failing EndExaminer -> live Day 2 MUST see $0.80 + 10m*$0.60 = $0.90!
		cur = day2Check
		transfer.Store(1.20)
		_ = ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 4.0, DailyBudget: 50.0})
		_, _, liveDay2, err := activeExaminerFromDisk(home, cur, 45*time.Minute, 1.50)
		if err != nil {
			t.Fatalf("activeExaminerFromDisk Day 2: %v", err)
		}
		if math.Abs(liveDay2-0.90) > 1e-4 {
			t.Fatalf("unresolved examiner Day 2 live spend want $0.90 ($0.80 transfer + 10m*$0.60), got $%.4f", liveDay2)
		}

		// Now EndExaminer succeeds at Day 2 00:10Z -> spent.jsonl MUST keep Day 2 = $0.90 AND Day 1 = $0.40 + 10m*$0.60 = $0.50!
		failEnd.Store(false)
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 4.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("Reconcile retire Day 2: %v", err)
		}
		sum, err := readSpentFile(filepath.Join(home, "spent.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		rec := sum.byContract[ledgerKey("vast", "993350")]
		if gotDay2 := rec.dollarsBetween(startOfDay(day2Check), day2Check); math.Abs(gotDay2-0.90) > 1e-4 {
			t.Fatalf("retired unresolved examiner Day 2 spend want $0.90, got $%.4f (rec=%+v)", gotDay2, rec)
		}
		if gotDay1 := rec.dollarsBetween(startOfDay(day1Start), time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)); math.Abs(gotDay1-0.50) > 1e-4 {
			t.Fatalf("retired unresolved examiner Day 1 spend want $0.50 ($0.40 + 10m*$0.60), got $%.4f", gotDay1)
		}

		// 2. P2 Finding 4: transferState.mergeState preserves Day-2 charges over legacy Day-1 snapshot
		//    AND preserves disjoint directional Day-1 timestamps when merged on Day 2!
		sNew := transferState{Observed: 0.60, HasObserved: true, Charges: []transferCharge{{At: day2Check, Amount: 0.20}}}
		sOld := transferState{Observed: 0.40, HasObserved: true, Charges: []transferCharge{{At: day1End, Amount: 0.40}}}
		sNew.mergeState(sOld, true, "running", day1Start, day2Check)
		if got := sNew.dollarsBetween(0.36, true, day1Start, startOfDay(day2Check), day2Check, true); math.Abs(got-0.20) > 1e-6 {
			t.Fatalf("mergeState erased Day-2 charge: want $0.20 on Day 2, got $%.4f (charges=%+v)", got, sNew.Charges)
		}
		if got := sNew.dollarsBetween(0.36, true, day1Start, startOfDay(day1Start), time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC), true); math.Abs(got-0.40) > 1e-6 {
			t.Fatalf("mergeState lost Day-1 charge: want $0.40 on Day 1, got $%.4f (charges=%+v)", got, sNew.Charges)
		}

		sDown := transferState{Observed: 0.30, HasObserved: true, Down: 0.30, DownObserved: true, Charges: []transferCharge{{At: day1Start, Amount: 0.30}}}
		sUp := transferState{Observed: 0.20, HasObserved: true, Up: 0.20, UpObserved: true, Charges: []transferCharge{{At: day1End, Amount: 0.20}}}
		sDown.mergeState(sUp, true, "running", day1Start, day2Check)
		if got := sDown.dollarsBetween(0.36, true, day1Start, startOfDay(day2Check), day2Check, true); got > 1e-6 {
			t.Fatalf("disjoint Day-1 directional merge must not move Day-1 charge to Day 2: got $%.4f (charges=%+v)", got, sDown.Charges)
		}
		if got := sDown.dollarsBetween(0.36, true, day1Start, startOfDay(day1Start), time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC), true); math.Abs(got-0.50) > 1e-6 {
			t.Fatalf("disjoint Day-1 directional merge must keep $0.50 on Day 1: got $%.4f", got)
		}

		// Fresh un-timestamped Day-2 Up reading merged into Day-1 Down state attributes +Up to Day 2.
		sDay1Down := transferState{Observed: 0.30, HasObserved: true, Down: 0.30, DownObserved: true, Charges: []transferCharge{{At: day1Start, Amount: 0.30}}}
		sLiveDay2Up := transferState{Observed: 0.20, HasObserved: true, Up: 0.20, UpObserved: true}
		sDay1Down.mergeState(sLiveDay2Up, true, "running", day1Start, day2Check)
		if got := sDay1Down.dollarsBetween(0.36, true, day1Start, startOfDay(day2Check), day2Check, true); math.Abs(got-0.20) > 1e-6 {
			t.Fatalf("fresh Day-2 directional reading must attribute +$0.20 to Day 2: got $%.4f (charges=%+v)", got, sDay1Down.Charges)
		}

		// Gate 4 Round 2 regressions: legacy Day-1 state merged with Day-2 charges must NOT double-count Day 2,
		// repeated Day-2 increases on legacy state must NOT double-count, and partial-legacy merge is symmetric!
		day2Later := day2Check.Add(5 * time.Minute)
		sLegacy := transferState{Observed: 0.40, HasObserved: true}
		sMem := transferState{Observed: 0.60, HasObserved: true, Charges: []transferCharge{{At: day2Check, Amount: 0.20}}}
		sLegacy.mergeState(sMem, true, "running", day1Start, day2Later)
		if got := sLegacy.dollarsBetween(0.36, true, day1Start, startOfDay(day2Check), day2Later, true); math.Abs(got-0.20) > 1e-6 {
			t.Fatalf("legacy + Day-2 charge double-counted Day 2: want $0.20, got $%.4f (charges=%+v)", got, sLegacy.Charges)
		}
		if got := sLegacy.dollarsBetween(0.36, true, day1Start, startOfDay(day1Start), time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC), true); math.Abs(got-0.40) > 1e-6 {
			t.Fatalf("legacy + Day-2 charge shrunk Day 1: want $0.40, got $%.4f", got)
		}

		sRepA := transferState{Observed: 0.50, HasObserved: true, Charges: []transferCharge{{At: day2Check.Add(-5 * time.Minute), Amount: 0.10}}}
		sRepB := transferState{Observed: 0.70, HasObserved: true, Charges: []transferCharge{{At: day2Check.Add(-5 * time.Minute), Amount: 0.10}, {At: day2Check, Amount: 0.20}}}
		sRepA.mergeState(sRepB, true, "running", day1Start, day2Later)
		if got := sRepA.dollarsBetween(0.36, true, day1Start, startOfDay(day2Check), day2Later, true); math.Abs(got-0.30) > 1e-6 {
			t.Fatalf("repeated Day-2 increases on legacy state double-counted Day 2: want $0.30, got $%.4f (charges=%+v)", got, sRepA.Charges)
		}

		sPartA := transferState{Observed: 0.40, HasObserved: true, Charges: []transferCharge{{At: day1End, Amount: 0.30}}}
		sPartB := transferState{Observed: 0.60, HasObserved: true, Charges: []transferCharge{{At: day2Check, Amount: 0.20}}}
		sPartA.mergeState(sPartB, true, "running", day1Start, day2Later)
		if got := sPartA.dollarsBetween(0.36, true, day1Start, startOfDay(day2Check), day2Later, true); math.Abs(got-0.20) > 1e-6 {
			t.Fatalf("partial-legacy Case 2 merge moved legacy remainder to Day 2: want $0.20, got $%.4f (charges=%+v)", got, sPartA.Charges)
		}
		if got := sPartA.dollarsBetween(0.36, true, day1Start, startOfDay(day1Start), time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC), true); math.Abs(got-0.40) > 1e-6 {
			t.Fatalf("partial-legacy Case 2 merge lost Day 1: want $0.40, got $%.4f", got)
		}

		// 3. P2 Finding 3: cmdDownRentalMeta backfills Pending FixedCostEstimated and Start BEFORE
		//    merging meta's transfer reading (both starting+$0 and exact-midnight attribution).
		var lookupStatus atomic.Int32
		lookupStatus.Store(404)
		probeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && strings.HasPrefix(r.URL.Path, "/api/v1/instances/"):
				w.WriteHeader(int(lookupStatus.Load()))
			case r.Method == "DELETE" && strings.HasPrefix(r.URL.Path, "/api/v0/instances/"):
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer probeSrv.Close()

		midnight := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
		fNow := midnight
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		fVM := newVast(probeSrv.URL, "vast-key")
		fVM.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{fVM}
		f.now = func() time.Time { return fNow }
		// Case A: meta has State="starting", TransferObserved=true, ObservedTransfer=0, FixedCost=0;
		// Pending carries FixedCost=0.60, FixedCostEstimated=true; Lookup 404s -> MUST retire with $0.60 fallback!
		if err := f.writeLedger(&ledger{
			Pods: map[string]*podRecord{},
			Pending: map[string]*pendingRent{
				"p-start": {
					ID: "p-start", Market: "vast", Handle: "stet-probe-a", GPU: "RTX 4090",
					Cost: 1.20, TransferCost: 0.60, FixedCost: 0.60, FixedCostEstimated: true,
					Created: day1Start,
				},
				"p-midnight": {
					ID: "p-midnight", Market: "vast", Handle: "stet-probe-b", GPU: "RTX 4090",
					Cost: 1.20, TransferCost: 0.60, FixedCost: 0.60, FixedCostEstimated: true,
					Created: day1Start,
				},
			},
		}); err != nil {
			t.Fatal(err)
		}
		if err := cmdDownRentalMeta(context.Background(), f, "vast", "993361", &Rental{
			Market: "vast", ID: "993361", Name: "stet-probe-a", Card: "RTX 4090",
			State: "starting", Price: 1.20, PendingID: "p-start",
			ObservedTransferCost: 0, TransferObserved: true,
		}); err != nil {
			t.Fatalf("cmdDownRentalMeta starting: %v", err)
		}
		// Case B: meta has Created.IsZero(), State="running", ObservedTransferCost=$0.40 at exact 00:00:00Z,
		// while Pending has Day-1 Created -> MUST attribute $0.40 to Day 1 ($0 on Day 2)!
		if err := cmdDownRentalMeta(context.Background(), f, "vast", "993362", &Rental{
			Market: "vast", ID: "993362", Name: "stet-probe-b", Card: "RTX 4090",
			State: "running", Price: 1.20, PendingID: "p-midnight",
			ObservedTransferCost: 0.40, TransferObserved: true,
		}); err != nil {
			t.Fatalf("cmdDownRentalMeta midnight: %v", err)
		}
		pSum, err := readSpentFile(f.spentLog())
		if err != nil {
			t.Fatal(err)
		}
		recA := pSum.byContract[ledgerKey("vast", "993361")]
		if recA.TransferObserved {
			t.Fatalf("cmdDownRentalMeta starting+$0 must ignore unconfirmed $0 transfer (rec=%+v)", recA)
		}
		if gotA := recA.dollarsBetween(startOfDay(day1Start), midnight); math.Abs(gotA-0.70) > 1e-4 {
			t.Fatalf("cmdDownRentalMeta starting+$0 with Pending FixedCost=0.60 want $0.70 ($0.60 + 10m*$0.60), got $%.4f (rec=%+v)", gotA, recA)
		}
		recB := pSum.byContract[ledgerKey("vast", "993362")]
		if gotBDay2 := recB.dollarsBetween(midnight, midnight.Add(time.Minute)); gotBDay2 > 1e-6 {
			t.Fatalf("cmdDownRentalMeta midnight with Day-1 Pending.Created must attribute $0 to Day 2, got $%.4f (rec=%+v)", gotBDay2, recB)
		}
		if gotBDay1 := recB.dollarsBetween(startOfDay(day1Start), midnight); math.Abs(gotBDay1-0.50) > 1e-4 {
			t.Fatalf("cmdDownRentalMeta midnight with Day-1 Pending.Created want $0.50 on Day 1 ($0.40 + 10m*$0.60), got $%.4f (rec=%+v)", gotBDay1, recB)
		}
	})
}

func TestReview34ExaminerOnstartLimitPartialTransferAndOfflineBilling(t *testing.T) {
	t.Run("p1_1_serialized_create_request_under_vast_4048_limit", func(t *testing.T) {
		certPEM, keyPEM, err := generateExaminerCert(time.Now(), 45*time.Minute)
		if err != nil {
			t.Fatalf("generateExaminerCert: %v", err)
		}
		var capturedBody map[string]any
		var reqCount atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			reqCount.Add(1)
			if r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/") {
				if err := json.NewDecoder(r.Body).Decode(&capturedBody); err != nil {
					t.Errorf("decode create body: %v", err)
				}
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993401}`))
				return
			}
			http.NotFound(w, r)
		}))
		defer srv.Close()

		vm := newVast(srv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		launch := ExaminerLaunch{
			Image:      defaultExaminerImage,
			Model:      defaultExaminerModel,
			Revision:   defaultExaminerRevision,
			Label:      "stet-examiner-owner1234567-s3-o00034",
			APIKey:     strings.Repeat("a", 64),
			CertPEM:    certPEM,
			KeyPEM:     keyPEM,
			TTLSeconds: 45 * 60,
			ExpireAt:   time.Now().Unix() + 45*60,
			DiskGB:     examinerDiskGB,
		}
		id, err := vm.RentExaminer(context.Background(), "777", launch)
		if err != nil || id != "993401" {
			t.Fatalf("RentExaminer: id=%q err=%v", id, err)
		}
		onstart, ok := capturedBody["onstart"].(string)
		if !ok || onstart == "" {
			t.Fatalf("serialized create request missing onstart: %+v", capturedBody)
		}
		if len(onstart) > vastMaxOnstartChars {
			t.Fatalf("serialized onstart length %d exceeds Vast 4,048-char limit", len(onstart))
		}
		for i := 0; i < len(onstart); i++ {
			if onstart[i] >= 0x80 {
				t.Fatalf("serialized onstart contains non-ASCII byte 0x%x at %d", onstart[i], i)
			}
		}
		if out, err := exec.Command("sh", "-n", "-c", onstart).CombinedOutput(); err != nil {
			t.Fatalf("serialized onstart failed sh -n: %v\n%s", err, out)
		}
		// Execute the actual compressed bootstrap into a temp file (without exec'ing vLLM)
		// to verify unpacking produces the exact full payload with mode 0700 and closing vllm launch.
		if _, err := exec.LookPath("python3"); err == nil {
			tmp := t.TempDir()
			unpackedPath := filepath.Join(tmp, "stet-onstart.sh")
			sandboxed := strings.ReplaceAll(onstart, "/tmp/stet-onstart.sh", unpackedPath)
			sandboxed = strings.ReplaceAll(sandboxed, `os.execvp("sh",["sh",p])`, `None`)
			if out, err := exec.Command("sh", "-c", sandboxed).CombinedOutput(); err != nil {
				t.Fatalf("executing compressed onstart bootstrap failed: %v\n%s", err, out)
			}
			fi, err := os.Stat(unpackedPath)
			if err != nil {
				t.Fatalf("stat unpacked onstart: %v", err)
			}
			if fi.Mode().Perm() != 0o700 {
				t.Fatalf("unpacked onstart perms = %04o, want 0700", fi.Mode().Perm())
			}
			raw, err := os.ReadFile(unpackedPath)
			if err != nil {
				t.Fatalf("read unpacked onstart: %v", err)
			}
			wantPayload := examinerOnstartPayload(launch, launch.Model+"@"+launch.Revision)
			if string(raw) != wantPayload {
				t.Fatalf("unpacked payload mismatch: got %d bytes, want %d bytes", len(raw), len(wantPayload))
			}
			if out, err := exec.Command("sh", "-n", unpackedPath).CombinedOutput(); err != nil {
				t.Fatalf("unpacked payload failed sh -n: %v\n%s", err, out)
			}
			for _, tail := range []string{"cat >/tmp/stet-vllm.sh <<'SH'", "chmod 700 /tmp/stet-vllm.sh", `nohup sh /tmp/stet-vllm.sh >>"$LOG" 2>&1 &`} {
				if !strings.Contains(string(raw), tail) {
					t.Fatalf("unpacked payload missing %q", tail)
				}
			}
		}
		// Oversized onstart must be rejected BEFORE sending any HTTP create request.
		before := reqCount.Load()
		bigLaunch := launch
		var sb strings.Builder
		x := uint64(0x9e3779b97f4a7c15)
		for i := 0; i < 6000; i++ {
			x ^= x >> 12
			x ^= x << 25
			x ^= x >> 27
			sb.WriteByte(byte('a' + (x*2685821657736338717)%26))
		}
		bigLaunch.Model = sb.String()
		_, err = vm.RentExaminer(context.Background(), "777", bigLaunch)
		if !errors.Is(err, errRentNotSent) {
			t.Fatalf("oversized onstart expected errRentNotSent, got %v", err)
		}
		if reqCount.Load() != before {
			t.Fatalf("oversized onstart sent HTTP request (%d -> %d)", before, reqCount.Load())
		}
	})

	t.Run("p1_2_missing_bandwidth_price_preserves_known_charge_both_orders_admission_and_retirement", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		tNow := t0.Add(6 * time.Minute) // 6 min @ $0.50/hr = $0.05 compute

		// Case 1 & 2: Both directions (down priced + up unpriced, AND up priced + down unpriced)
		// MUST report >= $2.05 and BLOCK `stet-cloud up 1` under `--daily-budget 1.00`, then when
		// the other direction's rate arrives on Poll 2, retire at exact $2.35 ($0.05 + $2.00 + $0.30).
		cases := []struct {
			name   string
			poll1  string
			poll2  string
			wantP1 float64
			wantP2 float64
		}{
			{
				name:   "down_priced_up_unpriced_then_up_priced",
				poll1:  fmt.Sprintf(`{"id":993410,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"inet_down_billed":20.0,"inet_up_billed":3.0,"start_date":%d}`, t0.Unix()),
				poll2:  fmt.Sprintf(`{"id":993410,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_up_cost":0.10,"inet_up_billed":3.0,"start_date":%d}`, t0.Unix()),
				wantP1: 2.05,
				wantP2: 2.35,
			},
			{
				name:   "up_priced_down_unpriced_then_down_priced",
				poll1:  fmt.Sprintf(`{"id":993410,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_up_cost":0.10,"inet_up_billed":20.0,"inet_down_billed":3.0,"start_date":%d}`, t0.Unix()),
				poll2:  fmt.Sprintf(`{"id":993410,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"inet_down_billed":3.0,"start_date":%d}`, t0.Unix()),
				wantP1: 2.05,
				wantP2: 2.35,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var poll atomic.Int32
				var creates atomic.Int32
				var deleted atomic.Bool
				vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						if deleted.Load() {
							_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
							return
						}
						if poll.Load() == 0 {
							_, _ = w.Write([]byte(`{"instances":[` + tc.poll1 + `],"next_token":null}`))
						} else {
							_, _ = w.Write([]byte(`{"instances":[` + tc.poll2 + `],"next_token":null}`))
						}
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						_, _ = w.Write([]byte(`{"offers":[{"id":999,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores":8,"cpu_ram":32768,"disk_space":120,"cuda_max_good":13.0,"dph_base":0.40,"dph_total":0.40,"storage_cost":0,"inet_down_cost":0,"inet_down":2000,"verified":true,"reliability2":0.99}]}`))
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						creates.Add(1)
						_, _ = w.Write([]byte(`{"success":true,"new_contract":993499}`))
					case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993410/":
						deleted.Store(true)
						_, _ = w.Write([]byte(`{"success":true}`))
					default:
						http.NotFound(w, r)
					}
				}))
				defer vastSrv.Close()

				rp, st := newFakeRunPod(t), newFakeStet(t)
				f, _ := testFleet(t, rp, st, 2)
				f.now = func() time.Time { return tNow }
				f.o.MaxWorkers = 4
				f.o.MaxHourly = 10.0
				f.o.DailyBudget = 1.00
				vm := newVast(vastSrv.URL, "vast-key")
				vm.a.sleep = func(context.Context, time.Duration) error { return nil }
				f.markets = []Market{vm}
				if err := f.writeLedger(&ledger{Pods: map[string]*podRecord{
					ledgerKey("vast", "993410"): {
						ID: "993410", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 4090",
						Cost: 1.10, TransferCost: 0.60, FixedCost: 0.60, FixedCostEstimated: true,
						Start: t0, Alive: t0, Tracked: true,
					},
				}}); err != nil {
					t.Fatal(err)
				}
				v1, err := f.look(context.Background())
				if err != nil {
					t.Fatalf("look poll1: %v", err)
				}
				if math.Abs(v1.Today-tc.wantP1) > 1e-4 {
					t.Fatalf("poll1 Today = $%.4f, want $%.2f", v1.Today, tc.wantP1)
				}
				// Admission under --daily-budget 1.00 MUST be blocked with 0 create calls!
				upErr := cmdUp(context.Background(), f, 1)
				if upErr == nil || !strings.Contains(upErr.Error(), "2.05") {
					t.Fatalf("cmdUp under $1 daily budget expected budget error mentioning $2.05, got %v", upErr)
				}
				if creates.Load() != 0 {
					t.Fatalf("cmdUp sent %d create request(s) despite known spend $2.05 > $1.00 daily budget", creates.Load())
				}

				// Poll 2 provides the previously missing direction's price -> retires at $2.35!
				poll.Store(1)
				v2, err := f.look(context.Background())
				if err != nil {
					t.Fatalf("look poll2: %v", err)
				}
				if math.Abs(v2.Today-tc.wantP2) > 1e-4 {
					t.Fatalf("poll2 Today = $%.4f, want $%.2f", v2.Today, tc.wantP2)
				}
				if err := cmdDown(context.Background(), f, true, nil); err != nil {
					t.Fatalf("cmdDown: %v", err)
				}
				vRet, err := f.look(context.Background())
				if err != nil {
					t.Fatalf("look retired: %v", err)
				}
				if math.Abs(vRet.Today-tc.wantP2) > 1e-4 {
					t.Fatalf("retired Today = $%.4f, want $%.2f", vRet.Today, tc.wantP2)
				}
			})
		}

		// Case 3: When known direction ($0.00) < FixedCost ($0.60) and the other direction is STILL
		// unpriced at retirement, retirement MUST preserve the $0.60 cold-start floor ($0.65 total).
		var delLow atomic.Bool
		lowSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if delLow.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(`{"instances":[{"id":993411,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_cost":0,"inet_down_cost":0.10,"inet_down_billed":0.0,"inet_up_billed":3.0,"start_date":%d}],"next_token":null}`, t0.Unix())))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993411/":
				delLow.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer lowSrv.Close()
		rp, st := newFakeRunPod(t), newFakeStet(t)
		fLow, _ := testFleet(t, rp, st, 1)
		fLow.now = func() time.Time { return tNow }
		vmLow := newVast(lowSrv.URL, "vast-key")
		vmLow.a.sleep = func(context.Context, time.Duration) error { return nil }
		fLow.markets = []Market{vmLow}
		if err := fLow.writeLedger(&ledger{Pods: map[string]*podRecord{
			ledgerKey("vast", "993411"): {
				ID: "993411", Market: "vast", Handle: fLow.keys[0].Handle, GPU: "RTX 4090",
				Cost: 1.10, TransferCost: 0.60, FixedCost: 0.60, FixedCostEstimated: true,
				Start: t0, Alive: t0, Tracked: true,
			},
		}}); err != nil {
			t.Fatal(err)
		}
		if _, err := fLow.look(context.Background()); err != nil {
			t.Fatalf("look low: %v", err)
		}
		if err := cmdDown(context.Background(), fLow, true, nil); err != nil {
			t.Fatalf("cmdDown low: %v", err)
		}
		vLowRet, err := fLow.look(context.Background())
		if err != nil {
			t.Fatalf("look low retired: %v", err)
		}
		if math.Abs(vLowRet.Today-0.65) > 1e-4 {
			t.Fatalf("retired incomplete low-charge pod dropped FixedCost floor: got $%.4f, want $0.65", vLowRet.Today)
		}
	})

	t.Run("p2_5_confirmed_offline_vast_workers_zero_storage_and_conservative_when_unreachable", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		cur := t0
		var status atomic.Value
		status.Store("offline")
		var failList atomic.Bool
		var deleted atomic.Bool

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if failList.Load() {
					w.WriteHeader(500)
					return
				}
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				st := status.Load().(string)
				// 80 GB disk @ $0.90/GB/month = $0.10/hour storage; $0.50/hr compute.
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993420,"label":"stet-rp-01","actual_status":%q,"intended_status":"running","cur_state":%q,"gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"disk_space":80,"storage_cost":0.90,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					st, st, t0.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993420/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return cur }
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}

		// Poll 1 at t0: actual_status=offline -> $0 spend, $0 hourly!
		v1, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0: %v", err)
		}
		if v1.Today > 1e-6 || v1.Hourly > 1e-6 {
			t.Fatalf("t0 offline: want Today=0 Hourly=0, got Today=$%.4f Hourly=$%.4f", v1.Today, v1.Hourly)
		}

		// Poll 2 at t0 + 12h: still actual_status=offline -> STILL $0.00 (NOT $1.20)!
		cur = t0.Add(12 * time.Hour)
		v2, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+12h: %v", err)
		}
		if v2.Today > 1e-6 || v2.Hourly > 1e-6 {
			t.Fatalf("t0+12h confirmed offline MUST NOT accrue storage charges: got Today=$%.4f Hourly=$%.4f", v2.Today, v2.Hourly)
		}

		// Poll 3 at t0 + 13h: Vast unreachable (HTTP 500) -> confirmed [t0, t0+12h] stays $0,
		// unobserved [t0+12h, t0+13h] conservatively bills 1h at running compute+disk rate ($0.60/hr: $0.50 base + $0.10 disk)!
		cur = t0.Add(13 * time.Hour)
		failList.Store(true)
		v3, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+13h unreachable: %v", err)
		}
		if math.Abs(v3.Today-0.60) > 1e-4 {
			t.Fatalf("unreachable after 12h offline: want $0.60 (1h unobserved @ $0.60/hr, 12h offline @ $0), got $%.4f", v3.Today)
		}
		if math.Abs(v3.Hourly-0.60) > 1e-4 {
			t.Fatalf("unreachable offline hourly reserve: want $0.60/hr, got $%.4f", v3.Hourly)
		}

		// Poll 4 at t0 + 14h: Vast reachable again and reports actual_status="exited" (stopped with disk billing).
		// Confirmed offline [t0, t0+12h] = $0; transition [t0+12h, t0+14h] bills 2h @ $0.10/hr storage = $0.20!
		failList.Store(false)
		status.Store("exited")
		cur = t0.Add(14 * time.Hour)
		v4, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+14h exited: %v", err)
		}
		if math.Abs(v4.Today-0.20) > 1e-4 || math.Abs(v4.Hourly-0.10) > 1e-4 {
			t.Fatalf("offline->exited at t0+14h: want Today=$0.20 Hourly=$0.10, got Today=$%.4f Hourly=$%.4f", v4.Today, v4.Hourly)
		}

		// Poll 5 at t0 + 16h: back to actual_status="offline" -> [t0+14h, t0+16h] bills 2h storage ($0.20),
		// cumulative = $0.40; Poll 6 at t0 + 20h still offline -> [t0+16h, t0+20h] bills $0, stays $0.40!
		status.Store("offline")
		cur = t0.Add(16 * time.Hour)
		if _, err := f.look(context.Background()); err != nil {
			t.Fatalf("look t0+16h offline: %v", err)
		}
		cur = t0.Add(20 * time.Hour)
		v6, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+20h offline: %v", err)
		}
		if math.Abs(v6.Today-0.40) > 1e-4 || v6.Hourly > 1e-6 {
			t.Fatalf("exited->offline at t0+20h: want Today=$0.40 Hourly=$0.00, got Today=$%.4f Hourly=$%.4f", v6.Today, v6.Hourly)
		}
	})

	t.Run("gate4_r34_offline_disk_unknown_examiner_hourly_and_unpriced_merges", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 2, 0, 0, 0, time.UTC)

		// 1. P1 Finding #1: exited (DiskCostUnknown=true, 4h @ $0.50/h = $2.00) -> offline MUST NOT
		//    erase the 4h of accrued unknown-rate stopped storage!
		cur := t0
		var stVal atomic.Value
		stVal.Store("exited")
		unkSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
				s := stVal.Load().(string)
				// storage_cost omitted, dph_total=0 -> DiskCostUnknown=true while exited.
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993430,"label":"stet-rp-01","actual_status":%q,"intended_status":"running","cur_state":%q,"gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					s, s, t0.Unix(),
				)))
				return
			}
			http.NotFound(w, r)
		}))
		defer unkSrv.Close()
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 1)
		f.now = func() time.Time { return cur }
		vm := newVast(unkSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if _, err := f.look(context.Background()); err != nil {
			t.Fatalf("look t0 exited: %v", err)
		}
		cur = t0.Add(4 * time.Hour)
		vEx, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+4h exited: %v", err)
		}
		if math.Abs(vEx.Today-2.00) > 1e-4 {
			t.Fatalf("exited 4h unknown-disk spend want $2.00, got $%.4f", vEx.Today)
		}
		stVal.Store("offline")
		vOff, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+4h offline: %v", err)
		}
		if math.Abs(vOff.Today-2.00) > 1e-4 {
			t.Fatalf("exited->offline erased accrued unknown-disk spend: want $2.00, got $%.4f", vOff.Today)
		}
		if vOff.Hourly > 1e-6 || vOff.hourlyUnknown() {
			t.Fatalf("confirmed offline worker must report $0 hourly and not unknown hourly: Hourly=$%.4f unknown=%v", vOff.Hourly, vOff.hourlyUnknown())
		}
		// 4 more hours offline MUST stay $2.00!
		cur = t0.Add(8 * time.Hour)
		vOff2, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+8h offline: %v", err)
		}
		if math.Abs(vOff2.Today-2.00) > 1e-4 {
			t.Fatalf("continued offline after unknown-disk exited must stay $2.00, got $%.4f", vOff2.Today)
		}

		// 2. P2 Finding #2: reconcileExaminerOnce excludes confirmed offline worker storage & DiskCostUnknown
		//    so an RTX 5090 examiner at $0.95/h fits under --max-hourly 1.00!
		exProv := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "ex-off-1", Card: "RTX 5090", Price: 0.95}},
		}
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 1.00
		f.o.DailyBudget = 50.0
		st.work = Work{Rounds: []WorkRound{{ID: "s3-o00034", Entries: 1, ExamAt: 0}}}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, exProv, f.now, func(string, ...any) {}, false)
		f.examiner = ex
		if err := reconcileExaminerOnce(context.Background(), f); err != nil {
			t.Fatalf("reconcileExaminerOnce with offline worker: %v", err)
		}
		if len(exProv.rented) != 1 {
			t.Fatalf("reconcileExaminerOnce must rent $0.95/h examiner under $1.00/h cap when only worker is confirmed offline, rented=%d", len(exProv.rented))
		}

		// 3. P2 Finding #3: mergeState must NOT let a stale unpriced snapshot re-taint a newer resolved snapshot
		//    (in either argument order, for both directional resolution and TotalObserved resolution).
		resolvedDir := transferState{
			Observed: 0.15, HasObserved: true,
			Down: 0.0, DownObserved: true,
			Up: 0.15, UpObserved: true,
			Charges: []transferCharge{{At: t0.Add(5 * time.Minute), Amount: 0.15}},
		}
		staleUnpriced := transferState{
			Observed: 0.0, HasObserved: true,
			Down: 0.0, DownObserved: true,
			UpUnpriced: true,
		}
		r1 := resolvedDir.clone()
		r1.mergeState(staleUnpriced, true, "running", t0, t0.Add(10*time.Minute))
		if r1.incomplete() {
			t.Fatalf("stale UpUnpriced snapshot re-tainted resolved directional state: %+v", r1)
		}
		if got := r1.dollarsBetween(1.80, true, t0, startOfDay(t0), t0.Add(10*time.Minute), true); math.Abs(got-0.15) > 1e-6 {
			t.Fatalf("retired resolved state inflated to cold-start floor: want $0.15, got $%.4f", got)
		}
		resolvedTot := transferState{
			Observed: 0.15, HasObserved: true,
			Total: 0.15, TotalObserved: true,
			Charges: []transferCharge{{At: t0.Add(5 * time.Minute), Amount: 0.15}},
		}
		r2 := resolvedTot.clone()
		r2.mergeState(staleUnpriced, true, "running", t0, t0.Add(10*time.Minute))
		if r2.incomplete() {
			t.Fatalf("stale UpUnpriced snapshot re-tainted resolved TotalObserved state: %+v", r2)
		}

		// 4. P2 Finding #4: malformed negative transfer_cost alongside $0 download MUST mark reading
		//    incomplete (TotalUnpriced=true) so retirement retains the $0.60 FixedCost floor.
		var badTot vastInstance
		if err := json.Unmarshal([]byte(`{"id":99,"transfer_cost":-1.0,"inet_down_cost":0.10,"inet_down_billed":0.0}`), &badTot); err != nil {
			t.Fatal(err)
		}
		trBad := vastInstanceTransferReading(badTot)
		if !trBad.TotalUnpriced {
			t.Fatalf("malformed negative transfer_cost must set TotalUnpriced=true, got %+v", trBad)
		}
		var tsBad transferState
		tsBad.mergeReading(trBad, true, "running", t0, t0.Add(time.Minute))
		if got := tsBad.dollarsBetween(0.60, true, t0, startOfDay(t0), t0.Add(time.Minute), true); math.Abs(got-0.60) > 1e-6 {
			t.Fatalf("malformed negative transfer_cost dropped $0.60 FixedCost floor on retirement: got $%.4f", got)
		}

		// 5. P3 Finding #5: strictly regressed transfer_cost ($0.10 < already observed $0.20) MUST NOT
		//    clear UpUnpriced=true in mergeReading.
		var tsReg transferState
		tsReg.mergeReading(transferReading{Effective: 0.20, Observed: true, Down: 0.20, DownObserved: true, UpUnpriced: true}, true, "running", t0, t0.Add(time.Minute))
		tsReg.mergeReading(transferReading{Effective: 0.10, Observed: true, Total: 0.10, TotalObserved: true}, true, "running", t0, t0.Add(2*time.Minute))
		if !tsReg.incomplete() {
			t.Fatalf("regressed transfer_cost ($0.10 < $0.20) must not clear UpUnpriced: %+v", tsReg)
		}
		if got := tsReg.dollarsBetween(0.60, true, t0, startOfDay(t0), t0.Add(2*time.Minute), true); math.Abs(got-0.60) > 1e-6 {
			t.Fatalf("regressed transfer_cost dropped $0.60 FixedCost floor on retirement: got $%.4f", got)
		}

		// 6. Gate 4 Round 2 P2: clean T1 snapshot at the exact same Total/Down/Up value MUST NOT erase
		//    a newer T2 post-observation unpriced flag (both in mergeState symmetry and single-process
		//    noteSavedPrice -> persistState!).
		cleanT1 := transferState{Observed: 0.20, HasObserved: true, Total: 0.20, TotalObserved: true, Charges: []transferCharge{{At: t0, Amount: 0.20}}}
		postUnpricedT2 := transferState{Observed: 0.20, HasObserved: true, Total: 0.20, TotalObserved: true, UpUnpriced: true, Charges: []transferCharge{{At: t0, Amount: 0.20}}}
		mAB := cleanT1.clone()
		mAB.mergeState(postUnpricedT2, true, "running", t0, t0.Add(5*time.Minute))
		mBA := postUnpricedT2.clone()
		mBA.mergeState(cleanT1, true, "running", t0, t0.Add(5*time.Minute))
		if !mAB.UpUnpriced || !mBA.UpUnpriced {
			t.Fatalf("clean T1 Total=$0.20 erased newer T2 post-Total UpUnpriced: mAB=%+v mBA=%+v", mAB, mBA)
		}
		// Single-process live poll sequence through noteSavedPrice -> persistState:
		exHome := t.TempDir()
		ex2 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, exHome, exProv, func() time.Time { return t0.Add(5 * time.Minute) }, func(string, ...any) {}, false)
		savedEx := examinerState{InstanceID: "ex-unp-1", Price: 0.60, TransferDollars: 1.80, TransferEstimated: true, Created: t0}
		ex2.state = savedEx
		// Poll 1: transfer_cost=0.20 -> clean TotalObserved=$0.20 on both savedEx and ex2.state + disk.
		ex2.noteSavedPrice(&savedEx, ExaminerInstance{ID: "ex-unp-1", State: "running", Price: 0.60, ObservedTransferCost: 0.20, TransferObserved: true, ObservedTransferTotal: 0.20, TransferTotalObserved: true})
		if err := ex2.persistState(&savedEx); err != nil {
			t.Fatalf("persistState poll1: %v", err)
		}
		// Poll 2: transfer_cost omitted, inet_up_billed=5.0 unpriced -> MUST persist TransferUpUnpriced=true!
		ex2.noteSavedPrice(&savedEx, ExaminerInstance{ID: "ex-unp-1", State: "running", Price: 0.60, TransferUpUnpriced: true})
		if err := ex2.persistState(&savedEx); err != nil {
			t.Fatalf("persistState poll2: %v", err)
		}
		diskAfter := readExaminerState(exHome)
		if diskAfter == nil {
			t.Fatal("readExaminerState returned nil")
		}
		if !savedEx.TransferUpUnpriced || !ex2.state.TransferUpUnpriced || !diskAfter.TransferUpUnpriced {
			t.Fatalf("post-Total UpUnpriced was wiped: saved=%v mem=%v disk=%v", savedEx.TransferUpUnpriced, ex2.state.TransferUpUnpriced, diskAfter.TransferUpUnpriced)
		}
		if got := diskAfter.transferState().dollarsBetween(1.80, true, t0, startOfDay(t0), t0.Add(5*time.Minute), true); math.Abs(got-1.80) > 1e-6 {
			t.Fatalf("post-Total UpUnpriced examiner retirement dropped $1.80 floor: got $%.4f", got)
		}
	})
}

func TestReview35VastStatusChargesPricingAndOfflineExaminer(t *testing.T) {
	t.Run("p1_1_vast_actual_status_unknown_worker_lookup_and_examiner", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 3, 0, 0, 0, time.UTC)
		cur := t0
		var status atomic.Value
		status.Store("running")
		var omitFromList atomic.Bool
		var deleted atomic.Bool
		var deleteCalls atomic.Int32
		var rentCalls atomic.Int32

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() || omitFromList.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				st := status.Load().(string)
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993501,"label":"stet-rp-01","actual_status":%q,"intended_status":"running","cur_state":%q,"gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					st, st, t0.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/instances/993501/":
				if deleted.Load() {
					http.NotFound(w, r)
					return
				}
				st := status.Load().(string)
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":{"id":993501,"label":"stet-rp-01","actual_status":%q,"intended_status":"running","cur_state":%q,"gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"inet_down_cost":0,"start_date":%d}}`,
					st, st, t0.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993501/":
				deleteCalls.Add(1)
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":5001,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":16,"cpu_ram":65536,"disk_space":200,"cuda_max_good":13.0,"dph_total":0.30,"storage_cost":0.10,"inet_down_cost":0,"inet_up_cost":0,"verified":true,"rentable":true,"rented":false}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993502}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 1
		f.o.MaxHourly = 2.0
		f.o.DailyBudget = 50.0
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		// Minute 0: running worker adopted into fleet.json.
		if _, err := f.look(context.Background()); err != nil {
			t.Fatalf("look t0: %v", err)
		}
		// Minute 10 -> 70: Vast flips actual_status to "unknown" (never reaches running).
		status.Store("unknown")
		cur = t0.Add(10 * time.Minute)
		v10, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+10m: %v", err)
		}
		if v10.Ledger.Pods["vast:993501"] == nil {
			t.Fatalf("unknown worker was silently retired from fleet.json!")
		}
		cur = t0.Add(70 * time.Minute)
		v70, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+70m: %v", err)
		}
		want70 := (70.0 / 60.0) * 0.50
		if math.Abs(v70.Today-want70) > 1e-3 || v70.liveWorkerCount() != 1 || math.Abs(v70.Hourly-0.50) > 1e-4 {
			t.Fatalf("unknown worker at 70m: want Today=$%.4f live=1 Hourly=$0.50, got Today=$%.4f live=%d Hourly=$%.4f",
				want70, v70.Today, v70.liveWorkerCount(), v70.Hourly)
		}
		// `up 1` under --max 1 MUST be blocked by the still-owned unknown worker!
		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp: %v", err)
		}
		if rentCalls.Load() != 0 {
			t.Fatalf("cmdUp rented a second contract while unknown contract filled --max 1 (rentCalls=%d)", rentCalls.Load())
		}
		// Lookup path (omitted from listing, returned as "unknown" by by-ID Lookup) MUST also keep
		// ownership, accrue spend, and queue immediate teardown in Policy.decide.
		omitFromList.Store(true)
		cur = t0.Add(75 * time.Minute)
		v75, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look t0+75m via Lookup: %v", err)
		}
		if v75.Ledger.Pods["vast:993501"] == nil || v75.liveWorkerCount() != 1 {
			t.Fatalf("unknown worker returned by Lookup lost ownership: pods=%d live=%d", len(v75.Ledger.Pods), v75.liveWorkerCount())
		}
		d := f.o.Policy.decide(v75.Work, v75.Workers, v75.Today, cur)
		if len(d.End) != 1 || d.End[0].Worker == nil || d.End[0].Worker.Rental.ID != "993501" {
			t.Fatalf("Policy.decide must immediately queue unknown worker for destruction, got End=%+v", d.End)
		}
		// Destroy queued unknown worker via f.end (also exercises Lookup returning unknown!).
		f.end(context.Background(), v75, d.End)
		if deleteCalls.Load() != 1 {
			t.Fatalf("expected DELETE call for unknown worker, got %d", deleteCalls.Load())
		}

		// Examiner with actual_status="unknown":
		// 1) When EndExaminer fails, retains ownership + full cost in Unresolved and blocks replacement.
		// 2) When EndExaminer succeeds, destroys unknown instance and immediately rents replacement!
		exHome := t.TempDir()
		owner := loadOrCreateExaminerOwner(exHome)
		lbl := examinerLabelPrefix + "-" + owner + "-s3-o00035-deadbeef"
		if err := writeExaminerState(exHome, &examinerState{
			InstanceID: "ex-unk-1", ReservedLabel: lbl, RoundID: "s3-o00035",
			APIKey: "k", CertPEM: "c", Price: 0.80, Created: t0, ObservedLiveAt: t0,
		}); err != nil {
			t.Fatal(err)
		}
		prov := &fakeExaminerProv{
			offers: []ExaminerOffer{{ID: "off-new", Card: "RTX 5090", Price: 0.80}},
			insts: map[string]ExaminerInstance{
				"ex-unk-1": {ID: "ex-unk-1", Label: lbl, State: "unknown", Status: "unknown", Price: 0.80, Created: t0},
			},
			endErr: map[string]error{"ex-unk-1": errors.New("Vast 503")},
		}
		exNow := t0.Add(10 * time.Minute)
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, exHome, prov, func() time.Time { return exNow }, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(exHome, "spent.jsonl"), rec) }
		openWork := &Work{Rounds: []WorkRound{{ID: "s3-o00035", Entries: 1, ExamAt: 0}}}
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err == nil {
			t.Fatalf("expected Reconcile error when EndExaminer fails on unknown examiner")
		}
		if len(prov.rented) != 0 {
			t.Fatalf("must NOT rent replacement while unknown examiner failed deletion, rented=%d", len(prov.rented))
		}
		if live, hourly, _, err := ex.ActiveSnapshot(exNow); err != nil || live != 1 || math.Abs(hourly-0.80) > 1e-4 {
			t.Fatalf("failed-delete unknown examiner must retain slot and full rate: live=%d hourly=%.2f err=%v", live, hourly, err)
		}
		// Now EndExaminer succeeds -> destroys ex-unk-1 and immediately rents replacement!
		delete(prov.endErr, "ex-unk-1")
		if err := ex.Reconcile(context.Background(), openWork, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("Reconcile after unknown examiner delete unlocked: %v", err)
		}
		if len(prov.ended) != 1 || prov.ended[0] != "ex-unk-1" {
			t.Fatalf("expected ex-unk-1 destroyed, ended=%v", prov.ended)
		}
		if len(prov.rented) != 1 {
			t.Fatalf("expected immediate replacement rental after destroying unknown examiner, rented=%d", len(prov.rented))
		}
	})

	t.Run("p1_2_vast_dated_charges_reconciliation_no_double_count_and_owner_scoped", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 4, 0, 0, 0, time.UTC)
		cur := t0
		var chargesMode atomic.Int32 // 0=empty/pending, 1=owned $2.00 + foreign $50.00
		var listingBilled atomic.Bool
		var deleted atomic.Bool
		var rentCalls atomic.Int32

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				extra := ""
				if listingBilled.Load() {
					// 20 GB @ $0.10/GB = $2.00 overlapping with /api/v0/charges!
					extra = `,"inet_down_billed":20.0`
				}
				// $0.10/GB ingress -> 6 GB pre-launch FixedCost estimate = $0.60, $0.05/h compute.
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993510,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"inet_down_cost":0.10%s,"start_date":%d}],"next_token":null}`,
					extra, t0.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if chargesMode.Load() == 0 {
					_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"next_token":null,"results":[]}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"count":2,"total":2,"next_token":null,"results":[`+
						`{"start":%d,"end":%d,"type":"instance","source":"instance-993510","amount":2.05,"items":[{"start":%d,"end":%d,"type":"gpu","amount":0.05},{"start":%d,"end":%d,"type":"bwd","amount":2.00}]},`+
						`{"start":%d,"end":%d,"type":"instance","source":"instance-7777777","amount":50.00,"items":[{"start":%d,"end":%d,"type":"bwd","amount":50.00}]}`+
						`]}`,
					t0.Unix(), t0.Add(time.Hour).Unix(),
					t0.Unix(), t0.Add(time.Hour).Unix(),
					t0.Unix(), t0.Add(time.Hour).Unix(),
					t0.Unix(), t0.Add(time.Hour).Unix(),
					t0.Unix(), t0.Add(time.Hour).Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993510/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":5002,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":16,"cpu_ram":65536,"disk_space":200,"cuda_max_good":13.0,"dph_total":0.10,"storage_cost":0,"inet_down_cost":0,"inet_up_cost":0,"verified":true,"rentable":true,"rented":false}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993511}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		// 1. Empty /api/v0/charges (pending): preserves $0.60 pre-launch FixedCost estimate!
		cur = t0.Add(30 * time.Minute)
		vPend, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look pending charges: %v", err)
		}
		if math.Abs(vPend.Today-0.625) > 1e-4 {
			t.Fatalf("pending charges must retain $0.60 estimate + $0.025 compute = $0.625, got $%.4f", vPend.Today)
		}

		// 2. /api/v0/charges posts $2.00 bwd for owned 993510 (and $50.00 for unrelated 7777777):
		//    Today becomes exact $2.05 at 1h (ignoring $50.00 foreign charge), blocking `up 1` under $1.00 daily budget!
		chargesMode.Store(1)
		cur = t0.Add(time.Hour)
		vChg, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look with /api/v0/charges: %v", err)
		}
		if math.Abs(vChg.Today-2.05) > 1e-4 {
			t.Fatalf("reconciled /api/v0/charges want $2.05 (ignoring foreign $50), got $%.4f", vChg.Today)
		}
		if err := cmdUp(context.Background(), f, 1); err == nil || !strings.Contains(err.Error(), "daily budget") {
			t.Fatalf("cmdUp under daily budget must refuse with daily budget error, got: %v", err)
		}
		if rentCalls.Load() != 0 {
			t.Fatalf("cmdUp MUST NOT rent when /api/v0/charges pushed Today ($2.05) past --daily-budget $1.00")
		}

		// 3. Repeated poll + overlapping instance listing `inet_down_billed=20` ($2.00) -> ZERO double-counting!
		listingBilled.Store(true)
		vRep, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("look repeated/overlap: %v", err)
		}
		if math.Abs(vRep.Today-2.05) > 1e-4 {
			t.Fatalf("repeated /api/v0/charges + overlapping listing counter double-counted: want $2.05, got $%.4f", vRep.Today)
		}

		// 4. Delayed post-retirement /api/v0/charges on an already-retired owned contract in spent.jsonl!
		f2, _ := testFleet(t, newFakeRunPod(t), newFakeStet(t), 1)
		f2.now = func() time.Time { return cur }
		f2.markets = []Market{vm}
		if _, err := appendSpendRecord(f2.spentLog(), podRecord{
			ID: "993510", Market: "vast", Handle: "stet-rp-01", GPU: "RTX 4090",
			Cost: 0.05, FixedCost: 0.60, FixedCostEstimated: true,
			Start: t0, Alive: t0.Add(time.Hour), End: t0.Add(time.Hour),
		}, true); err != nil {
			t.Fatal(err)
		}
		deleted.Store(true)
		vPost, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("look post-retirement delayed charges: %v", err)
		}
		if math.Abs(vPost.Today-2.05) > 1e-4 {
			t.Fatalf("delayed /api/v0/charges on retired owned contract want $2.05, got $%.4f", vPost.Today)
		}

		// 5. Examiner reconciles /api/v0/charges onto owned examiner ID while ignoring foreign contract!
		exHome := t.TempDir()
		owner := loadOrCreateExaminerOwner(exHome)
		exLbl := examinerLabelPrefix + "-" + owner + "-s3-o00035-11223344"
		exSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993520,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"inet_down_cost":0.05,"start_date":%d}],"next_token":null}`,
					exLbl, t0.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[`+
						`{"start":%d,"end":%d,"type":"instance","source":"instance-993520","items":[{"start":%d,"end":%d,"type":"bwd","amount":3.00}]},`+
						`{"start":%d,"end":%d,"type":"instance","source":"instance-8888888","items":[{"start":%d,"end":%d,"type":"bwd","amount":99.00}]}`+
						`]}`,
					t0.Unix(), cur.Unix(), t0.Unix(), cur.Unix(),
					t0.Unix(), cur.Unix(), t0.Unix(), cur.Unix(),
				)))
			default:
				http.NotFound(w, r)
			}
		}))
		defer exSrv.Close()
		if err := writeExaminerState(exHome, &examinerState{
			InstanceID: "993520", ReservedLabel: exLbl, RoundID: "s3-o00035",
			APIKey: "k", CertPEM: "c", Price: 0.60, TransferDollars: 0.90, TransferEstimated: true,
			Created: t0, ObservedLiveAt: t0,
		}); err != nil {
			t.Fatal(err)
		}
		exVM := newVast(exSrv.URL, "vast-key")
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 2 * time.Hour, MaxPrice: 1.50}, exHome, exVM, func() time.Time { return cur }, nil, false)
		if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00035", Entries: 1, ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("examiner Reconcile /api/v0/charges: %v", err)
		}
		_, _, exAcc, err := ex.ActiveSnapshot(cur)
		if err != nil {
			t.Fatalf("examiner ActiveSnapshot: %v", err)
		}
		// 1h @ $0.60 + $3.00 dated bwd = $3.60 (ignoring foreign $99.00).
		if math.Abs(exAcc-3.60) > 1e-4 {
			t.Fatalf("examiner dated /api/v0/charges accrual want $3.60, got $%.4f", exAcc)
		}
	})

	t.Run("p2_3_stopped_vast_instance_diskHour_and_storage_total_cost_admission", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 5, 0, 0, 0, time.UTC)
		for _, tc := range []struct {
			name       string
			instJSON   string
			offerPrice float64
			wantRented int
			wantHourly float64
		}{
			{
				name:       "dph_total_equals_dph_base_with_diskHour_blocks_040_under_045",
				instJSON:   fmt.Sprintf(`{"id":993530,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 4090","dph_base":0.50,"dph_total":0.50,"storage_total_cost":0.10,"instance":{"gpuCostPerHour":0,"diskHour":0.10,"totalHour":0.10},"start_date":%d}`, t0.Unix()),
				offerPrice: 0.40,
				wantRented: 0,
				wantHourly: 0.10,
			},
			{
				name:       "dph_total_omitted_with_diskHour_blocks_040_under_045",
				instJSON:   fmt.Sprintf(`{"id":993531,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 4090","storage_total_cost":0.10,"instance":{"gpuCostPerHour":0,"diskHour":0.10,"totalHour":0.10},"start_date":%d}`, t0.Unix()),
				offerPrice: 0.40,
				wantRented: 0,
				wantHourly: 0.10,
			},
			{
				name:       "dph_total_omitted_with_diskHour_admits_030_under_045",
				instJSON:   fmt.Sprintf(`{"id":993532,"label":"stet-rp-01","actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 4090","storage_total_cost":0.10,"instance":{"gpuCostPerHour":0,"diskHour":0.10,"totalHour":0.10},"start_date":%d}`, t0.Unix()),
				offerPrice: 0.30,
				wantRented: 1,
				wantHourly: 0.10,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var rentCalls atomic.Int32
				vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						_, _ = w.Write([]byte(`{"instances":[` + tc.instJSON + `],"next_token":null}`))
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"offers":[{"id":5003,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":16,"cpu_ram":65536,"disk_space":200,"cuda_max_good":13.0,"dph_total":%.4f,"storage_cost":0,"inet_down_cost":0,"inet_up_cost":0,"verified":true,"rentable":true,"rented":false}]}`,
							tc.offerPrice,
						)))
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						rentCalls.Add(1)
						_, _ = w.Write([]byte(`{"success":true,"new_contract":993539}`))
					default:
						http.NotFound(w, r)
					}
				}))
				defer vastSrv.Close()

				rp, st := newFakeRunPod(t), newFakeStet(t)
				f, _ := testFleet(t, rp, st, 2)
				f.now = func() time.Time { return t0.Add(time.Hour) }
				f.o.MaxWorkers = 4
				f.o.MaxHourly = 0.45
				f.o.DailyBudget = 50.0
				vm := newVast(vastSrv.URL, "vast-key")
				vm.a.sleep = func(context.Context, time.Duration) error { return nil }
				f.markets = []Market{vm}
				if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
					t.Fatal(err)
				}

				v, err := f.look(context.Background())
				if err != nil {
					t.Fatalf("look: %v", err)
				}
				if math.Abs(v.Hourly-tc.wantHourly) > 1e-4 || v.hourlyUnknown() {
					t.Fatalf("stopped worker with diskHour/storage_total_cost: want Hourly=$%.2f unknown=false, got Hourly=$%.4f unknown=%v",
						tc.wantHourly, v.Hourly, v.hourlyUnknown())
				}
				if err := cmdUp(context.Background(), f, 1); err != nil {
					t.Fatalf("cmdUp: %v", err)
				}
				if int(rentCalls.Load()) != tc.wantRented {
					t.Fatalf("offer $%.2f under $0.45 cap with $0.10 stopped disk: want rented=%d, got %d",
						tc.offerPrice, tc.wantRented, rentCalls.Load())
				}
			})
		}
	})

	t.Run("p2_4_failed_deletion_confirmed_offline_examiner_bills_only_running_time", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 6, 0, 0, 0, time.UTC)
		cur := t0
		exHome := t.TempDir()
		owner := loadOrCreateExaminerOwner(exHome)
		lbl := examinerLabelPrefix + "-" + owner + "-s3-o00036-abcd1234"
		var status atomic.Value
		status.Store("offline")
		var failDelete atomic.Bool
		failDelete.Store(true)
		var deleted atomic.Bool

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				st := status.Load().(string)
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993540,"label":%q,"actual_status":%q,"intended_status":"running","cur_state":%q,"gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.62,"disk_space":80,"storage_cost":0.18,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					lbl, st, st, t0.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993540/":
				if failDelete.Load() {
					w.WriteHeader(503)
					return
				}
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		if err := writeExaminerState(exHome, &examinerState{
			InstanceID: "993540", ReservedLabel: lbl, RoundID: "s3-o00036",
			APIKey: "k", CertPEM: "c", Price: 0.62, Created: t0, ObservedLiveAt: t0,
		}); err != nil {
			t.Fatal(err)
		}
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, exHome, vm, func() time.Time { return cur }, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(exHome, "spent.jsonl"), rec) }

		// Minutes 5, 15, 25: confirmed actual_status="offline", DELETE keeps failing with 503.
		for _, mins := range []time.Duration{5 * time.Minute, 15 * time.Minute, 25 * time.Minute} {
			cur = t0.Add(mins)
			if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err == nil {
				t.Fatalf("at %v expected DELETE 503 error", mins)
			}
		}
		wantRunningOnly := (5.0 / 60.0) * 0.62 // $0.051667
		live25, hourly25, acc25, err := ex.ActiveSnapshot(t0.Add(25 * time.Minute))
		if err != nil || live25 != 1 || hourly25 > 1e-6 || math.Abs(acc25-wantRunningOnly) > 1e-5 {
			t.Fatalf("at 25m confirmed offline: want live=1 hourly=0 accrued=$%.6f, got live=%d hourly=$%.4f accrued=$%.6f err=%v",
				wantRunningOnly, live25, hourly25, acc25, err)
		}
		// Unreachable/stale snapshot 5m past last confirmed offline observation (at 30m without a poll):
		// confirmed [5m, 25m] stays $0 while unobserved [25m, 30m] conservatively accrues at $0.62/h!
		live30, hourly30, acc30, err := ex.ActiveSnapshot(t0.Add(30 * time.Minute))
		wantUnobs30 := wantRunningOnly + (5.0/60.0)*0.62
		if err != nil || live30 != 1 || math.Abs(hourly30-0.62) > 1e-4 || math.Abs(acc30-wantUnobs30) > 1e-5 {
			t.Fatalf("at 30m unconfirmed past StoppedSeen: want live=1 hourly=$0.62 accrued=$%.6f, got live=%d hourly=$%.4f accrued=$%.6f err=%v",
				wantUnobs30, live30, hourly30, acc30, err)
		}
		// Minute 35: still confirmed offline and DELETE succeeds -> archives exact $0.051667 (NOT $0.361667)!
		cur = t0.Add(35 * time.Minute)
		failDelete.Store(false)
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("at 35m Reconcile after DELETE recovery: %v", err)
		}
		sum, err := readSpentFile(filepath.Join(exHome, "spent.jsonl"))
		if err != nil {
			t.Fatalf("readSpentFile: %v", err)
		}
		if len(sum.records) != 1 {
			t.Fatalf("expected 1 archived examiner spend row, got %d", len(sum.records))
		}
		gotArchived := sum.records[0].dollarsBetween(startOfDay(cur), cur)
		if math.Abs(gotArchived-wantRunningOnly) > 1e-5 {
			t.Fatalf("archived confirmed-offline examiner spend: want $%.6f (5m running + 30m offline), got $%.6f",
				wantRunningOnly, gotArchived)
		}
	})

	t.Run("gate4_r35_real_clock_offline_multiday_charges_and_resolve", func(t *testing.T) {
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)

		// 1. P1 #1: Real-clock jitter (+500ms after confirmed offline poll, and +500ms EndExaminer latency)
		//    MUST keep hourly=$0 and archive only running time; a listing outage MUST immediately revert
		//    to conservative full GPU hourly rate even 10s after StoppedSeen!
		exHome := t.TempDir()
		owner := loadOrCreateExaminerOwner(exHome)
		lbl := examinerLabelPrefix + "-" + owner + "-s3-o00037-feedface"
		var listFail atomic.Bool
		var delFail atomic.Bool
		delFail.Store(true)
		var deleted atomic.Bool
		clkNow := day2
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if listFail.Load() {
					w.WriteHeader(500)
					return
				}
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993560,"label":%q,"actual_status":"offline","intended_status":"running","cur_state":"offline","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.62,"disk_space":80,"storage_cost":0.18,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					lbl, day2.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993560/":
				// Simulate 500ms HTTP delete latency on the advancing clock!
				clkNow = clkNow.Add(500 * time.Millisecond)
				if delFail.Load() {
					w.WriteHeader(503)
					return
				}
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srv.Close()
		if err := writeExaminerState(exHome, &examinerState{
			InstanceID: "993560", ReservedLabel: lbl, RoundID: "s3-o00037",
			APIKey: "k", CertPEM: "c", Price: 0.62, Created: day2, ObservedLiveAt: day2,
		}); err != nil {
			t.Fatal(err)
		}
		vm := newVast(srv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, exHome, vm, func() time.Time { return clkNow }, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(exHome, "spent.jsonl"), rec) }

		// T0+5m: poll confirms offline, DELETE fails 500ms later; ActiveSnapshot at T0+5m+1s MUST stay hourly=$0!
		clkNow = day2.Add(5 * time.Minute)
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err == nil {
			t.Fatalf("expected DELETE 503 at 5m")
		}
		want5m := (5.0 / 60.0) * 0.62
		live, hr, acc, err := ex.ActiveSnapshot(day2.Add(5*time.Minute + time.Second))
		if err != nil || live != 1 || hr > 1e-6 || math.Abs(acc-want5m) > 1e-5 {
			t.Fatalf("real-clock +1s after offline poll must keep hourly=0 and accrued=$%.6f, got live=%d hr=$%.4f acc=$%.6f err=%v", want5m, live, hr, acc, err)
		}
		// T0+6m (only 1m after StoppedSeen, well inside grace): ListExaminers outage (500) MUST flip Unconfirmed=true
		// and immediately revert hourly to $0.62/h!
		clkNow = day2.Add(6 * time.Minute)
		listFail.Store(true)
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err == nil {
			t.Fatalf("expected ListExaminers 500 error")
		}
		liveOut, hrOut, _, err := ex.ActiveSnapshot(day2.Add(6*time.Minute + time.Second))
		if err != nil || liveOut != 1 || math.Abs(hrOut-0.62) > 1e-4 {
			t.Fatalf("listing outage on offline examiner must immediately reserve full $0.62/h: got live=%d hr=$%.4f err=%v", liveOut, hrOut, err)
		}
		// T0+15m: listing recovers confirming offline, DELETE succeeds after 500ms latency -> archives exact 5m running!
		listFail.Store(false)
		delFail.Store(false)
		clkNow = day2.Add(15 * time.Minute)
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("Reconcile at 15m recovery: %v", err)
		}
		sum, err := readSpentFile(filepath.Join(exHome, "spent.jsonl"))
		if err != nil || len(sum.records) != 1 {
			t.Fatalf("readSpentFile: err=%v len=%d", err, len(sum.records))
		}
		if got := sum.records[0].dollarsBetween(startOfDay(day2), clkNow); math.Abs(got-want5m) > 1e-5 {
			t.Fatalf("real-clock +500ms DELETE latency leaked running spend: want $%.6f, got $%.6f", want5m, got)
		}

		// 2. P1 #2A: Day 1 from /api/v1/instances/ ($2.00), Day 2 from /api/v0/charges ($1.00) -> Day 2=$1.00, Total=$3.00!
		var tsA transferState
		tsA.mergeReading(transferReading{Effective: 2.00, Observed: true, Down: 2.00, DownObserved: true}, true, "running", day1, day1.Add(30*time.Minute))
		tsA.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-28": {Down: 1.00}}, day1, day2)
		if gotD2 := tsA.dollarsBetween(0.60, true, day1, startOfDay(day2), day2, false); math.Abs(gotD2-1.00) > 1e-6 {
			t.Fatalf("P1 #2A Day 2 dated charge dropped: want $1.00, got $%.4f", gotD2)
		}
		if gotAll := tsA.dollarsBetween(0.60, true, day1, startOfDay(day1), day2, true); math.Abs(gotAll-3.00) > 1e-6 {
			t.Fatalf("P1 #2A lifetime total want $3.00, got $%.4f", gotAll)
		}
		// Catch-up listing counter ($3.00) and catch-up Day 1+2 /api/v0/charges add $0!
		tsA.mergeReading(transferReading{Effective: 3.00, Observed: true, Down: 3.00, DownObserved: true}, true, "running", day1, day2.Add(5*time.Minute))
		tsA.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-27": {Down: 2.00}, "2026-11-28": {Down: 1.00}}, day1, day2.Add(5*time.Minute))
		if gotD2 := tsA.dollarsBetween(0.60, true, day1, startOfDay(day2), day2.Add(5*time.Minute), false); math.Abs(gotD2-1.00) > 1e-6 {
			t.Fatalf("P1 #2A catch-up double-counted Day 2: want $1.00, got $%.4f", gotD2)
		}
		if gotAll := tsA.dollarsBetween(0.60, true, day1, startOfDay(day1), day2.Add(5*time.Minute), true); math.Abs(gotAll-3.00) > 1e-6 {
			t.Fatalf("P1 #2A catch-up double-counted lifetime: want $3.00, got $%.4f", gotAll)
		}

		// 3. P1 #2B: Contract started Day 1; on Day 2 listing reports Down=$1.00, then /api/v0/charges reports
		//    Up=$0.50, then Down=$1.00 + Up=$0.50 -> Day 2 MUST be exact $1.50 throughout!
		var tsB transferState
		tsB.mergeReading(transferReading{Effective: 1.00, Observed: true, Down: 1.00, DownObserved: true}, true, "running", day1, day2)
		tsB.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-28": {Up: 0.50}}, day1, day2.Add(time.Minute))
		if gotD2 := tsB.dollarsBetween(0.60, true, day1, startOfDay(day2), day2.Add(time.Minute), false); math.Abs(gotD2-1.50) > 1e-6 {
			t.Fatalf("P1 #2B Day 2 mixed-direction Up dropped: want $1.50, got $%.4f", gotD2)
		}
		tsB.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-28": {Down: 1.00, Up: 0.50}}, day1, day2.Add(2*time.Minute))
		if gotD2 := tsB.dollarsBetween(0.60, true, day1, startOfDay(day2), day2.Add(2*time.Minute), false); math.Abs(gotD2-1.50) > 1e-6 {
			t.Fatalf("P1 #2B Day 2 full refresh double-counted or dropped: want $1.50, got $%.4f", gotD2)
		}

		// 4. P2 #4: mergeState with disjoint Dated maps preserves BOTH Day 1 ($1.00) and Day 2 ($2.00) = $3.00!
		var s1, s2 transferState
		s1.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-27": {Down: 1.00}}, day1, day1.Add(10*time.Minute))
		s2.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}}, day1, day2)
		m := s1.clone()
		m.mergeState(s2, true, "running", day1, day2)
		if gotAll := m.dollarsBetween(0.60, true, day1, startOfDay(day1), day2, true); math.Abs(gotAll-3.00) > 1e-6 {
			t.Fatalf("P2 #4 mergeState disjoint Dated want total $3.00, got $%.4f", gotAll)
		}
		if gotD2 := m.dollarsBetween(0.60, true, day1, startOfDay(day2), day2, true); math.Abs(gotD2-2.00) > 1e-6 {
			t.Fatalf("P2 #4 mergeState disjoint Dated want Day 2 $2.00, got $%.4f", gotD2)
		}

		// 5. P2 #3: Missing Unresolved examiner orphan confirmed terminated on the same tick /api/v0/charges
		//    posts $3.00 MUST archive the $3.00 bandwidth charge into spent.jsonl!
		exHome3 := t.TempDir()
		_ = loadOrCreateExaminerOwner(exHome3)
		if err := writeExaminerState(exHome3, &examinerState{
			Unresolved: []ExaminerInstance{{
				ID: "993570", Label: "stet-examiner-test", State: "running", Price: 0.60,
				TransferDollars: 0.90, TransferEstimated: true, Created: day2, ObservedLiveAt: day2,
			}},
		}); err != nil {
			t.Fatal(err)
		}
		srv3 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993570","items":[{"type":"bwd","amount":3.00}]}]}`,
					day2.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993570/":
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srv3.Close()
		vm3 := newVast(srv3.URL, "vast-key")
		ex3 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 2 * time.Hour, MaxPrice: 1.50}, exHome3, vm3, func() time.Time { return day2.Add(time.Hour) }, nil, false)
		ex3.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(exHome3, "spent.jsonl"), rec) }
		if err := ex3.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("P2 #3 Reconcile missing orphan with /api/v0/charges: %v", err)
		}
		sum3, err := readSpentFile(filepath.Join(exHome3, "spent.jsonl"))
		if err != nil || len(sum3.records) != 1 {
			t.Fatalf("P2 #3 readSpentFile: err=%v len=%d", err, len(sum3.records))
		}
		// 1h @ $0.60 + $3.00 bwd (decoded via row.day fallback!) = $3.60.
		if got := sum3.records[0].dollarsBetween(startOfDay(day2), day2.Add(time.Hour)); math.Abs(got-3.60) > 1e-4 {
			t.Fatalf("P2 #3 missing orphan archived spend want $3.60 (with /api/v0/charges $3.00), got $%.4f", got)
		}

		// 6. P2 #5: resolvePendingExaminer --end on a confirmed-offline unresolved examiner polls ListExaminers
		//    and archives only its 5m running spend ($0.051667), NOT 35m ($0.361667)!
		resHome := t.TempDir()
		if err := writeExaminerState(resHome, &examinerState{
			Unresolved: []ExaminerInstance{{
				ID: "993580", Label: "stet-examiner-res", State: "stopped", Status: "offline",
				Stopped: true, Offline: true, Price: 0.62, Created: day2,
				StoppedAt: day2.Add(5 * time.Minute), StoppedSeen: day2.Add(10 * time.Minute),
				Segments: []billingSegment{{Start: day2, End: day2.Add(5 * time.Minute), Rate: 0.62}},
			}},
		}); err != nil {
			t.Fatal(err)
		}
		resProv := &fakeExaminerProv{
			insts: map[string]ExaminerInstance{
				"993580": {ID: "993580", Label: "stet-examiner-res", State: "stopped", Status: "offline", Offline: true, Price: 0.62, Created: day2},
			},
		}
		var resRecs []podRecord
		if err := resolvePendingExaminer(context.Background(), resHome, resProv, func() time.Time { return day2.Add(35 * time.Minute) }, nil, false, true, "", func(rec podRecord) error {
			resRecs = append(resRecs, rec)
			return nil
		}); err != nil {
			t.Fatalf("P2 #5 resolvePendingExaminer --end: %v", err)
		}
		if len(resRecs) != 1 {
			t.Fatalf("P2 #5 expected 1 spend record, got %d", len(resRecs))
		}
		if got := resRecs[0].dollarsBetween(startOfDay(day2), day2.Add(35*time.Minute)); math.Abs(got-want5m) > 1e-5 {
			t.Fatalf("P2 #5 resolvePendingExaminer --end offline spend want $%.6f, got $%.6f", want5m, got)
		}

		// 7. P3 #7: vastState classifies actual_status="destroyed" with intended_status="stopped" as "gone"!
		destroyed := "destroyed"
		if st, _ := vastState(vastInstance{ActualStatus: &destroyed, IntendedStatus: "stopped", CurState: "stopped"}); st != "gone" {
			t.Fatalf("P3 #7 vastState(destroyed + intended_status=stopped): want gone, got %q", st)
		}

		// 8. Gate 4 Round 2 P2: Repeated Down increments after an untyped transfer_cost=$3.00 reading
		//    MUST NOT inflate s.Up or phantom legacyDelta ($3.00 -> {2.50,1.00}=$3.50 -> {3.00,1.00}=$4.00 -> {3.50,1.00}=$4.50).
		var tsU transferState
		tsU.mergeReading(transferReading{Effective: 3.00, Observed: true, Total: 3.00, TotalObserved: true}, true, "running", day2, day2.Add(5*time.Minute))
		tsU.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-28": {Down: 2.50, Up: 1.00}}, day2, day2.Add(10*time.Minute))
		if got := tsU.dollarsBetween(0.60, true, day2, startOfDay(day2), day2.Add(10*time.Minute), false); math.Abs(got-3.50) > 1e-6 || math.Abs(tsU.Up-1.00) > 1e-6 {
			t.Fatalf("Gate 4 R2 poll1: want $3.50 and Up=$1.00, got $%.4f Up=$%.4f", got, tsU.Up)
		}
		tsU.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-28": {Down: 3.00, Up: 1.00}}, day2, day2.Add(15*time.Minute))
		if got := tsU.dollarsBetween(0.60, true, day2, startOfDay(day2), day2.Add(15*time.Minute), false); math.Abs(got-4.00) > 1e-6 || math.Abs(tsU.Up-1.00) > 1e-6 || math.Abs(tsU.Down-3.00) > 1e-6 {
			t.Fatalf("Gate 4 R2 poll2 inflated Up/spend: want $4.00 Down=$3.00 Up=$1.00, got $%.4f Down=$%.4f Up=$%.4f", got, tsU.Down, tsU.Up)
		}
		tsU.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-28": {Down: 3.50, Up: 1.00}}, day2, day2.Add(20*time.Minute))
		if got := tsU.dollarsBetween(0.60, true, day2, startOfDay(day2), day2.Add(20*time.Minute), false); math.Abs(got-4.50) > 1e-6 || math.Abs(tsU.Up-1.00) > 1e-6 || math.Abs(tsU.Down-3.50) > 1e-6 {
			t.Fatalf("Gate 4 R2 poll3: want $4.50 Down=$3.50 Up=$1.00, got $%.4f Down=$%.4f Up=$%.4f", got, tsU.Down, tsU.Up)
		}
	})
}

func TestReview36BillingLifecycleAndExaminerFreeStorage(t *testing.T) {
	t.Run("p1_1_midnight_spanning_bandwidth_single_day_vs_range", func(t *testing.T) {
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		day1Start := startOfDay(day1).Unix()
		day2Start := startOfDay(day2).Unix()

		var rangeSeen atomic.Int32
		var singleDayQueries atomic.Int32
		var rentCalls atomic.Int32

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993601,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"start_date":%d}],"next_token":null}`,
					day1.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				var filt struct {
					Day struct {
						GTE int64 `json:"gte"`
						LTE int64 `json:"lte"`
					} `json:"day"`
				}
				_ = json.Unmarshal([]byte(r.URL.Query().Get("select_filters")), &filt)
				span := filt.Day.LTE - filt.Day.GTE
				if span >= 86400 {
					// Multi-day range response: Vast groups contract into one spanning $3.00 line!
					rangeSeen.Add(1)
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"start":%d,"end":%d,"type":"instance","source":"instance-993601","items":[{"start":%d,"end":%d,"type":"bwd","amount":3.00}]}]}`,
						day1.Unix(), day2.Unix(), day1.Unix(), day2.Unix(),
					)))
					return
				}
				singleDayQueries.Add(1)
				// Single-day queries return exact per-day totals ($1.00 Day 1, $2.00 Day 2) even when
				// Vast preserves the contract's spanning [23:00 Day 1, 01:00 Day 2] timestamps!
				switch {
				case filt.Day.GTE == day1Start:
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"start":%d,"end":%d,"type":"instance","source":"instance-993601","items":[{"start":%d,"end":%d,"type":"bwd","amount":1.00}]}]}`,
						day1.Unix(), day2.Unix(), day1.Unix(), day2.Unix(),
					)))
				case filt.Day.GTE == day2Start:
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"start":%d,"end":%d,"type":"instance","source":"instance-993601","items":[{"start":%d,"end":%d,"type":"bwd","amount":2.00}]}]}`,
						day1.Unix(), day2.Unix(), day1.Unix(), day2.Unix(),
					)))
				default:
					_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
				}
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":601,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.20,"dph_total":0.20,"storage_cost":0.01,"inet_down_cost":0.0,"inet_down":500,"cuda_max_good":12.8,"verification":"verified","hosting_type":1,"gpu_arch":"nvidia","machine_id":6010}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993699}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		// Compare raw range response ($3.00 single spanning line) vs adapter single-day queries ($1 + $2).
		rawRangeFilter, _ := json.Marshal(map[string]any{
			"day":  map[string]int64{"gte": day1Start, "lte": day2Start + 86399},
			"type": map[string][]string{"in": {"instance"}},
		})
		resp, err := http.Get(vastSrv.URL + "/api/v0/charges?select_filters=" + url.QueryEscape(string(rawRangeFilter)))
		if err != nil {
			t.Fatalf("raw range query: %v", err)
		}
		var rawRange struct {
			Results []struct {
				Items []struct {
					Amount float64 `json:"amount"`
				} `json:"items"`
			} `json:"results"`
		}
		_ = json.NewDecoder(resp.Body).Decode(&rawRange)
		resp.Body.Close()
		if len(rawRange.Results) != 1 || len(rawRange.Results[0].Items) != 1 || math.Abs(rawRange.Results[0].Items[0].Amount-3.00) > 1e-6 {
			t.Fatalf("expected raw range query to return single $3.00 spanning line, got %+v", rawRange)
		}
		rangeSeen.Store(0)

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		perDay, err := vm.TransferCharges(context.Background(), day1, day2)
		if err != nil {
			t.Fatalf("TransferCharges: %v", err)
		}
		if rangeSeen.Load() != 0 {
			t.Fatalf("TransferCharges must query per UTC day, not multi-day range (got %d range queries)", rangeSeen.Load())
		}
		if gotD1, gotD2 := perDay["993601"]["2026-11-27"].Down, perDay["993601"]["2026-11-28"].Down; math.Abs(gotD1-1.00) > 1e-6 || math.Abs(gotD2-2.00) > 1e-6 {
			t.Fatalf("single-day totals want Day1=$1.00 Day2=$2.00 (sum=$3.00 matching range), got Day1=$%.2f Day2=$%.2f", gotD1, gotD2)
		}

		// End-to-end fleet check: $0.05 compute today + $2.00 Day 2 bwd = $2.05 -> blocks `up 1` under $1 cap!
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return day2 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		f.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("f.look: %v", err)
		}
		if math.Abs(v.Today-2.05) > 1e-4 {
			t.Fatalf("expected Today=$2.05 ($0.05 compute + $2.00 Day 2 bwd), got $%.4f", v.Today)
		}
		if err := cmdUp(context.Background(), f, 1); err == nil {
			t.Fatalf("expected cmdUp(1) blocked by --daily-budget $1.00 with $2.05 today")
		}
		if rentCalls.Load() != 0 {
			t.Fatalf("expected 0 paid creates under $1 daily cap, got %d", rentCalls.Load())
		}
		if singleDayQueries.Load() == 0 {
			t.Fatalf("expected single-day /api/v0/charges queries")
		}
	})

	t.Run("p1_2_restart_persists_retired_contract_dated_charge_through_503", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 10, 0, 0, 0, time.UTC)
		t1 := t0.Add(time.Hour)
		var billing503 atomic.Bool
		var rentCalls atomic.Int32

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if billing503.Load() {
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = w.Write([]byte(`{"msg":"billing unavailable"}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"start":%d,"end":%d,"type":"instance","source":"instance-993602","items":[{"start":%d,"end":%d,"type":"bwd","amount":2.00}]}]}`,
					t0.Unix(), t1.Unix(), t0.Unix(), t1.Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":602,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.20,"dph_total":0.20,"storage_cost":0.01,"inet_down_cost":0.0,"inet_down":500,"cuda_max_good":12.8,"verification":"verified","hosting_type":1,"gpu_arch":"nvidia","machine_id":6020}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993698}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f1, _ := testFleet(t, rp, st, 2)
		f1.now = func() time.Time { return t1 }
		f1.o.MaxWorkers = 4
		f1.o.MaxHourly = 5.0
		f1.o.DailyBudget = 1.00
		vm1 := newVast(vastSrv.URL, "vast-key")
		vm1.a.sleep = func(context.Context, time.Duration) error { return nil }
		f1.markets = []Market{vm1}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f1.o.Home); err != nil {
			t.Fatal(err)
		}
		// Seed retired worker in spent.jsonl: 1h @ $0.05/h compute + $0.60 estimated bandwidth.
		if _, err := appendSpendRecord(f1.spentLog(), podRecord{
			ID: "993602", Market: "vast", Handle: f1.keys[0].Handle, GPU: "RTX 4090",
			Cost: 0.05, FixedCost: 0.60, FixedCostEstimated: true, Start: t0, Alive: t1, End: t1,
		}, false); err != nil {
			t.Fatal(err)
		}

		// Controller 1 observes the late $2.00 download charge -> $2.05 today, blocks `up 1`.
		v1, err := f1.look(context.Background())
		if err != nil {
			t.Fatalf("f1.look: %v", err)
		}
		if math.Abs(v1.Today-2.05) > 1e-4 {
			t.Fatalf("controller 1 want Today=$2.05, got $%.4f", v1.Today)
		}
		if err := cmdUp(context.Background(), f1, 1); err == nil {
			t.Fatalf("controller 1 expected cmdUp(1) blocked under $1 cap")
		}

		// Restart with a brand-new Fleet sharing the same Home while ONLY /api/v0/charges returns 503!
		billing503.Store(true)
		vm2 := newVast(vastSrv.URL, "vast-key")
		vm2.a.sleep = func(context.Context, time.Duration) error { return nil }
		opts2 := *f1.o
		f2 := &Fleet{
			o:       &opts2,
			markets: []Market{vm2},
			fixed:   true,
			st:      f1.st,
			op:      f1.op,
			keys:    f1.keys,
			out:     io.Discard,
			now:     func() time.Time { return t1.Add(5 * time.Minute) },
		}
		v2, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("restarted f2.look during billing 503: %v", err)
		}
		if math.Abs(v2.Today-2.05) > 1e-4 {
			t.Fatalf("restarted controller must preserve persisted $2.05 through billing 503 (not revert to $0.65), got $%.4f", v2.Today)
		}
		if err := cmdUp(context.Background(), f2, 1); err == nil {
			t.Fatalf("restarted controller must still block cmdUp(1) under $1 cap during billing 503")
		}
		if rentCalls.Load() != 0 {
			t.Fatalf("expected 0 paid creates across restart + billing 503, got %d", rentCalls.Load())
		}
	})

	t.Run("p2_3_first_observation_after_midnight_no_double_count_idempotent", func(t *testing.T) {
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		cur := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		day1Start := startOfDay(day1).Unix()
		day2Start := startOfDay(cur).Unix()
		var rentCalls atomic.Int32

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				// Cumulative 20 GB @ $0.10/GB = $2.00 first observed after midnight (at 01:00 Day 2).
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993603,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"inet_down_cost":0.10,"inet_down_billed":20.0,"start_date":%d}],"next_token":null}`,
					day1.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				var filt struct {
					Day struct {
						GTE int64 `json:"gte"`
					} `json:"day"`
				}
				_ = json.Unmarshal([]byte(r.URL.Query().Get("select_filters")), &filt)
				if filt.Day.GTE == day1Start {
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"start":%d,"end":%d,"type":"instance","source":"instance-993603","items":[{"start":%d,"end":%d,"type":"bwd","amount":2.00}]}]}`,
						day1.Unix(), day2Start-1, day1.Unix(), day2Start-1,
					)))
					return
				}
				// Zero new bandwidth on Day 2!
				_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":603,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.20,"dph_total":0.20,"storage_cost":0.01,"inet_down_cost":0.0,"inet_down":500,"cuda_max_good":12.8,"verification":"verified","hosting_type":1,"gpu_arch":"nvidia","machine_id":6030}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993697}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		// Poll 1 at 01:00 Day 2: invoice moves the overlapping $2.00 from Day 2 back to Day 1!
		v1, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("poll 1 look: %v", err)
		}
		if math.Abs(v1.Today-0.05) > 1e-4 {
			t.Fatalf("poll 1 Today want $0.05 (not $2.05 double-counted), got $%.4f", v1.Today)
		}
		life1, err := f.spent(v1.Ledger, day1.Add(-time.Hour))
		if err != nil {
			t.Fatalf("poll 1 lifetime spent: %v", err)
		}
		if math.Abs(life1-2.10) > 1e-4 {
			t.Fatalf("poll 1 lifetime spend want $2.10 (not $4.10 double-counted), got $%.4f", life1)
		}

		// Poll 2 at 01:06 Day 2: idempotent (no duplicate charges on repeated polls)!
		cur = cur.Add(6 * time.Minute)
		v2, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("poll 2 look: %v", err)
		}
		if math.Abs(v2.Today-0.055) > 1e-4 {
			t.Fatalf("poll 2 Today want $0.0550, got $%.4f", v2.Today)
		}
		life2, err := f.spent(v2.Ledger, day1.Add(-time.Hour))
		if err != nil {
			t.Fatalf("poll 2 lifetime spent: %v", err)
		}
		if math.Abs(life2-2.105) > 1e-4 {
			t.Fatalf("poll 2 lifetime spend want $2.1050, got $%.4f", life2)
		}
		// With only $0.055 spent today under $1.00 cap, `up 1` must be allowed!
		if err := cmdUp(context.Background(), f, 1); err != nil {
			t.Fatalf("cmdUp(1) should succeed with only $0.055 spent today, got err: %v", err)
		}
		if rentCalls.Load() != 1 {
			t.Fatalf("expected 1 create when Today=$0.055 < $1.00, got %d", rentCalls.Load())
		}

		// Unit check: partial lag ($3.50 listing at Day 2 01:00, $2.00 invoice on Day 1) -> Day1=$2.00, Day2=$1.50, life=$3.50.
		var tsP transferState
		tsP.mergeReading(transferReading{Effective: 3.50, Observed: true, Down: 3.50, DownObserved: true}, true, "running", day1, time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC))
		tsP.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-27": {Down: 2.00}}, day1, time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC))
		gotD1 := tsP.dollarsBetween(0.60, true, day1, startOfDay(day1), startOfDay(cur).Add(-time.Nanosecond), false)
		gotD2 := tsP.dollarsBetween(0.60, true, day1, startOfDay(cur), cur, false)
		if math.Abs(gotD1-2.00) > 1e-6 || math.Abs(gotD2-1.50) > 1e-6 {
			t.Fatalf("partial lag want Day1=$2.00 Day2=$1.50, got Day1=$%.4f Day2=$%.4f", gotD1, gotD2)
		}
	})

	t.Run("p2_4_teardown_ignores_billing_retry_after_and_slow_search_refreshes_billing", func(t *testing.T) {
		// Part A: `down --force` must DELETE immediately without blocking on billing `Retry-After: 120`.
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		var chargesBeforeDelete atomic.Int32
		var deleted atomic.Bool
		var totalSlept atomic.Int64

		srvDown := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993604,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.20,"dph_total":0.20,"start_date":%d}],"next_token":null}`,
					t0.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if !deleted.Load() {
					chargesBeforeDelete.Add(1)
				}
				w.Header().Set("Retry-After", "120")
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"msg":"rate limited"}`))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993604/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srvDown.Close()

		rpA, stA := newFakeRunPod(t), newFakeStet(t)
		fA, _ := testFleet(t, rpA, stA, 2)
		fA.now = func() time.Time { return t0.Add(10 * time.Minute) }
		vmA := newVast(srvDown.URL, "vast-key")
		vmA.a.sleep = func(_ context.Context, d time.Duration) error {
			totalSlept.Add(int64(d))
			return nil
		}
		fA.markets = []Market{vmA}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fA.o.Home); err != nil {
			t.Fatal(err)
		}
		if err := cmdDown(context.Background(), fA, true, nil); err != nil {
			t.Fatalf("cmdDown --force: %v", err)
		}
		if !deleted.Load() {
			t.Fatalf("expected worker 993604 to be deleted by cmdDown --force")
		}
		if totalSlept.Load() != 0 {
			t.Fatalf("cmdDown --force must not sleep on billing Retry-After: 120, slept %v", time.Duration(totalSlept.Load()))
		}
		if chargesBeforeDelete.Load() != 0 {
			t.Fatalf("cmdDown --force must not call /api/v0/charges before DELETE, got %d call(s)", chargesBeforeDelete.Load())
		}
		// Even direct TransferCharges on 429 Retry-After: 120 must NOT sleep!
		_, _ = vmA.TransferCharges(context.Background(), t0, t0)
		if totalSlept.Load() != 0 {
			t.Fatalf("TransferCharges must use single-attempt non-blocking HTTP read, slept %v", time.Duration(totalSlept.Load()))
		}

		// Part B: 2-minute slow offer search makes a new $2.00 charge available -> final budget check
		// refreshes stale billing and blocks `up 1` under `--daily-budget 1.00`!
		clkB := newTestClock(t0.Add(time.Hour))
		var newChargeAvailable atomic.Bool
		var rentCalls atomic.Int32
		var chargesCalls atomic.Int32

		srvSlow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993605,"label":"stet-rp-01","actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"start_date":%d}],"next_token":null}`,
					t0.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				chargesCalls.Add(1)
				if !newChargeAvailable.Load() {
					_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
					return
				}
				nowUnix := clkB.Now().Unix()
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"start":%d,"end":%d,"type":"instance","source":"instance-993605","items":[{"start":%d,"end":%d,"type":"bwd","amount":2.00}]}]}`,
					t0.Unix(), nowUnix, t0.Unix(), nowUnix,
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				// Simulate a 2-minute offer search during which the $2.00 bandwidth charge posts!
				clkB.Advance(2 * time.Minute)
				newChargeAvailable.Store(true)
				_, _ = w.Write([]byte(`{"offers":[{"id":605,"gpu_name":"RTX 4090","gpu_ram":24576,"num_gpus":1,"dph_base":0.20,"dph_total":0.20,"storage_cost":0.01,"inet_down_cost":0.0,"inet_down":500,"cuda_max_good":12.8,"verification":"verified","hosting_type":1,"gpu_arch":"nvidia","machine_id":6050}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":993695}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srvSlow.Close()

		rpB, stB := newFakeRunPod(t), newFakeStet(t)
		fB, _ := testFleet(t, rpB, stB, 2)
		fB.now = clkB.Now
		fB.o.MaxWorkers = 4
		fB.o.MaxHourly = 5.0
		fB.o.DailyBudget = 1.00
		vmB := newVast(srvSlow.URL, "vast-key")
		vmB.a.sleep = func(context.Context, time.Duration) error { return nil }
		fB.markets = []Market{vmB}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fB.o.Home); err != nil {
			t.Fatal(err)
		}
		rented, err := cmdUpRentals(context.Background(), fB, 1)
		if err != nil {
			t.Fatalf("cmdUpRentals after slow search: %v", err)
		}
		if len(rented) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("slow search stale-billing refresh must block create under $1 cap: rented=%d rentCalls=%d", len(rented), rentCalls.Load())
		}
		if chargesCalls.Load() < 2 {
			t.Fatalf("expected billing refresh after 2m slow offer search (>=2 /api/v0/charges calls), got %d", chargesCalls.Load())
		}
	})

	t.Run("p2_5_exited_examiner_explicit_free_storage_not_billed_at_gpu_rate", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 14, 0, 0, 0, time.UTC)
		cur := t0
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		lbl := examinerLabelPrefix + "-" + owner + "-s3-o00036-free0001"
		var curLbl atomic.Value
		curLbl.Store(lbl)
		if err := writeExaminerState(home, &examinerState{
			InstanceID:     "993606",
			RoundID:        "s3-o00036",
			APIKey:         "k-free",
			CertPEM:        "cert",
			Price:          0.62,
			Created:        t0,
			ObservedLiveAt: t0,
		}); err != nil {
			t.Fatal(err)
		}

		var allowDelete atomic.Bool
		var deleted atomic.Bool
		var omitPricing atomic.Bool

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				pricing := `,"instance":{"diskHour":0},"storage_total_cost":0`
				if omitPricing.Load() {
					pricing = ""
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993606,"label":%q,"actual_status":"exited","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_base":0.62,"dph_total":0.0,"disk_space":80.0%s,"start_date":%d}],"next_token":null}`,
					curLbl.Load().(string), pricing, t0.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993606/":
				if !allowDelete.Load() {
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = w.Write([]byte(`{"msg":"delete unavailable"}`))
					return
				}
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 2 * time.Hour, MaxPrice: 1.50}, home, vm, func() time.Time { return cur }, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }

		// Exited at minute 5 with explicit diskHour=0 & storage_total_cost=0 while DELETE fails through minute 25.
		for m := 5; m <= 25; m += 2 {
			cur = t0.Add(time.Duration(m) * time.Minute)
			_ = ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0})
		}
		want5m := (5.0 / 60.0) * 0.62 // $0.051667
		live, hourly, accrued, err := ex.ActiveSnapshot(cur)
		if err != nil || live != 1 {
			t.Fatalf("minute 25 snapshot: live=%d err=%v", live, err)
		}
		if math.Abs(hourly-0.0) > 1e-6 {
			t.Fatalf("exited examiner with explicit free storage (diskHour=0, storage_total_cost=0) must report $0.00/h at min 25, got $%.4f/h", hourly)
		}
		if math.Abs(accrued-want5m) > 1e-5 {
			t.Fatalf("exited examiner with explicit free storage must accrue 5m ($%.6f) at min 25, got $%.6f", want5m, accrued)
		}
		if _, diskHourly, diskAcc, err := activeExaminerFromDisk(home, cur, 2*time.Hour, 1.50); err != nil || math.Abs(diskHourly) > 1e-6 || math.Abs(diskAcc-want5m) > 1e-5 {
			t.Fatalf("disk snapshot at min 25 want hourly=$0 accrued=$%.6f, got hourly=$%.4f accrued=$%.6f err=%v", want5m, diskHourly, diskAcc, err)
		}

		// Keep confirming stop through minute 33, then DELETE succeeds at minute 35 -> archives $0.051667 (NOT $0.361667)!
		for m := 27; m <= 33; m += 2 {
			cur = t0.Add(time.Duration(m) * time.Minute)
			_ = ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0})
		}
		allowDelete.Store(true)
		cur = t0.Add(35 * time.Minute)
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("minute 35 delete reconcile: %v", err)
		}
		sum, err := readSpentFile(filepath.Join(home, "spent.jsonl"))
		if err != nil || len(sum.records) != 1 {
			t.Fatalf("readSpentFile: err=%v len=%d", err, len(sum.records))
		}
		if got := sum.records[0].dollarsBetween(startOfDay(t0), cur); math.Abs(got-want5m) > 1e-5 {
			t.Fatalf("terminal archived spend want $%.6f (5m running + 30m free storage), got $%.6f", want5m, got)
		}

		// Contrast: identical exited examiner with OMITTED storage pricing still bills conservatively at $0.62/h!
		omitPricing.Store(true)
		allowDelete.Store(false)
		deleted.Store(false)
		homeUnk := t.TempDir()
		ownerUnk := loadOrCreateExaminerOwner(homeUnk)
		lblUnk := examinerLabelPrefix + "-" + ownerUnk + "-s3-o00036-unk0001"
		curLbl.Store(lblUnk)
		if err := writeExaminerState(homeUnk, &examinerState{
			InstanceID: "993606", RoundID: "s3-o00036",
			APIKey: "k-unk", CertPEM: "cert", Price: 0.62, Created: t0, ObservedLiveAt: t0,
		}); err != nil {
			t.Fatal(err)
		}
		exUnk := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 2 * time.Hour, MaxPrice: 1.50}, homeUnk, vm, func() time.Time { return cur }, nil, false)
		cur = t0.Add(5 * time.Minute)
		_ = exUnk.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0})
		if _, unkH, _, err := exUnk.ActiveSnapshot(cur); err != nil || math.Abs(unkH-0.62) > 1e-4 {
			t.Fatalf("omitted-storage exited examiner must stay conservatively billed at $0.62/h, got $%.4f err=%v", unkH, err)
		}
	})

	t.Run("gate4_r36_diskunknown_recency_flush_and_429_shortcircuit", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 15, 0, 0, 0, time.UTC)
		t5 := t0.Add(5 * time.Minute)
		t15 := t0.Add(15 * time.Minute)

		// 1. reloadState & savedOrphanInstance & snapshotFromState respect newer DiskCostUnknown=false!
		home := t.TempDir()
		stOlder := examinerState{
			InstanceID: "993610", RoundID: "s3-o00036", APIKey: "k", CertPEM: "c",
			Price: 0.62, DiskCostUnknown: true, Created: t0, ObservedLiveAt: t5,
			Stopped: true, StoppedAt: t5, StoppedSeen: t5,
			Segments: []billingSegment{{Start: t0, End: t5, Rate: 0.62}},
		}
		stNewer := stOlder
		stNewer.DiskCostUnknown = false
		stNewer.StoppedSeen = t15
		if err := writeExaminerState(home, &stNewer); err != nil {
			t.Fatal(err)
		}
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 2 * time.Hour, MaxPrice: 1.50}, home, nil, func() time.Time { return t15 }, nil, false)
		ex.mu.Lock()
		ex.state = stOlder
		ex.loaded = true
		ex.mu.Unlock()
		if err := ex.reloadState(true); err != nil {
			t.Fatalf("reloadState: %v", err)
		}
		ex.mu.RLock()
		gotUnk := ex.state.DiskCostUnknown
		ex.mu.RUnlock()
		if gotUnk {
			t.Fatalf("reloadState clobbered newer DiskCostUnknown=false with stale DiskCostUnknown=true")
		}
		// savedOrphanInstance with older saved (DiskCostUnknown=true) and newer Unresolved (DiskCostUnknown=false).
		uNew := ExaminerInstance{
			ID: "993610", State: "stopped", Price: 0.62, DiskCostUnknown: false,
			Created: t0, ObservedLiveAt: t5, Stopped: true, StoppedAt: t5, StoppedSeen: t15,
			Segments: []billingSegment{{Start: t0, End: t5, Rate: 0.62}},
		}
		if orph := savedOrphanInstance(stOlder, []ExaminerInstance{uNew}); orph.DiskCostUnknown {
			t.Fatalf("savedOrphanInstance clobbered newer Unresolved DiskCostUnknown=false")
		}
		// snapshotFromState with newer st (DiskCostUnknown=false) and older Unresolved (DiskCostUnknown=true).
		uOld := uNew
		uOld.DiskCostUnknown = true
		uOld.StoppedSeen = t5
		stSnap := stNewer
		stSnap.Unresolved = []ExaminerInstance{uOld}
		if _, h, _, err := activeExaminerFromDisk(home, t15, 2*time.Hour, 1.50); err != nil || math.Abs(h) > 1e-6 {
			t.Fatalf("activeExaminerFromDisk want $0/h, got $%.4f err=%v", h, err)
		}
		if _, h, _ := snapshotFromState(stSnap, home, t15, 2*time.Hour, 1.50); math.Abs(h) > 1e-6 {
			t.Fatalf("snapshotFromState clobbered newer st DiskCostUnknown=false with older Unresolved: hourly=$%.4f", h)
		}

		// 2. syncDatedCharges flushes in-memory f.datedCharges back into l.DatedCharges after transient writeLedger error.
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		if _, err := appendSpendRecord(f.spentLog(), podRecord{
			ID: "993611", Market: "vast", Handle: f.keys[0].Handle, GPU: "RTX 4090",
			Cost: 0.05, FixedCost: 0.60, FixedCostEstimated: true, Start: t0, Alive: t15, End: t15,
		}, false); err != nil {
			t.Fatal(err)
		}
		f.datedCharges = map[string]map[string]map[string]dayTransferCharge{
			"vast": {
				"993611":  {"2026-11-28": {Down: 2.00}},
				"foreign": {"2026-11-28": {Down: 99.00}},
			},
		}
		l := &ledger{Pods: map[string]*podRecord{}}
		if !f.syncDatedCharges(context.Background(), l, nil, t15) {
			t.Fatalf("expected syncDatedCharges to flush owned in-memory f.datedCharges into l.DatedCharges")
		}
		if got := l.DatedCharges["vast:993611"]["2026-11-28"].Down; math.Abs(got-2.00) > 1e-6 {
			t.Fatalf("expected owned vast:993611 flushed to l.DatedCharges=$2.00, got $%.2f", got)
		}
		if _, leaked := l.DatedCharges["vast:foreign"]; leaked {
			t.Fatalf("unowned foreign contract leaked into l.DatedCharges")
		}

		// 3. vastChargeMatchesDay checks explicit dayTS before spanning [start,end], and TransferCharges short-circuits on 429.
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		d1s, d2s, d3s := startOfDay(day1).Unix(), startOfDay(day2).Unix(), startOfDay(day2).AddDate(0, 0, 1).Unix()
		if vastChargeMatchesDay(float64(day1.Unix()), float64(day2.Unix()), float64(d1s), d2s, d3s) {
			t.Fatalf("explicit day=Day1 row must not match Day2 even when [start,end] spans midnight")
		}
		if !vastChargeMatchesDay(float64(day1.Unix()), float64(day2.Unix()), float64(d2s), d2s, d3s) {
			t.Fatalf("explicit day=Day2 row must match Day2")
		}
		var calls429 atomic.Int32
		srv429 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls429.Add(1)
			w.Header().Set("Retry-After", "120")
			w.WriteHeader(http.StatusTooManyRequests)
		}))
		defer srv429.Close()
		vm429 := newVast(srv429.URL, "k")
		_, _ = vm429.TransferCharges(context.Background(), day1.AddDate(0, 0, -5), day2)
		if calls429.Load() != 1 {
			t.Fatalf("TransferCharges must short-circuit on HTTP 429 after 1 request, got %d", calls429.Load())
		}
	})
}

func TestReview37ExaminerBillingUpgradeFreshnessAndTeardown(t *testing.T) {
	t.Run("p1_1_active_examiner_invoice_blocks_separate_cli_worker_create_and_no_double_count_on_retire", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-30 * time.Minute)
		var rentCalls atomic.Int32
		var examinerListed atomic.Bool
		examinerListed.Store(true)

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		owner := loadOrCreateExaminerOwner(f.o.Home)
		exLbl := examinerLabelPrefix + "-" + owner + "-s3-o00037-act0001"
		if err := writeExaminerState(f.o.Home, &examinerState{
			InstanceID:        "993701",
			ReservedLabel:     exLbl,
			RoundID:           "s3-o00037",
			APIKey:            "k-act",
			CertPEM:           "cert",
			Price:             0.60,
			TransferDollars:   0.30,
			TransferEstimated: true,
			Created:           created,
			ObservedLiveAt:    t0,
		}); err != nil {
			t.Fatal(err)
		}

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if examinerListed.Load() {
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":993701,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0.01,"start_date":%d}],"next_token":null}`,
						exLbl, created.Unix(),
					)))
					return
				}
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993701","items":[{"type":"bwd","amount":2.00}]}]}`,
					t0.Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773701,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883701}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		f.markets = []Market{vm}
		f.examiner = nil // Separate CLI process: only examiner.json on disk!
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		// 1. Separate CLI process (`f.examiner == nil`) MUST include the active examiner's $2.00
		//    Vast invoice ($0.30 compute + $2.00 bwd = $2.30) and block `cmdUpRentals`!
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("separate-CLI look: %v", err)
		}
		if math.Abs(v.Today-2.30) > 1e-4 {
			t.Fatalf("separate-CLI Today with active examiner $2.00 invoice: want $2.30, got $%.4f", v.Today)
		}
		rented, err := cmdUpRentals(context.Background(), f, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") {
			t.Fatalf("separate-CLI cmdUpRentals expected daily budget error, got err=%v", err)
		}
		if len(rented) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("active examiner $2.00 invoice must block separate-CLI worker create under $1 cap: rented=%d rentCalls=%d", len(rented), rentCalls.Load())
		}

		// 2. Same-process Fleet with f.examiner attached MUST also report $2.30 and issue 0 creates.
		rpSame, stSame := newFakeRunPod(t), newFakeStet(t)
		fSame, _ := testFleet(t, rpSame, stSame, 2)
		fSame.o.Home = f.o.Home
		fSame.now = func() time.Time { return t0 }
		fSame.o.MaxWorkers = 4
		fSame.o.MaxHourly = 5.0
		fSame.o.DailyBudget = 1.00
		fSame.markets = []Market{vm}
		fSame.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, vm, func() time.Time { return t0 }, nil, false)
		vSame, err := fSame.look(context.Background())
		if err != nil {
			t.Fatalf("same-process look: %v", err)
		}
		if math.Abs(vSame.Today-2.30) > 1e-4 {
			t.Fatalf("same-process Today with active examiner $2.00 invoice: want $2.30, got $%.4f", vSame.Today)
		}
		rentedSame, err := cmdUpRentals(context.Background(), fSame, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rentedSame) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("same-process active examiner invoice must block create: rented=%d calls=%d err=%v", len(rentedSame), rentCalls.Load(), err)
		}

		// 3. Retire examiner 993701 into spent.jsonl (even while stale examiner.json is still present!):
		//    $2.00 invoice MUST be counted EXACTLY ONCE ($2.30, NOT $4.30 and NOT $0.60)!
		examinerListed.Store(false)
		if err := appendExaminerSpend(f.spentLog(), podRecord{
			ID: "993701", Market: "vast", For: "examiner", Handle: "examiner", GPU: "RTX 5090",
			Cost: 0.60, FixedCost: 0.30, FixedCostEstimated: true,
			Start: created, Alive: t0, End: t0,
		}); err != nil {
			t.Fatal(err)
		}
		vRetStale, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("retired look with stale examiner.json: %v", err)
		}
		if math.Abs(vRetStale.Today-2.30) > 1e-4 {
			t.Fatalf("retired examiner with stale examiner.json must count $2.00 invoice once: want $2.30, got $%.4f", vRetStale.Today)
		}
		_ = os.Remove(filepath.Join(f.o.Home, "examiner.json"))
		vRetClean, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("retired look after clearing examiner.json: %v", err)
		}
		if math.Abs(vRetClean.Today-2.30) > 1e-4 {
			t.Fatalf("retired examiner after clearing examiner.json must count $2.00 invoice once: want $2.30, got $%.4f", vRetClean.Today)
		}

		// 4. Also verify when spent.jsonl ALREADY carries the dated $2.00 charge (no double-count!).
		rp2, st2 := newFakeRunPod(t), newFakeStet(t)
		f2, _ := testFleet(t, rp2, st2, 2)
		f2.now = func() time.Time { return t0 }
		f2.markets = []Market{vm}
		if err := appendExaminerSpend(f2.spentLog(), podRecord{
			ID: "993701", Market: "vast", For: "examiner", Handle: "examiner", GPU: "RTX 5090",
			Cost: 0.60, FixedCost: 0.30, FixedCostEstimated: true,
			ObservedTransferCost: 2.00, TransferObserved: true,
			ObservedTransferDown: 2.00, TransferDownObserved: true,
			TransferCharges: []transferCharge{{At: created, Amount: 2.00, Dir: "down", Dated: true}},
			DatedTransfer:   map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
			Start:           created, Alive: t0, End: t0,
		}); err != nil {
			t.Fatal(err)
		}
		vEmbedded, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("retired embedded dated charge look: %v", err)
		}
		if math.Abs(vEmbedded.Today-2.30) > 1e-4 {
			t.Fatalf("retired examiner with embedded dated charge double-counted: want $2.30, got $%.4f", vEmbedded.Today)
		}
	})

	t.Run("p1_2_edaaa08_ledger_upgrade_preserves_today_invoice", func(t *testing.T) {
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		d1s, d2s := startOfDay(day1).Unix(), startOfDay(day2).Unix()
		var rentCalls atomic.Int32

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		handle := f.keys[0].Handle

		// Write an EXACT edaaa08-format fleet.json where dated_transfer has 2026-11-28=$2.00
		// and transfer_charges has NO `"dated": true` field (schema before 31016d2).
		legacyJSON := fmt.Sprintf(`{
  "pods": {
    "vast:993702": {
      "id": "993702",
      "market": "vast",
      "handle": %q,
      "gpu": "RTX 4090",
      "cost": 0.05,
      "observed_transfer_cost": 2.0,
      "transfer_observed": true,
      "observed_transfer_down": 2.0,
      "transfer_down_observed": true,
      "transfer_charges": [
        {"at": "2026-11-28T00:00:00Z", "amount": 2.0, "dir": "down"}
      ],
      "dated_transfer": {
        "2026-11-28": {"down": 2.0}
      },
      "start": "2026-11-27T23:00:00Z",
      "alive": "2026-11-28T00:30:00Z"
    }
  },
  "dated_charges": {
    "vast:993702": {
      "2026-11-28": {"down": 2.0}
    }
  }
}`, handle)
		if err := os.WriteFile(filepath.Join(f.o.Home, "fleet.json"), []byte(legacyJSON), 0o600); err != nil {
			t.Fatal(err)
		}

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993702,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					handle, day1.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				sf := r.URL.Query().Get("select_filters")
				switch {
				case strings.Contains(sf, strconv.FormatInt(d1s, 10)):
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993702","items":[{"type":"bwd","amount":2.00}]}]}`,
						d1s,
					)))
				case strings.Contains(sf, strconv.FormatInt(d2s, 10)):
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993702","items":[{"type":"bwd","amount":2.00}]}]}`,
						d2s,
					)))
				default:
					_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
				}
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773702,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883702}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.now = func() time.Time { return day2 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		f.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("upgraded ledger look: %v", err)
		}
		if math.Abs(v.Today-2.05) > 1e-4 {
			t.Fatalf("upgraded edaaa08 ledger moved today's $2.00 invoice onto yesterday! want $2.05, got $%.4f", v.Today)
		}
		rec := v.Ledger.Pods["vast:993702"]
		if rec == nil {
			t.Fatalf("expected pod vast:993702 in ledger")
		}
		if gotLife := rec.dollarsBetween(startOfDay(day1), day2); math.Abs(gotLife-4.10) > 1e-4 {
			t.Fatalf("upgraded edaaa08 ledger lifetime want $4.10 ($2.05 Day1 + $2.05 Day2), got $%.4f", gotLife)
		}
		for _, tc := range rec.TransferCharges {
			if !tc.Dated {
				t.Fatalf("expected legacy dated charge to be promoted to Dated=true, got %+v", rec.TransferCharges)
			}
		}
		rented, err := cmdUpRentals(context.Background(), f, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rented) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("upgraded edaaa08 ledger must block create under $1 cap: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
		}

		// Partial legacy entry: edaaa08 dated_transfer=$2.00 on Day 2, transfer_charges=$3.50 on Day 2
		// (without Dated=true), then Day 1 posts $1.50 -> Day 2 preserves $2.00, Day 1 absorbs $1.50, total=$3.50!
		tsPart := transferState{
			Observed: 3.50, HasObserved: true,
			Down: 3.50, DownObserved: true,
			Charges: []transferCharge{{At: day2.Add(-30 * time.Minute), Amount: 3.50, Dir: "down", Dated: false}},
			Dated:   map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
		}
		tsPart.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-27": {Down: 1.50}, "2026-11-28": {Down: 2.00}}, day1, day2)
		if gotD2 := tsPart.dollarsBetween(0, false, day1, startOfDay(day2), day2, false); math.Abs(gotD2-2.00) > 1e-6 {
			t.Fatalf("partial legacy promotion Day 2 want $2.00, got $%.4f", gotD2)
		}
		if gotAll := tsPart.dollarsBetween(0, false, day1, startOfDay(day1), day2, false); math.Abs(gotAll-3.50) > 1e-6 {
			t.Fatalf("partial legacy promotion lifetime want $3.50, got $%.4f", gotAll)
		}
	})

	t.Run("p2_3_failed_billing_read_retried_and_defers_when_unavailable", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		start := t0.Add(-1 * time.Hour)

		// Part A: Transient 503 during initial look, then $2.00 on final pre-purchase check at SAME `now`!
		var chargesCallsA atomic.Int32
		var rentCallsA atomic.Int32
		rpA, stA := newFakeRunPod(t), newFakeStet(t)
		fA, _ := testFleet(t, rpA, stA, 2)
		handleA := fA.keys[0].Handle
		srvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993703,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					handleA, start.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if chargesCallsA.Add(1) == 1 {
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = w.Write([]byte(`{"msg":"billing temporarily unavailable"}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993703","items":[{"type":"bwd","amount":2.00}]}]}`,
					t0.Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773703,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCallsA.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883703}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srvA.Close()

		vmA := newVast(srvA.URL, "vast-key")
		vmA.a.sleep = func(context.Context, time.Duration) error { return nil }
		fA.now = func() time.Time { return t0 } // Same simulated timestamp across look + rent!
		fA.o.MaxWorkers = 4
		fA.o.MaxHourly = 5.0
		fA.o.DailyBudget = 1.00
		fA.markets = []Market{vmA}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fA.o.Home); err != nil {
			t.Fatal(err)
		}
		rentedA, err := cmdUpRentals(context.Background(), fA, 1)
		if err != nil {
			t.Fatalf("Part A cmdUpRentals: %v", err)
		}
		if len(rentedA) != 0 || rentCallsA.Load() != 0 {
			t.Fatalf("Part A failed look billing read MUST be retried at same timestamp and block create: rented=%d rentCalls=%d", len(rentedA), rentCallsA.Load())
		}
		if chargesCallsA.Load() < 2 {
			t.Fatalf("Part A expected >=2 /api/v0/charges calls (failed look + pre-create retry), got %d", chargesCallsA.Load())
		}

		// Part B: Persistent 503 on ALL /api/v0/charges calls with an owned running worker -> MUST defer!
		var chargesCallsB atomic.Int32
		var rentCallsB atomic.Int32
		rpB, stB := newFakeRunPod(t), newFakeStet(t)
		fB, _ := testFleet(t, rpB, stB, 2)
		handleB := fB.keys[0].Handle
		srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993704,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					handleB, start.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				chargesCallsB.Add(1)
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"msg":"billing down"}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773704,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCallsB.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883704}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srvB.Close()

		vmB := newVast(srvB.URL, "vast-key")
		vmB.a.sleep = func(context.Context, time.Duration) error { return nil }
		fB.now = func() time.Time { return t0 }
		fB.o.MaxWorkers = 4
		fB.o.MaxHourly = 5.0
		fB.o.DailyBudget = 1.00
		fB.markets = []Market{vmB}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fB.o.Home); err != nil {
			t.Fatal(err)
		}
		rentedB, err := cmdUpRentals(context.Background(), fB, 1)
		if err != nil {
			t.Fatalf("Part B cmdUpRentals: %v", err)
		}
		if len(rentedB) != 0 || rentCallsB.Load() != 0 {
			t.Fatalf("Part B persistent billing 503 with owned contract MUST defer create under --daily-budget: rented=%d rentCalls=%d", len(rentedB), rentCallsB.Load())
		}
		if chargesCallsB.Load() < 2 {
			t.Fatalf("Part B expected retry before deferral (>=2 billing calls), got %d", chargesCallsB.Load())
		}

		// Part C: Empty fleet (0 owned contracts on Vast) + persistent 503 -> create IS allowed!
		var rentCallsC atomic.Int32
		rpC, stC := newFakeRunPod(t), newFakeStet(t)
		fC, _ := testFleet(t, rpC, stC, 2)
		srvC := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"msg":"billing down"}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773705,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCallsC.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883705}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srvC.Close()

		vmC := newVast(srvC.URL, "vast-key")
		vmC.a.sleep = func(context.Context, time.Duration) error { return nil }
		fC.now = func() time.Time { return t0 }
		fC.o.MaxWorkers = 4
		fC.o.MaxHourly = 5.0
		fC.o.DailyBudget = 1.00
		fC.markets = []Market{vmC}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fC.o.Home); err != nil {
			t.Fatal(err)
		}
		rentedC, err := cmdUpRentals(context.Background(), fC, 1)
		if err != nil {
			t.Fatalf("Part C cmdUpRentals on empty fleet: %v", err)
		}
		if len(rentedC) != 1 || rentCallsC.Load() != 1 {
			t.Fatalf("Part C empty fleet with 0 owned contracts should allow create despite billing 503: rented=%d calls=%d", len(rentedC), rentCallsC.Load())
		}
	})

	t.Run("p2_4_automatic_examiner_teardown_runs_delete_before_stalled_billing", func(t *testing.T) {
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		exLbl := examinerLabelPrefix + "-" + owner + "-s3-o00037-tear001"
		if err := writeExaminerState(home, &examinerState{
			InstanceID:     "993706",
			ReservedLabel:  exLbl,
			RoundID:        "s3-o00037",
			APIKey:         "k-tear",
			CertPEM:        "cert",
			Price:          0.60,
			Created:        day1,
			ObservedLiveAt: day2,
		}); err != nil {
			t.Fatal(err)
		}

		var mu sync.Mutex
		var order []string
		var deleteAt time.Time
		var deleted atomic.Bool
		var stallBilling atomic.Bool
		stallBilling.Store(true)

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				mu.Lock()
				order = append(order, "LIST")
				mu.Unlock()
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993706,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					exLbl, day1.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993706/":
				mu.Lock()
				order = append(order, "DELETE")
				if deleteAt.IsZero() {
					deleteAt = time.Now()
				}
				mu.Unlock()
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				mu.Lock()
				order = append(order, "CHARGES")
				mu.Unlock()
				if stallBilling.Load() {
					// Stall past client timeout (150ms) so any pre-DELETE billing wait is immediately exposed.
					select {
					case <-r.Context().Done():
					case <-time.After(400 * time.Millisecond):
					}
					return
				}
				sf := r.URL.Query().Get("select_filters")
				if strings.Contains(sf, strconv.FormatInt(startOfDay(day2).Unix(), 10)) {
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993706","items":[{"type":"bwd","amount":2.00}]}]}`,
						startOfDay(day2).Unix(),
					)))
					return
				}
				_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.http = &http.Client{Timeout: 150 * time.Millisecond}
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return day2 }, nil, false)
		ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }

		started := time.Now()
		if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("Case 1 teardown reconcile: %v", err)
		}
		mu.Lock()
		gotOrder := append([]string(nil), order...)
		delLatency := deleteAt.Sub(started)
		mu.Unlock()
		if len(gotOrder) < 2 || gotOrder[0] != "LIST" || gotOrder[1] != "DELETE" {
			t.Fatalf("Case 1 automatic teardown MUST run DELETE immediately after LIST before stalled /api/v0/charges; got order=%v", gotOrder)
		}
		if delLatency >= 100*time.Millisecond {
			t.Fatalf("DELETE waited on stalled billing! elapsed=%s (timeout=150ms) order=%v", delLatency, gotOrder)
		}
		// Late billing reconciliation on a subsequent fleet look picks up $2.00 onto retired examiner 993706!
		stallBilling.Store(false)
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		f.o.Home = home
		f.now = func() time.Time { return day2 }
		f.markets = []Market{vm}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("post-teardown fleet look: %v", err)
		}
		// Day 2 compute: 1h * $0.60 = $0.60 + $2.00 late bwd charge = $2.60!
		if math.Abs(v.Today-2.60) > 1e-4 {
			t.Fatalf("subsequent fleet look must reconcile late $2.00 charge onto retired examiner: want $2.60, got $%.4f", v.Today)
		}

		// Case 2 timed-out teardown MUST ALSO issue DELETE before /api/v0/charges!
		home2 := t.TempDir()
		owner2 := loadOrCreateExaminerOwner(home2)
		exLbl2 := examinerLabelPrefix + "-" + owner2 + "-s3-o00037-tmo0001"
		if err := writeExaminerState(home2, &examinerState{
			InstanceID:     "993706",
			ReservedLabel:  exLbl2,
			RoundID:        "s3-o00037",
			APIKey:         "k-tmo",
			CertPEM:        "cert",
			Price:          0.60,
			Created:        day1,
			ObservedLiveAt: day2,
		}); err != nil {
			t.Fatal(err)
		}
		deleted.Store(false)
		stallBilling.Store(true)
		exLbl = exLbl2
		mu.Lock()
		order = nil
		deleteAt = time.Time{}
		mu.Unlock()
		ex2 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home2, vm, func() time.Time { return day2 }, nil, false)
		ex2.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home2, "spent.jsonl"), rec) }
		started2 := time.Now()
		// Work needs an exam, and instance 993706 exceeded 45m timeout (2h up) -> DELETE must run before stalled billing!
		_ = ex2.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00037", ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0})
		mu.Lock()
		gotOrder2 := append([]string(nil), order...)
		delLatency2 := deleteAt.Sub(started2)
		mu.Unlock()
		if len(gotOrder2) < 2 || gotOrder2[0] != "LIST" || gotOrder2[1] != "DELETE" {
			t.Fatalf("Case 2 timeout teardown MUST run DELETE immediately after LIST before stalled /api/v0/charges; got order=%v", gotOrder2)
		}
		if delLatency2 >= 100*time.Millisecond {
			t.Fatalf("Case 2 timeout DELETE waited on stalled billing! elapsed=%s order=%v", delLatency2, gotOrder2)
		}
	})

	t.Run("gate4_r37_mergestate_dated_production_teardown_pendingspends_and_eviction", func(t *testing.T) {
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)

		// 1. P1 #1: mergeState MUST NOT double-count other.Dated in Case 1 (disjointDir) or Case 2
		//    (otherEff <= prevLegacy), whether upgraded from edaaa08 (Dated=false) or modern (Dated=true),
		//    with mixed dated+undated charges or clock skew!
		for _, legacy := range []bool{false, true} {
			s := transferState{
				Observed: 2.00, HasObserved: true, Down: 2.00, DownObserved: true,
				Dated:   map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
				Charges: []transferCharge{{At: startOfDay(day2), Amount: 2.00, Dir: "down", Dated: !legacy}},
			}
			other := transferState{
				Observed: 1.00, HasObserved: true, Up: 1.00, UpObserved: true,
				Dated:   map[string]dayTransferCharge{"2026-11-28": {Up: 1.00}},
				Charges: []transferCharge{{At: startOfDay(day2), Amount: 1.00, Dir: "up", Dated: !legacy}},
			}
			s.mergeState(other, true, "running", day1, day2)
			if got := s.dollarsBetween(0, false, day1, startOfDay(day2), day2, false); math.Abs(got-3.00) > 1e-6 {
				t.Fatalf("Case 1 disjointDir legacy=%v want $3.00, got $%.4f (obs=$%.4f)", legacy, got, s.Observed)
			}
			// Clock skew: other's dated day precedes start -> still $3.00, never $4.00!
			sSkew := transferState{
				Observed: 2.00, HasObserved: true, Down: 2.00, DownObserved: true,
				Dated:   map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
				Charges: []transferCharge{{At: startOfDay(day2), Amount: 2.00, Dir: "down", Dated: !legacy}},
			}
			otherSkew := transferState{
				Observed: 1.00, HasObserved: true, Up: 1.00, UpObserved: true,
				Dated:   map[string]dayTransferCharge{"2026-11-27": {Up: 1.00}},
				Charges: []transferCharge{{At: startOfDay(day1), Amount: 1.00, Dir: "up", Dated: !legacy}},
			}
			sSkew.mergeState(otherSkew, true, "running", day2, day2)
			if got := sSkew.dollarsBetween(0, false, day2, startOfDay(day1), day2, false); math.Abs(got-3.00) > 1e-6 {
				t.Fatalf("Case 1 clock-skew legacy=%v want $3.00, got $%.4f (obs=$%.4f)", legacy, got, sSkew.Observed)
			}
		}
		// Case 1 mixed dated ($1.00) + extra undated ($0.50) Up -> $2.00 Down + $1.50 Up = $3.50!
		sMix := transferState{
			Observed: 2.00, HasObserved: true, Down: 2.00, DownObserved: true,
			Dated:   map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
			Charges: []transferCharge{{At: startOfDay(day2), Amount: 2.00, Dir: "down", Dated: true}},
		}
		otherMix := transferState{
			Observed: 1.50, HasObserved: true, Up: 1.50, UpObserved: true,
			Dated: map[string]dayTransferCharge{"2026-11-28": {Up: 1.00}},
			Charges: []transferCharge{
				{At: startOfDay(day2), Amount: 1.00, Dir: "up", Dated: true},
				{At: day2, Amount: 0.50, Dir: "up", Dated: false},
			},
		}
		sMix.mergeState(otherMix, true, "running", day1, day2)
		if got := sMix.dollarsBetween(0, false, day1, startOfDay(day2), day2, false); math.Abs(got-3.50) > 1e-6 {
			t.Fatalf("Case 1 mixed dated+undated want $3.50, got $%.4f", got)
		}
		// Case 2 overlapping dated ($2.00 Day 2 on both sides, prevLegacy=$3.00) -> Day 2 stays $2.00, lifetime $5.00!
		sCase2 := transferState{
			Observed: 5.00, HasObserved: true, Down: 5.00, DownObserved: true,
			Dated:   map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
			Charges: []transferCharge{{At: startOfDay(day2), Amount: 2.00, Dir: "down", Dated: true}},
		}
		otherCase2 := transferState{
			Observed: 2.00, HasObserved: true, Down: 2.00, DownObserved: true,
			Dated:   map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
			Charges: []transferCharge{{At: startOfDay(day2), Amount: 2.00, Dir: "down", Dated: true}},
		}
		sCase2.mergeState(otherCase2, true, "running", day1, day2)
		if gotD2 := sCase2.dollarsBetween(0, false, day1, startOfDay(day2), day2, false); math.Abs(gotD2-2.00) > 1e-6 {
			t.Fatalf("Case 2 overlapping dated Day 2 want $2.00, got $%.4f", gotD2)
		}
		if gotAll := sCase2.dollarsBetween(0, false, day1, startOfDay(day1), day2, false); math.Abs(gotAll-5.00) > 1e-6 {
			t.Fatalf("Case 2 overlapping dated lifetime want $5.00, got $%.4f", gotAll)
		}

		// 2. P2 #2: Production entrypoints `reconcileExaminerOnce` AND `tick` MUST run examiner DELETE
		//    BEFORE any stalled /api/v0/charges call, AND TransferCharges must short-circuit on timeout!
		for _, mode := range []string{"reconcileExaminerOnce", "tick"} {
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			f.now = func() time.Time { return day2 }
			owner := loadOrCreateExaminerOwner(f.o.Home)
			exLbl := examinerLabelPrefix + "-" + owner + "-s3-o00037-" + mode
			createdMultiDay := day2.AddDate(0, 0, -4) // 5 lookback days -> must short-circuit to 1 timeout!
			if err := writeExaminerState(f.o.Home, &examinerState{
				InstanceID: "993710", ReservedLabel: exLbl, RoundID: "s3-o00037",
				APIKey: "k-prod", CertPEM: "cert", Price: 0.60,
				Created: createdMultiDay, ObservedLiveAt: day2,
			}); err != nil {
				t.Fatal(err)
			}
			var mu sync.Mutex
			var order []string
			var deleteAt time.Time
			var chargesHits atomic.Int32
			var deleted atomic.Bool
			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					mu.Lock()
					order = append(order, "LIST")
					mu.Unlock()
					if deleted.Load() {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":993710,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						exLbl, createdMultiDay.Unix(),
					)))
				case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993710/":
					mu.Lock()
					order = append(order, "DELETE")
					if deleteAt.IsZero() {
						deleteAt = time.Now()
					}
					mu.Unlock()
					deleted.Store(true)
					_, _ = w.Write([]byte(`{"success":true}`))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					chargesHits.Add(1)
					mu.Lock()
					order = append(order, "CHARGES")
					mu.Unlock()
					select {
					case <-r.Context().Done():
					case <-time.After(400 * time.Millisecond):
					}
				default:
					http.NotFound(w, r)
				}
			}))
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.http = &http.Client{Timeout: 120 * time.Millisecond}
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.markets = []Market{vm}
			f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, vm, func() time.Time { return day2 }, nil, false)
			f.examiner.onSpent = func(rec podRecord) error { return appendExaminerSpend(f.spentLog(), rec) }

			started := time.Now()
			if mode == "reconcileExaminerOnce" {
				if err := reconcileExaminerOnce(context.Background(), f); err != nil {
					vastSrv.Close()
					t.Fatalf("%s failed: %v", mode, err)
				}
			} else {
				if err := tick(context.Background(), f); err != nil {
					vastSrv.Close()
					t.Fatalf("%s failed: %v", mode, err)
				}
			}
			vastSrv.Close()
			mu.Lock()
			gotOrder := append([]string(nil), order...)
			delLat := deleteAt.Sub(started)
			mu.Unlock()
			delIdx, chgIdx := -1, -1
			for i, op := range gotOrder {
				if op == "DELETE" && delIdx < 0 {
					delIdx = i
				}
				if op == "CHARGES" && chgIdx < 0 {
					chgIdx = i
				}
			}
			if delIdx < 0 || (chgIdx >= 0 && chgIdx < delIdx) {
				t.Fatalf("%s MUST execute examiner DELETE before any /api/v0/charges call: order=%v", mode, gotOrder)
			}
			if delLat >= 100*time.Millisecond {
				t.Fatalf("%s examiner DELETE stalled behind billing! latency=%s order=%v", mode, delLat, gotOrder)
			}
			// reconcileExaminerOnce makes at most 1 short-circuited timeout call (not 5 days = 5 calls)!
			if mode == "reconcileExaminerOnce" && chargesHits.Load() > 1 {
				t.Fatalf("TransferCharges must short-circuit on timeout (status=0) instead of repeating across 5 days: got %d calls", chargesHits.Load())
			}
		}

		// 3. P2 #3: PendingSpends record ended on Day 1 (23:55Z) MUST include delayed Day 2 $2.00 charge!
		rpP, stP := newFakeRunPod(t), newFakeStet(t)
		fP, _ := testFleet(t, rpP, stP, 1)
		day1End := time.Date(2026, 11, 27, 23, 55, 0, 0, time.UTC)
		day2Now := time.Date(2026, 11, 28, 0, 10, 0, 0, time.UTC)
		fP.now = func() time.Time { return day2Now }
		if err := writeExaminerState(fP.o.Home, &examinerState{
			PendingSpends: []podRecord{{
				ID: "993711", Market: "vast", For: "examiner", Handle: "examiner", GPU: "RTX 5090",
				Cost: 0.60, Start: day1End.Add(-15 * time.Minute), Alive: day1End, End: day1End,
			}},
		}); err != nil {
			t.Fatal(err)
		}
		lP := &ledger{
			Pods: map[string]*podRecord{},
			DatedCharges: map[string]map[string]dayTransferCharge{
				"vast:993711": {"2026-11-28": {Down: 2.00}},
			},
		}
		_, _, pendAcc, err := fP.examinerSnapshotFor(lP)
		if err != nil {
			t.Fatalf("PendingSpends examinerSnapshotFor: %v", err)
		}
		if math.Abs(pendAcc-2.00) > 1e-4 {
			t.Fatalf("PendingSpends ended on Day 1 MUST include delayed Day 2 $2.00 invoice: want $2.00, got $%.4f", pendAcc)
		}

		// 4. P3 #6: In `tick`, slow dispute-breaker offer search crossing --daily-budget MUST NOT
		//    evict warm idle worker for a blocked examiner either!
		clkEv := newTestClock(day2)
		var billingCrossed atomic.Bool
		var workerDeleted atomic.Bool
		rpEv, stEv := newFakeRunPod(t), newFakeStet(t)
		fEv, _ := testFleet(t, rpEv, stEv, 2)
		wHandle := fEv.keys[0].Handle
		// One disputed round needing an exam AND a fresh grader, with worker 0 idle/waiting!
		oneFresh := 1
		stEv.work = Work{
			Rounds: []WorkRound{{
				ID: "s3-o00037", ExamAt: 0, GradesWanted: 1, BaselineDisputed: true, FreshGradersWanted: &oneFresh,
			}},
			Machines: []Machine{{
				Handle: wHandle, Worker: true, LastSeen: day2.Unix(),
			}},
		}
		evSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993712,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					wHandle, day2.Add(-10*time.Minute).Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993712/":
				workerDeleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if !billingCrossed.Load() {
					_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993712","items":[{"type":"bwd","amount":2.00}]}]}`,
					startOfDay(day2).Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				// Slow offer search crosses billingStaleAfter and posts a $2.00 charge exceeding $1.00 cap!
				clkEv.Advance(2 * time.Minute)
				billingCrossed.Store(true)
				_, _ = w.Write([]byte(`{"offers":[{"id":773712,"gpu_name":"RTX 5090","num_gpus":1,"gpu_ram":32768,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":2000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.50,"dph_base":0.50,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.8,"verification":"verified","hosting_type":1,"gpu_arch":"nvidia","machine_id":7737}]}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer evSrv.Close()
		vmEv := newVast(evSrv.URL, "vast-key")
		vmEv.a.sleep = func(context.Context, time.Duration) error { return nil }
		fEv.now = clkEv.Now
		fEv.o.MaxWorkers = 1
		fEv.o.MaxHourly = 1.00
		fEv.o.DailyBudget = 1.00
		fEv.o.Policy.MaxWorkers = 1
		fEv.o.Policy.MaxHourly = 1.00
		fEv.o.Policy.DailyBudget = 1.00
		fEv.markets = []Market{vmEv}
		fEv.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, fEv.o.Home, vmEv, clkEv.Now, nil, false)
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fEv.o.Home); err != nil {
			t.Fatal(err)
		}
		if err := tick(context.Background(), fEv); err != nil {
			t.Fatalf("eviction guard tick: %v", err)
		}
		if workerDeleted.Load() {
			t.Fatalf("warm idle worker MUST NOT be evicted for examiner after slow offer search crossed --daily-budget")
		}
	})
}

func TestReview38LedgerMigrationPendingRentCredentialCrashAndPerDayBilling(t *testing.T) {
	t.Run("p1_1_upgrade_from_edaaa08_directly_and_via_31016d2", func(t *testing.T) {
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		d1s, d2s := startOfDay(day1).Unix(), startOfDay(day2).Unix()

		makeFixture := func(handle string, via31016d2 bool) string {
			if !via31016d2 {
				// Direct edaaa08 ledger: dated_transfer has Day 2, transfer_charges lacks `"dated": true`.
				return fmt.Sprintf(`{
  "pods": {
    "vast:993800": {
      "id": "993800", "market": "vast", "handle": %q, "gpu": "RTX 4090", "cost": 0.05,
      "observed_transfer_cost": 2.0, "transfer_observed": true,
      "observed_transfer_down": 2.0, "transfer_down_observed": true,
      "transfer_charges": [{"at": "2026-11-28T00:00:00Z", "amount": 2.0, "dir": "down"}],
      "dated_transfer": {"2026-11-28": {"down": 2.0}},
      "start": "2026-11-27T23:00:00Z", "alive": "2026-11-28T00:30:00Z"
    }
  },
  "dated_charges": {"vast:993800": {"2026-11-28": {"down": 2.0}}}
}`, handle)
			}
			// Ledger already processed by intermediate commit 31016d2:
			// dated_transfer has BOTH Day 1 ($2) and Day 2 ($2) and observed_transfer_down=$4,
			// but transfer_charges ONLY has Day 1 ($2, dated=true) because 31016d2 absorbed Day 2 onto Day 1!
			return fmt.Sprintf(`{
  "pods": {
    "vast:993800": {
      "id": "993800", "market": "vast", "handle": %q, "gpu": "RTX 4090", "cost": 0.05,
      "observed_transfer_cost": 4.0, "transfer_observed": true,
      "observed_transfer_down": 4.0, "transfer_down_observed": true,
      "transfer_charges": [{"at": "2026-11-27T23:00:00Z", "amount": 2.0, "dir": "down", "dated": true}],
      "dated_transfer": {"2026-11-27": {"down": 2.0}, "2026-11-28": {"down": 2.0}},
      "start": "2026-11-27T23:00:00Z", "alive": "2026-11-28T00:30:00Z"
    }
  },
  "dated_charges": {"vast:993800": {"2026-11-27": {"down": 2.0}, "2026-11-28": {"down": 2.0}}}
}`, handle)
		}

		for _, tc := range []struct {
			name       string
			via31016d2 bool
		}{
			{name: "direct_edaaa08", via31016d2: false},
			{name: "via_31016d2", via31016d2: true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var rentCalls atomic.Int32
				rp, st := newFakeRunPod(t), newFakeStet(t)
				f, _ := testFleet(t, rp, st, 2)
				handle := f.keys[0].Handle
				if err := os.WriteFile(filepath.Join(f.o.Home, "fleet.json"), []byte(makeFixture(handle, tc.via31016d2)), 0o600); err != nil {
					t.Fatal(err)
				}
				// Even BEFORE any network poll (while Alive is 00:30Z -> $0.025 compute today), the loaded
				// 31016d2 ledger MUST already include Day 2's $2.00 invoice ($2.025 today, $4.075 lifetime)!
				if tc.via31016d2 {
					lPre, err := f.readLedger()
					if err != nil {
						t.Fatal(err)
					}
					recPre := lPre.Pods["vast:993800"]
					if gotPre := recPre.dollarsBetween(startOfDay(day2), day2); math.Abs(gotPre-2.025) > 1e-4 {
						t.Fatalf("pre-poll 31016d2 ledger Today want $2.025, got $%.4f", gotPre)
					}
					if gotLife := recPre.dollarsBetween(startOfDay(day1), day2); math.Abs(gotLife-4.075) > 1e-4 {
						t.Fatalf("pre-poll 31016d2 ledger lifetime want $4.075, got $%.4f", gotLife)
					}
				}
				vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"instances":[{"id":993800,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
							handle, day1.Unix(),
						)))
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						sf := r.URL.Query().Get("select_filters")
						switch {
						case strings.Contains(sf, strconv.FormatInt(d1s, 10)):
							_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993800","items":[{"type":"bwd","amount":2.00}]}]}`, d1s)))
						case strings.Contains(sf, strconv.FormatInt(d2s, 10)):
							_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993800","items":[{"type":"bwd","amount":2.00}]}]}`, d2s)))
						default:
							_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
						}
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						_, _ = w.Write([]byte(`{"offers":[{"id":773800,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						rentCalls.Add(1)
						_, _ = w.Write([]byte(`{"success":true,"new_contract":883800}`))
					default:
						http.NotFound(w, r)
					}
				}))
				defer vastSrv.Close()
				vm := newVast(vastSrv.URL, "vast-key")
				vm.a.sleep = func(context.Context, time.Duration) error { return nil }
				f.now = func() time.Time { return day2 }
				f.o.MaxWorkers = 4
				f.o.MaxHourly = 5.0
				f.o.DailyBudget = 1.00
				f.markets = []Market{vm}
				if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
					t.Fatal(err)
				}
				// Repeated successful polls MUST preserve $2.05 today, $4.10 lifetime, and block creates!
				for poll := 1; poll <= 2; poll++ {
					v, err := f.look(context.Background())
					if err != nil {
						t.Fatalf("poll %d look: %v", poll, err)
					}
					if math.Abs(v.Today-2.05) > 1e-4 {
						t.Fatalf("poll %d Today want $2.05, got $%.4f", poll, v.Today)
					}
					rec := v.Ledger.Pods["vast:993800"]
					if gotLife := rec.dollarsBetween(startOfDay(day1), day2); math.Abs(gotLife-4.10) > 1e-4 {
						t.Fatalf("poll %d lifetime want $4.10, got $%.4f", poll, gotLife)
					}
					if len(rec.TransferCharges) != 2 {
						t.Fatalf("poll %d expected 2 repaired dated transfer_charges entries (Day1+Day2), got %+v", poll, rec.TransferCharges)
					}
				}
				rented, err := cmdUpRentals(context.Background(), f, 1)
				if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rented) != 0 || rentCalls.Load() != 0 {
					t.Fatalf("%s must block create under $1 cap: rented=%d calls=%d err=%v", tc.name, len(rented), rentCalls.Load(), err)
				}
			})
		}
	})

	t.Run("p1_2_materialized_pending_rent_examiner_reconciles_invoice_at_worker_admission", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-30 * time.Minute)
		var rentCalls atomic.Int32
		var listFail atomic.Bool

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		owner := loadOrCreateExaminerOwner(f.o.Home)
		resLabel := examinerLabelPrefix + "-" + owner + "-s3-o00038-mat0001"
		// Pre-create state written before RentExaminer: PendingRent=true, ReservedLabel set, NO InstanceID!
		if err := writeExaminerState(f.o.Home, &examinerState{
			PendingRent:       true,
			ReservedLabel:     resLabel,
			RoundID:           "s3-o00038",
			APIKey:            "k-mat",
			CertPEM:           "cert",
			Price:             0.60,
			TransferDollars:   0.30,
			TransferEstimated: true,
			Created:           created,
			ObservedLiveAt:    created,
		}); err != nil {
			t.Fatal(err)
		}

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if listFail.Load() {
					w.WriteHeader(http.StatusServiceUnavailable)
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":772,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0.01,"start_date":%d}],"next_token":null}`,
					resLabel, created.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-772","items":[{"type":"bwd","amount":2.00}]}]}`,
					t0.Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773802,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883802}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		f.markets = []Market{vm}
		f.examiner = nil // Separate CLI process!
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("separate-CLI look with materialized PendingRent: %v", err)
		}
		if math.Abs(v.Today-2.30) > 1e-4 {
			t.Fatalf("materialized PendingRent (instance 772) MUST report $2.30, got $%.4f", v.Today)
		}
		rented, err := cmdUpRentals(context.Background(), f, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rented) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("materialized PendingRent $2.00 invoice must block worker create under $1 cap: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
		}

		// If Vast listing fails while a fresh PendingRent is still unresolved (never seen in any listing),
		// refreshStaleDatedCharges MUST defer RunPod create!
		listFail.Store(true)
		rp2, st2 := newFakeRunPod(t), newFakeStet(t)
		f2, _ := testFleet(t, rp2, st2, 2)
		if err := writeExaminerState(f2.o.Home, &examinerState{
			PendingRent:       true,
			ReservedLabel:     resLabel,
			RoundID:           "s3-o00038",
			APIKey:            "k-mat",
			CertPEM:           "cert",
			Price:             0.60,
			TransferDollars:   0.30,
			TransferEstimated: true,
			Created:           created,
			ObservedLiveAt:    created,
		}); err != nil {
			t.Fatal(err)
		}
		f2.o.Cloud = "COMMUNITY"
		f2.o.MaxWorkers = 4
		f2.o.MaxHourly = 5.0
		f2.o.DailyBudget = 1.00
		f2.now = func() time.Time { return t0 }
		f2.markets = []Market{f2.markets[0], vm} // RunPod + Vast (Vast listing 503!)
		if err := (&Arming{Armed: map[string]Armed{"runpod": {At: 1}, "vast": {At: 1}}}).save(f2.o.Home); err != nil {
			t.Fatal(err)
		}
		rentedUnk, err := cmdUpRentals(context.Background(), f2, 1)
		if err != nil {
			t.Fatalf("unreconcilable PendingRent cmdUpRentals unexpected err: %v", err)
		}
		if len(rentedUnk) != 0 || len(rp2.created) != 0 {
			t.Fatalf("unreconcilable PendingRent with failing Vast listing must defer RunPod create: rented=%d rp=%d", len(rentedUnk), len(rp2.created))
		}
	})

	t.Run("p1_3_missing_vast_credential_defers_runpod_create_under_daily_budget", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-30 * time.Minute)

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2) // RunPod-only CLI: NO Vast client!
		f.o.Cloud = "COMMUNITY"
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		f.now = func() time.Time { return t0 }
		owner := loadOrCreateExaminerOwner(f.o.Home)
		exLbl := examinerLabelPrefix + "-" + owner + "-s3-o00038-nocred"
		if err := writeExaminerState(f.o.Home, &examinerState{
			InstanceID:        "993801",
			ReservedLabel:     exLbl,
			RoundID:           "s3-o00038",
			APIKey:            "k-nc",
			CertPEM:           "cert",
			Price:             0.60,
			TransferDollars:   0.30,
			TransferEstimated: true,
			Created:           created,
			ObservedLiveAt:    t0,
		}); err != nil {
			t.Fatal(err)
		}
		if err := (&Arming{Armed: map[string]Armed{"runpod": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		// 1. RunPod-only CLI with active Vast examiner in examiner.json MUST defer RunPod RTX 3080 Ti create!
		rented, err := cmdUpRentals(context.Background(), f, 1)
		if err != nil {
			t.Fatalf("RunPod-only cmdUpRentals with active Vast examiner: %v", err)
		}
		if len(rented) != 0 || len(rp.created) != 0 {
			t.Fatalf("removing Vast credential must NOT bypass --daily-budget on RunPod! rented=%d rp.created=%d", len(rented), len(rp.created))
		}

		// 2. Also verify owned retired Vast contract in spent.jsonl (no examiner.json) defers RunPod-only CLI!
		rp2, st2 := newFakeRunPod(t), newFakeStet(t)
		f2, _ := testFleet(t, rp2, st2, 2)
		f2.o.Cloud = "COMMUNITY"
		f2.o.MaxWorkers = 4
		f2.o.MaxHourly = 5.0
		f2.o.DailyBudget = 1.00
		f2.now = func() time.Time { return t0 }
		if _, err := appendSpendRecord(f2.spentLog(), podRecord{
			ID: "993809", Market: "vast", Handle: f2.keys[0].Handle, GPU: "RTX 4090",
			Cost: 0.20, Start: created, Alive: t0, End: t0,
		}, false); err != nil {
			t.Fatal(err)
		}
		if err := (&Arming{Armed: map[string]Armed{"runpod": {At: 1}}}).save(f2.o.Home); err != nil {
			t.Fatal(err)
		}
		rented2, err := cmdUpRentals(context.Background(), f2, 1)
		if err != nil || len(rented2) != 0 || len(rp2.created) != 0 {
			t.Fatalf("recent retired Vast contract without Vast client must defer RunPod create: rented=%d rp=%d err=%v", len(rented2), len(rp2.created), err)
		}

		// 3. Restoring Vast client with $0.00 invoice ($0.60 < $1.00) allows RunPod create; $2.00 blocks it!
		var vastCharge atomic.Int64 // cents
		vastCharge.Store(200)
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993801,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0.01,"start_date":%d}],"next_token":null}`,
					exLbl, created.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if c := vastCharge.Load(); c > 0 {
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993801","items":[{"type":"bwd","amount":%.2f}]}]}`, t0.Unix(), float64(c)/100.0)))
					return
				}
				_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.markets = append(f.markets, vm)
		rentedBlocked, err := cmdUpRentals(context.Background(), f, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rentedBlocked) != 0 || len(rp.created) != 0 {
			t.Fatalf("restored Vast client with $2.00 invoice must report $2.30 and block RunPod create: rented=%d rp=%d err=%v", len(rentedBlocked), len(rp.created), err)
		}
		// Reset cache with $0.00 invoice -> $0.60 < $1.00 allows RunPod create!
		f3, _ := testFleet(t, rp, st, 2)
		f3.o.Home = f.o.Home
		f3.o.Cloud = "COMMUNITY"
		f3.o.MaxWorkers = 4
		f3.o.MaxHourly = 5.0
		f3.o.DailyBudget = 1.00
		f3.now = func() time.Time { return t0 }
		f3.markets = append(f3.markets, vm)
		_ = os.Remove(filepath.Join(f3.o.Home, "fleet.json"))
		vastCharge.Store(0)
		rentedOK, err := cmdUpRentals(context.Background(), f3, 1)
		if err != nil || len(rentedOK) != 1 || len(rp.created) != 1 {
			t.Fatalf("restored Vast client with verified $0 invoice ($0.60 < $1.00) should allow RunPod create: rented=%d rp=%d err=%v", len(rentedOK), len(rp.created), err)
		}
	})

	t.Run("p1_4_crash_during_post_delete_billing_and_midnight_delete_timestamp", func(t *testing.T) {
		// Part A: Owner-label-only examiner (NO prior examiner.json!) deleted, then controller
		// interrupted during post-delete billing wait, then restarted against same home & provider.
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-30 * time.Minute)
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		exLbl := examinerLabelPrefix + "-" + owner + "-s3-o00038-crash01"

		var deleted atomic.Bool
		var stallFirstCharges atomic.Bool
		stallFirstCharges.Store(true)
		inBilling := make(chan struct{}, 1)
		var rentCalls atomic.Int32

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993802,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0.01,"start_date":%d}],"next_token":null}`,
					exLbl, created.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993802/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if stallFirstCharges.CompareAndSwap(true, false) {
					select {
					case inBilling <- struct{}{}:
					default:
					}
					<-r.Context().Done()
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993802","items":[{"type":"bwd","amount":2.00}]}]}`,
					t0.Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773802,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883802}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex1 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return t0 }, nil, false)
		ex1.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }

		// Simulate abrupt interruption (context cancelled) while waiting inside post-delete billing!
		// Note: we simulate hard process death by snapshotting examiner.json RIGHT when billing starts
		// and restoring it into a fresh crashHome so post-cancel cleanup doesn't even run!
		ctx1, cancel1 := context.WithCancel(context.Background())
		done1 := make(chan error, 1)
		go func() {
			done1 <- ex1.Reconcile(ctx1, &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 1.00})
		}()
		<-inBilling
		// Snapshot disk state AT THE EXACT MOMENT the process is stuck in post-delete billing (SIGKILL simulation!).
		crashHome := t.TempDir()
		ownerBytes, err := os.ReadFile(filepath.Join(home, "examiner-owner"))
		if err != nil {
			t.Fatalf("read examiner-owner: %v", err)
		}
		if err := os.WriteFile(filepath.Join(crashHome, "examiner-owner"), ownerBytes, 0o600); err != nil {
			t.Fatal(err)
		}
		exJSON, err := os.ReadFile(filepath.Join(home, "examiner.json"))
		if err != nil {
			t.Fatalf("examiner.json MUST already be durably persisted with PendingSpends before post-delete billing! err=%v", err)
		}
		if err := os.WriteFile(filepath.Join(crashHome, "examiner.json"), exJSON, 0o600); err != nil {
			t.Fatal(err)
		}
		cancel1()
		<-done1

		// Verify recovered fleet against crashHome (exact SIGKILL snapshot, 0 spent.jsonl rows yet,
		// Vast no longer lists 993802, Vast still returns $2.00 invoice for 993802):
		// 1) Separate CLI `up 1` BEFORE controller restart already sees $2.30 and blocks!
		rpRec, stRec := newFakeRunPod(t), newFakeStet(t)
		fRec, _ := testFleet(t, rpRec, stRec, 2)
		fRec.o.Home = crashHome
		fRec.now = func() time.Time { return t0 }
		fRec.o.MaxWorkers = 4
		fRec.o.MaxHourly = 5.0
		fRec.o.DailyBudget = 1.00
		fRec.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(crashHome); err != nil {
			t.Fatal(err)
		}
		vPre, err := fRec.look(context.Background())
		if err != nil {
			t.Fatalf("recovered CLI look before examiner restart: %v", err)
		}
		if math.Abs(vPre.Today-2.30) > 1e-4 {
			t.Fatalf("recovered fleet before controller restart want $2.30, got $%.4f", vPre.Today)
		}
		// 2) Restarted examiner controller reconciles $2.00 invoice and archives EXACTLY ONE terminal row!
		ex2 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, crashHome, vm, func() time.Time { return t0 }, nil, false)
		ex2.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(crashHome, "spent.jsonl"), rec) }
		if err := ex2.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 1.00}); err != nil {
			t.Fatalf("restarted ex2.Reconcile: %v", err)
		}
		sumCrash, err := readSpentFile(filepath.Join(crashHome, "spent.jsonl"))
		if err != nil || len(sumCrash.records) != 1 {
			t.Fatalf("restarted controller MUST archive 1 terminal row into spent.jsonl: len=%d err=%v", len(sumCrash.records), err)
		}
		if gotRow := sumCrash.records[0].dollarsBetween(startOfDay(t0), t0); math.Abs(gotRow-2.30) > 1e-4 {
			t.Fatalf("archived recovered row want $2.30, got $%.4f", gotRow)
		}
		vPost, err := fRec.look(context.Background())
		if err != nil || math.Abs(vPost.Today-2.30) > 1e-4 {
			t.Fatalf("post-recovery fleet look want $2.30, got $%.4f err=%v", vPost.Today, err)
		}
		rentedRec, err := cmdUpRentals(context.Background(), fRec, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rentedRec) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("recovered fleet MUST block create under $1 cap: rented=%d calls=%d err=%v", len(rentedRec), rentCalls.Load(), err)
		}

		// Part B: DELETE acknowledged at 23:59:50 UTC followed by 45s billing read (finishing 00:00:35 UTC)
		// MUST archive End=23:59:50 UTC with $0.00 next-day compute!
		day1End := time.Date(2026, 11, 27, 23, 59, 50, 0, time.UTC)
		day1Start := time.Date(2026, 11, 27, 23, 30, 0, 0, time.UTC)
		day2After := time.Date(2026, 11, 28, 0, 0, 35, 0, time.UTC)
		clkMid := newTestClock(day1End)
		midHome := t.TempDir()
		midOwner := loadOrCreateExaminerOwner(midHome)
		midLbl := examinerLabelPrefix + "-" + midOwner + "-s3-o00038-mid0001"
		var midDeleted atomic.Bool
		midSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if midDeleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993803,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					midLbl, day1Start.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993803/":
				midDeleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				// Simulate 45-second billing read crossing UTC midnight!
				if clkMid.Now().Before(day2After) {
					clkMid.Advance(45 * time.Second)
				}
				sf := r.URL.Query().Get("select_filters")
				if strings.Contains(sf, strconv.FormatInt(startOfDay(day1End).Unix(), 10)) {
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993803","items":[{"type":"bwd","amount":2.00}]}]}`,
						startOfDay(day1End).Unix(),
					)))
					return
				}
				_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer midSrv.Close()
		vmMid := newVast(midSrv.URL, "vast-key")
		vmMid.a.sleep = func(context.Context, time.Duration) error { return nil }
		exMid := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, midHome, vmMid, clkMid.Now, nil, false)
		exMid.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(midHome, "spent.jsonl"), rec) }
		if err := exMid.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 50.0}); err != nil {
			t.Fatalf("midnight teardown reconcile: %v", err)
		}
		sumMid, err := readSpentFile(filepath.Join(midHome, "spent.jsonl"))
		if err != nil || len(sumMid.records) != 1 {
			t.Fatalf("midnight spent.jsonl: len=%d err=%v", len(sumMid.records), err)
		}
		recMid := sumMid.records[0]
		if !recMid.End.Equal(day1End) {
			t.Fatalf("terminal End timestamp drifted across midnight billing wait: want %s, got %s", day1End.Format(time.RFC3339), recMid.End.Format(time.RFC3339))
		}
		if gotDay2 := recMid.dollarsBetween(startOfDay(day2After), day2After); gotDay2 > 1e-6 {
			t.Fatalf("next-day compute leaked from slow billing wait: want $0.00, got $%.6f", gotDay2)
		}
		wantDay1 := (day1End.Sub(day1Start).Hours() * 0.60) + 2.00
		if gotDay1 := recMid.dollarsBetween(startOfDay(day1End), startOfDay(day2After).Add(-time.Nanosecond)); math.Abs(gotDay1-wantDay1) > 1e-4 {
			t.Fatalf("Day 1 compute+bandwidth want $%.4f, got $%.4f", wantDay1, gotDay1)
		}
	})

	t.Run("p1_5_per_day_billing_completeness_404_retains_today_and_429_yesterday_allows_today", func(t *testing.T) {
		day1 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 11, 28, 5, 0, 0, 0, time.UTC) // 5h @ $0.05/h = $0.25 compute today!
		d1s, d2s := startOfDay(day1).Unix(), startOfDay(day2).Unix()

		// Part A: Today returns $2.00, yesterday returns 404 -> MUST keep today's $2.00 ($2.25) and block!
		var rentCallsA atomic.Int32
		rpA, stA := newFakeRunPod(t), newFakeStet(t)
		fA, _ := testFleet(t, rpA, stA, 2)
		handleA := fA.keys[0].Handle
		srvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993804,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					handleA, day1.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				sf := r.URL.Query().Get("select_filters")
				if strings.Contains(sf, strconv.FormatInt(d2s, 10)) {
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993804","items":[{"type":"bwd","amount":2.00}]}]}`, d2s)))
					return
				}
				w.WriteHeader(http.StatusNotFound)
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773804,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCallsA.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883804}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srvA.Close()
		vmA := newVast(srvA.URL, "vast-key")
		vmA.a.sleep = func(context.Context, time.Duration) error { return nil }
		fA.now = func() time.Time { return day2 }
		fA.o.MaxWorkers = 4
		fA.o.MaxHourly = 5.0
		fA.o.DailyBudget = 1.00
		fA.markets = []Market{vmA}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fA.o.Home); err != nil {
			t.Fatal(err)
		}
		vA, err := fA.look(context.Background())
		if err != nil {
			t.Fatalf("Part A look: %v", err)
		}
		if math.Abs(vA.Today-2.25) > 1e-4 {
			t.Fatalf("yesterday 404 erased today's $2.00! want $2.25, got $%.4f", vA.Today)
		}
		rentedA, err := cmdUpRentals(context.Background(), fA, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rentedA) != 0 || rentCallsA.Load() != 0 {
			t.Fatalf("Part A today $2.00 + yesterday 404 must block create: rented=%d calls=%d err=%v", len(rentedA), rentCallsA.Load(), err)
		}

		// Part B: Today succeeds ($0 bwd -> $0.25 compute), yesterday returns 429 -> MUST allow create!
		// And when yesterday recovers on the next poll ($1.50), yesterday's charge is picked up cleanly!
		var yest429 atomic.Bool
		yest429.Store(true)
		var rentCallsB atomic.Int32
		rpB, stB := newFakeRunPod(t), newFakeStet(t)
		fB, _ := testFleet(t, rpB, stB, 2)
		handleB := fB.keys[0].Handle
		srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993805,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					handleB, day1.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				sf := r.URL.Query().Get("select_filters")
				if strings.Contains(sf, strconv.FormatInt(d2s, 10)) {
					_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
					return
				}
				if strings.Contains(sf, strconv.FormatInt(d1s, 10)) {
					if yest429.Load() {
						w.Header().Set("Retry-After", "60")
						w.WriteHeader(http.StatusTooManyRequests)
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993805","items":[{"type":"bwd","amount":1.50}]}]}`, d1s)))
					return
				}
				_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773805,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCallsB.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883805}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srvB.Close()
		vmB := newVast(srvB.URL, "vast-key")
		vmB.a.sleep = func(context.Context, time.Duration) error { return nil }
		fB.now = func() time.Time { return day2 }
		fB.o.MaxWorkers = 4
		fB.o.MaxHourly = 5.0
		fB.o.DailyBudget = 1.00
		fB.markets = []Market{vmB}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fB.o.Home); err != nil {
			t.Fatal(err)
		}
		rentedB, err := cmdUpRentals(context.Background(), fB, 1)
		if err != nil {
			t.Fatalf("Part B cmdUpRentals: %v", err)
		}
		if len(rentedB) != 1 || rentCallsB.Load() != 1 {
			t.Fatalf("yesterday 429 MUST NOT block admission when today succeeded ($0.25 < $1.00): rented=%d calls=%d", len(rentedB), rentCallsB.Load())
		}
		// Historical recovery: next poll reconciles yesterday's $1.50 onto Day 1 without inflating Day 2!
		yest429.Store(false)
		vRec, err := fB.look(context.Background())
		if err != nil {
			t.Fatalf("Part B historical recovery look: %v", err)
		}
		recB := vRec.Ledger.Pods["vast:993805"]
		if recB == nil {
			t.Fatalf("expected pod vast:993805 in ledger")
		}
		if gotD1 := recB.dollarsBetween(startOfDay(day1), startOfDay(day2).Add(-time.Nanosecond)); math.Abs(gotD1-1.55) > 1e-4 {
			t.Fatalf("historical recovery Day 1 want $1.55 ($0.05 compute + $1.50 bwd), got $%.4f", gotD1)
		}
		if gotD2 := recB.dollarsBetween(startOfDay(day2), day2); math.Abs(gotD2-0.25) > 1e-4 {
			t.Fatalf("historical recovery Day 2 want $0.25, got $%.4f", gotD2)
		}
	})

	t.Run("gate4_r38_pendingrent_crash_new_contract_freshness_midnight_and_pagination", func(t *testing.T) {
		t.Run("p1_1_pendingrent_crash_teardown_no_double_count_and_no_deadlock", func(t *testing.T) {
			base := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			home := t.TempDir()
			owner := loadOrCreateExaminerOwner(home)
			resLabel := examinerLabelPrefix + "-" + owner + "-r1-aaaa1111"
			initSt := examinerState{
				PendingRent:   true,
				ReservedLabel: resLabel,
				RoundID:       "r1",
				Created:       base.Add(-10 * time.Minute),
				Price:         0.40,
				APIKey:        "secret-key",
				CertPEM:       "dummy-cert",
			}
			if err := writeExaminerState(home, &initSt); err != nil {
				t.Fatal(err)
			}
			prov := &fakeExaminerProv{}
			ex := newExaminer(ExaminerConfig{
				Addr:     "127.0.0.1:0",
				Model:    "test-model",
				MaxPrice: 1.50,
				Timeout:  time.Hour,
			}, home, prov, func() time.Time { return base }, nil, false)
			ex.onSpent = func(r podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), r) }
			if err := ex.reloadState(true); err != nil {
				t.Fatal(err)
			}
			saved := initSt
			inst := ExaminerInstance{
				ID:      "772",
				Label:   resLabel,
				State:   "running",
				Price:   0.40,
				Created: base.Add(-10 * time.Minute),
			}
			// Simulate crash immediately after ensureClosingTracked + EndExaminer("772") succeeded,
			// before recordClosingPending runs: PendingRent MUST be promoted to InstanceID="772".
			ex.ensureClosingTracked(inst, &saved, true, false, base, nil)
			onDisk, err := readExaminerStateErr(home)
			if err != nil {
				t.Fatalf("readExaminerStateErr: %v", err)
			}
			if onDisk.InstanceID != "772" || onDisk.PendingRent || onDisk.ReservedLabel != "" {
				t.Fatalf("expected atomic PendingRent promotion in ensureClosingTracked, got %+v", *onDisk)
			}
			if len(onDisk.Unresolved) != 1 || onDisk.Unresolved[0].ID != "772" {
				t.Fatalf("expected Unresolved=[772], got %+v", onDisk.Unresolved)
			}
			live, hourly, _ := snapshotFromState(*onDisk, home, base, time.Hour, 1.50)
			if live != 1 || math.Abs(hourly-0.40) > 1e-6 {
				t.Fatalf("crash after ensureClosingTracked must count 1x (not 2x): live=%d hourly=%.4f", live, hourly)
			}
			// Restart in Case 2 with instance 772 gone from Vast listing: MUST confirm ended, archive 1 row, and clear state!
			ex2 := newExaminer(ExaminerConfig{
				Addr:     "127.0.0.1:0",
				Model:    "test-model",
				MaxPrice: 1.50,
				Timeout:  time.Hour,
			}, home, prov, func() time.Time { return base.Add(time.Minute) }, nil, false)
			ex2.onSpent = func(r podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), r) }
			work := &Work{Rounds: []WorkRound{{ID: "r2", ExamAt: 0}}}
			if err := ex2.Reconcile(context.Background(), work, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0}); err != nil {
				t.Fatalf("restart Reconcile: %v", err)
			}
			afterSt, err := readExaminerStateErr(home)
			if err != nil {
				t.Fatalf("post-restart readExaminerStateErr: %v", err)
			}
			if afterSt != nil && (afterSt.InstanceID != "" || afterSt.PendingRent || len(afterSt.Unresolved) != 0 || len(afterSt.PendingSpends) != 0) {
				t.Fatalf("expected clean examiner.json after restart recovery, got %+v", *afterSt)
			}
			if !spentHasExaminer(home, "772") {
				t.Fatalf("expected contract 772 archived in spent.jsonl after restart recovery")
			}

			// Defense-in-depth: pre-fix crash state on disk (BOTH PendingRent AND Unresolved=[772])
			// MUST ALSO recover cleanly without deadlocking!
			home2 := t.TempDir()
			owner2 := loadOrCreateExaminerOwner(home2)
			resLabel2 := examinerLabelPrefix + "-" + owner2 + "-r1-aaaa1111"
			inst2 := inst
			inst2.Label = resLabel2
			legacyCrash := examinerState{
				PendingRent:   true,
				ReservedLabel: resLabel2,
				RoundID:       "r1",
				Created:       base.Add(-10 * time.Minute),
				Price:         0.40,
				Unresolved:    []ExaminerInstance{inst2},
			}
			if err := writeExaminerState(home2, &legacyCrash); err != nil {
				t.Fatal(err)
			}
			ex3 := newExaminer(ExaminerConfig{
				Addr:     "127.0.0.1:0",
				Model:    "test-model",
				MaxPrice: 1.50,
				Timeout:  time.Hour,
			}, home2, prov, func() time.Time { return base.Add(2 * time.Minute) }, nil, false)
			ex3.onSpent = func(r podRecord) error { return appendExaminerSpend(filepath.Join(home2, "spent.jsonl"), r) }
			if err := ex3.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r2", ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0}); err != nil {
				t.Fatalf("legacy crash Reconcile: %v", err)
			}
			afterLegacy, err := readExaminerStateErr(home2)
			if err != nil {
				t.Fatalf("post-legacy readExaminerStateErr: %v", err)
			}
			if afterLegacy != nil && (afterLegacy.PendingRent || afterLegacy.ReservedLabel != "" || len(afterLegacy.Unresolved) != 0) {
				t.Fatalf("defense-in-depth failed to clear PendingRent on legacy crash state: %+v", *afterLegacy)
			}
			if !spentHasExaminer(home2, "772") {
				t.Fatalf("expected legacy crash contract 772 archived in spent.jsonl")
			}
		})

		t.Run("p1_2_materialized_pendingrent_within_30s_ttl_invalidates_billing_cache", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			dayTS := startOfDay(t0).Unix()
			resLabel := examinerLabelPrefix + "-owner38g4p2-r2-bbbb2222"

			var materialized atomic.Bool
			var charges503 atomic.Bool
			var chargesCalls atomic.Int32
			var rentCalls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					if !materialized.Load() {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":7720,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.40,"dph_total":0.40,"disk_space":120,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						resLabel, t0.Add(-5*time.Minute).Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					chargesCalls.Add(1)
					if charges503.Load() {
						w.WriteHeader(http.StatusServiceUnavailable)
						return
					}
					if materialized.Load() {
						_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-7720","items":[{"type":"bwd","amount":2.00}]}]}`, dayTS)))
						return
					}
					_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[{"id":773899,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":883899}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()

			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			vm := newVast(srv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			curNow := t0
			f.now = func() time.Time { return curNow }
			f.o.MaxWorkers = 4
			f.o.MaxHourly = 5.0
			f.o.DailyBudget = 1.00
			f.markets = []Market{vm}
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}
			exSt := examinerState{
				PendingRent:   true,
				ReservedLabel: resLabel,
				Created:       t0.Add(-5 * time.Minute),
				Price:         0.40,
			}
			if err := writeExaminerState(f.o.Home, &exSt); err != nil {
				t.Fatal(err)
			}
			// Initial look at t0 while PendingRent has not materialized yet -> caches chargesSyncedAt["vast"] = t0.
			v0, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("initial look: %v", err)
			}
			if chargesCalls.Load() != 1 {
				t.Fatalf("expected 1 initial charges call, got %d", chargesCalls.Load())
			}
			// 5s later (< 30s billingStaleAfter), PendingRent materializes as contract 7720!
			// First with billing 503: MUST invalidate chargesSyncedAt and fail CLOSED!
			materialized.Store(true)
			charges503.Store(true)
			curNow = t0.Add(5 * time.Second)
			err = f.refreshStaleDatedCharges(context.Background(), v0.Ledger, nil, curNow)
			var covErr *billingCoverageError
			if !errors.As(err, &covErr) {
				t.Fatalf("materialized PendingRent within 30s TTL during 503 MUST fail closed with billingCoverageError, got %v", err)
			}
			if chargesCalls.Load() < 2 {
				t.Fatalf("expected billing re-query for newly materialized contract 7720, got %d calls", chargesCalls.Load())
			}
			// Now billing recovers with $2.00 for contract 7720 (still < 30s from t0!):
			// MUST fetch $2.00 and block creation under --daily-budget 1.00!
			charges503.Store(false)
			curNow = t0.Add(6 * time.Second)
			if err := f.refreshStaleDatedCharges(context.Background(), v0.Ledger, nil, curNow); err != nil {
				t.Fatalf("refreshStaleDatedCharges after 503 recovery: %v", err)
			}
			gotSpent, err := f.currentSpentToday(context.Background(), v0)
			if err != nil {
				t.Fatalf("currentSpentToday after materialized contract sync: %v", err)
			}
			if gotSpent < 2.00 {
				t.Fatalf("expected currentSpentToday >= $2.00 after materialized contract sync, got $%.4f", gotSpent)
			}
			rented, err := cmdUpRentals(context.Background(), f, 1)
			if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rented) != 0 || rentCalls.Load() != 0 {
				t.Fatalf("expected daily budget block after materialized contract $2.00 invoice, rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
			}
		})

		t.Run("p2_3_standalone_midnight_rollover_during_post_teardown_billing", func(t *testing.T) {
			day1End := time.Date(2026, 11, 28, 23, 59, 55, 0, time.UTC)
			day2Start := time.Date(2026, 11, 29, 0, 0, 10, 0, time.UTC)
			d1s := startOfDay(day1End).Unix()

			var mu sync.Mutex
			clock := day1End
			nowFn := func() time.Time {
				mu.Lock()
				defer mu.Unlock()
				return clock
			}
			var rented atomic.Int32
			var chargesDates []string
			home := t.TempDir()
			owner := loadOrCreateExaminerOwner(home)
			initSt := examinerState{
				InstanceID: "7730",
				RoundID:    "r-day1",
				Created:    day1End.Add(-2 * time.Hour),
				Price:      0.10,
				APIKey:     "k1",
				CertPEM:    "c1",
			}
			if err := writeExaminerState(home, &initSt); err != nil {
				t.Fatal(err)
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":7730,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.10,"dph_total":0.10,"disk_space":120,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						examinerLabelPrefix+"-"+owner+"-r-day1-cccc3333", day1End.Add(-2*time.Hour).Unix(),
					)))
				case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/7730/":
					// Clock crosses UTC midnight right as DELETE completes!
					mu.Lock()
					clock = day2Start
					mu.Unlock()
					_, _ = w.Write([]byte(`{"success":true}`))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					sf := r.URL.Query().Get("select_filters")
					mu.Lock()
					chargesDates = append(chargesDates, sf)
					mu.Unlock()
					if strings.Contains(sf, strconv.FormatInt(d1s, 10)) {
						_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-7730","items":[{"type":"bwd","amount":2.00}]}]}`, d1s)))
						return
					}
					_, _ = w.Write([]byte(`{"success":true,"results":[]}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[{"id":997730,"gpu_name":"RTX 5090","num_gpus":1,"gpu_ram":32768,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.40,"dph_base":0.40,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.8,"direct_port_count":2}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rented.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":7731}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			vm := newVast(srv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			ex := newExaminer(ExaminerConfig{
				Addr:     "127.0.0.1:0",
				Model:    "test-model",
				MaxPrice: 1.50,
				Timeout:  time.Hour,
			}, home, vm, nowFn, nil, false)
			ex.onSpent = func(r podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), r) }
			_, _, preAcc := snapshotFromState(initSt, home, day1End, time.Hour, 1.50)
			err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r-day2", ExamAt: 0}}}, ExaminerBudget{
				MaxWorkers:  2,
				MaxHourly:   5.0,
				DailyBudget: 1.00,
				SpentToday:  preAcc,
			})
			if err != nil {
				t.Fatalf("midnight rollover Reconcile: %v", err)
			}
			if rented.Load() != 1 {
				t.Fatalf("Day 1 $2.00 charge MUST NOT block Day 2 rental after midnight rollover: rented=%d", rented.Load())
			}
		})

		t.Run("p2_4_standalone_flushed_pending_spends_fails_closed_on_503", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			home := t.TempDir()
			_ = loadOrCreateExaminerOwner(home)
			initSt := examinerState{
				PendingSpends: []podRecord{{
					ID:     "7740",
					Market: "vast",
					For:    "examiner",
					Cost:   0.10,
					Start:  t0.Add(-10 * time.Minute),
					End:    t0.Add(-5 * time.Minute),
				}},
			}
			if err := writeExaminerState(home, &initSt); err != nil {
				t.Fatal(err)
			}
			var rented atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					w.WriteHeader(http.StatusServiceUnavailable)
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[{"id":997740,"gpu_name":"RTX 5090","num_gpus":1,"gpu_ram":32768,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.40,"dph_base":0.40,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.8,"direct_port_count":2}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rented.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":7741}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			vm := newVast(srv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			ex := newExaminer(ExaminerConfig{
				Addr:     "127.0.0.1:0",
				Model:    "test-model",
				MaxPrice: 1.50,
				Timeout:  time.Hour,
			}, home, vm, func() time.Time { return t0 }, nil, false)
			ex.onSpent = func(r podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), r) }
			err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r-p24", ExamAt: 0}}}, ExaminerBudget{
				MaxWorkers:  2,
				MaxHourly:   5.0,
				DailyBudget: 10.00,
			})
			var covErr *billingCoverageError
			if !errors.As(err, &covErr) || rented.Load() != 0 {
				t.Fatalf("flushed PendingSpends during 503 MUST fail closed with billingCoverageError: err=%v rented=%d", err, rented.Load())
			}
		})

		t.Run("p2_5_dollars_between_clock_skew_and_p3_2_pagination_and_p3_3_merge_state", func(t *testing.T) {
			// P2 #5: dollarsBetween on 31016d2 ledger with provider-ahead clock skew.
			dayStart := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
			startAhead := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			localTo := time.Date(2026, 11, 28, 11, 59, 30, 0, time.UTC)
			tsSkew := transferState{
				HasObserved:  true,
				DownObserved: true,
				Down:         2.00,
				Observed:     2.00,
				Dated:        map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
			}
			if got := tsSkew.dollarsBetween(0, true, startAhead, dayStart, localTo, false); math.Abs(got-2.00) > 1e-6 {
				t.Fatalf("dollarsBetween under provider-ahead clock skew want $2.00, got $%.4f", got)
			}

			// P3 #2: 50-page truncated Vast charges response marks day incomplete.
			var pageNum atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := pageNum.Add(1)
				_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[],"next_token":"tok-%d"}`, n)))
			}))
			defer srv.Close()
			vm := newVast(srv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			res, err := vm.TransferChargesDetailed(context.Background(), dayStart, dayStart.Add(time.Hour))
			if err == nil || !strings.Contains(err.Error(), "50 pages") {
				t.Fatalf("50-page truncation MUST return error, got err=%v", err)
			}
			if res.CompleteDays["2026-11-28"] || res.DayErrors["2026-11-28"] == nil {
				t.Fatalf("50-page truncation MUST leave CompleteDays[day]=false and populate DayErrors, got %+v", res)
			}

			// P3 #3: mergeState with non-empty other.Dated and otherEff == 0 on "starting" retains Dated.
			var dst transferState
			src := transferState{
				Dated: map[string]dayTransferCharge{"2026-11-28": {Down: 2.00}},
			}
			now := time.Date(2026, 11, 28, 12, 5, 0, 0, time.UTC)
			if !dst.mergeState(src, true, "starting", startAhead, now) {
				t.Fatalf("mergeState with other.Dated on starting MUST report changed=true")
			}
			if got := dst.dollarsBetween(0.50, true, startAhead, dayStart, now, false); math.Abs(got-2.00) > 1e-6 {
				t.Fatalf("mergeState starting other.Dated want $2.00, got $%.4f (dst=%+v)", got, dst)
			}
		})
	})
}

func TestReview39DurableLabelSecondExaminerRepairBalanceCursorAndUnwritableCheckpoint(t *testing.T) {
	t.Run("p1_1_omitted_pendingrent_listing_retains_persisted_invoice_same_process_and_restart", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-30 * time.Minute)
		var omitContract atomic.Bool
		var rentCalls atomic.Int32

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		owner := loadOrCreateExaminerOwner(f.o.Home)
		resLabel := examinerLabelPrefix + "-" + owner + "-s3-o00039-om0001"
		if err := writeExaminerState(f.o.Home, &examinerState{
			PendingRent:       true,
			ReservedLabel:     resLabel,
			RoundID:           "s3-o00039",
			APIKey:            "k-om",
			CertPEM:           "cert",
			Price:             0.60,
			TransferDollars:   0.30,
			TransferEstimated: true,
			Created:           created,
			ObservedLiveAt:    created,
		}); err != nil {
			t.Fatal(err)
		}

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if omitContract.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":772,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0.01,"start_date":%d}],"next_token":null}`,
					resLabel, created.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-772","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`,
					t0.Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773901,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883901}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.now = func() time.Time { return t0 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		f.markets = []Market{vm}
		f.examiner = nil
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		// Poll 1: Vast lists contract 772 -> $2.30 ($0.30 compute + $2.00 invoice) and persists label->ID + invoice to fleet.json.
		v1, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("Poll 1 look: %v", err)
		}
		if math.Abs(v1.Today-2.30) > 1e-4 {
			t.Fatalf("Poll 1 want $2.30, got $%.4f", v1.Today)
		}
		if v1.Ledger.ExaminerLabels[resLabel] != "772" {
			t.Fatalf("expected fleet.json ExaminerLabels[%q]=772, got %+v", resLabel, v1.Ledger.ExaminerLabels)
		}

		// Poll 2 (same process): Vast omits contract 772 from listing while billing still has $2.00 -> MUST still report $2.30 and block!
		omitContract.Store(true)
		v2, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("Poll 2 same-process look: %v", err)
		}
		if math.Abs(v2.Today-2.30) > 1e-4 {
			t.Fatalf("Poll 2 same-process omission dropped invoice! want $2.30, got $%.4f", v2.Today)
		}
		rented, err := cmdUpRentals(context.Background(), f, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rented) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("Poll 2 same-process MUST block create under $1 cap: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
		}

		// Poll 3 (fresh restarted Fleet process reading same Home): Vast STILL omits 772 -> MUST still report $2.30 and block!
		rp2, st2 := newFakeRunPod(t), newFakeStet(t)
		f2, _ := testFleet(t, rp2, st2, 2)
		f2.o.Home = f.o.Home
		f2.now = func() time.Time { return t0 }
		f2.o.MaxWorkers = 4
		f2.o.MaxHourly = 5.0
		f2.o.DailyBudget = 1.00
		f2.markets = []Market{vm}
		f2.examiner = nil
		v3, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("Poll 3 restarted look: %v", err)
		}
		if math.Abs(v3.Today-2.30) > 1e-4 {
			t.Fatalf("Poll 3 restarted omission dropped invoice! want $2.30, got $%.4f", v3.Today)
		}
		rented2, err := cmdUpRentals(context.Background(), f2, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rented2) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("Poll 3 restarted MUST block create under $1 cap: rented=%d calls=%d err=%v", len(rented2), rentCalls.Load(), err)
		}

		// Once retired in spent.jsonl and cleared from examiner.json, stale ExaminerLabels entry is pruned cleanly!
		if err := appendExaminerSpend(filepath.Join(f.o.Home, "spent.jsonl"), podRecord{
			ID: "772", Market: "vast", For: "examiner", Cost: 0.60, Start: created, End: t0,
		}); err != nil {
			t.Fatal(err)
		}
		_ = os.Remove(examinerStatePath(f.o.Home))
		v4, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("Poll 4 post-retirement look: %v", err)
		}
		if len(v4.Ledger.ExaminerLabels) != 0 {
			t.Fatalf("expected pruned ExaminerLabels after retirement, got %+v", v4.Ledger.ExaminerLabels)
		}
	})

	t.Run("p1_2_worker_cli_counts_second_owned_examiner_slot_rate_and_invoice_ignores_foreign", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-time.Hour) // 1h @ $0.60/h = $0.60 compute each!

		runScenario := func(t *testing.T, foreignSecond bool) (*View, int, error) {
			t.Helper()
			var rentCalls atomic.Int32
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 3)
			owner := loadOrCreateExaminerOwner(f.o.Home)
			lbl1 := examinerLabelPrefix + "-" + owner + "-s3-o00039-aaaa1111"
			secondOwner := owner
			if foreignSecond {
				secondOwner = "foreignowner"
			}
			lbl2 := examinerLabelPrefix + "-" + secondOwner + "-s3-o00040-bbbb2222"
			if err := writeExaminerState(f.o.Home, &examinerState{
				InstanceID:     "701",
				RoundID:        "s3-o00039",
				APIKey:         "k-1",
				CertPEM:        "cert-1",
				Price:          0.60,
				Created:        created,
				ObservedLiveAt: t0,
			}); err != nil {
				t.Fatal(err)
			}
			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[`+
							`{"id":701,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":120,"inet_down_cost":0,"start_date":%d},`+
							`{"id":702,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":120,"inet_down_cost":0,"start_date":%d}`+
							`],"next_token":null}`,
						lbl1, created.Unix(), lbl2, created.Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-702","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`,
						t0.Unix(),
					)))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[{"id":773902,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":883902}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.now = func() time.Time { return t0 }
			f.o.MaxWorkers = 2
			f.o.MaxHourly = 5.0
			f.o.DailyBudget = 1.00
			f.markets = []Market{vm}
			f.examiner = nil // Worker CLI!
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}
			v, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("look (foreign=%v): %v", foreignSecond, err)
			}
			_, upErr := cmdUpRentals(context.Background(), f, 1)
			return v, int(rentCalls.Load()), upErr
		}

		// Same deployment owner: MUST count 2 slots, $1.20/h, $3.20 today ($0.60 + $0.60 + $2.00), and block create!
		vOwned, callsOwned, errOwned := runScenario(t, false)
		if vOwned.ExaminerLive != 2 || math.Abs(vOwned.Hourly-1.20) > 1e-4 || math.Abs(vOwned.Today-3.20) > 1e-4 {
			t.Fatalf("second owned examiner must count 2 slots, $1.20/h, $3.20 today; got live=%d hourly=%.4f today=%.4f",
				vOwned.ExaminerLive, vOwned.Hourly, vOwned.Today)
		}
		if errOwned == nil || callsOwned != 0 {
			t.Fatalf("second owned examiner must block `up 1` under --max 2 --daily-budget 1: calls=%d err=%v", callsOwned, errOwned)
		}

		// Foreign deployment owner: MUST count ONLY 1 slot, $0.60/h, $0.60 today, and allow create!
		vForeign, callsForeign, errForeign := runScenario(t, true)
		if vForeign.ExaminerLive != 1 || math.Abs(vForeign.Hourly-0.60) > 1e-4 || math.Abs(vForeign.Today-0.60) > 1e-4 {
			t.Fatalf("foreign examiner must be ignored (1 slot, $0.60/h, $0.60 today); got live=%d hourly=%.4f today=%.4f",
				vForeign.ExaminerLive, vForeign.Hourly, vForeign.Today)
		}
		if errForeign != nil || callsForeign != 1 {
			t.Fatalf("foreign examiner must NOT block `up 1`: calls=%d err=%v", callsForeign, errForeign)
		}
	})

	t.Run("p1_3_repair_missing_nov28_invoice_uses_unallocated_balance_preserves_nov29_increase", func(t *testing.T) {
		nov27 := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC) // 1h on Nov 27 ($0.05) + 24h on Nov 28 ($1.20) + 1h on Nov 29 ($0.05) = $1.30 compute!
		nov28 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		nov29 := time.Date(2026, 11, 29, 1, 0, 0, 0, time.UTC)
		d27s, d28s := startOfDay(nov27).Unix(), startOfDay(nov28).Unix()

		// Exact sequence: $2 invoiced Nov 27 (edaaa08), $2 invoiced Nov 28 with missing Nov 28 history entry (31016d2),
		// then cumulative listing increase $4 -> $5 recorded on Nov 29 (e83a817).
		preUpgradePod := &podRecord{
			ID:                   "993903",
			Market:               "vast",
			Handle:               "worker-01",
			GPU:                  "RTX 4090",
			Cost:                 0.05,
			Start:                nov27,
			Alive:                nov29,
			Tracked:              true,
			TransferObserved:     true,
			ObservedTransferCost: 5.00,
			TransferDownObserved: true,
			ObservedTransferDown: 5.00,
			TransferCharges: []transferCharge{
				{At: nov27, Amount: 2.00, Dir: "down", Dated: false},
				{At: nov29, Amount: 1.00, Dir: "down", Dated: false},
			},
			DatedTransfer: map[string]dayTransferCharge{
				"2026-11-27": {Down: 2.00},
				"2026-11-28": {Down: 2.00},
			},
		}
		// Pre-poll dollarsBetween on Nov 29 MUST report $1.05 ($0.05 compute + $1.00 Nov 29 increase) and $6.30 lifetime!
		if gotNov29 := preUpgradePod.dollarsBetween(startOfDay(nov29), nov29); math.Abs(gotNov29-1.05) > 1e-4 {
			t.Fatalf("pre-poll Nov 29 want $1.05, got $%.4f", gotNov29)
		}
		if gotLife := preUpgradePod.dollarsBetween(startOfDay(nov27), nov29); math.Abs(gotLife-6.30) > 1e-4 {
			t.Fatalf("pre-poll lifetime want $6.30, got $%.4f", gotLife)
		}

		// Live fleet look + cmdUpRentals under --daily-budget 1.00 MUST report $1.05 on Nov 29 and BLOCK create!
		var rentCalls atomic.Int32
		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		preUpgradePod.Handle = f.keys[0].Handle
		if err := f.writeLedger(&ledger{
			Pods:    map[string]*podRecord{"vast:993903": preUpgradePod},
			Pending: map[string]*pendingRent{},
			DatedCharges: map[string]map[string]dayTransferCharge{
				"vast:993903": {
					"2026-11-27": {Down: 2.00},
					"2026-11-28": {Down: 2.00},
				},
			},
		}); err != nil {
			t.Fatal(err)
		}
		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				// Cumulative listing counter still reports $5.00 (50 GB @ $0.10/GB) on Nov 29!
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993903,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"disk_space":80,"inet_down_cost":0.10,"inet_down_billed":50.0,"start_date":%d}],"next_token":null}`,
					f.keys[0].Handle, nov27.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				sf := r.URL.Query().Get("select_filters")
				switch {
				case strings.Contains(sf, strconv.FormatInt(d27s, 10)):
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993903","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`, d27s)))
				case strings.Contains(sf, strconv.FormatInt(d28s, 10)):
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993903","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`, d28s)))
				default:
					_, _ = w.Write([]byte(`{"success":true,"results":[],"next_token":null}`))
				}
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773903,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883903}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()
		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.now = func() time.Time { return nov29 }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		f.markets = []Market{vm}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}
		v, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("post-upgrade look: %v", err)
		}
		if math.Abs(v.Today-1.05) > 1e-4 {
			t.Fatalf("post-upgrade Nov 29 MUST preserve $1.05 (not drop to $0.05), got $%.4f", v.Today)
		}
		rec := v.Ledger.Pods["vast:993903"]
		if gotLife := rec.dollarsBetween(startOfDay(nov27), nov29); math.Abs(gotLife-6.30) > 1e-4 {
			t.Fatalf("post-upgrade lifetime want $6.30, got $%.4f", gotLife)
		}
		rented, err := cmdUpRentals(context.Background(), f, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rented) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("post-upgrade Nov 29 $1.05 MUST block create under $1 cap: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
		}
	})

	t.Run("p2_4_vast_charges_envelope_and_cursor_validation_no_cycle_overcharge", func(t *testing.T) {
		day := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		dayStart := startOfDay(day)
		dayKey := dayStart.Format("2006-01-02")

		// A. Self-repeating nonempty cursor -> MUST mark day incomplete and block purchase!
		srvSelf := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Query().Get("after_token") == "" {
				_, _ = w.Write([]byte(`{"success":true,"results":[],"next_token":"stuck-1"}`))
				return
			}
			_, _ = w.Write([]byte(`{"success":true,"results":[],"next_token":"stuck-1"}`))
		}))
		defer srvSelf.Close()
		vmSelf := newVast(srvSelf.URL, "vast-key")
		vmSelf.a.sleep = func(context.Context, time.Duration) error { return nil }
		resSelf, errSelf := vmSelf.TransferChargesDetailed(context.Background(), dayStart, day)
		if errSelf == nil || resSelf.CompleteDays[dayKey] || resSelf.DayErrors[dayKey] == nil {
			t.Fatalf("self-repeating nonempty cursor MUST fail day: res=%+v err=%v", resSelf, errSelf)
		}

		// B. Two cursors pointing to each other (2-page cycle) -> MUST NOT accumulate $0.60 25 times ($15.00)!
		// Preserves verified unique $0.60 row ONCE, marks day incomplete, and after restart + healthy response shows $0.65 (not $15.05)!
		var cycleHealthy atomic.Bool
		var rentCallsB atomic.Int32
		rpB, stB := newFakeRunPod(t), newFakeStet(t)
		fB, _ := testFleet(t, rpB, stB, 2)
		handleB := fB.keys[0].Handle
		srvCycle := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993904,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.05,"dph_total":0.05,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					handleB, day.Add(-time.Hour).Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if cycleHealthy.Load() {
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993904","items":[{"type":"bwd","amount":0.60}]}],"next_token":null}`, dayStart.Unix())))
					return
				}
				switch r.URL.Query().Get("after_token") {
				case "", "cur-a":
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993904","items":[{"type":"bwd","amount":0.60}]}],"next_token":"cur-b"}`, dayStart.Unix())))
				default:
					_, _ = w.Write([]byte(`{"success":true,"results":[],"next_token":"cur-a"}`))
				}
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773904,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCallsB.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883904}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srvCycle.Close()
		vmCycle := newVast(srvCycle.URL, "vast-key")
		vmCycle.a.sleep = func(context.Context, time.Duration) error { return nil }
		fB.now = func() time.Time { return day }
		fB.o.MaxWorkers = 4
		fB.o.MaxHourly = 5.0
		fB.o.DailyBudget = 1.00
		fB.markets = []Market{vmCycle}
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fB.o.Home); err != nil {
			t.Fatal(err)
		}
		vCyc, err := fB.look(context.Background())
		if err != nil {
			t.Fatalf("cycle look: %v", err)
		}
		// Must preserve verified unique $0.60 ONCE ($0.65 total), NOT $15.05, and MUST defer create due to incomplete billing!
		if math.Abs(vCyc.Today-0.65) > 1e-4 {
			t.Fatalf("2-cursor cycle overcharged! want $0.65 ($0.05 compute + $0.60 once), got $%.4f", vCyc.Today)
		}
		if _, covCheckErr := fB.currentSpentToday(context.Background(), vCyc); covCheckErr == nil {
			t.Fatalf("incomplete 2-cursor cycle MUST report billingCoverageError in currentSpentToday")
		} else {
			var bcErr *billingCoverageError
			if !errors.As(covCheckErr, &bcErr) {
				t.Fatalf("expected billingCoverageError, got %v", covCheckErr)
			}
		}
		if rentedCyc, errCyc := cmdUpRentals(context.Background(), fB, 1); errCyc != nil || len(rentedCyc) != 0 || rentCallsB.Load() != 0 {
			t.Fatalf("incomplete 2-cursor cycle MUST defer create under $1 cap: rented=%d calls=%d err=%v", len(rentedCyc), rentCallsB.Load(), errCyc)
		}
		// After restart + healthy response: ledger MUST show $0.65 (not $15.05) and allow create!
		cycleHealthy.Store(true)
		rpB2, stB2 := newFakeRunPod(t), newFakeStet(t)
		fB2, _ := testFleet(t, rpB2, stB2, 2)
		fB2.o.Home = fB.o.Home
		fB2.now = func() time.Time { return day }
		fB2.o.MaxWorkers = 4
		fB2.o.MaxHourly = 5.0
		fB2.o.DailyBudget = 1.00
		fB2.markets = []Market{vmCycle}
		vRec, err := fB2.look(context.Background())
		if err != nil {
			t.Fatalf("recovered cycle look: %v", err)
		}
		if math.Abs(vRec.Today-0.65) > 1e-4 {
			t.Fatalf("recovered after 2-cursor cycle want $0.65 (no durable overcharge!), got $%.4f", vRec.Today)
		}
		if rentedOK, errOK := cmdUpRentals(context.Background(), fB2, 1); errOK != nil || len(rentedOK) != 1 || rentCallsB.Load() != 1 {
			t.Fatalf("healthy $0.65 < $1.00 after cycle recovery should allow create: rented=%d calls=%d err=%v", len(rentedOK), rentCallsB.Load(), errOK)
		}

		// C. HTTP 200 with success:false AND HTTP 204 empty body AND `{}` missing results MUST ALL fail day!
		for _, tc := range []struct {
			name   string
			status int
			body   string
		}{
			{"success_false", http.StatusOK, `{"success":false,"msg":"temporary failure","results":[]}`},
			{"http_204", http.StatusNoContent, ``},
			{"empty_200", http.StatusOK, ``},
			{"missing_results", http.StatusOK, `{"success":true}`},
			{"empty_string_next_token", http.StatusOK, `{"success":true,"results":[],"next_token":""}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.WriteHeader(tc.status)
					if tc.body != "" {
						_, _ = w.Write([]byte(tc.body))
					}
				}))
				defer srv.Close()
				vm := newVast(srv.URL, "vast-key")
				vm.a.sleep = func(context.Context, time.Duration) error { return nil }
				res, err := vm.TransferChargesDetailed(context.Background(), dayStart, day)
				if err == nil || res.Unsupported || res.CompleteDays[dayKey] || res.DayErrors[dayKey] == nil {
					t.Fatalf("%s MUST fail day (not empty complete / unsupported): res=%+v err=%v", tc.name, res, err)
				}
			})
		}
	})

	t.Run("p2_5_unwritable_dir_checkpoint_surfaces_error_and_preserves_terminal_row_in_spent_jsonl_before_billing", func(t *testing.T) {
		if os.Geteuid() == 0 {
			t.Skip("chmod 0500 directory check requires non-root user")
		}
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-30 * time.Minute)
		home := t.TempDir()
		owner := loadOrCreateExaminerOwner(home)
		exLbl := examinerLabelPrefix + "-" + owner + "-s3-o00039-rodir01"
		// Pre-create writable spent.jsonl inside home, then make home directory unwritable (0500)!
		spentPath := filepath.Join(home, "spent.jsonl")
		if err := os.WriteFile(spentPath, nil, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(home, 0o500); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(home, 0o700) })

		var deleted atomic.Bool
		var stallFirstCharges atomic.Bool
		stallFirstCharges.Store(true)
		inBilling := make(chan struct{}, 1)
		var rentCalls atomic.Int32

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				if deleted.Load() {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":993905,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0.01,"start_date":%d}],"next_token":null}`,
					exLbl, created.Unix(),
				)))
			case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/993905/":
				deleted.Store(true)
				_, _ = w.Write([]byte(`{"success":true}`))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				if stallFirstCharges.CompareAndSwap(true, false) {
					select {
					case inBilling <- struct{}{}:
					default:
					}
					<-r.Context().Done()
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-993905","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`,
					t0.Unix(),
				)))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":773905,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":883905}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		ex1 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vm, func() time.Time { return t0 }, nil, false)
		ex1.onSpent = func(rec podRecord) error { return appendExaminerSpend(spentPath, rec) }

		ctx1, cancel1 := context.WithCancel(context.Background())
		done1 := make(chan error, 1)
		go func() {
			done1 <- ex1.Reconcile(ctx1, &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 2.0, DailyBudget: 1.00})
		}()
		<-inBilling
		if !deleted.Load() {
			t.Fatalf("teardown MUST stay prompt even when fleet directory is unwritable")
		}
		// Snapshot spent.jsonl AT THE EXACT MOMENT billing starts (before cancel1!) — simulating SIGKILL!
		spentSnap, err := os.ReadFile(spentPath)
		if err != nil {
			t.Fatalf("read spent.jsonl snapshot: %v", err)
		}
		cancel1()
		recErr := <-done1
		if recErr == nil {
			t.Fatalf("Reconcile MUST surface checkpoint save failure when directory is unwritable")
		}
		// Restore into fresh writable crashHome (only owner + pre-billing spentSnap, NO examiner.json)!
		crashHome := t.TempDir()
		ownerBytes, err := os.ReadFile(filepath.Join(home, "examiner-owner"))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(crashHome, "examiner-owner"), ownerBytes, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(crashHome, "spent.jsonl"), spentSnap, 0o600); err != nil {
			t.Fatal(err)
		}
		if !spentHasExaminer(crashHome, "993905") {
			t.Fatalf("terminal row for 993905 MUST be preserved in writable spent.jsonl BEFORE waiting on billing! snap=%q", string(spentSnap))
		}
		rpRec, stRec := newFakeRunPod(t), newFakeStet(t)
		fRec, _ := testFleet(t, rpRec, stRec, 2)
		fRec.o.Home = crashHome
		fRec.now = func() time.Time { return t0 }
		fRec.o.MaxWorkers = 4
		fRec.o.MaxHourly = 5.0
		fRec.o.DailyBudget = 1.00
		fRec.markets = []Market{vm}
		fRec.examiner = nil
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(crashHome); err != nil {
			t.Fatal(err)
		}
		vRec, err := fRec.look(context.Background())
		if err != nil {
			t.Fatalf("restarted look after unwritable-dir crash: %v", err)
		}
		if math.Abs(vRec.Today-2.30) > 1e-4 {
			t.Fatalf("restarted fleet after unwritable-dir crash want $2.30 ($0.30 compute + $2.00 invoice), got $%.4f", vRec.Today)
		}
		rented, err := cmdUpRentals(context.Background(), fRec, 1)
		if err == nil || !strings.Contains(err.Error(), "daily budget") || len(rented) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("restarted fleet MUST block create under $1 cap: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
		}
	})

	t.Run("gate4_r39_durable_extra_examiners_per_dir_balance_cycle_staging_and_fallback", func(t *testing.T) {
		t.Run("g4_1_untracked_examiner_survives_omission_outage_and_confirmed_absence", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			created := t0.Add(-time.Hour)
			var listMode atomic.Int32   // 0=lists 702, 1=omits 702, 2=503 outage
			var lookupMode atomic.Int32 // 0=503 transient, 1=404 confirmed gone
			var rentCalls atomic.Int32

			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 3)
			owner := loadOrCreateExaminerOwner(f.o.Home)
			lbl2 := examinerLabelPrefix + "-" + owner + "-s3-o00039-extra702"

			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					switch listMode.Load() {
					case 0:
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"instances":[{"id":702,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":120,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
							lbl2, created.Unix(),
						)))
					case 1:
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					default:
						w.WriteHeader(http.StatusServiceUnavailable)
					}
				case r.Method == "GET" && r.URL.Path == "/api/v0/instances/702/":
					if lookupMode.Load() == 0 {
						w.WriteHeader(http.StatusServiceUnavailable)
						return
					}
					w.WriteHeader(http.StatusNotFound)
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					if listMode.Load() == 2 {
						w.WriteHeader(http.StatusServiceUnavailable)
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-702","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`,
						t0.Unix(),
					)))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[{"id":773911,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":883911}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.now = func() time.Time { return t0 }
			f.o.MaxWorkers = 4
			f.o.MaxHourly = 5.0
			f.o.DailyBudget = 1.00
			f.markets = []Market{vm}
			f.examiner = nil
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}, "runpod": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}

			// Tick 1: NO examiner.json at all; owned 702 listed -> persisted in l.Examiners + l.DatedCharges!
			v1, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("Tick 1 look: %v", err)
			}
			if v1.ExaminerLive != 1 || math.Abs(v1.Today-2.60) > 1e-4 || v1.Ledger.Examiners["702"] == nil {
				t.Fatalf("Tick 1 want live=1 today=$2.60 persisted Examiners[702], got live=%d today=%.4f examiners=%+v",
					v1.ExaminerLive, v1.Today, v1.Ledger.Examiners)
			}

			// Tick 2: Vast omits 702 from listing while Lookup fails 503 -> MUST retain slot + $2.60!
			listMode.Store(1)
			lookupMode.Store(0)
			v2, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("Tick 2 look: %v", err)
			}
			if v2.ExaminerLive != 1 || math.Abs(v2.Today-2.60) > 1e-4 {
				t.Fatalf("Tick 2 omission + 503 lookup dropped 702! want live=1 today=$2.60, got live=%d today=%.4f",
					v2.ExaminerLive, v2.Today)
			}

			// Tick 3: Fresh restarted CLI + Vast outage (RunPod armed!) -> MUST load l.Examiners[702] + $2.60 and block RunPod create!
			listMode.Store(2)
			rp2, st2 := newFakeRunPod(t), newFakeStet(t)
			f2, _ := testFleet(t, rp2, st2, 3)
			f2.o.Home = f.o.Home
			f2.o.Cloud = "COMMUNITY"
			f2.o.MaxWorkers = 4
			f2.o.MaxHourly = 5.0
			f2.o.DailyBudget = 1.00
			f2.now = func() time.Time { return t0 }
			f2.markets = []Market{f2.markets[0], vm}
			f2.examiner = nil
			v3, err := f2.look(context.Background())
			if err != nil {
				t.Fatalf("Tick 3 outage look: %v", err)
			}
			if v3.ExaminerLive != 1 || math.Abs(v3.Today-2.60) > 1e-4 {
				t.Fatalf("Tick 3 fresh CLI + Vast outage dropped 702! want live=1 today=$2.60, got live=%d today=%.4f",
					v3.ExaminerLive, v3.Today)
			}
			if rentedOut, errOut := cmdUpRentals(context.Background(), f2, 1); errOut == nil || len(rentedOut) != 0 || len(rp2.created) != 0 {
				t.Fatalf("Tick 3 outage MUST block RunPod create under $1 cap: rented=%d rp=%d err=%v", len(rentedOut), len(rp2.created), errOut)
			}

			// Tick 4: Confirmed 404 absence on Lookup -> retires 702 to spent.jsonl (0 ghost slots, STILL $2.60 today!).
			listMode.Store(1)
			lookupMode.Store(1)
			v4, err := f2.look(context.Background())
			if err != nil {
				t.Fatalf("Tick 4 confirmed-gone look: %v", err)
			}
			if v4.ExaminerLive != 0 || math.Abs(v4.Today-2.60) > 1e-4 || !spentHasExaminer(f.o.Home, "702") {
				t.Fatalf("Tick 4 confirmed absence want live=0 today=$2.60 in spent.jsonl, got live=%d today=%.4f inSpent=%v",
					v4.ExaminerLive, v4.Today, spentHasExaminer(f.o.Home, "702"))
			}
		})

		t.Run("g4_2_per_direction_unallocated_balance_no_cross_direction_inflation", func(t *testing.T) {
			nov27 := time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC)
			nov28 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)

			// Repro 1: mergeDatedCharges must NOT let Down consume Up's unallocated balance.
			ts1 := transferState{
				HasObserved:  true,
				DownObserved: true, Down: 2.00,
				UpObserved: true, Up: 1.00,
				Observed: 3.00,
				Charges:  []transferCharge{{At: nov28, Amount: 2.00, Dir: "down"}},
			}
			ts1.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-27": {Down: 2.00, Up: 1.00}}, nov27, nov28)
			if math.Abs(ts1.Down-2.00) > 1e-6 || math.Abs(ts1.Up-1.00) > 1e-6 || math.Abs(ts1.Observed-3.00) > 1e-6 {
				t.Fatalf("mergeDatedCharges cross-direction inflation! want Down=2 Up=1 Obs=3, got Down=%.4f Up=%.4f Obs=%.4f", ts1.Down, ts1.Up, ts1.Observed)
			}
			if got28 := ts1.dollarsBetween(0, true, nov27, startOfDay(nov28), nov28, false); math.Abs(got28) > 1e-6 {
				t.Fatalf("mergeDatedCharges phantom Nov 28 spend! want $0.00, got $%.4f (charges=%+v)", got28, ts1.Charges)
			}
			if got27 := ts1.dollarsBetween(0, true, nov27, startOfDay(nov27), startOfDay(nov28).Add(-time.Nanosecond), false); math.Abs(got27-3.00) > 1e-6 {
				t.Fatalf("mergeDatedCharges Nov 27 want $3.00, got $%.4f", got27)
			}

			// Repro 2: reconcileLegacyDatedCharges Pass 2 must NOT let Down consume Up's unallocated balance.
			ts2 := transferState{
				HasObserved:  true,
				DownObserved: true, Down: 2.00,
				UpObserved: true, Up: 1.00,
				Observed: 3.00,
				Dated:    map[string]dayTransferCharge{"2026-11-27": {Down: 2.00}},
				Charges:  []transferCharge{{At: nov28, Amount: 2.00, Dir: "down"}},
			}
			ts2.reconcileLegacyDatedCharges(nov27, nov28)
			if math.Abs(ts2.Down-2.00) > 1e-6 || math.Abs(ts2.Up-1.00) > 1e-6 || math.Abs(ts2.Observed-3.00) > 1e-6 {
				t.Fatalf("reconcileLegacyDatedCharges cross-direction inflation! want Down=2 Up=1 Obs=3, got Down=%.4f Up=%.4f Obs=%.4f", ts2.Down, ts2.Up, ts2.Observed)
			}
			if got28 := ts2.dollarsBetween(0, true, nov27, startOfDay(nov28), nov28, false); math.Abs(got28) > 1e-6 {
				t.Fatalf("reconcileLegacyDatedCharges phantom Nov 28 spend! want $0.00, got $%.4f", got28)
			}
		})

		t.Run("g4_3_and_10_alt_cursor_cycle_50page_repeat_and_zero_row_id", func(t *testing.T) {
			day := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			dayStart := startOfDay(day)
			dayKey := dayStart.Format("2006-01-02")

			// Repro 1: "" -> $0.60 + cur-a, cur-a -> $0.60 + cur-b, cur-b -> [] + cur-a -> MUST commit only page 0 ($0.60, not $1.20)!
			srvAlt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Query().Get("after_token") {
				case "":
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-703","items":[{"type":"bwd","amount":0.60}]}],"next_token":"cur-a"}`, dayStart.Unix())))
				case "cur-a":
					_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-703","items":[{"type":"bwd","amount":0.60}]}],"next_token":"cur-b"}`, dayStart.Unix())))
				default:
					_, _ = w.Write([]byte(`{"success":true,"results":[],"next_token":"cur-a"}`))
				}
			}))
			defer srvAlt.Close()
			vmAlt := newVast(srvAlt.URL, "vast-key")
			vmAlt.a.sleep = func(context.Context, time.Duration) error { return nil }
			resAlt, errAlt := vmAlt.TransferChargesDetailed(context.Background(), dayStart, day)
			if errAlt == nil || resAlt.CompleteDays[dayKey] {
				t.Fatalf("alt cursor cycle must fail day: res=%+v err=%v", resAlt, errAlt)
			}
			if got := resAlt.ByContract["703"][dayKey].Down; math.Abs(got-0.60) > 1e-6 {
				t.Fatalf("alt cursor cycle overcharged! want $0.60 (page 0 only), got $%.4f", got)
			}

			// Repro 2: 50-page nonce-token repeat loop -> MUST commit only page 0 ($0.60, not $30.00)!
			var pageCnt atomic.Int32
			srv50 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := pageCnt.Add(1)
				_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-704","items":[{"type":"bwd","amount":0.60}]}],"next_token":"nonce-%d"}`, dayStart.Unix(), n)))
			}))
			defer srv50.Close()
			vm50 := newVast(srv50.URL, "vast-key")
			vm50.a.sleep = func(context.Context, time.Duration) error { return nil }
			res50, err50 := vm50.TransferChargesDetailed(context.Background(), dayStart, day)
			if err50 == nil || res50.CompleteDays[dayKey] {
				t.Fatalf("50-page truncation must fail day: res=%+v err=%v", res50, err50)
			}
			if got := res50.ByContract["704"][dayKey].Down; math.Abs(got-0.60) > 1e-6 {
				t.Fatalf("50-page truncation overcharged! want $0.60 (page 0 only), got $%.4f", got)
			}

			// Gate 4 #10: rows with `"id": 0` MUST NOT be deduplicated as the same ID!
			srvZero := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"id":0,"day":%d,"type":"instance","source":"instance-705","items":[{"type":"bwd","amount":0.60}]},{"id":0,"day":%d,"type":"instance","source":"instance-705","items":[{"type":"bwd","amount":0.60}]}],"next_token":null}`, dayStart.Unix(), dayStart.Unix())))
			}))
			defer srvZero.Close()
			vmZero := newVast(srvZero.URL, "vast-key")
			vmZero.a.sleep = func(context.Context, time.Duration) error { return nil }
			resZero, errZero := vmZero.TransferChargesDetailed(context.Background(), dayStart, day)
			if errZero != nil || !resZero.CompleteDays[dayKey] || math.Abs(resZero.ByContract["705"][dayKey].Down-1.20) > 1e-6 {
				t.Fatalf("rows with id:0 must not be dropped: res=%+v err=%v", resZero, errZero)
			}
		})

		t.Run("g4_4_partial_rate_extra_examiner_gates_max_hourly", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			var rentCalls atomic.Int32
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			owner := loadOrCreateExaminerOwner(f.o.Home)
			lbl := examinerLabelPrefix + "-" + owner + "-s3-o00039-part01"
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					// dph_total=0, dph_base=0.40 -> PartialRate=true!
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":706,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.40,"dph_total":0,"disk_space":120,"start_date":%d}],"next_token":null}`,
						lbl, t0.Add(-10*time.Minute).Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_, _ = w.Write([]byte(`{"success":true,"results":[],"next_token":null}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[{"id":773914,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":1.00,"dph_base":1.00,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":883914}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			vm := newVast(srv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.now = func() time.Time { return t0 }
			f.o.MaxWorkers = 4
			f.o.MaxHourly = 2.00
			f.markets = []Market{vm}
			f.examiner = nil
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}
			v, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("look: %v", err)
			}
			if !v.hourlyUnknown() {
				t.Fatalf("partial-rate extra examiner MUST mark v.hourlyUnknown()")
			}
			rented, err := cmdUpRentals(context.Background(), f, 1)
			if err != nil || len(rented) != 0 || rentCalls.Load() != 0 {
				t.Fatalf("partial-rate extra examiner MUST defer create under --max-hourly: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
			}
		})

		t.Run("g4_5_8_9_11_pendingrent_suppression_corrupt_owner_live_merge_and_better_label", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			owner := loadOrCreateExaminerOwner(f.o.Home)
			resLabel := examinerLabelPrefix + "-" + owner + "-s3-o00039-g4p5"

			// Gate 4 #5: PendingRent still on disk while 772 is ALREADY retired in spent.jsonl and omitted from Vast listing ->
			// keepMapping retains resLabel -> 772 so PendingRent is suppressed (0 live, NO double-count)!
			if err := writeExaminerState(f.o.Home, &examinerState{
				PendingRent: true, ReservedLabel: resLabel, Price: 0.60, Created: t0.Add(-30 * time.Minute),
			}); err != nil {
				t.Fatal(err)
			}
			if err := appendExaminerSpend(filepath.Join(f.o.Home, "spent.jsonl"), podRecord{
				ID: "772", Market: "vast", For: "examiner", Cost: 0.60, Start: t0.Add(-30 * time.Minute), End: t0,
			}); err != nil {
				t.Fatal(err)
			}
			l := &ledger{
				Pods:           map[string]*podRecord{},
				Pending:        map[string]*pendingRent{},
				ExaminerLabels: map[string]string{resLabel: "772"},
			}
			if _, err := f.recordListedExaminers(context.Background(), l, nil, map[string]bool{"vast": true}, t0); err != nil {
				t.Fatal(err)
			}
			if l.ExaminerLabels[resLabel] != "772" {
				t.Fatalf("Gate 4 #5: keepMapping prematurely pruned active PendingRent label mapping: %+v", l.ExaminerLabels)
			}
			live, hourly, accrued, err := f.examinerSnapshotFor(l)
			if err != nil {
				t.Fatal(err)
			}
			if live != 0 || hourly != 0 || accrued != 0 {
				t.Fatalf("Gate 4 #5: stale PendingRent already in spent.jsonl must be suppressed (0/0/0), got live=%d hourly=%.4f accrued=%.4f", live, hourly, accrued)
			}

			// Gate 4 #9: Fresh live extra telemetry overrides stale stopped/offline disk state and bumps Price/ObservedTransfer!
			liveExtra := []ExaminerInstance{{
				ID: "709", Label: resLabel, State: "running", Price: 1.20, Created: t0.Add(-time.Hour), ObservedLiveAt: t0,
				TransferObserved: true, TransferDownObserved: true, ObservedTransferDown: 2.00, ObservedTransferCost: 2.00,
			}}
			staleDisk := examinerState{
				InstanceID: "709", Price: 0.60, Created: t0.Add(-time.Hour),
				Stopped: true, Offline: true, StoppedAt: t0.Add(-2 * time.Minute), StoppedSeen: t0.Add(-time.Minute),
			}
			l9, h9, acc9 := snapshotFromStateWithDatedResolvedExtra(staleDisk, t.TempDir(), t0, time.Hour, 1.50, nil, nil, liveExtra)
			if l9 != 1 || math.Abs(h9-1.20) > 1e-4 || acc9 < 3.00 {
				t.Fatalf("Gate 4 #9: fresh live extra must override stale offline/price/transfer (want live=1 h=1.20 acc>=3.00), got live=%d h=%.4f acc=%.4f", l9, h9, acc9)
			}

			// Gate 4 #11: Duplicate label in one listing picks betterRental ("running" beats "gone")!
			lDup := &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}
			fDup, _ := testFleet(t, newFakeRunPod(t), newFakeStet(t), 1)
			ownDup := loadOrCreateExaminerOwner(fDup.o.Home)
			dupLbl := examinerLabelPrefix + "-" + ownDup + "-s3-o00039-dup"
			_, err = fDup.recordListedExaminers(context.Background(), lDup, []Rental{
				{Market: "vast", ID: "801", Name: dupLbl, State: "running", Price: 0.60, Created: t0},
				{Market: "vast", ID: "802", Name: dupLbl, State: "ended", Price: 0.60, Created: t0},
			}, map[string]bool{"vast": true}, t0)
			if err != nil {
				t.Fatal(err)
			}
			if lDup.ExaminerLabels[dupLbl] != "801" {
				t.Fatalf("Gate 4 #11: expected betterRental to select running 801 over ended 802, got %q", lDup.ExaminerLabels[dupLbl])
			}

			// Gate 4 #8: Corrupt examiner-owner MUST fail closed in both recordListedExaminers and activeExaminerFromDisk!
			badHome := t.TempDir()
			if err := os.WriteFile(examinerOwnerPath(badHome), []byte("corrupt-owner!\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, _, _, err := activeExaminerFromDiskWithDatedResolvedExtra(badHome, t0, time.Hour, 1.50, nil, nil, nil); err == nil {
				t.Fatalf("Gate 4 #8: corrupt examiner-owner must fail closed in activeExaminerFromDisk")
			}
			fBad, _ := testFleet(t, newFakeRunPod(t), newFakeStet(t), 1)
			fBad.o.Home = badHome
			if _, err := fBad.recordListedExaminers(context.Background(), &ledger{}, nil, map[string]bool{"vast": true}, t0); err == nil {
				t.Fatalf("Gate 4 #8: corrupt examiner-owner must fail closed in recordListedExaminers")
			}
		})

		t.Run("g4_6_7_12_idempotent_fallback_no_missing_saved_stall_and_standalone_retired_billing", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			created := t0.Add(-20 * time.Minute)
			home := t.TempDir()
			owner := loadOrCreateExaminerOwner(home)

			// Gate 4 #6 + #7: saved.InstanceID already retired in spent.jsonl (e.g. after 0500-dir fallback)
			// -> Case 2 clears stale examiner.json immediately (no missingSavedHeld stall!) and rents replacement,
			// while Gate 4 #12 ensures standalone Reconcile also reconciles /api/v0/charges onto that retired row!
			if err := writeExaminerState(home, &examinerState{
				InstanceID: "712", RoundID: "r-old", APIKey: "k", CertPEM: "c", Price: 0.60, Created: created,
			}); err != nil {
				t.Fatal(err)
			}
			if err := appendExaminerSpend(filepath.Join(home, "spent.jsonl"), podRecord{
				ID: "712", Market: "vast", For: "examiner", Cost: 0.60, Start: created, End: t0,
			}); err != nil {
				t.Fatal(err)
			}
			var chargeAmt atomic.Int32 // 0 -> $0 (allows rent, verifying Gate 4 #7 no stall!), 2 -> $2.00 (blocks rent, verifying Gate 4 #12!)
			var rentCalls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					if chargeAmt.Load() > 0 {
						_, _ = w.Write([]byte(fmt.Sprintf(`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-712","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`, startOfDay(t0).Unix())))
						return
					}
					_, _ = w.Write([]byte(`{"success":true,"results":[],"next_token":null}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[{"id":997712,"gpu_name":"RTX 5090","num_gpus":1,"gpu_ram":32768,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.40,"dph_base":0.40,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.8,"direct_port_count":2}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":713}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			vm := newVast(srv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			_ = owner

			// First check Gate 4 #12: with $2.00 invoice on retired 712, standalone Reconcile clears stale examiner.json AND blocks new rent under $1 cap!
			chargeAmt.Store(2)
			exA := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Model: "m", MaxPrice: 1.50, Timeout: time.Hour}, home, vm, func() time.Time { return t0 }, nil, false)
			exA.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
			if err := exA.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r-new", ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 1.00, SpentToday: 0.20}); err != nil {
				t.Fatalf("Gate 4 #12 Reconcile: %v", err)
			}
			if rentCalls.Load() != 0 {
				t.Fatalf("Gate 4 #12: standalone Reconcile must reconcile $2.00 invoice on retired 712 and block rent under $1 cap")
			}
			if stAfter, err := readExaminerStateErr(home); err != nil || stAfter != nil {
				t.Fatalf("Gate 4 #7: stale retired examiner.json must be cleared immediately, got st=%+v err=%v", stAfter, err)
			}

			// Now check Gate 4 #7 end-to-end: re-write stale retired examiner.json with $0 invoice -> MUST NOT stall on missingSavedHeld and MUST rent immediately!
			chargeAmt.Store(0)
			if err := writeExaminerState(home, &examinerState{
				InstanceID: "712", RoundID: "r-old", APIKey: "k", CertPEM: "c", Price: 0.60, Created: created,
			}); err != nil {
				t.Fatal(err)
			}
			exB := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Model: "m", MaxPrice: 1.50, Timeout: time.Hour}, home, vm, func() time.Time { return t0 }, nil, false)
			exB.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
			if err := exB.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r-new", ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 10.00, SpentToday: 0.20}); err != nil {
				t.Fatalf("Gate 4 #7 Reconcile: %v", err)
			}
			if rentCalls.Load() != 1 {
				t.Fatalf("Gate 4 #7: retired saved.InstanceID must clear immediately and rent new examiner without stalling, rentCalls=%d", rentCalls.Load())
			}

			// Gate 4 #6: repeated recordClosingPending fallback on already-retired ID MUST NOT append a duplicate row or set flushedToJournal=true!
			recDup := podRecord{ID: "712", Market: "vast", For: "examiner", Cost: 0.60, Start: created, End: t0}
			flushed, _ := exB.recordClosingPending(nil, recDup, false, errors.New("load failed"))
			if flushed {
				t.Fatalf("Gate 4 #6: fallback on already-retired ID 712 must return flushedToJournal=false")
			}
			rawSpent, err := os.ReadFile(filepath.Join(home, "spent.jsonl"))
			if err != nil {
				t.Fatal(err)
			}
			if lines := strings.Split(strings.TrimSpace(string(rawSpent)), "\n"); len(lines) != 1 {
				t.Fatalf("Gate 4 #6: fallback appended duplicate row to spent.jsonl! got %d lines: %s", len(lines), string(rawSpent))
			}
		})

		t.Run("g4_pass2_ended_retry_timestamp_same_day_untyped_debit_partial_retire_offline_and_standalone_spent_err", func(t *testing.T) {
			// Pass 2 P2 #1 + P3 #3 + P3 #4:
			// (a) Retrying prev.State=="ended" next UTC day preserves frozen prev.ObservedLiveAt (no 13h phantom billing)!
			// (b) buildRetiredExtraExaminerRecord uses higherValidRate(Price, fallbackRate) when PartialRate==true!
			// (c) Confirmed offline examiner transitioning to State=="ended" under dry-run preserves $0 offline interval and 0 live slots!
			nov27Start := time.Date(2026, 11, 27, 22, 0, 0, 0, time.UTC)
			nov27End := time.Date(2026, 11, 27, 23, 0, 0, 0, time.UTC)
			nov28Noon := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			srv404 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == "GET" && r.URL.Path == "/api/v1/instances/" {
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					return
				}
				w.WriteHeader(http.StatusNotFound)
			}))
			defer srv404.Close()
			vm404 := newVast(srv404.URL, "vast-key")
			vm404.a.sleep = func(context.Context, time.Duration) error { return nil }

			f1, _ := testFleet(t, newFakeRunPod(t), newFakeStet(t), 1)
			f1.o.DryRun = true
			f1.o.Examiner.MaxPrice = 1.50
			f1.markets = []Market{vm404}
			l1 := &ledger{
				Pods:    map[string]*podRecord{},
				Pending: map[string]*pendingRent{},
				Examiners: map[string]*ExaminerInstance{
					"721": {ID: "721", State: "running", Price: 0.60, Created: nov27Start, ObservedLiveAt: nov27End},
					"722": {ID: "722", State: "stopped", Stopped: true, Offline: true, Price: 0.60, Created: nov27Start, StoppedAt: nov27Start, StoppedSeen: nov27End, ObservedLiveAt: nov27End},
					"723": {ID: "723", State: "running", Price: 0.40, PartialRate: true, Created: nov27Start, ObservedLiveAt: nov27End},
				},
			}
			// Dry-run confirmation at Nov 27 23:00Z freezes ObservedLiveAt=nov27End and preserves offline segment for 722.
			if _, err := f1.recordListedExaminers(context.Background(), l1, nil, map[string]bool{"vast": true}, nov27End); err != nil {
				t.Fatal(err)
			}
			if l1.Examiners["722"] == nil || l1.Examiners["722"].State != "ended" || !l1.Examiners["722"].Offline {
				t.Fatalf("Pass 2 P3 #4: dry-run ended offline examiner must preserve Offline=true, got %+v", l1.Examiners["722"])
			}
			f1.now = func() time.Time { return nov27End }
			liveDry, hourlyDry, accDry, err := f1.examinerSnapshotFor(l1)
			if err != nil {
				t.Fatal(err)
			}
			// 0 live slots (all 3 ended!), 0 hourly, 721=$0.60 + 722=$0.00 (offline!) + 723=$1.50 (partial fallback) = $2.10!
			if liveDry != 0 || hourlyDry != 0 || math.Abs(accDry-2.10) > 1e-4 {
				t.Fatalf("Pass 2 P3 #4 dry-run ended snapshot want live=0 h=0 acc=$2.10, got live=%d h=%.4f acc=%.4f", liveDry, hourlyDry, accDry)
			}
			// Now non-dry-run tick on Nov 28 12:00Z retires all 3 to spent.jsonl with End == Nov 27 23:00Z (ZERO Nov 28 phantom hours!)
			f1.o.DryRun = false
			if _, err := f1.recordListedExaminers(context.Background(), l1, nil, map[string]bool{"vast": true}, nov28Noon); err != nil {
				t.Fatal(err)
			}
			sum, err := f1.readSpentSummary()
			if err != nil {
				t.Fatal(err)
			}
			r721 := sum.byContract["vast:721"]
			if !r721.End.Equal(nov27End) || r721.dollarsBetween(startOfDay(nov28Noon), nov28Noon) > 1e-6 {
				t.Fatalf("Pass 2 P2 #1: ended retry inflated End past nov27End! rec=%+v", r721)
			}
			r722 := sum.byContract["vast:722"]
			if got := r722.dollarsBetween(startOfDay(nov27Start), nov28Noon); got > 1e-6 {
				t.Fatalf("Pass 2 P3 #4: confirmed offline 722 overbilled on retirement! got $%.4f rec=%+v", got, r722)
			}
			r723 := sum.byContract["vast:723"]
			if math.Abs(r723.Cost-1.50) > 1e-6 {
				t.Fatalf("Pass 2 P3 #3: partial-rate 723 retired at $%.2f instead of fallback $1.50", r723.Cost)
			}

			// Pass 2 P2 #2: mergeDatedCharges debits absSameUntyped from prevDownCap before consumePrevLegacy!
			tsUnt := transferState{
				HasObserved:  true,
				DownObserved: true, Down: 2.00,
				UpObserved: true, Up: 1.00,
				Observed: 3.00,
				Charges: []transferCharge{
					{At: nov27Start, Amount: 1.00, Dir: ""},
					{At: nov28Noon, Amount: 1.00, Dir: "down"},
				},
			}
			tsUnt.mergeDatedCharges(map[string]dayTransferCharge{"2026-11-27": {Down: 2.00, Up: 1.00}}, nov27Start, nov28Noon)
			if math.Abs(tsUnt.Down-2.00) > 1e-6 || math.Abs(tsUnt.Up-1.00) > 1e-6 || math.Abs(tsUnt.Observed-3.00) > 1e-6 {
				t.Fatalf("Pass 2 P2 #2: same-day untyped debit failed (want Down=2 Up=1 Obs=3), got Down=%.4f Up=%.4f Obs=%.4f", tsUnt.Down, tsUnt.Up, tsUnt.Observed)
			}
			if got28 := tsUnt.dollarsBetween(0, true, nov27Start, startOfDay(nov28Noon), nov28Noon, false); math.Abs(got28) > 1e-6 {
				t.Fatalf("Pass 2 P2 #2: phantom Nov 28 spend $%.4f (charges=%+v)", got28, tsUnt.Charges)
			}

			// Pass 2 P3 #5: standalone Reconcile surfaces corrupt spent.jsonl error!
			corruptHome := t.TempDir()
			_ = loadOrCreateExaminerOwner(corruptHome)
			if err := os.WriteFile(filepath.Join(corruptHome, "spent.jsonl"), []byte("{not-json\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			exBadSpent := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Model: "m", MaxPrice: 1.50, Timeout: time.Hour}, corruptHome, &fakeExaminerProv{}, func() time.Time { return nov28Noon }, nil, false)
			if err := exBadSpent.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r1", ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 10.0}); err == nil {
				t.Fatalf("Pass 2 P3 #5: standalone Reconcile MUST surface corrupt spent.jsonl error")
			}

			// Pass 3 P3: ended/gone examiner with Stopped=true and DiskCostUnknown=true MUST NOT count live or gate hourlyUnknown!
			goneLive, goneHourly, _ := snapshotFromStateWithDatedResolvedExtra(examinerState{}, t.TempDir(), nov28Noon, time.Hour, 1.50, nil, nil, []ExaminerInstance{
				{ID: "724", State: "gone", Stopped: true, DiskCostUnknown: true, Price: 0.60, Created: nov27Start, ObservedLiveAt: nov27End},
				{ID: "725", State: "ended", Stopped: true, DiskCostUnknown: true, Price: 0.60, Created: nov27Start, ObservedLiveAt: nov27End},
			})
			if goneLive != 0 || goneHourly != 0 {
				t.Fatalf("Pass 3 P3: gone/ended stopped examiners must have 0 live/hourly, got live=%d hourly=%.4f", goneLive, goneHourly)
			}
		})
	})
}

func TestReview40(t *testing.T) {
	t.Run("p1_1_fresh_cli_retains_displaced_billed_examiner_when_label_moves", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created772 := t0.Add(-30 * time.Minute) // 0.5h @ $0.60/h = $0.30 compute
		created773 := t0.Add(-time.Hour)        // 1.0h @ $0.60/h = $0.60 compute

		for _, tc := range []struct {
			name            string
			legacyNoPersist bool // simulate pre-fix fleet.json with only ExaminerLabels + DatedCharges (no l.Examiners)
			lookup772Gone   bool
		}{
			{"live_displaced_after_restart", false, false},
			{"live_displaced_from_legacy_ledger_labels_only", true, false},
			{"gone_displaced_retires_invoice_after_restart", false, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var phase atomic.Int32 // 1 = list 772; 2 = list only 773 (772 omitted, available by ID or 404)
				phase.Store(1)
				var lookup772Calls, rentCalls atomic.Int32

				rp, st := newFakeRunPod(t), newFakeStet(t)
				f1, _ := testFleet(t, rp, st, 2)
				owner := loadOrCreateExaminerOwner(f1.o.Home)
				resLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-disp"
				if err := writeExaminerState(f1.o.Home, &examinerState{
					PendingRent:    true,
					ReservedLabel:  resLabel,
					RoundID:        "s3-o00040",
					APIKey:         "k-r40",
					CertPEM:        "cert",
					Price:          0.60,
					Created:        created772,
					ObservedLiveAt: created772,
				}); err != nil {
					t.Fatal(err)
				}

				vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						if phase.Load() == 1 {
							_, _ = w.Write([]byte(fmt.Sprintf(
								`{"instances":[{"id":772,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
								resLabel, created772.Unix(),
							)))
							return
						}
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"instances":[{"id":773,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
							resLabel, created773.Unix(),
						)))
					case r.Method == "GET" && r.URL.Path == "/api/v0/instances/772/":
						lookup772Calls.Add(1)
						if tc.lookup772Gone {
							http.NotFound(w, r)
							return
						}
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"instances":{"id":772,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}}`,
							resLabel, created772.Unix(),
						)))
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						if phase.Load() == 1 {
							_, _ = w.Write([]byte(fmt.Sprintf(
								`{"success":true,"count":1,"total":1,"results":[{"day":%d,"type":"instance","source":"instance-772","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`,
								t0.Unix(),
							)))
							return
						}
						_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						_, _ = w.Write([]byte(`{"offers":[{"id":400101,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						rentCalls.Add(1)
						_, _ = w.Write([]byte(`{"success":true,"new_contract":884001}`))
					default:
						http.NotFound(w, r)
					}
				}))
				defer vastSrv.Close()

				vm1 := newVast(vastSrv.URL, "vast-key")
				vm1.a.sleep = func(context.Context, time.Duration) error { return nil }
				f1.now = func() time.Time { return t0 }
				f1.o.MaxWorkers = 2
				f1.o.MaxHourly = 5.0
				f1.o.DailyBudget = 1.00
				f1.markets = []Market{vm1}
				f1.examiner = nil
				if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f1.o.Home); err != nil {
					t.Fatal(err)
				}

				v1, err := f1.look(context.Background())
				if err != nil {
					t.Fatalf("Poll 1 look: %v", err)
				}
				if v1.ExaminerLive != 1 || math.Abs(v1.Today-2.30) > 1e-4 {
					t.Fatalf("Poll 1 want live=1 today=$2.30, got live=%d today=$%.4f", v1.ExaminerLive, v1.Today)
				}
				if tc.legacyNoPersist {
					// Simulate an older fleet.json that had ExaminerLabels + DatedCharges without l.Examiners.
					lDisk, err := f1.readLedger()
					if err != nil {
						t.Fatal(err)
					}
					lDisk.Examiners = nil
					if err := f1.writeLedger(lDisk); err != nil {
						t.Fatal(err)
					}
				}

				// Restart fresh CLI process; listing now shows ONLY 773 with label L!
				phase.Store(2)
				rp2, st2 := newFakeRunPod(t), newFakeStet(t)
				f2, _ := testFleet(t, rp2, st2, 2)
				f2.o.Home = f1.o.Home
				f2.now = func() time.Time { return t0 }
				f2.o.MaxWorkers = 2
				f2.o.MaxHourly = 5.0
				f2.o.DailyBudget = 1.00
				vm2 := newVast(vastSrv.URL, "vast-key")
				vm2.a.sleep = func(context.Context, time.Duration) error { return nil }
				f2.markets = []Market{vm2}
				f2.examiner = nil

				v2, err := f2.look(context.Background())
				if err != nil {
					t.Fatalf("Poll 2 restarted look: %v", err)
				}
				if lookup772Calls.Load() == 0 {
					t.Fatalf("displaced contract 772 MUST be queried via Lookup after label moved to 773")
				}
				if tc.lookup772Gone {
					if v2.ExaminerLive != 1 || math.Abs(v2.Today-2.90) > 1e-4 || !spentHasExaminer(f2.o.Home, "772") {
						t.Fatalf("404 displaced 772 want live=1 today=$2.90 retired=true, got live=%d today=$%.4f retired=%v",
							v2.ExaminerLive, v2.Today, spentHasExaminer(f2.o.Home, "772"))
					}
				} else {
					if v2.ExaminerLive != 2 || math.Abs(v2.Today-2.90) > 1e-4 || v2.Ledger.Examiners["772"] == nil {
						t.Fatalf("live displaced 772 want live=2 today=$2.90 persisted=true, got live=%d today=$%.4f persisted=%v",
							v2.ExaminerLive, v2.Today, v2.Ledger.Examiners["772"] != nil)
					}
				}
				rented, err := cmdUpRentals(context.Background(), f2, 1)
				if len(rented) != 0 || rentCalls.Load() != 0 {
					t.Fatalf("cmdUp MUST NOT create when displaced 772 holds slot/budget: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
				}
			})
		}
	})

	t.Run("p1_2_final_purchase_refreshes_stale_inventory_and_checks_slots_hourly_and_daily_together", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)

		t.Run("two_examiners_visible_during_search_block_max_2_even_without_daily_budget", func(t *testing.T) {
			for _, dailyBudget := range []float64{0, 100.0} {
				t.Run(fmt.Sprintf("daily_budget_%.0f", dailyBudget), func(t *testing.T) {
					cur := t0
					var searchRan atomic.Bool
					var rentCalls atomic.Int32
					rp, st := newFakeRunPod(t), newFakeStet(t)
					f, _ := testFleet(t, rp, st, 2)
					owner := loadOrCreateExaminerOwner(f.o.Home)
					resLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-p12a"
					extraLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-p12b"
					if err := writeExaminerState(f.o.Home, &examinerState{
						PendingRent:    true,
						ReservedLabel:  resLabel,
						RoundID:        "s3-o00040",
						APIKey:         "k",
						CertPEM:        "c",
						Price:          0.60,
						Created:        t0.Add(-10 * time.Minute),
						ObservedLiveAt: t0.Add(-10 * time.Minute),
					}); err != nil {
						t.Fatal(err)
					}
					vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						switch {
						case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
							if !searchRan.Load() {
								_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
								return
							}
							_, _ = w.Write([]byte(fmt.Sprintf(
								`{"instances":[`+
									`{"id":781,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d},`+
									`{"id":782,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}`+
									`],"next_token":null}`,
								resLabel, t0.Add(-10*time.Minute).Unix(),
								extraLabel, t0.Add(-5*time.Minute).Unix(),
							)))
						case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
							_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
						case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
							// Simulate a 2-minute offer search during which BOTH examiners become visible!
							cur = cur.Add(2 * time.Minute)
							searchRan.Store(true)
							_, _ = w.Write([]byte(`{"offers":[{"id":400201,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
						case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
							rentCalls.Add(1)
							_, _ = w.Write([]byte(`{"success":true,"new_contract":884002}`))
						default:
							http.NotFound(w, r)
						}
					}))
					defer vastSrv.Close()

					vm := newVast(vastSrv.URL, "vast-key")
					vm.a.sleep = func(context.Context, time.Duration) error { return nil }
					f.now = func() time.Time { return cur }
					f.o.MaxWorkers = 2
					f.o.MaxHourly = 5.0
					f.o.DailyBudget = dailyBudget
					f.markets = []Market{vm}
					f.examiner = nil
					if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
						t.Fatal(err)
					}

					rented, err := cmdUpRentals(context.Background(), f, 1)
					if err != nil || len(rented) != 0 || rentCalls.Load() != 0 {
						t.Fatalf("expected 0 creates once both examiners became visible mid-search under --max 2: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
					}
				})
			}
		})

		t.Run("no_pending_reservation_new_examiner_with_invoice_visible_during_search_blocks_daily_cap", func(t *testing.T) {
			cur := t0
			var searchRan atomic.Bool
			var rentCalls atomic.Int32
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			owner := loadOrCreateExaminerOwner(f.o.Home)
			exLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-p12inv"
			// One worker running, NO examiner.json (no pending reservation).
			rp.pods["rp-w1"] = &Pod{ID: "rp-w1", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.20, CreatedAt: t0.Add(-10 * time.Minute)}

			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					if !searchRan.Load() {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":783,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						exLabel, t0.Add(-time.Hour).Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					if !searchRan.Load() {
						_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"count":1,"total":1,"results":[{"day":%d,"type":"instance","source":"instance-783","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`,
						cur.Unix(),
					)))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					cur = cur.Add(2 * time.Minute)
					searchRan.Store(true)
					_, _ = w.Write([]byte(`{"offers":[{"id":400202,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":884003}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.now = func() time.Time { return cur }
			f.o.MaxWorkers = 4
			f.o.MaxHourly = 5.0
			f.o.DailyBudget = 1.00
			f.markets = append(f.markets, vm)
			f.examiner = nil
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}

			rented, err := cmdUpRentals(context.Background(), f, 1)
			if err != nil || len(rented) != 0 || rentCalls.Load() != 0 {
				t.Fatalf("expected stale listing refresh to discover new examiner 783 + $2 invoice and block under $1 cap: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
			}
		})

		t.Run("mid_search_examiner_updates_hourly_and_unknown_rate_gates", func(t *testing.T) {
			for _, partial := range []bool{false, true} {
				t.Run(fmt.Sprintf("partial_%v", partial), func(t *testing.T) {
					cur := t0
					var searchRan atomic.Bool
					var rentCalls atomic.Int32
					rp, st := newFakeRunPod(t), newFakeStet(t)
					f, _ := testFleet(t, rp, st, 2)
					owner := loadOrCreateExaminerOwner(f.o.Home)
					exLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-p12hr"
					vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						switch {
						case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
							if !searchRan.Load() {
								_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
								return
							}
							dphTotal := 1.20
							if partial {
								dphTotal = 0 // base-only partial rate -> hourlyUnknown()!
							}
							_, _ = w.Write([]byte(fmt.Sprintf(
								`{"instances":[{"id":784,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.40,"dph_total":%.2f,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
								exLabel, dphTotal, t0.Unix(),
							)))
						case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
							_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
						case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
							cur = cur.Add(2 * time.Minute)
							searchRan.Store(true)
							_, _ = w.Write([]byte(`{"offers":[{"id":400203,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.50,"dph_base":0.50,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
						case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
							rentCalls.Add(1)
							_, _ = w.Write([]byte(`{"success":true,"new_contract":884004}`))
						default:
							http.NotFound(w, r)
						}
					}))
					defer vastSrv.Close()

					vm := newVast(vastSrv.URL, "vast-key")
					vm.a.sleep = func(context.Context, time.Duration) error { return nil }
					f.now = func() time.Time { return cur }
					f.o.MaxWorkers = 4
					f.o.MaxHourly = 1.50
					f.o.DailyBudget = 0
					f.markets = []Market{vm}
					f.examiner = nil
					if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
						t.Fatal(err)
					}

					rented, err := cmdUpRentals(context.Background(), f, 1)
					if err != nil || len(rented) != 0 || rentCalls.Load() != 0 {
						t.Fatalf("mid-search examiner (partial=%v) MUST block under --max-hourly $1.50: rented=%d calls=%d err=%v", partial, len(rented), rentCalls.Load(), err)
					}
				})
			}
		})
	})

	t.Run("p2_3_forced_worker_down_ignores_corrupt_examiner_owner_and_omitted_examiner_429", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)

		t.Run("malformed_examiner_owner_does_not_block_forced_down_but_still_blocks_look", func(t *testing.T) {
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			f.now = func() time.Time { return t0 }
			handle := f.keys[0].Handle
			rp.pods["rp-down-1"] = &Pod{ID: "rp-down-1", Name: handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-15 * time.Minute)}
			if err := os.WriteFile(examinerOwnerPath(f.o.Home), []byte("corrupt-owner!\n"), 0o600); err != nil {
				t.Fatal(err)
			}

			// Admission / look MUST still fail closed on corrupt examiner-owner.
			if _, err := f.look(context.Background()); err == nil {
				t.Fatalf("expected f.look to fail closed on malformed examiner-owner")
			}

			// Forced shutdown of an identified worker MUST proceed immediately and DELETE the pod!
			if err := cmdDown(context.Background(), f, true, []string{handle}); err != nil {
				t.Fatalf("cmdDown --force %s failed on unrelated malformed examiner-owner: %v", handle, err)
			}
			if _, stillPresent := rp.pods["rp-down-1"]; stillPresent {
				t.Fatalf("worker pod rp-down-1 was NOT deleted by cmdDown --force %s", handle)
			}
		})

		t.Run("omitted_examiner_429_retry_after_does_not_stall_forced_down_or_look", func(t *testing.T) {
			var lookupCalls atomic.Int32
			var slept atomic.Int64
			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				case r.Method == "GET" && r.URL.Path == "/api/v0/instances/702/":
					lookupCalls.Add(1)
					w.Header().Set("Retry-After", "120")
					http.Error(w, "rate limited", http.StatusTooManyRequests)
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			owner := loadOrCreateExaminerOwner(f.o.Home)
			handle := f.keys[0].Handle
			rp.pods["rp-down-2"] = &Pod{ID: "rp-down-2", Name: handle, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-15 * time.Minute)}
			if err := f.writeLedger(&ledger{
				Pods: map[string]*podRecord{},
				Examiners: map[string]*ExaminerInstance{
					"702": {
						ID:             "702",
						Label:          examinerLabelPrefix + "-" + owner + "-s3-o00040-omit",
						State:          "running",
						Price:          0.60,
						Created:        t0.Add(-time.Hour),
						ObservedLiveAt: t0.Add(-5 * time.Minute),
					},
				},
			}); err != nil {
				t.Fatal(err)
			}
			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(_ context.Context, d time.Duration) error {
				slept.Add(int64(d))
				return nil
			}
			f.now = func() time.Time { return t0 }
			f.markets = append(f.markets, vm)
			f.examiner = nil

			if err := cmdDown(context.Background(), f, true, []string{handle}); err != nil {
				t.Fatalf("cmdDown --force %s failed: %v", handle, err)
			}
			if _, stillPresent := rp.pods["rp-down-2"]; stillPresent {
				t.Fatalf("worker pod rp-down-2 was NOT deleted by cmdDown --force %s", handle)
			}
			if lookupCalls.Load() != 0 || slept.Load() != 0 {
				t.Fatalf("cmdDown MUST NOT query omitted examiners or sleep on 429: lookups=%d slept=%v", lookupCalls.Load(), time.Duration(slept.Load()))
			}

			// Normal look still queries omitted 702 via non-blocking LookupOnce: 0 sleep, keeps 702 Unconfirmed!
			v, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("post-down look: %v", err)
			}
			if lookupCalls.Load() != 1 || slept.Load() != 0 {
				t.Fatalf("normal look MUST use non-blocking LookupOnce without sleeping 120s: lookups=%d slept=%v", lookupCalls.Load(), time.Duration(slept.Load()))
			}
			if v.ExaminerLive != 1 || v.Ledger.Examiners["702"] == nil || !v.Ledger.Examiners["702"].Unconfirmed {
				t.Fatalf("429 on omitted 702 MUST keep 702 live & Unconfirmed: live=%d ex=%+v", v.ExaminerLive, v.Ledger.Examiners["702"])
			}
		})
	})

	t.Run("p2_4_repeated_offline_extra_examiner_preserves_stop_start_across_restart", func(t *testing.T) {
		tStart := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
		tFirstOff := time.Date(2026, 11, 28, 1, 5, 0, 0, time.UTC)  // 1h05m @ $0.60/h = $0.65
		tSecondOff := time.Date(2026, 11, 28, 4, 5, 0, 0, time.UTC) // 3h later, still offline!

		var rentCalls atomic.Int32
		rp1, st1 := newFakeRunPod(t), newFakeStet(t)
		f1, _ := testFleet(t, rp1, st1, 2)
		owner := loadOrCreateExaminerOwner(f1.o.Home)
		exLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-off"

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":790,"label":%q,"actual_status":"offline","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"storage_total_cost":0,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					exLabel, tStart.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":400401,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":884004}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm1 := newVast(vastSrv.URL, "vast-key")
		vm1.a.sleep = func(context.Context, time.Duration) error { return nil }
		f1.now = func() time.Time { return tFirstOff }
		f1.o.MaxWorkers = 4
		f1.o.MaxHourly = 5.0
		f1.o.DailyBudget = 1.00
		f1.markets = []Market{vm1}
		f1.examiner = nil
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f1.o.Home); err != nil {
			t.Fatal(err)
		}

		v1, err := f1.look(context.Background())
		if err != nil {
			t.Fatalf("01:05 look: %v", err)
		}
		if math.Abs(v1.Today-0.65) > 1e-4 || math.Abs(v1.Hourly) > 1e-6 {
			t.Fatalf("01:05 want today=$0.65 hourly=$0, got today=$%.4f hourly=$%.4f", v1.Today, v1.Hourly)
		}

		// Fresh CLI at 04:05 UTC sees 790 STILL offline -> MUST preserve StoppedAt=01:05, stay at $0.65, and allow rental under $1 cap!
		rp2, st2 := newFakeRunPod(t), newFakeStet(t)
		f2, _ := testFleet(t, rp2, st2, 2)
		f2.o.Home = f1.o.Home
		f2.now = func() time.Time { return tSecondOff }
		f2.o.MaxWorkers = 4
		f2.o.MaxHourly = 5.0
		f2.o.DailyBudget = 1.00
		vm2 := newVast(vastSrv.URL, "vast-key")
		vm2.a.sleep = func(context.Context, time.Duration) error { return nil }
		f2.markets = []Market{vm2}
		f2.examiner = nil

		v2, err := f2.look(context.Background())
		if err != nil {
			t.Fatalf("04:05 restarted look: %v", err)
		}
		ex790 := v2.Ledger.Examiners["790"]
		if ex790 == nil || !ex790.StoppedAt.Equal(tFirstOff) || !ex790.StoppedSeen.Equal(tSecondOff) {
			t.Fatalf("04:05 offline MUST preserve StoppedAt=%v and advance StoppedSeen=%v, got %+v", tFirstOff, tSecondOff, ex790)
		}
		if math.Abs(v2.Today-0.65) > 1e-4 || math.Abs(v2.Hourly) > 1e-6 {
			t.Fatalf("04:05 offline overbilled! want today=$0.65 hourly=$0, got today=$%.4f hourly=$%.4f", v2.Today, v2.Hourly)
		}
		rented, err := cmdUpRentals(context.Background(), f2, 1)
		if err != nil || len(rented) != 1 || rentCalls.Load() != 1 {
			t.Fatalf("04:05 offline ($0.65 < $1 cap) MUST allow rental: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
		}
	})

	t.Run("p2_5_explicit_destroyed_status_freezes_terminal_time_across_restart_and_retry", func(t *testing.T) {
		tStart := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
		tDestroyed := time.Date(2026, 11, 28, 1, 5, 0, 0, time.UTC) // 1h05m @ $0.60/h = $0.65
		tLater := time.Date(2026, 11, 28, 5, 0, 0, 0, time.UTC)     // 5h = $3.00 if end time wasn't frozen!

		for _, tc := range []struct {
			name        string
			viaLookup   bool
			dryRunFirst bool
		}{
			{"listing_destroyed_retires_immediately", false, false},
			{"listing_destroyed_dryrun_freezes_then_retries_at_0105", false, true},
			{"lookup_destroyed_dryrun_freezes_then_retries_at_0105", true, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var phase atomic.Int32 // 1 = 01:05 destroyed (listing or lookup); 2 = 05:00 omitted + 404
				phase.Store(1)
				rp1, st1 := newFakeRunPod(t), newFakeStet(t)
				f1, _ := testFleet(t, rp1, st1, 2)
				owner := loadOrCreateExaminerOwner(f1.o.Home)
				exLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-dest"
				if tc.viaLookup {
					// Pre-seed as previously observed running so omission triggers per-ID Lookup!
					if err := f1.writeLedger(&ledger{
						Pods: map[string]*podRecord{},
						Examiners: map[string]*ExaminerInstance{
							"795": {
								ID: "795", Label: exLabel, State: "running", Price: 0.60,
								Created: tStart, ObservedLiveAt: tStart.Add(30 * time.Minute),
							},
						},
					}); err != nil {
						t.Fatal(err)
					}
				}

				vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						if phase.Load() == 1 && !tc.viaLookup {
							_, _ = w.Write([]byte(fmt.Sprintf(
								`{"instances":[{"id":795,"label":%q,"actual_status":"destroyed","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
								exLabel, tStart.Unix(),
							)))
							return
						}
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
					case r.Method == "GET" && r.URL.Path == "/api/v0/instances/795/":
						if phase.Load() == 1 && tc.viaLookup {
							_, _ = w.Write([]byte(fmt.Sprintf(
								`{"instances":{"id":795,"label":%q,"actual_status":"destroyed","intended_status":"stopped","cur_state":"stopped","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}}`,
								exLabel, tStart.Unix(),
							)))
							return
						}
						http.NotFound(w, r)
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
					default:
						http.NotFound(w, r)
					}
				}))
				defer vastSrv.Close()

				vm1 := newVast(vastSrv.URL, "vast-key")
				vm1.a.sleep = func(context.Context, time.Duration) error { return nil }
				f1.now = func() time.Time { return tDestroyed }
				f1.o.DryRun = tc.dryRunFirst
				f1.markets = []Market{vm1}
				f1.examiner = nil

				v1, err := f1.look(context.Background())
				if err != nil {
					t.Fatalf("01:05 look: %v", err)
				}
				if v1.ExaminerLive != 0 || math.Abs(v1.Today-0.65) > 1e-4 {
					t.Fatalf("01:05 destroyed want live=0 today=$0.65, got live=%d today=$%.4f", v1.ExaminerLive, v1.Today)
				}
				if tc.dryRunFirst {
					if v1.Ledger.Examiners["795"] == nil || v1.Ledger.Examiners["795"].State != "ended" || !v1.Ledger.Examiners["795"].ObservedLiveAt.Equal(tDestroyed) {
						t.Fatalf("dry-run destroyed MUST freeze State=ended ObservedLiveAt=01:05, got %+v", v1.Ledger.Examiners["795"])
					}
				} else if !spentHasExaminer(f1.o.Home, "795") {
					t.Fatalf("non-dry-run destroyed MUST immediately append 795 to spent.jsonl")
				}

				// Restart at 05:00 UTC with listing omission + 404 lookup -> MUST stay at End=01:05 and $0.65!
				phase.Store(2)
				rp2, st2 := newFakeRunPod(t), newFakeStet(t)
				f2, _ := testFleet(t, rp2, st2, 2)
				f2.o.Home = f1.o.Home
				f2.now = func() time.Time { return tLater }
				f2.o.DryRun = false
				vm2 := newVast(vastSrv.URL, "vast-key")
				vm2.a.sleep = func(context.Context, time.Duration) error { return nil }
				f2.markets = []Market{vm2}
				f2.examiner = nil

				v2, err := f2.look(context.Background())
				if err != nil {
					t.Fatalf("05:00 restarted look: %v", err)
				}
				if v2.ExaminerLive != 0 || math.Abs(v2.Today-0.65) > 1e-4 {
					t.Fatalf("05:00 restarted look inflated destroyed spend! want live=0 today=$0.65, got live=%d today=$%.4f", v2.ExaminerLive, v2.Today)
				}
				sum, err := f2.readSpentSummary()
				if err != nil {
					t.Fatal(err)
				}
				rec, ok := sum.byContract["vast:795"]
				if !ok || !rec.End.Equal(tDestroyed) {
					t.Fatalf("spent.jsonl terminal record for 795 MUST freeze End=%v, got ok=%v rec=%+v", tDestroyed, ok, rec)
				}
			})
		}
	})

	t.Run("p2_6_terminating_billing_cursor_validates_counts_and_blocks_duplicate_contract_pages", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-5 * time.Minute) // 5m @ $0.60/h = $0.05 compute
		dayStart := startOfDay(t0)
		dayKey := dayStart.Format("2006-01-02")

		t.Run("truncated_total_gt_returned_with_null_next_token_blocks_create", func(t *testing.T) {
			var completeResp atomic.Bool
			var rentCalls atomic.Int32
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			owner := loadOrCreateExaminerOwner(f.o.Home)
			exLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-trunc"

			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":770,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						exLabel, created.Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					if !completeResp.Load() {
						// Declares total=2, count=1, returns only 1 unrelated contract with next_token=null!
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"success":true,"total":2,"count":1,"results":[{"day":%d,"type":"instance","source":"instance-999999","items":[{"type":"bwd","amount":10.00}]}],"next_token":null}`,
							dayStart.Unix(),
						)))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"total":2,"count":2,"results":[`+
							`{"day":%d,"type":"instance","source":"instance-999999","items":[{"type":"bwd","amount":10.00}]},`+
							`{"day":%d,"type":"instance","source":"instance-770","items":[{"type":"bwd","amount":2.00}]}`+
							`],"next_token":null}`,
						dayStart.Unix(), dayStart.Unix(),
					)))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_, _ = w.Write([]byte(`{"offers":[{"id":400601,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":884006}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			res, err := vm.TransferChargesDetailed(context.Background(), dayStart, t0)
			if err == nil || res.CompleteDays[dayKey] {
				t.Fatalf("truncated total=2 count=1 MUST fail day completeness: res=%+v err=%v", res, err)
			}

			f.now = func() time.Time { return t0 }
			f.o.MaxWorkers = 4
			f.o.MaxHourly = 5.0
			f.o.DailyBudget = 1.00
			f.markets = []Market{vm}
			f.examiner = nil
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}

			rented, err := cmdUpRentals(context.Background(), f, 1)
			if err != nil || len(rented) != 0 || rentCalls.Load() != 0 {
				t.Fatalf("truncated charges page MUST defer create under $1 cap: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
			}

			// Control: complete 2-contract response reports $2.05 ($0.05 compute + $2.00 bwd).
			completeResp.Store(true)
			v2, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("complete look: %v", err)
			}
			if math.Abs(v2.Today-2.05) > 1e-4 {
				t.Fatalf("complete control want $2.05, got $%.4f", v2.Today)
			}
		})

		t.Run("repeated_unidd_contract_across_advancing_cursor_never_persists_double_charge", func(t *testing.T) {
			var mode atomic.Int32 // 0 = duplicate 771 across p2->null; 1 = healthy single-page 771; 2 = disjoint two pages
			rp1, st1 := newFakeRunPod(t), newFakeStet(t)
			f1, _ := testFleet(t, rp1, st1, 2)
			owner := loadOrCreateExaminerOwner(f1.o.Home)
			exLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-dup"

			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":771,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						exLabel, created.Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					tok := r.URL.Query().Get("after_token")
					switch mode.Load() {
					case 0:
						if tok == "" {
							_, _ = w.Write([]byte(fmt.Sprintf(
								`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-771","items":[{"type":"bwd","amount":0.60}]}],"next_token":"p2"}`,
								dayStart.Unix(),
							)))
							return
						}
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-771","items":[{"type":"bwd","amount":0.60}]}],"next_token":null}`,
							dayStart.Unix(),
						)))
					case 1:
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"success":true,"count":1,"total":1,"results":[{"day":%d,"type":"instance","source":"instance-771","items":[{"type":"bwd","amount":0.60}]}],"next_token":null}`,
							dayStart.Unix(),
						)))
					default:
						if tok == "" {
							_, _ = w.Write([]byte(fmt.Sprintf(
								`{"success":true,"count":1,"total":2,"results":[{"day":%d,"type":"instance","source":"instance-771","items":[{"type":"bwd","amount":0.60}]}],"next_token":"p2"}`,
								dayStart.Unix(),
							)))
							return
						}
						_, _ = w.Write([]byte(fmt.Sprintf(
							`{"success":true,"count":1,"total":2,"results":[{"day":%d,"type":"instance","source":"instance-999999","items":[{"type":"bwd","amount":5.00}]}],"next_token":null}`,
							dayStart.Unix(),
						)))
					}
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			vm1 := newVast(vastSrv.URL, "vast-key")
			vm1.a.sleep = func(context.Context, time.Duration) error { return nil }
			f1.now = func() time.Time { return t0 }
			f1.markets = []Market{vm1}
			f1.examiner = nil

			// Duplicate across advancing cursor p2 -> null: MUST NOT sum $0.60+$0.60=$1.20 or mark complete!
			vDup, err := f1.look(context.Background())
			if err != nil {
				t.Fatalf("dup look: %v", err)
			}
			if math.Abs(vDup.Today-0.65) > 1e-4 {
				t.Fatalf("duplicate cross-page row poisoned spend! want $0.65, got $%.4f", vDup.Today)
			}
			if f1.chargesSyncedAt["vast"] != (time.Time{}) {
				t.Fatalf("duplicate cross-page row MUST NOT mark billing coverage complete")
			}

			// Restart with healthy $0.60 invoice -> MUST remain $0.65 (NOT stuck at $1.25)!
			mode.Store(1)
			rp2, st2 := newFakeRunPod(t), newFakeStet(t)
			f2, _ := testFleet(t, rp2, st2, 2)
			f2.o.Home = f1.o.Home
			f2.now = func() time.Time { return t0 }
			vm2 := newVast(vastSrv.URL, "vast-key")
			vm2.a.sleep = func(context.Context, time.Duration) error { return nil }
			f2.markets = []Market{vm2}
			f2.examiner = nil
			vHealthy, err := f2.look(context.Background())
			if err != nil {
				t.Fatalf("healthy restarted look: %v", err)
			}
			if math.Abs(vHealthy.Today-0.65) > 1e-4 {
				t.Fatalf("after restart with healthy $0.60 invoice want $0.65, got $%.4f", vHealthy.Today)
			}

			// Control: two disjoint pages (total=2, count=1 each) succeed cleanly and produce $0.65!
			mode.Store(2)
			resDisj, errDisj := vm2.TransferChargesDetailed(context.Background(), dayStart, t0)
			if errDisj != nil || !resDisj.CompleteDays[dayKey] || math.Abs(resDisj.ByContract["771"][dayKey].Down-0.60) > 1e-6 {
				t.Fatalf("two disjoint pages control failed: res=%+v err=%v", resDisj, errDisj)
			}
		})
	})

	t.Run("p2_7_first_page_404_after_established_support_fails_closed_same_process_and_after_restart", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
		created := t0.Add(-5 * time.Minute)
		cur := t0
		var chargeStep atomic.Int32 // 1 = 200 empty; 2 = single 404; 3+ = 200 with $2.00 charge
		var chargeCalls, rentCalls atomic.Int32

		rp, st := newFakeRunPod(t), newFakeStet(t)
		f, _ := testFleet(t, rp, st, 2)
		owner := loadOrCreateExaminerOwner(f.o.Home)
		exLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-404"

		vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"instances":[{"id":779,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
					exLabel, created.Unix(),
				)))
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				n := chargeCalls.Add(1)
				step := chargeStep.Load()
				switch {
				case step == 1:
					_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
				case step == 2:
					// Return ONE 404 on today's first request, then $2.00 on the next request!
					if n == 2 {
						http.NotFound(w, r)
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"count":1,"total":1,"results":[{"day":%d,"type":"instance","source":"instance-779","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`,
						cur.Unix(),
					)))
				case step == 3:
					// Persistent 404 after restart -> MUST still fail closed (NOT Unsupported)!
					http.NotFound(w, r)
				}
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				_, _ = w.Write([]byte(`{"offers":[{"id":400701,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				rentCalls.Add(1)
				_, _ = w.Write([]byte(`{"success":true,"new_contract":884007}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer vastSrv.Close()

		vm := newVast(vastSrv.URL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f.now = func() time.Time { return cur }
		f.o.MaxWorkers = 4
		f.o.MaxHourly = 5.0
		f.o.DailyBudget = 1.00
		f.markets = []Market{vm}
		f.examiner = nil
		if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
			t.Fatal(err)
		}

		// Step 1: Successful initial sync establishes endpoint support (even with empty results!).
		chargeStep.Store(1)
		v1, err := f.look(context.Background())
		if err != nil {
			t.Fatalf("Step 1 look: %v", err)
		}
		if !v1.Ledger.BillingSupported["vast"] {
			t.Fatalf("expected fleet.json to persist BillingSupported[vast]=true after HTTP 200 sync")
		}

		// Step 2: Advance clock 1 minute; first billing request returns 404, second returns $2.00!
		cur = cur.Add(time.Minute)
		chargeStep.Store(2)
		rented, err := cmdUpRentals(context.Background(), f, 1)
		if err != nil || len(rented) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("first-page 404 after working sync MUST trigger refresh and block under $1 cap: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
		}
		if chargeCalls.Load() < 3 {
			t.Fatalf("expected refresh to read the follow-up $2 charge response (calls>=3), got %d", chargeCalls.Load())
		}

		// Step 3: Restart fresh CLI with fresh vastMarket on same Home (empty DatedCharges, only BillingSupported=true):
		// a first-page 404 MUST STILL fail closed instead of downgrading to Unsupported!
		lClean, err := f.readLedger()
		if err != nil {
			t.Fatal(err)
		}
		lClean.DatedCharges = nil
		if err := f.writeLedger(lClean); err != nil {
			t.Fatal(err)
		}
		chargeStep.Store(3)
		rp2, st2 := newFakeRunPod(t), newFakeStet(t)
		f2, _ := testFleet(t, rp2, st2, 2)
		f2.o.Home = f.o.Home
		f2.now = func() time.Time { return cur }
		f2.o.MaxWorkers = 4
		f2.o.MaxHourly = 5.0
		f2.o.DailyBudget = 1.00
		vm2 := newVast(vastSrv.URL, "vast-key")
		vm2.a.sleep = func(context.Context, time.Duration) error { return nil }
		f2.markets = []Market{vm2}
		f2.examiner = nil

		rented2, err2 := cmdUpRentals(context.Background(), f2, 1)
		if err2 != nil || len(rented2) != 0 || rentCalls.Load() != 0 {
			t.Fatalf("restarted CLI first-page 404 after persisted BillingSupported MUST fail closed: rented=%d calls=%d err=%v", len(rented2), rentCalls.Load(), err2)
		}
	})

	t.Run("gate4_r40_audit_fixes", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)

		t.Run("p1_1_reconcile_defers_when_examiner_or_worker_appears_during_search", func(t *testing.T) {
			cur := t0
			var searchRan atomic.Bool
			var rentCalls atomic.Int32
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			owner := loadOrCreateExaminerOwner(f.o.Home)
			exLabel := examinerLabelPrefix + "-" + owner + "-s3-o00040-g4p11"
			st.work = Work{Rounds: []WorkRound{{ID: "s3-o00040", ExamAt: 0}}}

			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					if !searchRan.Load() {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":801,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":1.20,"dph_total":1.20,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						exLabel, t0.Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					cur = cur.Add(2 * time.Minute)
					searchRan.Store(true)
					_, _ = w.Write([]byte(`{"offers":[{"id":401101,"gpu_name":"RTX 5090","num_gpus":1,"gpu_ram":32768,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":2000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.60,"dph_base":0.60,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":13.3,"geolocation":"US"}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":884101}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.now = func() time.Time { return cur }
			f.o.MaxWorkers = 1
			f.o.MaxHourly = 1.50
			f.o.DailyBudget = 0
			f.o.Examiner.MaxPrice = 1.50
			f.markets = []Market{vm}
			f.examiner = newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, f.o.Home, vm, func() time.Time { return cur }, f.say, false)
			f.examiner.owner = owner

			if err := reconcileExaminerOnce(context.Background(), f); err != nil {
				t.Fatalf("reconcileExaminerOnce: %v", err)
			}
			if rentCalls.Load() != 0 {
				t.Fatalf("Gate 4 P1-1: Examiner.Reconcile rented a duplicate examiner after 801 appeared mid-search (calls=%d)", rentCalls.Load())
			}
		})

		t.Run("p1_2_stale_rental_outage_defers_and_resumed_worker_blocks_create", func(t *testing.T) {
			cur := t0
			var searchRan atomic.Bool
			var vastOutage atomic.Bool
			var rentCalls atomic.Int32
			rp, st := newFakeRunPod(t), newFakeStet(t)
			f, _ := testFleet(t, rp, st, 2)
			_ = loadOrCreateExaminerOwner(f.o.Home)
			vastSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					if vastOutage.Load() {
						http.Error(w, "upstream down", http.StatusInternalServerError)
						return
					}
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					cur = cur.Add(2 * time.Minute)
					searchRan.Store(true)
					vastOutage.Store(true)
					_, _ = w.Write([]byte(`{"offers":[{"id":401201,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCalls.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":884102}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrv.Close()

			vm := newVast(vastSrv.URL, "vast-key")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			f.now = func() time.Time { return cur }
			f.o.MaxWorkers = 2
			f.o.MaxHourly = 5.0
			f.o.DailyBudget = 0
			f.markets = append(f.markets, vm)
			f.examiner = nil
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(f.o.Home); err != nil {
				t.Fatal(err)
			}

			rented, err := cmdUpRentals(context.Background(), f, 1)
			if err != nil || len(rented) != 0 || rentCalls.Load() != 0 || !searchRan.Load() {
				t.Fatalf("Gate 4 P1-2: stale Vast listing 500 during search MUST defer create even with DailyBudget=0: rented=%d calls=%d err=%v", len(rented), rentCalls.Load(), err)
			}

			// Now Vast recovers, while a RunPod worker appears mid-search filling --max 1!
			vastOutage.Store(false)
			f.o.MaxWorkers = 1
			rp.pods["rp-mid"] = &Pod{ID: "rp-mid", Name: f.keys[0].Handle, Status: "RUNNING", Cost: 0.30, CreatedAt: cur}
			vFresh := &View{Ledger: &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}, AnsweredMarkets: map[string]bool{"runpod": true, "vast": true}}
			f.rentalsSyncedAt["runpod"] = cur.Add(-2 * time.Minute)
			f.rentalsSyncedAt["vast"] = cur
			f.vastRentalsSyncedAt = cur
			if _, err := f.currentSpentToday(context.Background(), vFresh); err != nil {
				t.Fatalf("currentSpentToday with mid-search RunPod worker: %v", err)
			}
			if vFresh.liveWorkerCount() != 1 || math.Abs(vFresh.Hourly-0.30) > 1e-6 {
				t.Fatalf("Gate 4 P1-2: stale RunPod worker refresh want live=1 hourly=$0.30, got live=%d hourly=%.4f", vFresh.liveWorkerCount(), vFresh.Hourly)
			}
		})

		t.Run("p1_3_p1_4_p2_2_p2_3_destroyed_tracked_pendingrent_unresolved_offline_and_retry", func(t *testing.T) {
			tStart := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
			tOff := time.Date(2026, 11, 28, 1, 5, 0, 0, time.UTC) // $0.65 compute @ $0.60/h
			tLater := time.Date(2026, 11, 28, 4, 5, 0, 0, time.UTC)

			// P1-3: Examiner.Reconcile retires already-destroyed instance WITHOUT calling EndExaminer or blocking replacement!
			home3 := t.TempDir()
			owner3 := loadOrCreateExaminerOwner(home3)
			prov3 := &fakeExaminerProv{
				insts: map[string]ExaminerInstance{
					"803": {
						ID: "803", Label: examinerLabelPrefix + "-" + owner3 + "-s3-o00040-old",
						State: "gone", Status: "destroyed", Price: 0.60, Created: tStart,
					},
				},
				offers: []ExaminerOffer{{ID: "off-new", Card: "RTX 5090", Price: 0.60}},
				endErr: map[string]error{"803": errors.New("400 instance already destroyed")},
			}
			ex3 := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: time.Hour, MaxPrice: 1.50}, home3, prov3, func() time.Time { return tOff }, nil, false)
			ex3.owner = owner3
			ex3.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home3, "spent.jsonl"), rec) }
			if err := ex3.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00040", ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0}); err != nil {
				t.Fatalf("Gate 4 P1-3: Reconcile failed on already-destroyed instance: %v", err)
			}
			if len(prov3.ended) != 0 || len(prov3.rented) != 1 || !spentHasExaminer(home3, "803") {
				t.Fatalf("Gate 4 P1-3: already-destroyed 803 must retire without EndExaminer and allow replacement: ended=%v rented=%d retired=%v", prov3.ended, len(prov3.rented), spentHasExaminer(home3, "803"))
			}

			// P1-3: snapshotFromStateWithDatedResolvedExtra respects State="ended" on InstanceID & Unresolved!
			liveT, hrT, accT := snapshotFromStateWithDatedResolvedExtra(
				examinerState{
					InstanceID: "805", Price: 0.60, Created: tStart,
					Unresolved: []ExaminerInstance{{ID: "806", Price: 0.60, Created: tStart}},
				},
				t.TempDir(), tLater, 10*time.Hour, 1.50, nil, nil,
				[]ExaminerInstance{
					{ID: "805", State: "ended", Price: 0.60, Created: tStart, ObservedLiveAt: tOff},
					{ID: "806", State: "ended", Price: 0.60, Created: tStart, ObservedLiveAt: tOff},
				},
			)
			if liveT != 0 || hrT != 0 || math.Abs(accT-1.30) > 1e-4 {
				t.Fatalf("Gate 4 P1-3: ended InstanceID/Unresolved want live=0 hr=0 acc=$1.30, got live=%d hr=%.4f acc=%.4f", liveT, hrT, accT)
			}

			// P1-4: PendingRent materializing directly as destroyed (zero Created/Price/Transfer) preserves exSt spend!
			rp4, st4 := newFakeRunPod(t), newFakeStet(t)
			f4, _ := testFleet(t, rp4, st4, 1)
			owner4 := loadOrCreateExaminerOwner(f4.o.Home)
			lbl4 := examinerLabelPrefix + "-" + owner4 + "-s3-o00040-p14"
			if err := writeExaminerState(f4.o.Home, &examinerState{
				PendingRent: true, ReservedLabel: lbl4, Created: tStart, Price: 1.50,
				TransferDollars: 1.80, TransferEstimated: true,
			}); err != nil {
				t.Fatal(err)
			}
			l4 := &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}
			if _, err := f4.recordListedExaminers(context.Background(), l4, []Rental{
				{Market: "vast", ID: "807", Name: lbl4, State: "gone", Status: "destroyed"},
			}, map[string]bool{"vast": true}, tOff); err != nil {
				t.Fatal(err)
			}
			sum4, err := f4.readSpentSummary()
			if err != nil {
				t.Fatal(err)
			}
			rec4 := sum4.byContract["vast:807"]
			want4 := 1.50*(65.0/60.0) + 1.80 // $1.625 compute + $1.80 transfer = $3.425
			if got4 := rec4.dollarsBetween(tStart, tOff); math.Abs(got4-want4) > 1e-4 {
				t.Fatalf("Gate 4 P1-4: destroyed PendingRent dropped exSt metadata! want $%.4f, got $%.4f (rec=%+v)", want4, got4, rec4)
			}

			// P2-2: Fresh CLI preserves offline Unresolved interval across restart (stays $0.65, not $2.45)!
			rp22, st22 := newFakeRunPod(t), newFakeStet(t)
			f22, _ := testFleet(t, rp22, st22, 1)
			owner22 := loadOrCreateExaminerOwner(f22.o.Home)
			lbl22 := examinerLabelPrefix + "-" + owner22 + "-s3-o00040-p22"
			if err := writeExaminerState(f22.o.Home, &examinerState{
				Unresolved: []ExaminerInstance{{
					ID: "808", Label: lbl22, State: "stopped", Status: "offline",
					Stopped: true, Offline: true, Price: 0.60, Created: tStart,
					StoppedAt: tOff, StoppedSeen: tOff,
					Segments: []billingSegment{{Start: tStart, End: tOff, Rate: 0.60}},
				}},
			}); err != nil {
				t.Fatal(err)
			}
			l22 := &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}
			f22.now = func() time.Time { return tLater }
			if _, err := f22.recordListedExaminers(context.Background(), l22, []Rental{
				{Market: "vast", ID: "808", Name: lbl22, State: "stopped", Status: "offline", Offline: true, Price: 0.60, Created: tStart},
			}, map[string]bool{"vast": true}, tLater); err != nil {
				t.Fatal(err)
			}
			_, h22, acc22, err := f22.examinerSnapshotFor(l22)
			if err != nil {
				t.Fatal(err)
			}
			if h22 != 0 || math.Abs(acc22-0.65) > 1e-4 {
				t.Fatalf("Gate 4 P2-2: fresh CLI overbilled offline Unresolved examiner! want h=0 acc=$0.65, got h=%.4f acc=%.4f", h22, acc22)
			}

			// P2-3: Frozen State="ended" PendingRent-matched examiner retries spent.jsonl when omitted!
			rp23, st23 := newFakeRunPod(t), newFakeStet(t)
			f23, _ := testFleet(t, rp23, st23, 1)
			owner23 := loadOrCreateExaminerOwner(f23.o.Home)
			lbl23 := examinerLabelPrefix + "-" + owner23 + "-s3-o00040-p23"
			if err := writeExaminerState(f23.o.Home, &examinerState{
				PendingRent: true, ReservedLabel: lbl23, Created: tStart, Price: 0.60,
			}); err != nil {
				t.Fatal(err)
			}
			l23 := &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}
			f23.o.DryRun = true
			if _, err := f23.recordListedExaminers(context.Background(), l23, []Rental{
				{Market: "vast", ID: "809", Name: lbl23, State: "gone", Status: "destroyed", Price: 0.60, Created: tStart},
			}, map[string]bool{"vast": true}, tOff); err != nil {
				t.Fatal(err)
			}
			f23.o.DryRun = false
			if _, err := f23.recordListedExaminers(context.Background(), l23, nil, map[string]bool{"vast": true}, tLater); err != nil {
				t.Fatal(err)
			}
			if !spentHasExaminer(f23.o.Home, "809") {
				t.Fatalf("Gate 4 P2-3: frozen ended PendingRent examiner MUST retry spent.jsonl when omitted")
			}
		})

		t.Run("p1_5_p1_6_p2_1_p2_4_p3_1_billing_edges_standalone_support_reserved_hourly_and_down_429", func(t *testing.T) {
			dayStart := startOfDay(t0)
			dayKey := dayStart.Format("2006-01-02")

			// P1-5a: Valid multi-row flat bwd+bwu for same contract with count=2, total=2 MUST succeed!
			srvFlat := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"count":2,"total":2,"results":[`+
						`{"id":1,"day":%d,"type":"bwd","source":"instance-810","amount":0.40},`+
						`{"id":2,"day":%d,"type":"bwu","source":"instance-810","amount":0.20}`+
						`],"next_token":null}`,
					dayStart.Unix(), dayStart.Unix(),
				)))
			}))
			defer srvFlat.Close()
			resFlat, errFlat := newVast(srvFlat.URL, "k").TransferChargesDetailed(context.Background(), dayStart, t0)
			if errFlat != nil || !resFlat.CompleteDays[dayKey] || math.Abs(resFlat.ByContract["810"][dayKey].Down-0.40) > 1e-6 || math.Abs(resFlat.ByContract["810"][dayKey].Up-0.20) > 1e-6 {
				t.Fatalf("Gate 4 P1-5a: valid flat bwd+bwu rows failed: res=%+v err=%v", resFlat, errFlat)
			}

			// P1-5b: Stalled ID-bearing Page 1 repeating id:101 from Page 0 MUST fail coverage (not CompleteDays=true)!
			srvStall := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				next := `"p2"`
				if r.URL.Query().Get("after_token") == "p2" {
					next = `null`
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"id":101,"day":%d,"type":"instance","source":"instance-811","items":[{"type":"bwd","amount":0.60}]}],"next_token":%s}`,
					dayStart.Unix(), next,
				)))
			}))
			defer srvStall.Close()
			resStall, errStall := newVast(srvStall.URL, "k").TransferChargesDetailed(context.Background(), dayStart, t0)
			if errStall == nil || resStall.CompleteDays[dayKey] || math.Abs(resStall.ByContract["811"][dayKey].Down-0.60) > 1e-6 {
				t.Fatalf("Gate 4 P1-5b: stalled ID-bearing page MUST fail coverage and keep $0.60: res=%+v err=%v", resStall, errStall)
			}

			// P1-5c: Mixed un-ID'd Page 0 -> ID'd Page 1 for same contract MUST fail and keep ONLY $0.60!
			srvMix := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Query().Get("after_token") == "" {
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"results":[{"day":%d,"type":"instance","source":"instance-812","items":[{"type":"bwd","amount":0.60}]}],"next_token":"p2"}`,
						dayStart.Unix(),
					)))
					return
				}
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"results":[{"id":102,"day":%d,"type":"instance","source":"instance-812","items":[{"type":"bwd","amount":0.60}]}],"next_token":null}`,
					dayStart.Unix(),
				)))
			}))
			defer srvMix.Close()
			resMix, errMix := newVast(srvMix.URL, "k").TransferChargesDetailed(context.Background(), dayStart, t0)
			if errMix == nil || resMix.CompleteDays[dayKey] || math.Abs(resMix.ByContract["812"][dayKey].Down-0.60) > 1e-6 {
				t.Fatalf("Gate 4 P1-5c: mixed un-ID'd -> ID'd cross-page duplicate MUST fail and keep $0.60: res=%+v err=%v", resMix, errMix)
			}

			// P1-6: Standalone Examiner persists billing support across restart (even after empty 200), so post-restart 404 fails closed!
			var mode6 atomic.Int32 // 0 = 200 empty; 1 = 404
			srv6 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if mode6.Load() == 0 {
					_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
					return
				}
				http.NotFound(w, r)
			}))
			defer srv6.Close()
			home6 := t.TempDir()
			ex6a := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: time.Hour, MaxPrice: 1.50}, home6, newVast(srv6.URL, "k"), func() time.Time { return t0 }, nil, false)
			if _, err := ex6a.syncDatedCharges(context.Background(), &examinerState{}, nil, t0); err != nil {
				t.Fatalf("P1-6 initial 200 sync: %v", err)
			}
			mode6.Store(1)
			ex6b := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: time.Hour, MaxPrice: 1.50}, home6, newVast(srv6.URL, "k"), func() time.Time { return t0.Add(time.Minute) }, nil, false)
			if _, err := ex6b.syncDatedCharges(context.Background(), &examinerState{}, nil, t0.Add(time.Minute)); err == nil {
				t.Fatalf("Gate 4 P1-6: standalone Examiner MUST fail closed on post-restart 404 after prior 200")
			}

			// P2-1: syncExaminerView clears v.ExaminerReservedHourly once v.ExaminerLive > 0!
			rp21, st21 := newFakeRunPod(t), newFakeStet(t)
			f21, _ := testFleet(t, rp21, st21, 1)
			_ = loadOrCreateExaminerOwner(f21.o.Home)
			v21 := &View{
				Ledger: &ledger{
					Pods: map[string]*podRecord{},
					Examiners: map[string]*ExaminerInstance{
						"813": {ID: "813", State: "running", Price: 1.20, Created: t0.Add(-10 * time.Minute), ObservedLiveAt: t0},
					},
				},
				ExaminerReservedHourly: 1.50,
			}
			f21.now = func() time.Time { return t0 }
			if err := f21.syncExaminerView(v21); err != nil {
				t.Fatal(err)
			}
			if v21.ExaminerLive != 1 || v21.ExaminerReservedHourly != 0 || math.Abs(v21.Hourly-1.20) > 1e-6 {
				t.Fatalf("Gate 4 P2-1: syncExaminerView must clear ExaminerReservedHourly when ExaminerLive>0: live=%d reserved=%.2f hourly=%.2f",
					v21.ExaminerLive, v21.ExaminerReservedHourly, v21.Hourly)
			}

			// P2-4: cmdDown --force does NOT sleep behind 429 Retry-After on an unrelated omitted Vast worker in l.Pods!
			var slept24 atomic.Int64
			srv24 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
				case r.Method == "GET" && r.URL.Path == "/api/v0/instances/555/":
					w.Header().Set("Retry-After", "120")
					http.Error(w, "rate limited", http.StatusTooManyRequests)
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv24.Close()
			rp24, st24 := newFakeRunPod(t), newFakeStet(t)
			f24, _ := testFleet(t, rp24, st24, 2)
			h24 := f24.keys[0].Handle
			rp24.pods["rp-down-24"] = &Pod{ID: "rp-down-24", Name: h24, Status: "RUNNING", Cost: 0.30, CreatedAt: t0.Add(-10 * time.Minute)}
			if err := f24.writeLedger(&ledger{
				Pods: map[string]*podRecord{
					"vast:555": {ID: "555", Market: "vast", Handle: f24.keys[1].Handle, Cost: 0.40, Start: t0.Add(-time.Hour), Alive: t0.Add(-5 * time.Minute)},
				},
			}); err != nil {
				t.Fatal(err)
			}
			vm24 := newVast(srv24.URL, "k")
			vm24.a.sleep = func(_ context.Context, d time.Duration) error {
				slept24.Add(int64(d))
				return nil
			}
			f24.now = func() time.Time { return t0 }
			f24.markets = append(f24.markets, vm24)
			if err := cmdDown(context.Background(), f24, true, []string{h24}); err != nil {
				t.Fatalf("Gate 4 P2-4: cmdDown --force failed: %v", err)
			}
			if _, still := rp24.pods["rp-down-24"]; still || slept24.Load() != 0 {
				t.Fatalf("Gate 4 P2-4: cmdDown --force must delete immediately without 429 sleep: still=%v slept=%v", still, time.Duration(slept24.Load()))
			}

			// P3-1: rentalStatePriority ranks stopped above gone!
			if !betterRental(&Rental{State: "gone", Price: 0.60}, &Rental{State: "stopped", Price: 0}) {
				t.Fatalf("Gate 4 P3-1: stopped rental MUST outrank gone rental in betterRental")
			}

			// Pass 2 P1-A: Mid-search newly visible Vast worker (with $2 bwd charge) and RunPod worker ($1.50 compute)
			// MUST be recorded into v.Ledger.Pods BEFORE syncDatedCharges/spentFor and block --daily-budget!
			curA := t0
			var searchRanA atomic.Bool
			var rentCallsA atomic.Int32
			rpA, stA := newFakeRunPod(t), newFakeStet(t)
			fA, _ := testFleet(t, rpA, stA, 3)
			workerHandle := fA.keys[1].Handle
			vastSrvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					if !searchRanA.Load() {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":901,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 4090","dph_base":0.20,"dph_total":0.20,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						workerHandle, t0.Add(-15*time.Minute).Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					if !searchRanA.Load() {
						_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"success":true,"count":1,"total":1,"results":[{"day":%d,"type":"instance","source":"instance-901","items":[{"type":"bwd","amount":2.00}]}],"next_token":null}`,
						dayStart.Unix(),
					)))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					curA = curA.Add(2 * time.Minute)
					searchRanA.Store(true)
					_, _ = w.Write([]byte(`{"offers":[{"id":402101,"gpu_name":"RTX 4090","num_gpus":1,"gpu_ram":24576,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":1000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.20,"dph_base":0.20,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":12.6}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					rentCallsA.Add(1)
					_, _ = w.Write([]byte(`{"success":true,"new_contract":884201}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer vastSrvA.Close()
			vmA := newVast(vastSrvA.URL, "k")
			vmA.a.sleep = func(context.Context, time.Duration) error { return nil }
			fA.now = func() time.Time { return curA }
			fA.o.MaxWorkers = 4
			fA.o.MaxHourly = 5.0
			fA.o.DailyBudget = 1.00
			fA.markets = []Market{vmA}
			fA.examiner = nil
			if err := (&Arming{Armed: map[string]Armed{"vast": {At: 1}}}).save(fA.o.Home); err != nil {
				t.Fatal(err)
			}
			rentedA, errA := cmdUpRentals(context.Background(), fA, 1)
			if errA != nil || len(rentedA) != 0 || rentCallsA.Load() != 0 {
				t.Fatalf("Pass 2 P1-A: mid-search Vast worker 901 with $2 invoice MUST block under $1 cap: rented=%d calls=%d err=%v", len(rentedA), rentCallsA.Load(), errA)
			}

			// Pass 2 P1-B: Standalone Examiner.Reconcile persists lastExLive across non-stale refreshAdmission after tier-0 errNoRoom!
			curB := t0
			homeB := t.TempDir()
			ownerB := loadOrCreateExaminerOwner(homeB)
			var listStepB atomic.Int32
			var rentCallsB atomic.Int32
			srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					if listStepB.Load() == 0 {
						_, _ = w.Write([]byte(`{"instances":[],"next_token":null}`))
						return
					}
					_, _ = w.Write([]byte(fmt.Sprintf(
						`{"instances":[{"id":902,"label":%q,"actual_status":"running","intended_status":"running","cur_state":"running","gpu_name":"RTX 5090","dph_base":0.60,"dph_total":0.60,"disk_space":80,"inet_down_cost":0,"start_date":%d}],"next_token":null}`,
						examinerLabelPrefix+"-"+ownerB+"-s3-o00040-p1b", t0.Unix(),
					)))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_, _ = w.Write([]byte(`{"success":true,"count":0,"total":0,"results":[],"next_token":null}`))
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					if listStepB.Load() == 0 {
						_, _ = w.Write([]byte(`{"offers":[{"id":402201,"gpu_name":"RTX 5090","num_gpus":1,"gpu_ram":32768,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":2000,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.60,"dph_base":0.60,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":13.3,"geolocation":"US"}]}`))
						return
					}
					curB = curB.Add(time.Second) // non-stale after tier-0 refresh!
					_, _ = w.Write([]byte(`{"offers":[{"id":402202,"gpu_name":"RTX 5090","num_gpus":1,"gpu_ram":32768,"cpu_cores_effective":8,"cpu_ram":32768,"disk_space":200,"inet_down":600,"inet_up":1000,"inet_down_cost":0,"inet_up_cost":0,"dph_total":0.60,"dph_base":0.60,"storage_cost":0,"verified":true,"rentable":true,"rented":false,"reliability2":0.99,"cuda_max_good":13.3,"geolocation":"US"}]}`))
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					c := rentCallsB.Add(1)
					if c == 1 {
						// Tier-0 offer stocks out after 40s during which owned examiner 902 appeared!
						curB = curB.Add(40 * time.Second)
						listStepB.Store(1)
						http.Error(w, `{"error":"no_such_ask"}`, http.StatusNotFound)
						return
					}
					_, _ = w.Write([]byte(`{"success":true,"new_contract":884202}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer srvB.Close()
			vmB := newVast(srvB.URL, "k")
			vmB.a.sleep = func(context.Context, time.Duration) error { return nil }
			exB := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: time.Hour, MaxPrice: 1.50}, homeB, vmB, func() time.Time { return curB }, nil, false)
			exB.owner = ownerB
			if err := exB.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00040", ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0}); err != nil {
				t.Fatalf("Pass 2 P1-B Reconcile: %v", err)
			}
			if rentCallsB.Load() != 1 {
				t.Fatalf("Pass 2 P1-B: standalone Reconcile MUST stop after discovering examiner 902 on tier-0 refresh (want 1 attempt, got %d)", rentCallsB.Load())
			}

			// Pass 2 P1-C: Same-page duplicate explicit row ID MUST fail coverage (cannot satisfy count=2/total=2)!
			srv1C := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"count":2,"total":2,"results":[`+
						`{"id":101,"day":%d,"type":"bwd","source":"instance-815","amount":0.40},`+
						`{"id":101,"day":%d,"type":"bwd","source":"instance-815","amount":0.40}`+
						`],"next_token":null}`,
					dayStart.Unix(), dayStart.Unix(),
				)))
			}))
			defer srv1C.Close()
			res1C, err1C := newVast(srv1C.URL, "k").TransferChargesDetailed(context.Background(), dayStart, t0)
			if err1C == nil || res1C.CompleteDays[dayKey] {
				t.Fatalf("Pass 2 P1-C: same-page duplicate explicit row id MUST fail coverage: res=%+v err=%v", res1C, err1C)
			}

			// Pass 2 P2-A: Valid multi-row distinct-ID type:"instance" response with count=2, total=2 MUST succeed!
			srv2A := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = w.Write([]byte(fmt.Sprintf(
					`{"success":true,"count":2,"total":2,"results":[`+
						`{"id":201,"day":%d,"type":"instance","source":"instance-816","items":[{"type":"bwd","amount":0.40}]},`+
						`{"id":202,"day":%d,"type":"instance","source":"instance-816","items":[{"type":"bwu","amount":0.20}]}`+
						`],"next_token":null}`,
					dayStart.Unix(), dayStart.Unix(),
				)))
			}))
			defer srv2A.Close()
			res2A, err2A := newVast(srv2A.URL, "k").TransferChargesDetailed(context.Background(), dayStart, t0)
			if err2A != nil || !res2A.CompleteDays[dayKey] || math.Abs(res2A.ByContract["816"][dayKey].Down-0.40) > 1e-6 || math.Abs(res2A.ByContract["816"][dayKey].Up-0.20) > 1e-6 {
				t.Fatalf("Pass 2 P2-A: valid multi-row distinct-ID type:instance rows MUST succeed: res=%+v err=%v", res2A, err2A)
			}

			// Pass 3 P2-1 + P3-1: Stale-discovered stopped worker sets PartialCost=true, preserves provider StoppedAt,
			// and reconcileStaleWorkerRentals skips contracts already retired in spent.jsonl!
			rpP3, stP3 := newFakeRunPod(t), newFakeStet(t)
			fP3, _ := testFleet(t, rpP3, stP3, 2)
			hP3 := fP3.keys[0].Handle
			if _, err := appendSpendRecord(fP3.spentLog(), podRecord{
				ID: "908", Market: "vast", Handle: fP3.keys[1].Handle, Cost: 0.40, DiskCost: 0.05,
				Start: t0.Add(-2 * time.Hour), End: t0.Add(-10 * time.Minute),
			}, true); err != nil {
				t.Fatal(err)
			}
			lP3 := &ledger{Pods: map[string]*podRecord{}, Pending: map[string]*pendingRent{}}
			vP3 := &View{Ledger: lP3}
			stopAtP3 := t0.Add(-30 * time.Minute)
			rawP3 := []Rental{
				{Market: "vast", ID: "907", Name: hP3, State: "stopped", Price: 0.05, DiskCost: 0.05, Created: t0.Add(-time.Hour), StoppedAt: stopAtP3},
				{Market: "vast", ID: "908", Name: fP3.keys[1].Handle, State: "stopped", Price: 0.05, DiskCost: 0.05, Created: t0.Add(-2 * time.Hour)},
			}
			reconciledP3, _, errP3 := fP3.reconcileWorkerRentals(context.Background(), lP3, rawP3, map[string]bool{"vast": true}, t0)
			if errP3 != nil {
				t.Fatalf("reconcileWorkerRentals: %v", errP3)
			}
			fP3.lastMarketRentals = map[string][]Rental{"vast": reconciledP3}
			fP3.reconcileStaleWorkerRentals(vP3, t0)
			rec907 := lP3.Pods["vast:907"]
			if rec907 == nil || !rec907.PartialCost || !rec907.StoppedAt.Equal(stopAtP3) {
				t.Fatalf("Pass 3 P2-1: stale stopped worker must preserve PartialCost=true and StoppedAt=%v, got %+v", stopAtP3, rec907)
			}
			if lP3.Pods["vast:908"] != nil || math.Abs(vP3.Hourly-0.05) > 1e-6 {
				t.Fatalf("Pass 3 P3-1: retired 908 must be skipped (want Hourly=$0.05 for 907 only), got pod908=%v hourly=%.4f", lP3.Pods["vast:908"], vP3.Hourly)
			}
		})
	})
}

func TestReview41(t *testing.T) {
	vastOfferPayload := func(id int64, dph float64) map[string]any {
		return map[string]any{
			"id": id, "gpu_name": "RTX 4090", "gpu_ram": 24576, "num_gpus": 1,
			"dph_base": dph, "dph_total": dph, "storage_cost": 0.0, "inet_down_cost": 0.0,
			"inet_down": 1000, "cuda_max_good": 13.0, "verification": "verified",
			"hosting_type": 1, "geolocation": "US", "gpu_arch": "nvidia",
			"machine_id": 4100 + id, "cpu_name": "AMD EPYC",
		}
	}
	newVastFleet := func(t *testing.T, home string, vastURL string, st *fakeStet, nowFn func() time.Time, keys []*Key, op *Key, maxWorkers int, maxHourly, dailyBudget float64) (*Fleet, *bytes.Buffer) {
		t.Helper()
		arm := &Arming{Armed: map[string]Armed{"vast": {At: 1}}, Curators: map[string]Armed{"vast": {At: 1}}}
		if err := arm.save(home); err != nil {
			t.Fatalf("arm.save: %v", err)
		}
		var out bytes.Buffer
		vm := newVast(vastURL, "vast-key")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		f := &Fleet{
			o: &Options{
				Home:         home,
				Market:       "vast",
				Cloud:        "ANY",
				Disk:         40,
				Idle:         10,
				MinGPUMemory: 16,
				MinCPU:       4,
				MinRAM:       12,
				MinCUDA:      "12.0",
				Every:        time.Minute,
				Policy: Policy{
					MaxWorkers:  maxWorkers,
					PerWorker:   4,
					MaxHourly:   maxHourly,
					DailyBudget: dailyBudget,
					Grace:       15 * time.Minute,
					Silence:     15 * time.Minute,
				},
			},
			markets: []Market{vm},
			fixed:   true,
			arming:  arm,
			st:      newStet(st.srv.URL),
			op:      op,
			out:     &out,
			now:     nowFn,
			keys:    keys,
			lease:   4 * time.Hour,
		}
		return f, &out
	}

	// P1 #1: Pending worker appearing mid-search (running, stopped, or destroyed) with a $2 invoice
	// must be adopted/retired before billing sync and block further creates under --daily-budget 1.
	t.Run("p1_1_pending_worker_mid_search_adoption_and_invoice", func(t *testing.T) {
		for _, mode := range []string{"running", "stopped", "destroyed"} {
			t.Run(mode, func(t *testing.T) {
				t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
				clk := newTestClock(t0)
				home := t.TempDir()
				st := newFakeStet(t)
				st.work = *round(20, 0, 0, 0)
				op, _ := newKey("op")
				k1, _ := newKey("stet-rp-01")
				k2, _ := newKey("stet-rp-02")
				st.workers[k1.Public] = true
				st.workers[k2.Public] = true

				var mu sync.Mutex
				appeared := false
				creates := 0
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mu.Lock()
					defer mu.Unlock()
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						insts := []map[string]any{}
						if appeared {
							inst := map[string]any{
								"id": 771, "label": k1.Handle, "gpu_name": "RTX 4090",
								"dph_base": 0.40, "dph_total": 0.40, "storage_total_cost": 0.02,
								"start_date": float64(t0.Add(-5 * time.Minute).Unix()),
							}
							switch mode {
							case "running":
								inst["actual_status"] = "running"
								inst["intended_status"] = "running"
								inst["cur_state"] = "running"
							case "stopped":
								inst["actual_status"] = "exited"
								inst["intended_status"] = "stopped"
								inst["cur_state"] = "stopped"
							case "destroyed":
								inst["actual_status"] = "destroyed"
								inst["intended_status"] = "deleted"
								inst["cur_state"] = "destroyed"
							}
							insts = append(insts, inst)
						}
						_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						charges := []map[string]any{}
						if appeared {
							charges = append(charges, map[string]any{
								"id": 9001, "instance_id": 771, "type": "instance",
								"day": float64(startOfDay(t0).Unix()), "start": float64(t0.Unix()), "end": float64(clk.Now().Unix()),
								"items": []map[string]any{{"type": "bwd", "amount": 2.00}},
							})
						}
						_ = json.NewEncoder(w).Encode(map[string]any{"charges": charges})
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						// Simulate slow offer search during which 771 materializes and incurs $2 invoice.
						clk.Advance(2 * time.Minute)
						appeared = true
						_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5001, 0.30)}})
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						creates++
						_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9900 + creates})
					default:
						w.WriteHeader(404)
					}
				}))
				defer srv.Close()

				f, out := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2}, op, 2, 5.0, 1.00)
				if err := f.writeLedger(&ledger{
					Pods: map[string]*podRecord{},
					Pending: map[string]*pendingRent{
						"pend-771": {
							ID: "pend-771", Market: "vast", Handle: k1.Handle, GPU: "RTX 4090",
							Cost: 0.40, Created: t0.Add(-5 * time.Minute),
						},
					},
				}); err != nil {
					t.Fatalf("seed ledger: %v", err)
				}

				if err := cmdUp(context.Background(), f, 1); err != nil {
					t.Fatalf("cmdUp (%s): %v\n%s", mode, err, out.String())
				}
				mu.Lock()
				gotCreates := creates
				mu.Unlock()
				if gotCreates != 0 {
					t.Fatalf("%s: expected 0 creates once pending worker 771 appeared with $2 invoice under $1 daily cap, got %d\n%s", mode, gotCreates, out.String())
				}
				lDisk, err := f.readLedger()
				if err != nil {
					t.Fatalf("readLedger (%s): %v", mode, err)
				}
				if len(lDisk.Pending) != 0 {
					t.Fatalf("%s: expected pending reservation cleared after adoption/retirement, got %+v", mode, lDisk.Pending)
				}
				dayKey := startOfDay(t0).Format("2006-01-02")
				if dc := lDisk.DatedCharges["vast:771"][dayKey]; dc.Down < 1.99 {
					t.Fatalf("%s: expected $2.00 dated invoice persisted for vast:771, got %+v", mode, lDisk.DatedCharges)
				}
				if mode == "destroyed" {
					sum, serr := f.readSpentSummary()
					if serr != nil || !sum.hasContract("vast", "771") || !sum.byPendingID["pend-771"] {
						t.Fatalf("destroyed: expected 771 retired in spent.jsonl with pend-771, got sum=%+v err=%v", sum, serr)
					}
				} else if lDisk.Pods["vast:771"] == nil {
					t.Fatalf("%s: expected 771 adopted into l.Pods, got %+v", mode, lDisk.Pods)
				}
				// Fresh restarted Fleet sees > $2 spent immediately.
				f2, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2}, op, 2, 5.0, 1.00)
				v2, err := f2.look(context.Background())
				if err != nil {
					t.Fatalf("restart look (%s): %v", mode, err)
				}
				if v2.Today < 2.0 {
					t.Fatalf("%s: expected restarted look Today >= $2.00, got $%.2f", mode, v2.Today)
				}
			})
		}
	})

	// P1 #2: Running worker transfer counter rise during offer search must persist to fleet.json
	// across restart, and persistence errors on this path must NOT be swallowed.
	t.Run("p1_2_running_worker_counter_persisted_and_write_errors_handled", func(t *testing.T) {
		t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
		clk := newTestClock(t0.Add(5 * time.Minute))
		home := t.TempDir()
		st := newFakeStet(t)
		st.work = *round(20, 0, 0, 0)
		op, _ := newKey("op")
		k1, _ := newKey("stet-rp-01")
		k2, _ := newKey("stet-rp-02")
		st.workers[k1.Public] = true
		st.workers[k2.Public] = true

		var mu sync.Mutex
		counterMode := "zero" // "zero" -> "two" -> "omitted"
		creates := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			defer mu.Unlock()
			switch {
			case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
				inst := map[string]any{
					"id": 771, "label": k1.Handle, "gpu_name": "RTX 4090",
					"actual_status": "running", "intended_status": "running", "cur_state": "running",
					"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
				}
				switch counterMode {
				case "zero":
					inst["transfer_cost"] = 0.0
				case "two":
					inst["transfer_cost"] = 2.00
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{inst}, "next_token": nil})
			case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
				_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
			case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
				clk.Advance(2 * time.Minute)
				if counterMode == "zero" {
					counterMode = "two"
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5002, 0.30)}})
			case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
				creates++
				_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9910 + creates})
			default:
				w.WriteHeader(404)
			}
		}))
		defer srv.Close()

		f1, out1 := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2}, op, 2, 5.0, 1.00)
		if err := cmdUp(context.Background(), f1, 1); err != nil {
			t.Fatalf("cmdUp #1: %v\n%s", err, out1.String())
		}
		mu.Lock()
		c1 := creates
		counterMode = "omitted"
		mu.Unlock()
		if c1 != 0 {
			t.Fatalf("cmdUp #1: expected 0 creates when counter rose to $2, got %d\n%s", c1, out1.String())
		}
		lDisk, err := f1.readLedger()
		if err != nil || lDisk.Pods["vast:771"] == nil || lDisk.Pods["vast:771"].ObservedTransferCost < 1.99 {
			t.Fatalf("expected $2.00 ObservedTransferCost persisted on disk, got pod=%+v err=%v", lDisk.Pods["vast:771"], err)
		}

		// Fresh CLI after restart when provider omits optional transfer counter MUST stay >= $2.05 and refuse create.
		clk.Advance(58 * time.Minute)
		f2, out2 := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2}, op, 2, 5.0, 1.00)
		err2 := cmdUp(context.Background(), f2, 1)
		if err2 != nil && !strings.Contains(err2.Error(), "daily budget") {
			t.Fatalf("cmdUp #2 after restart: unexpected err=%v\n%s", err2, out2.String())
		}
		mu.Lock()
		c2 := creates
		mu.Unlock()
		if c2 != 0 {
			t.Fatalf("cmdUp #2 after restart MUST refuse create using persisted $2 counter, got creates=%d\n%s", c2, out2.String())
		}
		v2, err := f2.look(context.Background())
		if err != nil || v2.Today < 2.05 {
			t.Fatalf("expected restarted Today >= $2.05, got $%.2f err=%v", v2.Today, err)
		}

		// Persistence failure handling: if fleet.json cannot be saved during pre-purchase refresh,
		// BOTH cmdUp and tick MUST return a persistence error (not silently succeed with nil) and create 0 rentals.
		for _, mode := range []string{"up", "tick"} {
			t.Run("write_error_"+mode, func(t *testing.T) {
				errHome := t.TempDir()
				clkE := newTestClock(t0.Add(5 * time.Minute))
				stE := newFakeStet(t)
				stE.work = Work{
					Rounds: []WorkRound{{ID: "s3-o00041", Entries: 10, GradesWanted: 20}},
				}
				stE.workers[k1.Public] = true
				stE.workers[k2.Public] = true
				var muE sync.Mutex
				raised := false
				errCreates := 0
				srvE := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					muE.Lock()
					defer muE.Unlock()
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						inst := map[string]any{
							"id": 772, "label": k1.Handle, "gpu_name": "RTX 4090",
							"actual_status": "running", "intended_status": "running", "cur_state": "running",
							"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
						}
						if raised {
							inst["transfer_cost"] = 2.00
						} else {
							inst["transfer_cost"] = 0.0
						}
						_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{inst}, "next_token": nil})
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						clkE.Advance(2 * time.Minute)
						raised = true
						// Block fleet.json.tmp write by creating a directory at fleet.json.tmp.
						_ = os.MkdirAll(filepath.Join(errHome, "fleet.json.tmp"), 0o700)
						_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5003, 0.30)}})
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						errCreates++
						_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9920})
					default:
						w.WriteHeader(404)
					}
				}))
				defer srvE.Close()
				t.Cleanup(func() { _ = os.RemoveAll(filepath.Join(errHome, "fleet.json.tmp")) })

				fe, outE := newVastFleet(t, errHome, srvE.URL, stE, clkE.Now, []*Key{k1, k2}, op, 2, 5.0, 1.00)
				var runErr error
				if mode == "up" {
					runErr = cmdUp(context.Background(), fe, 1)
				} else {
					runErr = tick(context.Background(), fe)
				}
				if runErr == nil || !strings.Contains(runErr.Error(), "fleet.json.tmp") {
					t.Fatalf("%s: expected persistence error when fleet.json write fails during pre-purchase refresh, got err=%v\n%s", mode, runErr, outE.String())
				}
				muE.Lock()
				gotC := errCreates
				muE.Unlock()
				if gotC != 0 {
					t.Fatalf("%s: expected 0 creates on persistence failure, got %d", mode, gotC)
				}
			})
		}
	})

	// P1 #3: Offline worker omitted from post-search listing must be checked by per-ID endpoint:
	// resumed -> blocks --max 1; uncertain 500 -> reserves slot & compute rate; 404 -> retires & allows create.
	t.Run("p1_3_omitted_offline_worker_per_id_lookup_blocks_max_1", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			lookupMode  string
			maxWorkers  int
			maxHourly   float64
			wantCreates int
		}{
			{name: "resumed_on_lookup_blocks_max_1", lookupMode: "running", maxWorkers: 1, maxHourly: 5.0, wantCreates: 0},
			{name: "uncertain_500_lookup_reserves_slot_under_max_1", lookupMode: "500", maxWorkers: 1, maxHourly: 5.0, wantCreates: 0},
			{name: "uncertain_500_lookup_reserves_compute_rate_under_max_hourly", lookupMode: "500", maxWorkers: 2, maxHourly: 0.70, wantCreates: 0},
			{name: "confirmed_404_lookup_retires_and_allows_create", lookupMode: "404", maxWorkers: 1, maxHourly: 5.0, wantCreates: 1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
				clk := newTestClock(t0.Add(10 * time.Minute))
				home := t.TempDir()
				st := newFakeStet(t)
				st.work = *round(20, 0, 0, 0)
				op, _ := newKey("op")
				k1, _ := newKey("stet-rp-01")
				k2, _ := newKey("stet-rp-02")
				st.workers[k1.Public] = true
				st.workers[k2.Public] = true

				var mu sync.Mutex
				omitted := false
				lookupHits := 0
				creates := 0
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mu.Lock()
					defer mu.Unlock()
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						insts := []map[string]any{}
						if !omitted {
							insts = append(insts, map[string]any{
								"id": 771, "label": k1.Handle, "gpu_name": "RTX 4090",
								"actual_status": "offline", "intended_status": "stopped", "cur_state": "offline",
								"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
							})
						}
						_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
					case r.Method == "GET" && r.URL.Path == "/api/v0/instances/771/":
						lookupHits++
						switch tc.lookupMode {
						case "running":
							_ = json.NewEncoder(w).Encode(map[string]any{
								"instances": map[string]any{
									"id": 771, "label": k1.Handle, "gpu_name": "RTX 4090",
									"actual_status": "running", "intended_status": "running", "cur_state": "running",
									"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
								},
							})
						case "500":
							w.WriteHeader(500)
							_, _ = w.Write([]byte(`{"msg":"backend error"}`))
						case "404":
							w.WriteHeader(404)
						}
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						clk.Advance(2 * time.Minute)
						omitted = true
						_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5004, 0.25)}})
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						creates++
						_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9930 + creates})
					default:
						w.WriteHeader(404)
					}
				}))
				defer srv.Close()

				f, out := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2}, op, tc.maxWorkers, tc.maxHourly, 10.0)
				// Seed full running rate $0.60/h on 771 so offline worker has known compute rate on resume/uncertainty.
				if err := f.writeLedger(&ledger{
					Pods: map[string]*podRecord{
						"vast:771": {
							ID: "771", Market: "vast", Handle: k1.Handle, GPU: "RTX 4090",
							Cost: 0.60, Start: t0, Alive: t0.Add(5 * time.Minute), Tracked: true,
						},
					},
					Pending: map[string]*pendingRent{},
				}); err != nil {
					t.Fatalf("seed ledger: %v", err)
				}
				if err := cmdUp(context.Background(), f, 1); err != nil {
					t.Fatalf("cmdUp (%s): %v\n%s", tc.name, err, out.String())
				}
				mu.Lock()
				gotLookups, gotCreates := lookupHits, creates
				mu.Unlock()
				if gotLookups == 0 {
					t.Fatalf("%s: expected per-ID lookup on omitted offline worker, got 0", tc.name)
				}
				if gotCreates != tc.wantCreates {
					t.Fatalf("%s: want %d creates, got %d\n%s", tc.name, tc.wantCreates, gotCreates, out.String())
				}
			})
		}
	})

	// P2 #4: Examiner and Fleet commands must share durable evidence of established billing support
	// in BOTH directions (examiner -> fleet AND fleet -> examiner).
	t.Run("p2_4_shared_durable_billing_support_between_examiner_and_fleet", func(t *testing.T) {
		t.Run("examiner_to_fleet", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
			clk := newTestClock(t0.Add(5 * time.Minute))
			home := t.TempDir()
			st := newFakeStet(t)
			st.work = *round(20, 0, 0, 0)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			st.workers[k1.Public] = true
			ownerID := loadOrCreateExaminerOwner(home)

			var mu sync.Mutex
			chargesStatus := 200
			chargesInvoice := false
			exDeleted := false
			creates := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				defer mu.Unlock()
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					insts := []map[string]any{}
					if !exDeleted {
						insts = append(insts, map[string]any{
							"id": 881, "label": examinerLabelPrefix + "-" + ownerID + "-r1-aabbccdd",
							"gpu_name": "RTX 5090", "actual_status": "running", "intended_status": "running",
							"cur_state": "running", "dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
						})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
				case r.Method == "DELETE" && r.URL.Path == "/api/v0/instances/881/":
					exDeleted = true
					_ = json.NewEncoder(w).Encode(map[string]any{"success": true})
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					if chargesStatus != 200 {
						w.WriteHeader(chargesStatus)
						return
					}
					rows := []map[string]any{}
					if chargesInvoice {
						rows = append(rows, map[string]any{
							"id": 9101, "instance_id": 881, "type": "instance",
							"day": float64(startOfDay(t0).Unix()), "start": float64(t0.Unix()), "end": float64(clk.Now().Unix()),
							"items": []map[string]any{{"type": "bwd", "amount": 2.00}},
						})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": rows})
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5005, 0.30)}})
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					creates++
					_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9940})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			// 1. Standalone examiner retires 881, gets 200 empty charges, writes examiner-billing-supported.
			vmEx := newVast(srv.URL, "vast-key")
			ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vmEx, clk.Now, nil, false)
			ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
			if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 1.00}); err != nil {
				t.Fatalf("examiner retire reconcile: %v", err)
			}
			if !hasExaminerBillingSupported(home) {
				t.Fatalf("expected examiner-billing-supported marker after 200 empty charges")
			}

			// 2. Fresh worker CLI (`up 1`) sees 404 on /api/v0/charges -> MUST fail closed (0 creates!).
			mu.Lock()
			chargesStatus = 404
			mu.Unlock()
			fUp, outUp := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 1.00)
			if err := cmdUp(context.Background(), fUp, 1); err != nil {
				t.Fatalf("cmdUp on 404: %v\n%s", err, outUp.String())
			}
			mu.Lock()
			c1 := creates
			chargesStatus = 200
			chargesInvoice = true
			mu.Unlock()
			if c1 != 0 {
				t.Fatalf("fresh up 1 MUST respect examiner-billing-supported and fail closed on 404, got creates=%d\n%s", c1, outUp.String())
			}

			// 3. Next response delivers $2 invoice for retired examiner 881 -> total >= $2.05, still 0 creates.
			fUp2, outUp2 := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 1.00)
			if err := cmdUp(context.Background(), fUp2, 1); err != nil && !strings.Contains(err.Error(), "daily budget") {
				t.Fatalf("cmdUp on 200 invoice: unexpected err=%v\n%s", err, outUp2.String())
			}
			vCheck, err := fUp2.look(context.Background())
			if err != nil || vCheck.Today < 2.04 {
				t.Fatalf("expected Today >= $2.05 with retired examiner invoice, got $%.2f err=%v", vCheck.Today, err)
			}
			mu.Lock()
			c2 := creates
			mu.Unlock()
			if c2 != 0 {
				t.Fatalf("expected 0 creates once $2 invoice arrived, got %d", c2)
			}
		})

		t.Run("fleet_to_examiner", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
			clk := newTestClock(t0.Add(5 * time.Minute))
			home := t.TempDir()
			st := newFakeStet(t)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			if err := appendExaminerSpend(filepath.Join(home, "spent.jsonl"), podRecord{
				ID: "882", Market: "vast", Handle: "examiner", GPU: "RTX 5090", Cost: 0.60,
				Start: t0, End: t0.Add(5 * time.Minute), For: "examiner",
			}); err != nil {
				t.Fatal(err)
			}
			var mu sync.Mutex
			chargesStatus := 200
			exCreates := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				defer mu.Unlock()
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{}, "next_token": nil})
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					if chargesStatus != 200 {
						w.WriteHeader(chargesStatus)
						return
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"offers": []map[string]any{{
							"id": 50901, "gpu_name": "RTX 5090", "num_gpus": 1,
							"dph_base": 0.60, "dph_total": 0.60, "cuda_max_good": 13.3, "inet_down": 2000,
						}},
					})
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					exCreates++
					_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9945})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			// Fleet status establishes Vast billing support -> fleet.json + marker.
			fSt, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 1.00)
			if _, err := fSt.look(context.Background()); err != nil {
				t.Fatalf("fleet look: %v", err)
			}
			// Remove standalone marker to verify Examiner ALSO consults fleet.json BillingSupported.
			_ = os.Remove(examinerBillingSupportedPath(home))

			mu.Lock()
			chargesStatus = 404
			mu.Unlock()
			vmEx := newVast(srv.URL, "vast-key")
			ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vmEx, clk.Now, nil, false)
			ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
			err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "s3-o00041", Entries: 1, ExamAt: 0}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 1.00, SpentToday: 0.05})
			if err == nil {
				t.Fatalf("expected standalone examiner Reconcile to fail closed on 404 when fleet.json recorded BillingSupported")
			}
			mu.Lock()
			gotC := exCreates
			mu.Unlock()
			if gotC != 0 {
				t.Fatalf("expected 0 examiner creates on 404 after established fleet billing support, got %d", gotC)
			}
		})
	})

	// P2 #5: Handle occupancy must be rechecked after refreshing inventory so occupied handles
	// are skipped in favor of the next free key (both post-search and during inner f.rent retries).
	t.Run("p2_5_handle_occupancy_rechecked_after_refresh", func(t *testing.T) {
		for _, innerRetry := range []bool{false, true} {
			name := "post_search_refresh"
			if innerRetry {
				name = "inner_rent_refresh_after_no_room"
			}
			t.Run(name, func(t *testing.T) {
				t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
				clk := newTestClock(t0)
				home := t.TempDir()
				st := newFakeStet(t)
				st.work = *round(20, 0, 0, 0)
				op, _ := newKey("op")
				k1, _ := newKey("stet-rp-01")
				k2, _ := newKey("stet-rp-02")
				k3, _ := newKey("stet-rp-03")
				for _, k := range []*Key{k1, k2, k3} {
					st.workers[k.Public] = true
				}

				var mu sync.Mutex
				occ1, occ2 := false, false
				var createdLabels []string
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mu.Lock()
					defer mu.Unlock()
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						insts := []map[string]any{}
						if occ1 {
							insts = append(insts, map[string]any{
								"id": 771, "label": k1.Handle, "gpu_name": "RTX 4090",
								"actual_status": "running", "intended_status": "running", "cur_state": "running",
								"dph_base": 0.30, "dph_total": 0.30, "start_date": float64(t0.Unix()),
							})
						}
						if occ2 {
							insts = append(insts, map[string]any{
								"id": 772, "label": k2.Handle, "gpu_name": "RTX 4090",
								"actual_status": "running", "intended_status": "running", "cur_state": "running",
								"dph_base": 0.30, "dph_total": 0.30, "start_date": float64(t0.Unix()),
							})
						}
						_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						clk.Advance(2 * time.Minute)
						occ1 = true
						_ = json.NewEncoder(w).Encode(map[string]any{
							"offers": []map[string]any{
								vastOfferPayload(5010, 0.25),
								vastOfferPayload(5011, 0.30),
							},
						})
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						var body struct {
							Label string `json:"label"`
						}
						_ = json.NewDecoder(r.Body).Decode(&body)
						if innerRetry && strings.HasSuffix(r.URL.Path, "/5010/") && body.Label == k2.Handle {
							// Offer 5010 returns 404 (no room) after 2 minutes while k2 becomes occupied externally!
							clk.Advance(2 * time.Minute)
							occ2 = true
							w.WriteHeader(404)
							_, _ = w.Write([]byte(`{"msg":"no_such_ask"}`))
							return
						}
						createdLabels = append(createdLabels, body.Label)
						_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9950 + len(createdLabels)})
					default:
						w.WriteHeader(404)
					}
				}))
				defer srv.Close()

				f, out := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2, k3}, op, 4, 5.0, 10.0)
				if err := cmdUp(context.Background(), f, 1); err != nil {
					t.Fatalf("cmdUp (%s): %v\n%s", name, err, out.String())
				}
				mu.Lock()
				gotLabels := append([]string(nil), createdLabels...)
				mu.Unlock()
				wantLabel := k2.Handle
				if innerRetry {
					wantLabel = k3.Handle
				}
				if len(gotLabels) != 1 || gotLabels[0] != wantLabel {
					t.Fatalf("%s: expected 1 create on %s, got %v\n%s", name, wantLabel, gotLabels, out.String())
				}
				lDisk, err := f.readLedger()
				if err != nil {
					t.Fatalf("readLedger: %v", err)
				}
				if lDisk.Pods["vast:771"] == nil || lDisk.Pods["vast:771"].Handle != k1.Handle {
					t.Fatalf("%s: expected 771 tracked under %s, got %+v", name, k1.Handle, lDisk.Pods)
				}
				if lDisk.Pods["vast:9951"] == nil || lDisk.Pods["vast:9951"].Handle != wantLabel {
					t.Fatalf("%s: expected 9951 tracked under %s, got %+v", name, wantLabel, lDisk.Pods)
				}
			})
		}
	})

	// P2 #6: Explicitly tracked examiner.json IDs (saved InstanceID and Unresolved) must persist
	// terminal and offline observations across CLI restarts & empty listings, with deduplicated spent.jsonl rows.
	t.Run("p2_6_explicit_examiner_json_ids_persist_terminal_and_offline", func(t *testing.T) {
		t.Run("saved_destroyed_then_restart_empty_and_repeated_destroyed", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
			clk := newTestClock(t0.Add(65 * time.Minute)) // 01:05 UTC -> 1h05m @ $0.60/h = $0.65
			home := t.TempDir()
			st := newFakeStet(t)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			ownerID := loadOrCreateExaminerOwner(home)
			label := examinerLabelPrefix + "-" + ownerID + "-r41-deadbeef"
			if err := writeExaminerState(home, &examinerState{
				InstanceID: "777", ReservedLabel: label, RoundID: "r41",
				Price: 0.60, Created: t0, ObservedLiveAt: t0,
			}); err != nil {
				t.Fatal(err)
			}

			var mu sync.Mutex
			listMode := "destroyed" // "destroyed" -> "empty" -> "destroyed"
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				defer mu.Unlock()
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					insts := []map[string]any{}
					if listMode == "destroyed" {
						insts = append(insts, map[string]any{
							"id": 777, "label": label, "gpu_name": "RTX 5090",
							"actual_status": "destroyed", "intended_status": "deleted", "cur_state": "destroyed",
							"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
						})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			// 1. At 01:05 UTC: destroyed -> 0 slots and $0.65, plus terminal journal row.
			f1, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
			v1, err := f1.look(context.Background())
			if err != nil {
				t.Fatalf("look @ 01:05: %v", err)
			}
			if v1.ExaminerLive != 0 || math.Abs(v1.Today-0.65) > 0.01 {
				t.Fatalf("@01:05 destroyed: want 0 slots and $0.65, got live=%d today=$%.4f", v1.ExaminerLive, v1.Today)
			}

			// 2. Restart at 04:05 UTC with EMPTY listing -> MUST stay 0 slots and $0.65 (NOT 1 slot & $2.45!).
			clk.Set(t0.Add(4*time.Hour + 5*time.Minute))
			mu.Lock()
			listMode = "empty"
			mu.Unlock()
			f2, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
			v2, err := f2.look(context.Background())
			if err != nil {
				t.Fatalf("look @ 04:05 empty: %v", err)
			}
			if v2.ExaminerLive != 0 || math.Abs(v2.Today-0.65) > 0.01 {
				t.Fatalf("@04:05 empty after restart: want 0 slots and $0.65, got live=%d today=$%.4f", v2.ExaminerLive, v2.Today)
			}

			// 3. Restart at 04:05 UTC with Vast STILL reporting destroyed -> STILL 0 slots, $0.65, 1 spent row.
			mu.Lock()
			listMode = "destroyed"
			mu.Unlock()
			f3, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
			v3, err := f3.look(context.Background())
			if err != nil {
				t.Fatalf("look @ 04:05 repeated destroyed: %v", err)
			}
			if v3.ExaminerLive != 0 || math.Abs(v3.Today-0.65) > 0.01 {
				t.Fatalf("@04:05 repeated destroyed: want 0 slots and $0.65, got live=%d today=$%.4f", v3.ExaminerLive, v3.Today)
			}

			// 4. Examiner.Reconcile later clears examiner.json without writing a duplicate spent.jsonl row.
			vmEx := newVast(srv.URL, "vast-key")
			ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 45 * time.Minute, MaxPrice: 1.50}, home, vmEx, clk.Now, nil, false)
			ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
			if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 10.0}); err != nil {
				t.Fatalf("examiner Reconcile cleanup: %v", err)
			}
			rawSpent, err := os.ReadFile(filepath.Join(home, "spent.jsonl"))
			if err != nil {
				t.Fatalf("read spent.jsonl: %v", err)
			}
			lines := 0
			for _, ln := range strings.Split(strings.TrimSpace(string(rawSpent)), "\n") {
				if strings.TrimSpace(ln) != "" {
					lines++
				}
			}
			if lines != 1 {
				t.Fatalf("expected exactly 1 deduplicated spent.jsonl row for examiner 777, got %d:\n%s", lines, string(rawSpent))
			}
		})

		t.Run("saved_destroyed_dryrun_frozen_then_restart_empty", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
			clk := newTestClock(t0.Add(65 * time.Minute)) // 01:05 UTC -> $0.65
			home := t.TempDir()
			st := newFakeStet(t)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			ownerID := loadOrCreateExaminerOwner(home)
			label := examinerLabelPrefix + "-" + ownerID + "-r41-cafebabe"
			if err := writeExaminerState(home, &examinerState{
				InstanceID: "778", ReservedLabel: label, RoundID: "r41",
				Price: 0.60, Created: t0, ObservedLiveAt: t0,
			}); err != nil {
				t.Fatal(err)
			}
			var mu sync.Mutex
			listMode := "destroyed"
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				defer mu.Unlock()
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					insts := []map[string]any{}
					if listMode == "destroyed" {
						insts = append(insts, map[string]any{
							"id": 778, "label": label, "gpu_name": "RTX 5090",
							"actual_status": "destroyed", "intended_status": "deleted", "cur_state": "destroyed",
							"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
						})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			// Dry-run at 01:05 cannot write spent.jsonl, so it MUST freeze State="ended", ObservedLiveAt=01:05 in fleet.json.
			f1, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
			f1.o.DryRun = true
			v1, err := f1.look(context.Background())
			if err != nil || v1.ExaminerLive != 0 || math.Abs(v1.Today-0.65) > 0.01 {
				t.Fatalf("dry-run @01:05: want 0 slots & $0.65, got live=%d today=$%.4f err=%v", v1.ExaminerLive, v1.Today, err)
			}
			// Restart non-dry-run at 04:05 with EMPTY listing -> MUST retire using frozen 01:05 ($0.65, NOT $2.45)!
			clk.Set(t0.Add(4*time.Hour + 5*time.Minute))
			mu.Lock()
			listMode = "empty"
			mu.Unlock()
			f2, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
			v2, err := f2.look(context.Background())
			if err != nil || v2.ExaminerLive != 0 || math.Abs(v2.Today-0.65) > 0.01 {
				t.Fatalf("restart empty @04:05 after frozen terminal: want 0 slots & $0.65, got live=%d today=$%.4f err=%v", v2.ExaminerLive, v2.Today, err)
			}
			if !spentHasExaminer(home, "778") {
				t.Fatalf("expected 778 durably retired to spent.jsonl on non-dry-run retry")
			}
		})

		t.Run("saved_and_unresolved_offline_preserve_interval_start_across_restarts", func(t *testing.T) {
			for _, kind := range []string{"saved", "unresolved"} {
				t.Run(kind, func(t *testing.T) {
					t0 := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
					clk := newTestClock(t0.Add(65 * time.Minute)) // 01:05 UTC -> $0.65
					home := t.TempDir()
					st := newFakeStet(t)
					op, _ := newKey("op")
					k1, _ := newKey("stet-rp-01")
					ownerID := loadOrCreateExaminerOwner(home)
					label := examinerLabelPrefix + "-" + ownerID + "-r41-01234567"
					if kind == "saved" {
						if err := writeExaminerState(home, &examinerState{
							InstanceID: "779", ReservedLabel: label, RoundID: "r41",
							Price: 0.60, Created: t0, ObservedLiveAt: t0,
						}); err != nil {
							t.Fatal(err)
						}
					} else {
						if err := writeExaminerState(home, &examinerState{
							Unresolved: []ExaminerInstance{{
								ID: "779", Label: label, State: "running",
								Price: 0.60, Created: t0, ObservedLiveAt: t0,
							}},
						}); err != nil {
							t.Fatal(err)
						}
					}
					var mu sync.Mutex
					omit := false
					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						mu.Lock()
						defer mu.Unlock()
						switch {
						case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
							insts := []map[string]any{}
							if !omit {
								insts = append(insts, map[string]any{
									"id": 779, "label": label, "gpu_name": "RTX 5090",
									"actual_status": "offline", "intended_status": "stopped", "cur_state": "offline",
									"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
								})
							}
							_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
						case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
							_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
						default:
							w.WriteHeader(404)
						}
					}))
					defer srv.Close()

					// Poll 1 @ 01:05: offline -> $0.65, persisted in fleet.json l.Examiners.
					f1, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
					v1, err := f1.look(context.Background())
					if err != nil || math.Abs(v1.Today-0.65) > 0.01 {
						t.Fatalf("%s @01:05: want $0.65, got $%.4f err=%v", kind, v1.Today, err)
					}

					// Intervening empty listing @ 02:00 on restarted CLI MUST NOT wipe StoppedAt=01:05!
					clk.Set(t0.Add(2 * time.Hour))
					mu.Lock()
					omit = true
					mu.Unlock()
					fMid, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
					if _, err := fMid.look(context.Background()); err != nil {
						t.Fatalf("%s @02:00 omitted: %v", kind, err)
					}

					// Poll 3 @ 04:05 on restarted CLI: offline again -> MUST stay $0.65 (NOT $2.45)!
					clk.Set(t0.Add(4*time.Hour + 5*time.Minute))
					mu.Lock()
					omit = false
					mu.Unlock()
					f2, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
					v2, err := f2.look(context.Background())
					if err != nil || math.Abs(v2.Today-0.65) > 0.01 {
						t.Fatalf("%s @04:05 repeated offline after restart: want $0.65 (not $2.45), got $%.4f err=%v", kind, v2.Today, err)
					}
				})
			}
		})
	})

	// P2 #7: HTTP 200 error envelopes and missing/null instance arrays must fail inventory
	// freshness and defer creates instead of pretending inventory is empty.
	t.Run("p2_7_http_200_inventory_error_envelopes_defer_create", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			status      int
			body        string
			wantCreates int
		}{
			{name: "vast_200_success_false", status: 200, body: `{"success":false,"msg":"temporarily unavailable"}`, wantCreates: 0},
			{name: "vast_200_empty_object", status: 200, body: `{}`, wantCreates: 0},
			{name: "vast_200_instances_null", status: 200, body: `{"instances":null}`, wantCreates: 0},
			{name: "vast_200_empty_body", status: 200, body: ``, wantCreates: 0},
			{name: "vast_503_control", status: 503, body: `{"msg":"unavailable"}`, wantCreates: 0},
			{name: "vast_200_valid_empty_control", status: 200, body: `{"instances":[]}`, wantCreates: 1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
				clk := newTestClock(t0)
				home := t.TempDir()
				st := newFakeStet(t)
				st.work = *round(20, 0, 0, 0)
				op, _ := newKey("op")
				k1, _ := newKey("stet-rp-01")
				k2, _ := newKey("stet-rp-02")
				st.workers[k1.Public] = true
				st.workers[k2.Public] = true

				var mu sync.Mutex
				postSearch := false
				creates := 0
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mu.Lock()
					defer mu.Unlock()
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						if !postSearch {
							_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{}, "next_token": nil})
							return
						}
						w.WriteHeader(tc.status)
						_, _ = w.Write([]byte(tc.body))
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						clk.Advance(2 * time.Minute)
						postSearch = true
						_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5020, 0.30)}})
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						creates++
						_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9960})
					default:
						w.WriteHeader(404)
					}
				}))
				defer srv.Close()

				f, out := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2}, op, 1, 5.0, 10.0)
				if err := cmdUp(context.Background(), f, 1); err != nil {
					t.Fatalf("cmdUp (%s): %v\n%s", tc.name, err, out.String())
				}
				mu.Lock()
				gotC := creates
				mu.Unlock()
				if gotC != tc.wantCreates {
					t.Fatalf("%s: want %d creates, got %d\n%s", tc.name, tc.wantCreates, gotC, out.String())
				}
			})
		}

		// Also verify ListExaminers, Lookup, RunPod, Clore, Lium, and Salad reject HTTP 200 error/missing-array envelopes.
		badSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case strings.HasPrefix(r.URL.Path, "/api/v1/instances/"):
				_, _ = w.Write([]byte(`{"success":false,"msg":"temporarily unavailable"}`))
			case strings.HasPrefix(r.URL.Path, "/api/v0/instances/771/"):
				_, _ = w.Write([]byte(`{"success":false,"instances":[],"msg":"rate limited"}`))
			case r.URL.Path == "/pods":
				_, _ = w.Write([]byte(`{}`))
			case r.URL.Path == "/my_orders":
				_, _ = w.Write([]byte(`{"code":0}`))
			case strings.HasSuffix(r.URL.Path, "/containers"):
				_, _ = w.Write([]byte(`{}`))
			default:
				w.WriteHeader(404)
			}
		}))
		defer badSrv.Close()

		vm := newVast(badSrv.URL, "k")
		vm.a.sleep = func(context.Context, time.Duration) error { return nil }
		if _, err := vm.ListExaminers(context.Background()); err == nil {
			t.Fatal("ListExaminers MUST reject HTTP 200 success=false envelope")
		}
		if _, exists, err := vm.LookupOnce(context.Background(), "771"); err == nil || !exists && err == nil {
			t.Fatalf("LookupOnce MUST reject HTTP 200 success=false envelope (never report absent), got exists=%v err=%v", exists, err)
		}
		rp := newRunPod(badSrv.URL, "k")
		rp.sleep = func(context.Context, time.Duration) error { return nil }
		if _, err := rp.pods(context.Background()); err == nil {
			t.Fatal("RunPod.pods MUST reject HTTP 200 empty object without pods array")
		}
		cl := newClore(badSrv.URL, "k")
		cl.a.sleep = func(context.Context, time.Duration) error { return nil }
		if _, err := cl.Rentals(context.Background()); err == nil {
			t.Fatal("cloreMarket.Rentals MUST reject HTTP 200 code=0 without orders array")
		}
		lm := newLium(badSrv.URL, "k")
		lm.a.sleep = func(context.Context, time.Duration) error { return nil }
		if _, err := lm.Rentals(context.Background()); err == nil {
			t.Fatal("liumMarket.Rentals MUST reject HTTP 200 non-array object")
		}
		sm := newSalad(badSrv.URL, "k", "org", "proj")
		sm.a.sleep = func(context.Context, time.Duration) error { return nil }
		if _, err := sm.Rentals(context.Background()); err == nil {
			t.Fatal("saladMarket.Rentals MUST reject HTTP 200 empty object without items array")
		}
	})

	// Gate 4 Pass 1 regression suite: covers all P1/P2/P3 edge cases discovered during self-audit.
	t.Run("gate4_pass1_regressions", func(t *testing.T) {
		// P1-1: Pending worker materializing during a sub-30s (5s) or 0s offer search must STILL
		// force a post-search inventory refresh, adopt the contract, assign its $2 invoice, and refuse create.
		for _, searchDur := range []time.Duration{0, 5 * time.Second} {
			t.Run("p1_1_fast_search_"+searchDur.String(), func(t *testing.T) {
				t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
				clk := newTestClock(t0.Add(2 * time.Minute))
				home := t.TempDir()
				st := newFakeStet(t)
				st.work = *round(20, 0, 0, 0)
				op, _ := newKey("op")
				k1, _ := newKey("stet-rp-01")
				k2, _ := newKey("stet-rp-02")
				st.workers[k1.Public] = true
				st.workers[k2.Public] = true

				var mu sync.Mutex
				materialized := false
				creates := 0
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mu.Lock()
					defer mu.Unlock()
					switch {
					case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
						insts := []map[string]any{}
						if materialized {
							insts = append(insts, map[string]any{
								"id": 771, "label": k1.Handle, "gpu_name": "RTX 4090",
								"actual_status": "running", "intended_status": "running", "cur_state": "running",
								"dph_base": 0.30, "dph_total": 0.30, "start_date": float64(t0.Unix()),
							})
						}
						_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
					case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
						rows := []map[string]any{}
						if materialized {
							rows = append(rows, map[string]any{
								"id": 9101, "instance_id": 771, "type": "instance",
								"day": float64(startOfDay(t0).Unix()), "start": float64(t0.Unix()), "end": float64(clk.Now().Unix()),
								"items": []map[string]any{{"type": "bwd", "amount": 2.00}},
							})
						}
						_ = json.NewEncoder(w).Encode(map[string]any{"charges": rows})
					case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
						if searchDur > 0 {
							clk.Advance(searchDur)
						}
						materialized = true
						_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5050, 0.30)}})
					case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
						creates++
						_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9970})
					default:
						w.WriteHeader(404)
					}
				}))
				defer srv.Close()

				f, out := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2}, op, 2, 5.0, 1.00)
				if err := f.writeLedger(&ledger{
					Pending: map[string]*pendingRent{
						"vast:pending-fast": {
							ID: "vast:pending-fast", Market: "vast", Handle: k1.Handle,
							GPU: "RTX 4090", Cost: 0.30, Created: t0,
						},
					},
				}); err != nil {
					t.Fatal(err)
				}
				err := cmdUp(context.Background(), f, 1)
				if err != nil && !strings.Contains(err.Error(), "daily budget") {
					t.Fatalf("unexpected cmdUp err=%v\n%s", err, out.String())
				}
				mu.Lock()
				gotC := creates
				mu.Unlock()
				if gotC != 0 {
					t.Fatalf("searchDur=%s: expected 0 creates after pending adopted with $2 invoice, got %d\n%s", searchDur, gotC, out.String())
				}
			})
		}

		// P1-2: Newly retired destroyed stray examiner inside refreshStaleDatedCharges while
		// /api/v0/charges is 503 must refresh spentSum immediately so the retired examiner's spend
		// and billing-contract ownership block a new create under --daily-budget.
		t.Run("p1_2_retired_examiner_refreshes_spentSum_during_503", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
			clk := newTestClock(t0.Add(2 * time.Hour))
			home := t.TempDir()
			st := newFakeStet(t)
			st.work = *round(20, 0, 0, 0)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			st.workers[k1.Public] = true
			ownerID := loadOrCreateExaminerOwner(home)
			exLabel := examinerLabelPrefix + "-" + ownerID + "-r41-deadbeef"

			var mu sync.Mutex
			postSearch := false
			creates := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				defer mu.Unlock()
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					insts := []map[string]any{}
					if postSearch {
						insts = append(insts, map[string]any{
							"id": 881, "label": exLabel, "gpu_name": "RTX 5090",
							"actual_status": "destroyed", "intended_status": "deleted", "cur_state": "destroyed",
							"dph_base": 1.00, "dph_total": 1.00, "start_date": float64(t0.Unix()),
						})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					if !postSearch {
						_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
						return
					}
					w.WriteHeader(503)
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					clk.Advance(2 * time.Minute)
					postSearch = true
					_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5051, 0.30)}})
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					creates++
					_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9971})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			f, out := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 1.00)
			if err := cmdUp(context.Background(), f, 1); err != nil && !strings.Contains(err.Error(), "daily budget") {
				t.Fatalf("unexpected err=%v\n%s", err, out.String())
			}
			mu.Lock()
			gotC := creates
			mu.Unlock()
			if gotC != 0 {
				t.Fatalf("expected 0 creates after newly retired $2+ stray examiner during charges 503, got %d\n%s", gotC, out.String())
			}
			if !spentHasExaminer(home, "881") {
				t.Fatalf("expected stray destroyed examiner 881 retired to spent.jsonl")
			}
		})

		// P2-1: Examiner.Reconcile (Case 1 & Case 2), EnforceTimeout, and teardownKnownDueOnListErr
		// must honor fleet.json l.Examiners frozen terminal timestamps and offline intervals when Vast
		// returns empty listing [] or 503, without calling EndExaminer or inflating spend to now.
		t.Run("p2_1_examiner_honors_fleet_frozen_terminal_and_offline", func(t *testing.T) {
			for _, mode := range []string{"reconcile_idle", "reconcile_active", "enforce_timeout", "list_err"} {
				t.Run(mode, func(t *testing.T) {
					t0 := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
					tOff := t0.Add(time.Hour)     // 1h running = $0.60
					tEnd := t0.Add(3 * time.Hour) // 2h offline = $0.00, destroyed at t0+3h
					tNow := t0.Add(5 * time.Hour) // 2h later; naive billing would be $3.00
					clk := newTestClock(tNow)
					home := t.TempDir()
					ownerID := loadOrCreateExaminerOwner(home)
					label := examinerLabelPrefix + "-" + ownerID + "-r41-00011122"

					if err := writeExaminerState(home, &examinerState{
						InstanceID: "901", ReservedLabel: label, RoundID: "r41",
						APIKey: "k", CertPEM: "c",
						Price: 0.60, Created: t0, ObservedLiveAt: t0,
					}); err != nil {
						t.Fatal(err)
					}
					// Persist fleet.json observation: offline [t0+1h, t0+3h], destroyed at t0+3h.
					fl := &ledger{
						Examiners: map[string]*ExaminerInstance{
							"901": {
								ID: "901", Label: label, State: "ended",
								Price: 0.60, Created: t0, ObservedLiveAt: tEnd,
								Stopped: true, Offline: true, Unconfirmed: false,
								StoppedAt: tOff, StoppedSeen: tEnd,
								Segments: []billingSegment{{Start: t0, End: tOff, Rate: 0.60, Stopped: false}},
							},
						},
					}
					rawL, _ := json.Marshal(fl)
					if err := os.WriteFile(filepath.Join(home, "fleet.json"), rawL, 0o600); err != nil {
						t.Fatal(err)
					}

					var endCalls atomic.Int32
					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						switch {
						case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
							if mode == "list_err" {
								w.WriteHeader(503)
								return
							}
							_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{}, "next_token": nil})
						case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
							_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
						case r.Method == "DELETE":
							endCalls.Add(1)
							w.WriteHeader(200)
							_, _ = w.Write([]byte(`{"success":true}`))
						default:
							w.WriteHeader(404)
						}
					}))
					defer srv.Close()

					vm := newVast(srv.URL, "k")
					vm.a.sleep = func(context.Context, time.Duration) error { return nil }
					ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 10 * time.Hour, MaxPrice: 1.50}, home, vm, clk.Now, nil, false)
					ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }

					switch mode {
					case "reconcile_idle":
						if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 10.0}); err != nil {
							t.Fatalf("Reconcile idle: %v", err)
						}
					case "reconcile_active":
						// MaxWorkers=0 ensures after clearing 901 it doesn't try to rent a replacement.
						if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r41"}}}, ExaminerBudget{MaxWorkers: 0, MaxHourly: 5.0, DailyBudget: 10.0}); err != nil {
							t.Fatalf("Reconcile active: %v", err)
						}
					case "enforce_timeout":
						if err := ex.EnforceTimeout(context.Background()); err != nil {
							t.Fatalf("EnforceTimeout: %v", err)
						}
					case "list_err":
						_ = ex.EnforceTimeout(context.Background())
					}
					if endCalls.Load() != 0 {
						t.Fatalf("%s: expected 0 EndExaminer calls for fleet-frozen terminal 901, got %d", mode, endCalls.Load())
					}
					sum, err := readSpentFile(filepath.Join(home, "spent.jsonl"))
					if err != nil || len(sum.records) != 1 {
						t.Fatalf("%s: expected 1 spent.jsonl record, got %d err=%v", mode, len(sum.records), err)
					}
					rec := sum.records[0]
					if !rec.End.Equal(tEnd) {
						t.Fatalf("%s: expected frozen End=%v, got %v", mode, tEnd, rec.End)
					}
					dollars := rec.dollarsBetween(t0, tNow)
					if math.Abs(dollars-0.60) > 0.01 {
						t.Fatalf("%s: expected $0.60 (1h running + 2h offline, frozen at +3h), got $%.4f", mode, dollars)
					}
					stDisk, err := readExaminerStateErr(home)
					if err != nil {
						t.Fatalf("%s: read examiner.json: %v", mode, err)
					}
					if stDisk != nil && stDisk.InstanceID != "" {
						t.Fatalf("%s: expected examiner.json InstanceID cleared, still %q", mode, stDisk.InstanceID)
					}
				})
			}
		})

		// P2-2: snapshotFromStateWithDatedResolvedExtra preserves offline segments on running resume
		// AND Unconfirmed omission, and Examiner.Reconcile persists noteSavedBilling structural changes
		// to examiner.json even when price did not change.
		t.Run("p2_2_snapshot_resume_unconfirmed_and_noteSavedBilling_persist", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
			t1 := t0.Add(time.Hour)
			t2 := t0.Add(2 * time.Hour)
			t3 := t0.Add(3 * time.Hour)
			home := t.TempDir()

			baseSt := examinerState{
				InstanceID: "902", Price: 0.60, Created: t0, ObservedLiveAt: t0,
			}
			resumedExtra := []ExaminerInstance{{
				ID: "902", State: "running", Price: 0.60, Created: t0,
				ObservedLiveAt: t2, ResumeAt: t2,
				Segments: []billingSegment{
					{Start: t0, End: t1, Rate: 0.60, Stopped: false},
					{Start: t1, End: t2, Rate: 0, Stopped: true, Offline: true},
				},
			}}
			liveR, hrR, accR := snapshotFromStateWithDatedResolvedExtra(baseSt, home, t3, 10*time.Hour, 1.50, nil, nil, resumedExtra)
			if liveR != 1 || math.Abs(hrR-0.60) > 0.01 || math.Abs(accR-1.20) > 0.01 {
				t.Fatalf("running resume extra: want live=1 hr=$0.60 acc=$1.20, got live=%d hr=$%.4f acc=$%.4f", liveR, hrR, accR)
			}

			// Unconfirmed omission in extra MUST preserve prior offline segment AND apply conservative accrual after omission.
			omittedExtra := []ExaminerInstance{{
				ID: "902", State: "stopped", Price: 0.60, Created: t0,
				Stopped: true, Offline: true, Unconfirmed: true,
				StoppedAt: t1, StoppedSeen: t1, ObservedLiveAt: t1,
				Segments: []billingSegment{{Start: t0, End: t1, Rate: 0.60, Stopped: false}},
			}}
			liveU, hrU, accU := snapshotFromStateWithDatedResolvedExtra(baseSt, home, t2, 10*time.Hour, 1.50, nil, nil, omittedExtra)
			if liveU != 1 || math.Abs(hrU-0.60) > 0.01 || math.Abs(accU-1.20) > 0.01 {
				t.Fatalf("unconfirmed omitted extra: want live=1 hr=$0.60 acc=$1.20 (unconfirmed conservatively bills running), got live=%d hr=$%.4f acc=$%.4f", liveU, hrU, accU)
			}

			// Examiner.Reconcile persists fleet.json offline+resume segments into examiner.json with unchanged price.
			recHome := t.TempDir()
			ownerID := loadOrCreateExaminerOwner(recHome)
			label := examinerLabelPrefix + "-" + ownerID + "-r41-22334455"
			if err := writeExaminerState(recHome, &examinerState{
				InstanceID: "903", ReservedLabel: label, RoundID: "r41",
				APIKey: "k", CertPEM: "c",
				Price: 0.60, Created: t0, ObservedLiveAt: t0,
			}); err != nil {
				t.Fatal(err)
			}
			t1Mid := t1.Add(30 * time.Minute)
			fl := &ledger{
				Examiners: map[string]*ExaminerInstance{
					"903": {
						ID: "903", Label: label, State: "stopped",
						Price: 0.60, Created: t0, ObservedLiveAt: t1Mid,
						Stopped: true, Offline: true, StoppedAt: t1, StoppedSeen: t1Mid,
						Segments: []billingSegment{{Start: t0, End: t1, Rate: 0.60, Stopped: false}},
					},
				},
			}
			rawL, _ := json.Marshal(fl)
			if err := os.WriteFile(filepath.Join(recHome, "fleet.json"), rawL, 0o600); err != nil {
				t.Fatal(err)
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"instances": []map[string]any{{
							"id": 903, "label": label, "gpu_name": "RTX 5090",
							"actual_status": "running", "intended_status": "running", "cur_state": "running",
							"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
						}},
						"next_token": nil,
					})
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			clk := newTestClock(t2)
			vm := newVast(srv.URL, "k")
			ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 10 * time.Hour, MaxPrice: 1.50}, recHome, vm, clk.Now, nil, false)
			if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r41"}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 10.0}); err != nil {
				t.Fatalf("Reconcile resume: %v", err)
			}
			stDisk, err := readExaminerStateErr(recHome)
			if err != nil || stDisk == nil {
				t.Fatalf("read examiner.json after resume: %v", err)
			}
			if len(stDisk.Segments) < 2 || !stDisk.ResumeAt.Equal(t1Mid) {
				t.Fatalf("expected Reconcile to persist offline+resume segments to examiner.json without price change, got segments=%+v resumeAt=%v", stDisk.Segments, stDisk.ResumeAt)
			}
		})

		// P2-4: When reconcileWorkerRentals fails during refreshStaleDatedCharges (e.g. retiring
		// a confirmed-404 omitted worker fails to append spent.jsonl), rentalsSyncedAt must NOT be
		// stamped fresh, while any dirty rate/counter observation on a live worker is still best-effort
		// saved to fleet.json.
		t.Run("p2_4_reconcile_err_does_not_stamp_fresh_and_saves_dirty", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
			clk := newTestClock(t0.Add(5 * time.Minute))
			home := t.TempDir()
			st := newFakeStet(t)
			st.work = *round(20, 0, 0, 0)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			k2, _ := newKey("stet-rp-02")
			k3, _ := newKey("stet-rp-03")
			st.workers[k1.Public] = true
			st.workers[k2.Public] = true
			st.workers[k3.Public] = true

			var mu sync.Mutex
			postSearch := false
			creates := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				defer mu.Unlock()
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					insts := []map[string]any{{
						"id": 780, "label": k1.Handle, "gpu_name": "RTX 4090",
						"actual_status": "running", "intended_status": "running", "cur_state": "running",
						"dph_base": 0.30, "dph_total": 0.30, "start_date": float64(t0.Unix()),
					}}
					if postSearch {
						insts[0]["transfer_cost"] = 2.00
					} else {
						insts = append(insts, map[string]any{
							"id": 781, "label": k2.Handle, "gpu_name": "RTX 4090",
							"actual_status": "running", "intended_status": "running", "cur_state": "running",
							"dph_base": 0.30, "dph_total": 0.30, "start_date": float64(t0.Unix()),
						})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
				case r.Method == "GET" && r.URL.Path == "/api/v0/instances/781/":
					w.WriteHeader(404)
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
				case r.Method == "POST" && r.URL.Path == "/api/v0/bundles/":
					clk.Advance(2 * time.Minute)
					postSearch = true
					// Block spent.jsonl append so retireGone returns a hard error inside reconcileWorkerRentals.
					_ = os.WriteFile(filepath.Join(home, "spent.jsonl"), []byte(""), 0o400)
					_ = json.NewEncoder(w).Encode(map[string]any{"offers": []map[string]any{vastOfferPayload(5052, 0.30)}})
				case r.Method == "PUT" && strings.HasPrefix(r.URL.Path, "/api/v0/asks/"):
					creates++
					_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "new_contract": 9972})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()
			t.Cleanup(func() { _ = os.Chmod(filepath.Join(home, "spent.jsonl"), 0o600) })

			f, out := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1, k2, k3}, op, 3, 5.0, 10.0)
			if vm, ok := f.market("vast").(*vastMarket); ok {
				vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			}
			runErr := cmdUp(context.Background(), f, 1)
			if runErr == nil {
				t.Fatalf("expected reconcileWorkerRentals error from unwritable spent.jsonl, got nil\n%s", out.String())
			}
			mu.Lock()
			gotC := creates
			mu.Unlock()
			if gotC != 0 {
				t.Fatalf("expected 0 creates when reconcileWorkerRentals failed, got %d\n%s", gotC, out.String())
			}
			if !f.vastRentalsSyncedAt.IsZero() {
				t.Fatalf("expected vastRentalsSyncedAt cleared after reconcileWorkerRentals error, got %v", f.vastRentalsSyncedAt)
			}
			lDisk, err := f.readLedger()
			if err != nil || lDisk.Pods["vast:780"] == nil || lDisk.Pods["vast:780"].ObservedTransferCost < 1.99 {
				t.Fatalf("expected dirty $2.00 transfer_cost on vast:780 best-effort saved despite reconcile error, got pod=%+v err=%v", lDisk.Pods["vast:780"], err)
			}
		})

		// P2-5: Unresolved examiner ID with null/missing-owner label is matched by both
		// filterOwnedExaminers and Fleet.recordListedExaminers.
		t.Run("p2_5_unresolved_examiner_matched_without_owner_label", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
			clk := newTestClock(t0.Add(time.Hour))
			home := t.TempDir()
			st := newFakeStet(t)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			ownerID := loadOrCreateExaminerOwner(home)

			unresolved := []ExaminerInstance{{
				ID: "905", Label: "legacy-unowned-label", State: "running",
				Price: 0.60, Created: t0, ObservedLiveAt: t0,
			}}
			if err := writeExaminerState(home, &examinerState{Unresolved: unresolved}); err != nil {
				t.Fatal(err)
			}
			filtered := filterOwnedExaminers([]ExaminerInstance{{ID: "905", Label: "", State: "stopped", Offline: true}}, ownerID, "", "", unresolved)
			if len(filtered) != 1 || filtered[0].ID != "905" {
				t.Fatalf("filterOwnedExaminers missed Unresolved ID 905 with empty label: %+v", filtered)
			}

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"instances": []map[string]any{{
							"id": 905, "label": nil, "gpu_name": "RTX 5090",
							"actual_status": "offline", "intended_status": "stopped", "cur_state": "offline",
							"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
						}},
						"next_token": nil,
					})
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			f, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
			if _, err := f.look(context.Background()); err != nil {
				t.Fatalf("look: %v", err)
			}
			lDisk, err := f.readLedger()
			if err != nil || lDisk.Examiners["905"] == nil || !lDisk.Examiners["905"].Offline {
				t.Fatalf("expected recordListedExaminers to persist Unresolved examiner 905 offline state despite null label, got %+v err=%v", lDisk.Examiners["905"], err)
			}
		})

		// P2-6: Examiner.Reconcile and snapshotFromState unblock PendingRent when worker CLI already
		// mapped ReservedLabel -> ID in fleet.json and retired it to spent.jsonl (or froze it terminal).
		t.Run("p2_6_pending_rent_unblocked_by_fleet_label_map", func(t *testing.T) {
			for _, sub := range []string{"retired_in_spent", "frozen_terminal_in_fleet"} {
				t.Run(sub, func(t *testing.T) {
					t0 := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
					tEnd := t0.Add(30 * time.Minute)
					tNow := t0.Add(2 * time.Hour)
					clk := newTestClock(tNow)
					home := t.TempDir()
					ownerID := loadOrCreateExaminerOwner(home)
					label := examinerLabelPrefix + "-" + ownerID + "-r41-99887766"

					if err := writeExaminerState(home, &examinerState{
						PendingRent: true, ReservedLabel: label, RoundID: "r41",
						APIKey: "k", CertPEM: "c", Price: 0.60, Created: t0,
					}); err != nil {
						t.Fatal(err)
					}
					fl := &ledger{
						ExaminerLabels: map[string]string{label: "906"},
					}
					if sub == "retired_in_spent" {
						if err := appendExaminerSpend(filepath.Join(home, "spent.jsonl"), podRecord{
							ID: "906", Market: "vast", Handle: "examiner", GPU: "RTX 5090",
							Cost: 0.60, Start: t0, Alive: tEnd, End: tEnd, For: "examiner", Round: "r41",
						}); err != nil {
							t.Fatal(err)
						}
					} else {
						fl.Examiners = map[string]*ExaminerInstance{
							"906": {
								ID: "906", Label: label, State: "ended",
								Price: 0.60, Created: t0, ObservedLiveAt: tEnd,
							},
						}
					}
					rawL, _ := json.Marshal(fl)
					if err := os.WriteFile(filepath.Join(home, "fleet.json"), rawL, 0o600); err != nil {
						t.Fatal(err)
					}

					if sub == "retired_in_spent" {
						st0, _ := readExaminerStateErr(home)
						live, hr, _ := snapshotFromState(*st0, home, tNow, time.Hour, 1.50)
						if live != 0 || hr != 0 {
							t.Fatalf("snapshotFromState with nil resolveLabel should resolve via fleet.json ExaminerLabels and see spent.jsonl retirement, got live=%d hr=$%.2f", live, hr)
						}
					}

					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						switch {
						case r.Method == "GET" && r.URL.Path == "/api/v1/instances/":
							_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{}, "next_token": nil})
						case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
							_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
						default:
							w.WriteHeader(404)
						}
					}))
					defer srv.Close()

					vm := newVast(srv.URL, "k")
					ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: time.Hour, MaxPrice: 1.50}, home, vm, clk.Now, nil, false)
					ex.onSpent = func(rec podRecord) error { return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec) }
					if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r41"}}}, ExaminerBudget{MaxWorkers: 0, MaxHourly: 5.0, DailyBudget: 10.0}); err != nil {
						t.Fatalf("%s: Reconcile: %v", sub, err)
					}
					stAfter, err := readExaminerStateErr(home)
					if err != nil {
						t.Fatalf("%s: read examiner.json: %v", sub, err)
					}
					if stAfter != nil && (stAfter.PendingRent || stAfter.ReservedLabel != "") {
						t.Fatalf("%s: expected PendingRent cleared, got %+v", sub, stAfter)
					}
					if !spentHasExaminer(home, "906") {
						t.Fatalf("%s: expected 906 in spent.jsonl", sub)
					}
				})
			}
		})

		// P2-7: vastMarket.End rejects HTTP 200 success=false, and TransferChargesDetailed rejects
		// HTTP 200 error envelopes without flipping ChargesSupported() to true.
		t.Run("p2_7_vast_end_and_charges_envelope_validation", func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "DELETE" && strings.HasPrefix(r.URL.Path, "/api/v0/instances/"):
					_, _ = w.Write([]byte(`{"success":false,"msg":"delete rejected"}`))
				case r.Method == "GET" && r.URL.Path == "/api/v0/charges":
					_, _ = w.Write([]byte(`{"success":false,"msg":"billing temporarily disabled","charges":[]}`))
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			vm := newVast(srv.URL, "k")
			vm.a.sleep = func(context.Context, time.Duration) error { return nil }
			if err := vm.End(context.Background(), "771"); err == nil {
				t.Fatal("vastMarket.End MUST reject HTTP 200 success=false envelope")
			}
			t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
			res, err := vm.TransferChargesDetailed(context.Background(), t0, t0.Add(time.Hour))
			if err == nil && res.CompleteDays[t0.Format("2006-01-02")] {
				t.Fatalf("TransferChargesDetailed MUST reject HTTP 200 success=false envelope: res=%+v err=%v", res, err)
			}
			if vm.ChargesSupported() {
				t.Fatal("TransferChargesDetailed MUST NOT set ChargesSupported=true on HTTP 200 error envelope")
			}
		})

		// P3 fixes: RunPod empty nextCursor fails closed; fleetLedgerHasVastBillingSupport checks
		// Pods & Examiners DatedTransfer; reconcileStaleWorkerRentals clears stale GradeOnly/Plan.
		t.Run("p3_runpod_cursor_dated_support_and_stale_plan_reset", func(t *testing.T) {
			rpSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = w.Write([]byte(`{"pods":[],"pagination":{"hasNextPage":true,"nextCursor":""}}`))
			}))
			defer rpSrv.Close()
			rp := newRunPod(rpSrv.URL, "k")
			rp.sleep = func(context.Context, time.Duration) error { return nil }
			if _, err := rp.pods(context.Background()); err == nil {
				t.Fatal("RunPod.pods MUST fail closed when hasNextPage=true with empty nextCursor")
			}

			// fleetLedgerHasVastBillingSupport checks Pods and Examiners DatedTransfer.
			for _, kind := range []string{"pod", "examiner"} {
				h := t.TempDir()
				fl := &ledger{}
				if kind == "pod" {
					fl.Pods = map[string]*podRecord{
						"vast:1": {ID: "1", Market: "vast", DatedTransfer: map[string]dayTransferCharge{"2026-11-28": {Down: 0.50}}},
					}
				} else {
					fl.Examiners = map[string]*ExaminerInstance{
						"901": {ID: "901", DatedTransfer: map[string]dayTransferCharge{"2026-11-28": {Down: 0.50}}},
					}
				}
				raw, _ := json.Marshal(fl)
				if err := os.WriteFile(filepath.Join(h, "fleet.json"), raw, 0o600); err != nil {
					t.Fatal(err)
				}
				if !fleetLedgerHasVastBillingSupport(h) {
					t.Fatalf("fleetLedgerHasVastBillingSupport(%s) expected true, got false", kind)
				}
			}

			// reconcileStaleWorkerRentals clears stale w.GradeOnly / w.Plan / w.NoCurators when rental disappears.
			home := t.TempDir()
			st := newFakeStet(t)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			f, _ := newVastFleet(t, home, "http://127.0.0.1:1", st, time.Now, []*Key{k1}, op, 1, 5.0, 10.0)
			f.lastMarketRentals = map[string][]Rental{"vast": {}}
			v := &View{
				Ledger: &ledger{Pods: map[string]*podRecord{}},
				Workers: []*Worker{{
					Key:        k1,
					Rental:     &Rental{Market: "vast", ID: "771", Name: k1.Handle, State: "running"},
					Plan:       4,
					GradeOnly:  true,
					NoCurators: "old-round",
				}},
			}
			f.reconcileStaleWorkerRentals(v, time.Now())
			if v.Workers[0].Rental != nil || v.Workers[0].Plan != 0 || v.Workers[0].GradeOnly || v.Workers[0].NoCurators != "" {
				t.Fatalf("expected stale Plan/GradeOnly/NoCurators cleared when rental vanished, got %+v", v.Workers[0])
			}

			// cmdStatus hides already-retired PendingRent and counts only non-retired Unresolved.
			t0 := time.Date(2026, 11, 28, 1, 0, 0, 0, time.UTC)
			stHome := t.TempDir()
			ownerID := loadOrCreateExaminerOwner(stHome)
			pendLabel := examinerLabelPrefix + "-" + ownerID + "-r41-aabbccdd"
			if err := writeExaminerState(stHome, &examinerState{
				PendingRent: true, ReservedLabel: pendLabel, RoundID: "r41",
				Price: 0.60, Created: t0,
				Unresolved: []ExaminerInstance{
					{ID: "910", Label: "u1", State: "running", Price: 0.60, Created: t0},
					{ID: "911", Label: "u2", State: "running", Price: 0.60, Created: t0},
				},
			}); err != nil {
				t.Fatal(err)
			}
			for _, id := range []string{"909", "910"} {
				if err := appendExaminerSpend(filepath.Join(stHome, "spent.jsonl"), podRecord{
					ID: id, Market: "vast", Handle: "examiner", GPU: "RTX 5090",
					Cost: 0.60, Start: t0, Alive: t0.Add(time.Minute), End: t0.Add(time.Minute), For: "examiner",
				}); err != nil {
					t.Fatal(err)
				}
			}
			rawF, _ := json.Marshal(&ledger{ExaminerLabels: map[string]string{pendLabel: "909"}})
			if err := os.WriteFile(filepath.Join(stHome, "fleet.json"), rawF, 0o600); err != nil {
				t.Fatal(err)
			}
			statusSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/v1/instances/":
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{}, "next_token": nil})
				case "/api/v0/charges":
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
				default:
					w.WriteHeader(404)
				}
			}))
			defer statusSrv.Close()
			fSt, outSt := newVastFleet(t, stHome, statusSrv.URL, st, func() time.Time { return t0.Add(5 * time.Minute) }, []*Key{k1}, op, 1, 5.0, 10.0)
			if err := cmdStatus(context.Background(), fSt); err != nil {
				t.Fatalf("cmdStatus: %v", err)
			}
			txt := outSt.String()
			if strings.Contains(txt, pendLabel) {
				t.Fatalf("cmdStatus should hide already-retired PendingRent %q:\n%s", pendLabel, txt)
			}
			if !strings.Contains(txt, "1 unresolved") {
				t.Fatalf("cmdStatus should count only 1 non-retired Unresolved (not 2):\n%s", txt)
			}
		})
	})

	// Gate 4 Pass 2 regression suite: verifies every P1/P2/P3 edge case from Pass 2 audit.
	t.Run("gate4_pass2_regressions", func(t *testing.T) {
		// P1-1: mergeExaminerInstance must NOT let an older or Unconfirmed stateless running
		// snapshot clobber newer offline/stopped billing history.
		t.Run("p1_1_mergeExaminerInstance_preserves_newer_offline_against_older_or_unconfirmed", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 10, 0, 0, 0, time.UTC)
			t30 := t0.Add(30 * time.Minute)
			t35 := t0.Add(35 * time.Minute)

			newerOffline := ExaminerInstance{
				ID: "920", State: "stopped", Price: 0.60, Created: t0,
				Stopped: true, Offline: true, StoppedAt: t30, StoppedSeen: t30, ObservedLiveAt: t30,
				Segments: []billingSegment{{Start: t0, End: t30, Rate: 0.60, Stopped: false}},
			}
			olderRunning := ExaminerInstance{
				ID: "920", State: "running", Price: 0.60, Created: t0, ObservedLiveAt: t0,
			}
			m1 := mergeExaminerInstance(newerOffline, olderRunning)
			if !m1.Stopped || !m1.Offline || !m1.StoppedAt.Equal(t30) || m1.State != "stopped" {
				t.Fatalf("older stateless running clobbered newer offline: %+v", m1)
			}

			unconfirmedRunning := ExaminerInstance{
				ID: "920", State: "running", Unconfirmed: true, Price: 0.60, Created: t0, ObservedLiveAt: t35,
			}
			m2 := mergeExaminerInstance(newerOffline, unconfirmedRunning)
			if !m2.Stopped || !m2.Offline || !m2.StoppedAt.Equal(t30) || !m2.Unconfirmed {
				t.Fatalf("unconfirmed stateless running clobbered newer offline: %+v", m2)
			}

			// End-to-end worker CLI: 10:00 running -> 10:30 examiner.json offline -> 10:35 worker CLI offline
			// must preserve StoppedAt=10:30 (not reset to 10:35).
			home := t.TempDir()
			st := newFakeStet(t)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			ownerID := loadOrCreateExaminerOwner(home)
			label := examinerLabelPrefix + "-" + ownerID + "-r41-11223344"
			if err := writeExaminerState(home, &examinerState{
				InstanceID: "920", ReservedLabel: label, RoundID: "r41",
				Price: 0.60, Created: t0, ObservedLiveAt: t0,
			}); err != nil {
				t.Fatal(err)
			}
			var mu sync.Mutex
			status := "running"
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				curStatus := status
				mu.Unlock()
				switch r.URL.Path {
				case "/api/v1/instances/":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"instances": []map[string]any{{
							"id": 920, "label": label, "gpu_name": "RTX 5090",
							"actual_status": curStatus, "intended_status": curStatus, "cur_state": curStatus,
							"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
						}},
						"next_token": nil,
					})
				case "/api/v0/charges":
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			clk := newTestClock(t0)
			f1, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
			if _, err := f1.look(context.Background()); err != nil {
				t.Fatalf("look @10:00: %v", err)
			}
			// Examiner observes offline at 10:30 and writes examiner.json.
			if err := writeExaminerState(home, &examinerState{
				InstanceID: "920", ReservedLabel: label, RoundID: "r41",
				Price: 0.60, Created: t0, ObservedLiveAt: t30,
				Stopped: true, Offline: true, StoppedAt: t30, StoppedSeen: t30,
				Segments: []billingSegment{{Start: t0, End: t30, Rate: 0.60, Stopped: false}},
			}); err != nil {
				t.Fatal(err)
			}
			mu.Lock()
			status = "offline"
			mu.Unlock()
			clk.Set(t35)
			f2, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 10.0)
			if _, err := f2.look(context.Background()); err != nil {
				t.Fatalf("look @10:35: %v", err)
			}
			lDisk, err := f2.readLedger()
			if err != nil || lDisk.Examiners["920"] == nil {
				t.Fatalf("read fleet.json: %v", err)
			}
			if !lDisk.Examiners["920"].StoppedAt.Equal(t30) {
				t.Fatalf("expected StoppedAt preserved at 10:30, got %v", lDisk.Examiners["920"].StoppedAt)
			}
		})

		// P2-1: snapshotFromStateWithDatedResolvedExtra ignores stale stateless running extra and
		// closes confirmed offline segments on newer stateless running resume.
		t.Run("p2_1_snapshot_extra_stale_stateless_and_resume_segment_preservation", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 10, 0, 0, 0, time.UTC)
			t30 := t0.Add(30 * time.Minute)
			t60 := t0.Add(time.Hour)
			home := t.TempDir()

			stOffline := examinerState{
				InstanceID: "921", Price: 1.00, Created: t0, ObservedLiveAt: t30,
				Stopped: true, Offline: true, StoppedAt: t0, StoppedSeen: t30,
			}
			// Stale stateless running extra at 10:00 MUST NOT clobber newer 10:30 offline state.
			_, hrStale, _ := snapshotFromStateWithDatedResolvedExtra(stOffline, home, t30.Add(time.Minute), 4*time.Hour, 1.50, nil, nil, []ExaminerInstance{
				{ID: "921", State: "running", Price: 1.00, Created: t0, ObservedLiveAt: t0},
			})
			if hrStale != 0 {
				t.Fatalf("stale stateless running extra clobbered newer offline state: hourly=$%.4f", hrStale)
			}
			// Newer stateless running extra at 11:00 MUST preserve [10:00, 10:30] offline ($0.50 total, NOT $1.00).
			liveRes, hrRes, accRes := snapshotFromStateWithDatedResolvedExtra(stOffline, home, t60, 4*time.Hour, 1.50, nil, nil, []ExaminerInstance{
				{ID: "921", State: "running", Price: 1.00, Created: t0, ObservedLiveAt: t60},
			})
			if liveRes != 1 || math.Abs(hrRes-1.00) > 0.01 || math.Abs(accRes-0.50) > 0.01 {
				t.Fatalf("stateless running resume erased offline segment: want live=1 hr=$1.00 acc=$0.50, got live=%d hr=$%.4f acc=$%.4f", liveRes, hrRes, accRes)
			}
		})

		// P2-2: refreshAdmission refreshes Vast unconditionally when l.Pending has a Vast pending
		// worker, even with zero clock advance and without Fleet.choicesNowFor running (e.g. after
		// Examiner.Reconcile's own ExaminerOffersByTier offer search).
		t.Run("p2_2_refreshAdmission_unconditional_pending_refresh_at_same_timestamp", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
			clk := newTestClock(t0)
			home := t.TempDir()
			st := newFakeStet(t)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")

			var mu sync.Mutex
			appeared := false
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				show := appeared
				mu.Unlock()
				switch r.URL.Path {
				case "/api/v1/instances/":
					insts := []map[string]any{}
					if show {
						insts = append(insts, map[string]any{
							"id": 922, "label": k1.Handle, "gpu_name": "RTX 4090",
							"actual_status": "running", "intended_status": "running", "cur_state": "running",
							"dph_base": 0.30, "dph_total": 0.30, "start_date": float64(t0.Unix()),
						})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
				case "/api/v0/charges":
					rows := []map[string]any{}
					if show {
						rows = append(rows, map[string]any{
							"id": 9220, "instance_id": 922, "type": "instance",
							"day": float64(startOfDay(t0).Unix()), "start": float64(t0.Unix()), "end": float64(t0.Unix()),
							"items": []map[string]any{{"type": "bwd", "amount": 2.00}},
						})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"charges": rows})
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			f, _ := newVastFleet(t, home, srv.URL, st, clk.Now, []*Key{k1}, op, 2, 5.0, 1.00)
			if err := f.writeLedger(&ledger{
				Pending: map[string]*pendingRent{
					"vast:pend-922": {ID: "vast:pend-922", Market: "vast", Handle: k1.Handle, GPU: "RTX 4090", Cost: 0.30, Created: t0},
				},
			}); err != nil {
				t.Fatal(err)
			}
			// Initial look at 12:00:00 before pending appears.
			v0, err := f.look(context.Background())
			if err != nil {
				t.Fatalf("initial look: %v", err)
			}
			// Pending worker materializes with $2 invoice at the EXACT same clock timestamp, WITHOUT choicesNowFor.
			mu.Lock()
			appeared = true
			mu.Unlock()
			today, err := f.refreshAdmission(context.Background(), v0)
			if err != nil {
				t.Fatalf("refreshAdmission: %v", err)
			}
			if today < 2.00 {
				t.Fatalf("expected refreshAdmission at same timestamp to adopt pending 922 and include $2.00 invoice, got today=$%.4f", today)
			}
		})

		// P2-3: Omitting a stopped/offline examiner from Vast listing must mark it Unconfirmed
		// (both when l.Examiners had an older running entry AND when l.Examiners never saw it).
		t.Run("p2_3_omitted_offline_examiner_stops_trusting_stale_zero_rate", func(t *testing.T) {
			for _, hadPrev := range []bool{true, false} {
				name := "fresh_ledger"
				if hadPrev {
					name = "stale_running_in_ledger"
				}
				t.Run(name, func(t *testing.T) {
					t0 := time.Date(2026, 11, 28, 10, 0, 0, 0, time.UTC)
					t30 := t0.Add(30 * time.Minute)
					t35 := t0.Add(35 * time.Minute)
					home := t.TempDir()
					st := newFakeStet(t)
					op, _ := newKey("op")
					k1, _ := newKey("stet-rp-01")
					ownerID := loadOrCreateExaminerOwner(home)
					label := examinerLabelPrefix + "-" + ownerID + "-r41-55667788"

					if err := writeExaminerState(home, &examinerState{
						InstanceID: "923", ReservedLabel: label, RoundID: "r41",
						Price: 0.60, Created: t0, ObservedLiveAt: t30,
						Stopped: true, Offline: true, Unconfirmed: false,
						StoppedAt: t30, StoppedSeen: t30,
						Segments: []billingSegment{{Start: t0, End: t30, Rate: 0.60, Stopped: false}},
					}); err != nil {
						t.Fatal(err)
					}
					if hadPrev {
						rawL, _ := json.Marshal(&ledger{
							Examiners: map[string]*ExaminerInstance{
								"923": {ID: "923", Label: label, State: "running", Price: 0.60, Created: t0, ObservedLiveAt: t0},
							},
						})
						if err := os.WriteFile(filepath.Join(home, "fleet.json"), rawL, 0o600); err != nil {
							t.Fatal(err)
						}
					}
					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						switch r.URL.Path {
						case "/api/v1/instances/":
							_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{}, "next_token": nil})
						case "/api/v0/charges":
							_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
						default:
							w.WriteHeader(404)
						}
					}))
					defer srv.Close()

					f, _ := newVastFleet(t, home, srv.URL, st, func() time.Time { return t35 }, []*Key{k1}, op, 2, 5.0, 10.0)
					v, err := f.look(context.Background())
					if err != nil {
						t.Fatalf("look: %v", err)
					}
					if math.Abs(v.ExaminerHourly-0.60) > 0.01 {
						t.Fatalf("expected omitted offline examiner to conservatively reserve $0.60/h, got $%.4f", v.ExaminerHourly)
					}
				})
			}
		})

		// P2-4: syncSavedOmission syncs fleet.json-hydrated offline state into e.state and examiner.json
		// on Reconcile omission, EnforceTimeout omission, and listing-outage teardownKnownDueOnListErr.
		t.Run("p2_4_syncSavedOmission_persists_fleet_hydrated_offline_across_omission_paths", func(t *testing.T) {
			for _, mode := range []string{"reconcile_omit", "timeout_omit", "list_err"} {
				t.Run(mode, func(t *testing.T) {
					t0 := time.Date(2026, 11, 28, 10, 0, 0, 0, time.UTC)
					t30 := t0.Add(30 * time.Minute)
					t35 := t0.Add(35 * time.Minute)
					home := t.TempDir()
					ownerID := loadOrCreateExaminerOwner(home)
					label := examinerLabelPrefix + "-" + ownerID + "-r41-88776655"

					if err := writeExaminerState(home, &examinerState{
						InstanceID: "924", ReservedLabel: label, RoundID: "r41",
						APIKey: "k", CertPEM: "c", Price: 0.60, Created: t0, ObservedLiveAt: t0,
					}); err != nil {
						t.Fatal(err)
					}
					rawL, _ := json.Marshal(&ledger{
						Examiners: map[string]*ExaminerInstance{
							"924": {
								ID: "924", Label: label, State: "stopped", Price: 0.60, Created: t0,
								ObservedLiveAt: t30, Stopped: true, Offline: true, Unconfirmed: true,
								StoppedAt: t30, StoppedSeen: t30,
								Segments: []billingSegment{{Start: t0, End: t30, Rate: 0.60, Stopped: false}},
							},
						},
					})
					if err := os.WriteFile(filepath.Join(home, "fleet.json"), rawL, 0o600); err != nil {
						t.Fatal(err)
					}
					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						switch r.URL.Path {
						case "/api/v1/instances/":
							if mode == "list_err" {
								w.WriteHeader(503)
								return
							}
							_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{}, "next_token": nil})
						case "/api/v0/charges":
							_ = json.NewEncoder(w).Encode(map[string]any{"charges": []map[string]any{}})
						default:
							w.WriteHeader(404)
						}
					}))
					defer srv.Close()

					vm := newVast(srv.URL, "k")
					vm.a.sleep = func(context.Context, time.Duration) error { return nil }
					ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: 4 * time.Hour, MaxPrice: 1.50}, home, vm, func() time.Time { return t35 }, nil, false)
					switch mode {
					case "reconcile_omit":
						if err := ex.Reconcile(context.Background(), &Work{Rounds: []WorkRound{{ID: "r41"}}}, ExaminerBudget{MaxWorkers: 2, MaxHourly: 5.0, DailyBudget: 10.0}); err != nil {
							t.Fatalf("Reconcile: %v", err)
						}
					case "timeout_omit", "list_err":
						_ = ex.EnforceTimeout(context.Background())
					}
					stDisk, err := readExaminerStateErr(home)
					if err != nil || stDisk == nil {
						t.Fatalf("%s: read examiner.json: %v", mode, err)
					}
					if !stDisk.Stopped || !stDisk.Offline || !stDisk.Unconfirmed || !stDisk.StoppedAt.Equal(t30) || len(stDisk.Segments) != 1 {
						t.Fatalf("%s: expected fleet-hydrated offline+unconfirmed persisted in examiner.json, got %+v", mode, stDisk)
					}
					ex.mu.RLock()
					mem := ex.state
					ex.mu.RUnlock()
					if !mem.Stopped || !mem.Offline || !mem.Unconfirmed || !mem.StoppedAt.Equal(t30) {
						t.Fatalf("%s: expected fleet-hydrated offline+unconfirmed synced into e.state, got %+v", mode, mem)
					}
				})
			}
		})

		// P2-5: resolvePendingExaminer retires terminal matches in adopt mode (never adopting
		// destroyed contracts), clears fleet.json-mapped retired PendingRent, and retires frozen
		// terminal fleet.json contracts even under --clear without discarding spend.
		t.Run("p2_5_resolvePendingExaminer_terminal_and_fleet_mapped", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 10, 0, 0, 0, time.UTC)
			tEnd := t0.Add(30 * time.Minute)
			tNow := t0.Add(2 * time.Hour)
			for _, tc := range []struct {
				name       string
				listed     bool
				inSpent    bool
				clearLabel bool
			}{
				{name: "adopt_destroyed_match_retires", listed: true},
				{name: "empty_list_mapped_already_in_spent", inSpent: true},
				{name: "empty_list_mapped_frozen_no_clear"},
				{name: "empty_list_mapped_frozen_with_clear", clearLabel: true},
			} {
				t.Run(tc.name, func(t *testing.T) {
					home := t.TempDir()
					ownerID := loadOrCreateExaminerOwner(home)
					label := examinerLabelPrefix + "-" + ownerID + "-r41-a1b2c3d4"
					if err := writeExaminerState(home, &examinerState{
						PendingRent: true, ReservedLabel: label, RoundID: "r41",
						APIKey: "k", CertPEM: "c", Price: 0.60, Created: t0,
					}); err != nil {
						t.Fatal(err)
					}
					if !tc.listed {
						fl := &ledger{ExaminerLabels: map[string]string{label: "925"}}
						if tc.inSpent {
							if err := appendExaminerSpend(filepath.Join(home, "spent.jsonl"), podRecord{
								ID: "925", Market: "vast", Handle: "examiner", GPU: "RTX 5090",
								Cost: 0.60, Start: t0, Alive: tEnd, End: tEnd, For: "examiner", Round: "r41",
							}); err != nil {
								t.Fatal(err)
							}
						} else {
							fl.Examiners = map[string]*ExaminerInstance{
								"925": {ID: "925", Label: label, State: "ended", Price: 0.60, Created: t0, ObservedLiveAt: tEnd},
							}
						}
						rawL, _ := json.Marshal(fl)
						if err := os.WriteFile(filepath.Join(home, "fleet.json"), rawL, 0o600); err != nil {
							t.Fatal(err)
						}
					}
					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						insts := []map[string]any{}
						if tc.listed {
							insts = append(insts, map[string]any{
								"id": 925, "label": label, "gpu_name": "RTX 5090",
								"actual_status": "destroyed", "intended_status": "deleted", "cur_state": "destroyed",
								"dph_base": 0.60, "dph_total": 0.60, "start_date": float64(t0.Unix()),
							})
						}
						_ = json.NewEncoder(w).Encode(map[string]any{"instances": insts, "next_token": nil})
					}))
					defer srv.Close()

					vm := newVast(srv.URL, "k")
					clearArg := ""
					if tc.clearLabel {
						clearArg = label
					}
					err := resolvePendingExaminer(context.Background(), home, vm, func() time.Time { return tNow }, nil, false, false, clearArg, func(rec podRecord) error {
						return appendExaminerSpend(filepath.Join(home, "spent.jsonl"), rec)
					})
					if err != nil {
						t.Fatalf("%s: resolvePendingExaminer: %v", tc.name, err)
					}
					stAfter, err := readExaminerStateErr(home)
					if err != nil {
						t.Fatalf("%s: read examiner.json: %v", tc.name, err)
					}
					if stAfter != nil && (stAfter.PendingRent || stAfter.InstanceID != "" || stAfter.ReservedLabel != "") {
						t.Fatalf("%s: expected cleared examiner.json (not adopted destroyed), got %+v", tc.name, stAfter)
					}
					if !spentHasExaminer(home, "925") {
						t.Fatalf("%s: expected 925 recorded in spent.jsonl (never discarded)", tc.name)
					}
					if !tc.listed && !tc.inSpent {
						sum, _ := readSpentFile(filepath.Join(home, "spent.jsonl"))
						if len(sum.records) != 1 || !sum.records[0].End.Equal(tEnd) {
							t.Fatalf("%s: expected frozen End=%v, got %+v", tc.name, tEnd, sum.records)
						}
					}
				})
			}
		})

		// P3-2 & P3-3: syncDatedCharges hydrates BillingSupported from l.Pods/l.Examiners DatedTransfer,
		// and Reconcile Case 1 --dry-run stays silent when saved.InstanceID is already retired or frozen.
		t.Run("p3_2_3_syncDatedCharges_support_and_case1_dryrun_silent", func(t *testing.T) {
			t0 := time.Date(2026, 11, 28, 10, 0, 0, 0, time.UTC)
			home := t.TempDir()
			st := newFakeStet(t)
			op, _ := newKey("op")
			k1, _ := newKey("stet-rp-01")
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/v1/instances/":
					_ = json.NewEncoder(w).Encode(map[string]any{"instances": []map[string]any{}, "next_token": nil})
				case "/api/v0/charges":
					w.WriteHeader(404)
				default:
					w.WriteHeader(404)
				}
			}))
			defer srv.Close()

			f, _ := newVastFleet(t, home, srv.URL, st, func() time.Time { return t0 }, []*Key{k1}, op, 1, 5.0, 10.0)
			l := &ledger{
				Examiners: map[string]*ExaminerInstance{
					"930": {ID: "930", DatedTransfer: map[string]dayTransferCharge{"2026-11-28": {Down: 0.25}}},
				},
			}
			f.syncDatedCharges(context.Background(), l, map[string]bool{"vast": true}, t0)
			if !l.BillingSupported["vast"] {
				t.Fatalf("expected syncDatedCharges to hydrate BillingSupported[vast] from l.Examiners DatedTransfer")
			}

			// Case 1 dry-run silent when already retired in spent.jsonl.
			dryHome := t.TempDir()
			if err := writeExaminerState(dryHome, &examinerState{
				InstanceID: "931", RoundID: "r41", Price: 0.60, Created: t0,
			}); err != nil {
				t.Fatal(err)
			}
			if err := appendExaminerSpend(filepath.Join(dryHome, "spent.jsonl"), podRecord{
				ID: "931", Market: "vast", Handle: "examiner", GPU: "RTX 5090",
				Cost: 0.60, Start: t0, Alive: t0.Add(time.Minute), End: t0.Add(time.Minute), For: "examiner",
			}); err != nil {
				t.Fatal(err)
			}
			var logs bytes.Buffer
			vm := newVast(srv.URL, "k")
			ex := newExaminer(ExaminerConfig{Addr: "127.0.0.1:0", Timeout: time.Hour, MaxPrice: 1.50}, dryHome, vm, func() time.Time { return t0.Add(5 * time.Minute) }, func(f string, a ...any) {
				fmt.Fprintf(&logs, f+"\n", a...)
			}, true)
			if err := ex.Reconcile(context.Background(), &Work{}, ExaminerBudget{MaxWorkers: 1, MaxHourly: 5.0, DailyBudget: 10.0}); err != nil {
				t.Fatalf("Case 1 dry-run Reconcile: %v", err)
			}
			if strings.Contains(logs.String(), "would end missing examiner GPU") {
				t.Fatalf("Case 1 dry-run should not claim it would end already-retired 931:\n%s", logs.String())
			}
		})
	})
}
