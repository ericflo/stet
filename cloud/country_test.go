package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestBlockedRegion(t *testing.T) {
	blocked := map[string]string{
		"CN":                   "CN",
		"cn":                   "CN",
		", CN":                 "CN",
		"China, CN":            "CN",
		"Guangdong, China":     "CN",
		"Beijing, PRC":         "CN",
		"cn-north-1":           "CN",
		"Hong Kong, HK":        "HK",
		"Hong Kong":            "HK",
		"Macao, MO":            "MO",
		"Macau":                "MO",
		"RU":                   "RU",
		"Moscow, RU":           "RU",
		"Russia":               "RU",
		"Russian Federation":   "RU",
		"ru-central1":          "RU",
		"BY":                   "BY",
		"Minsk, Belarus":       "BY",
		"IR":                   "IR",
		"Iran":                 "IR",
		"KP":                   "KP",
		"North Korea":          "KP",
		"DPRK":                 "KP",
		"CU":                   "CU",
		"Cuba":                 "CU",
		"SY":                   "SY",
		"Syria":                "SY",
		"Syrian Arab Republic": "SY",
	}
	for region, want := range blocked {
		code, ok := blockedRegion(region)
		if !ok || code != want {
			t.Errorf("blockedRegion(%q) = (%q, %v), want (%q, true)", region, code, ok, want)
		}
	}

	allowed := []string{
		"",
		"US",
		"California, US",
		"Indiana, US",
		"United States, US",
		"Taiwan, TW",
		"France, FR",
		"Japan, JP",
		"South Korea, KR",
		"Ukraine, UA",
		"UA",
		"Germany, DE",
		"Czechia, CZ",
		"Romania, RO",
		"Cyprus, CY",
		"US-TX-3",
		"EU-RO-1",
	}
	for _, region := range allowed {
		if code, ok := blockedRegion(region); ok {
			t.Errorf("blockedRegion(%q) = (%q, true), want allowed", region, code)
		}
	}
}

func TestVastOffersAndExaminerSkipBlockedCountries(t *testing.T) {
	var tiersSeen []float64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v0/bundles/" {
			http.NotFound(w, r)
			return
		}
		var q map[string]any
		_ = json.NewDecoder(r.Body).Decode(&q)
		inetDown := 0.0
		if m, ok := q["inet_down"].(map[string]any); ok {
			if v, ok := m["gte"].(float64); ok {
				inetDown = v
			}
		}
		tiersSeen = append(tiersSeen, inetDown)

		// Examiner search uses gpu_name == "RTX 5090".
		if _, isExam := q["gpu_name"]; isExam {
			if inetDown >= 1500 {
				// Tier 0 has ONLY China/HK hosts: ExaminerOffersByTier MUST skip all of them
				// and automatically fall through to tier 1 (500 Mbps).
				_, _ = w.Write([]byte(`{"offers":[
					{"id":1001,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.55,"dph_base":0.50,"storage_cost":0.45,"inet_down_cost":0.01,"cuda_max_good":13.3,"inet_down":4000,"geolocation":", CN"},
					{"id":1002,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.58,"dph_base":0.53,"storage_cost":0.45,"inet_down_cost":0.01,"cuda_max_good":13.3,"inet_down":2500,"geolocation":"Hong Kong, HK"}
				]}`))
				return
			}
			_, _ = w.Write([]byte(`{"offers":[
				{"id":1003,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.46,"dph_base":0.42,"storage_cost":0.45,"inet_down_cost":0.01,"cuda_max_good":13.3,"inet_down":700,"geolocation":"China, CN"},
				{"id":1004,"gpu_name":"RTX 5090","num_gpus":1,"dph_total":0.59,"dph_base":0.55,"storage_cost":0.45,"inet_down_cost":0.01,"cuda_max_good":13.3,"inet_down":700,"geolocation":"California, US"}
			]}`))
			return
		}

		// Worker offers search.
		_, _ = w.Write([]byte(`{"offers":[
			{"id":2001,"gpu_name":"RTX 5090","gpu_ram":32768,"num_gpus":1,"dph_base":0.45,"dph_total":0.46,"storage_cost":0.10,"inet_down_cost":0.01,"cuda_max_good":13.2,"verification":"verified","hosting_type":0,"geolocation":", CN"},
			{"id":2002,"gpu_name":"RTX 5090","gpu_ram":32768,"num_gpus":1,"dph_base":0.47,"dph_total":0.48,"storage_cost":0.10,"inet_down_cost":0.01,"cuda_max_good":13.2,"verification":"verified","hosting_type":0,"geolocation":"China, CN"},
			{"id":2003,"gpu_name":"RTX 5090","gpu_ram":32768,"num_gpus":1,"dph_base":0.48,"dph_total":0.49,"storage_cost":0.10,"inet_down_cost":0.01,"cuda_max_good":13.2,"verification":"verified","hosting_type":0,"geolocation":"Moscow, RU"},
			{"id":2004,"gpu_name":"RTX 5090","gpu_ram":32768,"num_gpus":1,"dph_base":0.49,"dph_total":0.50,"storage_cost":0.10,"inet_down_cost":0.01,"cuda_max_good":13.2,"verification":"verified","hosting_type":0,"geolocation":"Macao, MO"},
			{"id":2005,"gpu_name":"RTX 5090","gpu_ram":32768,"num_gpus":1,"dph_base":0.55,"dph_total":0.56,"storage_cost":0.10,"inet_down_cost":0.01,"cuda_max_good":13.2,"verification":"verified","hosting_type":0,"geolocation":"California, US"},
			{"id":2006,"gpu_name":"RTX 5090","gpu_ram":32768,"num_gpus":1,"dph_base":0.60,"dph_total":0.61,"storage_cost":0.10,"inet_down_cost":0.01,"cuda_max_good":13.2,"verification":"verified","hosting_type":0,"geolocation":"Taiwan, TW"}
		]}`))
	}))
	defer srv.Close()

	vm := newVast(srv.URL, "test-key")
	workerOffers, err := vm.Offers(context.Background(), Need{MinGPUMemGB: 24, DiskGB: 120})
	if err != nil {
		t.Fatalf("Offers: %v", err)
	}
	if len(workerOffers) != 2 || workerOffers[0].ID != "2005" || workerOffers[1].ID != "2006" {
		t.Fatalf("expected only US and TW worker offers, got %+v", workerOffers)
	}

	examOffers, tier, err := vm.ExaminerOffersByTier(context.Background(), 1.50, -1, 0, nil)
	if err != nil {
		t.Fatalf("ExaminerOffersByTier: %v", err)
	}
	if tier != 1 {
		t.Fatalf("expected examiner search to fall through blocked tier 0 to tier 1, got tier %d (tiersSeen=%v)", tier, tiersSeen)
	}
	if len(examOffers) != 1 || examOffers[0].ID != "1004" || examOffers[0].Region != "California, US" {
		t.Fatalf("expected only California US examiner offer 1004, got %+v", examOffers)
	}
}

func TestCloreLiumFleetAndExaminerFilterBlockedCountries(t *testing.T) {
	baseClore := func(cc string) cloreServer {
		s := cloreServer{
			ID:          100,
			MRL:         24,
			CUDA:        "13.0",
			AllowedCoin: []string{cloreCurrency},
		}
		s.Price.OnDemand = map[string]float64{cloreCurrency: 10.0}
		s.Specs.GPU = "1x NVIDIA GeForce RTX 5090"
		s.Specs.GPURAM = 32
		s.Specs.CPUs = "8/16"
		s.Specs.RAM = 32
		s.Specs.Disk = "NVMe 500GB"
		s.Specs.Net.CC = cc
		s.Specs.Net.Down = 500
		return s
	}
	need := Need{MinGPUMemGB: 24, MinCUDA: "13.0", MinCPUs: 6, MinRAMGB: 24, DiskGB: 120}
	for _, cc := range []string{"CN", "HK", "MO", "RU", "BY", "IR", "KP", "CU", "SY"} {
		if _, ok := cloreOffer(baseClore(cc), need); ok {
			t.Errorf("cloreOffer allowed blocked country %q", cc)
		}
	}
	for _, cc := range []string{"US", "UA", "DE", "TW"} {
		if _, ok := cloreOffer(baseClore(cc), need); !ok {
			t.Errorf("cloreOffer rejected allowed country %q", cc)
		}
	}

	baseLium := func(cc string) liumExecutor {
		e := liumExecutor{
			ID:                "exec-1",
			MachineName:       "NVIDIA RTX 5090",
			GPUCount:          1,
			AvailableGPUCount: 1,
			PricePerGPU:       0.60,
			Tier:              "secure",
			MaxCUDAVersion:    13.0,
		}
		e.Specs.CPU.Count = 8
		e.Specs.RAM.Total = 32e6
		e.Specs.HardDisk.Free = 200e6
		e.Specs.GPU.Details = []struct {
			Name     string  `json:"name"`
			Capacity float64 `json:"capacity"`
		}{{Name: "RTX 5090", Capacity: 32768}}
		e.Location.CountryCode = cc
		return e
	}
	for _, cc := range []string{"CN", "HK", "MO", "RU", "BY", "IR", "KP", "CU", "SY"} {
		if _, ok := liumOffer(baseLium(cc), need); ok {
			t.Errorf("liumOffer allowed blocked country %q", cc)
		}
	}
	for _, cc := range []string{"US", "FR", "JP"} {
		if _, ok := liumOffer(baseLium(cc), need); !ok {
			t.Errorf("liumOffer rejected allowed country %q", cc)
		}
	}

	// Defense in depth: Fleet.unfitReason rejects blocked regions regardless of market.
	f := &Fleet{o: &Options{MinGPUMemory: 12}}
	reason := f.unfitReason(Offer{Maker: "NVIDIA", Card: "RTX 5090", Model: "RTX 5090", MemoryGB: 32, Region: ", CN"})
	if !strings.Contains(reason, "blocked country/region CN") {
		t.Fatalf("expected Fleet.unfitReason to reject ', CN', got %q", reason)
	}
	if r := f.unfitReason(Offer{Maker: "NVIDIA", Card: "RTX 5090", Model: "RTX 5090", MemoryGB: 32, Region: "California, US"}); r != "" {
		t.Fatalf("expected Fleet.unfitReason to allow California, US, got %q", r)
	}

	// Defense in depth: cheapestValidExaminerOffer ignores blocked countries even if cheapest.
	best := cheapestValidExaminerOffer([]ExaminerOffer{
		{ID: "cn", Price: 0.40, Region: ", CN"},
		{ID: "ru", Price: 0.45, Region: "Moscow, RU"},
		{ID: "us", Price: 0.65, Region: "California, US"},
	}, 1.50, -1)
	if best != 0.65 {
		t.Fatalf("cheapestValidExaminerOffer = %.2f, want 0.65 (skipping CN/RU)", best)
	}
}
