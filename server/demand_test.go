package main

import (
	"context"
	"fmt"
	"html"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// A world where rounds are drawn on demand and one person may have three entries in play.
func demandWorld(t *testing.T, change func(*Config)) (*world, *actor) {
	t.Helper()
	pub, priv := newKey()
	cfg := testConfig(t, pub)
	cfg.RoundMinGap, cfg.EntriesInPlay = time.Hour, 3
	if change != nil {
		change(&cfg)
	}
	w := startWorld(t, cfg, newMemKV(), dirBlobs{filepath.Join(cfg.DataDir, "blobs")})
	return w, w.join("anchor-one", priv)
}

func (w *world) scheduledAt() (at int64) {
	w.app.st.view(func(s *State) {
		if r := s.roundWithStatus("scheduled"); r != nil {
			at = r.DrawAt
		}
	})
	return at
}

func TestARoundIsDrawnSoonWhenAnEntryIsWaiting(t *testing.T) {
	w, anchor := demandWorld(t, nil)
	alice := w.join("alice", nil)
	grid := w.app.season.DrawGrid
	w.app.tick(context.Background())
	usual := w.scheduledAt()
	if usual == 0 || usual%int64(w.cfg.RoundInterval.Seconds()) != 0 && usual > now()+drawNotice+grid {
		t.Fatalf("with nobody waiting the draw is not at the usual time: %d", usual)
	}

	// Nobody who runs editors is around: a round drawn now would only use up its number.
	w.submit(alice, "first", "print(1)")
	w.app.tick(context.Background())
	if at := w.scheduledAt(); at != usual {
		t.Fatalf("the draw moved from %d to %d with nobody there to run curators", usual, at)
	}

	// The organisers' machine asks for work. The entry that is waiting gets its round at
	// the first mark on the grid that leaves verifiers their notice.
	if c := w.claim(anchor, true); c.Job != nil {
		t.Fatalf("a job before any round: %+v", c.Job)
	}
	w.app.tick(context.Background())
	at := w.scheduledAt()
	if at < now()+drawNotice-2 || at > now()+drawNotice+grid || at%grid != 0 {
		t.Fatalf("the draw is %ds away, want between %d and %d and on the grid", at-now(), drawNotice, drawNotice+grid)
	}
	w.check()

	// Whoever submits next is told the draw they will be in, not the one six hours off.
	var out struct {
		Enters struct {
			DrawAt int64 `json:"draw_at"`
		} `json:"enters"`
		InPlay int `json:"in_play"`
		Limit  int `json:"in_play_limit"`
	}
	if code := alice.do("POST", "/api/v1/editors", bundle(t, "second", "print(2)"), &out); code != 201 {
		t.Fatalf("HTTP %d", code)
	}
	if out.Enters.DrawAt != at || out.InPlay != 2 || out.Limit != 3 {
		t.Fatalf("the reply says draw %d, %d of %d in play; the draw is at %d", out.Enters.DrawAt, out.InPlay, out.Limit, at)
	}
}

func TestDrawsOnDemandKeepAGapAndStopWhenNobodyIsWaiting(t *testing.T) {
	w, anchor := demandWorld(t, func(c *Config) { c.QualifyRounds = 2 })
	alice := w.join("alice", nil)
	grid := w.app.season.DrawGrid
	w.submit(alice, "first", "print(1)")
	loss := func(string, int) float64 { return 3.0 }

	// One round in, the entry is still qualifying: the next is brought forward, but not to
	// less than the gap after the last draw.
	w.play(anchor, 1, loss)
	var drawn int64
	w.app.st.view(func(s *State) { drawn = s.Rounds[s.maxRound()-1].DrawnAt })
	w.app.tick(context.Background())
	at, gap := w.scheduledAt(), int64(w.cfg.RoundMinGap.Seconds())
	// It is the first mark on the grid at least the gap after the last draw that no other
	// round was announced for: a slot once announced is never another round's, and near a
	// usual time (every six hours) the first mark after the gap is often the one the last
	// round was announced for before it was drawn early.
	var taken map[int64]bool
	w.app.st.view(func(s *State) { taken = announcedSlots(s, s.roundWithStatus("scheduled")) })
	for m := w.app.season.nextGrid(drawn + gap - 1); m < at; m = w.app.season.nextGrid(m) {
		if !taken[w.app.season.Beacon.drandRoundAt(m)] {
			t.Fatalf("the next draw is %ds after the last, though %ds after it was free; an entry is waiting and the gap is %ds", at-drawn, m-drawn, gap)
		}
	}
	if usual := w.app.nextSlot(now()); usual >= drawn+gap && at < drawn+gap {
		t.Fatalf("the next draw is %ds after the last, inside the gap of %ds", at-drawn, gap)
	}

	// Its second round is its last. Then nobody is waiting, and the schedule is the usual one.
	w.play(anchor, 1, loss)
	w.app.tick(context.Background())
	w.app.st.view(func(s *State) {
		if w.app.waiting(s) {
			t.Fatal("a curator that has had its rounds still counts as waiting")
		}
	})
	// (A slot once announced for another round is not used again, so "the usual time" may
	// be a mark or two after the interval's own.)
	if at, usual := w.scheduledAt(), w.app.laterSlot(); at < usual || at > usual+6*grid {
		t.Fatalf("with nobody waiting the draw is at %d, not the usual %d", at, usual)
	}
	w.check()
}

func TestOnePersonMayHaveSeveralEntriesInPlay(t *testing.T) {
	w, _ := demandWorld(t, nil)
	alice := w.join("alice", nil)
	a1 := w.submit(alice, "idea-a", "print('a1')")
	b := w.submit(alice, "idea-b", "print('b')")
	c := w.submit(alice, "idea-c", "print('c')")
	status := func(id string) (st string) {
		w.app.st.view(func(s *State) { st = s.Editors[id].Status })
		return st
	}
	for _, id := range []string{a1, b, c} {
		if status(id) != "queued" {
			t.Fatalf("three entries with three names: %s is %s", id[:8], status(id))
		}
	}
	// Spread them out in time, oldest first: a, b, c.
	w.app.st.update(context.Background(), func(tx *Tx) error {
		for i, id := range []string{a1, b, c} {
			tx.s.Editors[id].CreatedAt -= int64(300 - 100*i)
			tx.saveEditor(tx.s.Editors[id])
		}
		return nil
	})

	// A new version of an entry takes the old version's place, and nothing else's.
	a2 := w.submit(alice, "idea-a", "print('a2')")
	if status(a1) != "withdrawn" || status(b) != "queued" || status(c) != "queued" || status(a2) != "queued" {
		t.Fatalf("after a new version of a: a1 %s, b %s, c %s, a2 %s", status(a1), status(b), status(c), status(a2))
	}
	// A fourth idea: the oldest of the others makes way.
	d := w.submit(alice, "idea-d", "print('d')")
	if status(b) != "withdrawn" || status(c) != "queued" || status(a2) != "queued" || status(d) != "queued" {
		t.Fatalf("after a fourth entry: b %s, c %s, a2 %s, d %s", status(b), status(c), status(a2), status(d))
	}
	w.check()
}

// A round turns nobody away: one person's three and everybody else's all run in the next draw.
// What bounds a round is what one person may have in play, settled when an entry is submitted.
func TestARoundTakesEveryCuratorWaiting(t *testing.T) {
	w, anchor := demandWorld(t, nil)
	alice, bob, carol := w.join("alice", nil), w.join("bob", nil), w.join("carol", nil)
	for _, n := range []string{"alice-1", "alice-2", "alice-3"} {
		w.submit(alice, n, "print('"+n+"')")
	}
	// Alice's three are the oldest in the queue by a long way.
	w.app.st.update(context.Background(), func(tx *Tx) error {
		for _, e := range tx.s.Editors {
			e.CreatedAt -= 600
			tx.saveEditor(e)
		}
		return nil
	})
	w.submit(bob, "bob-1", "print('b1')")
	w.submit(carol, "carol-1", "print('c1')")
	w.claim(anchor, true)
	idx := w.draw()
	owners := map[string]int{}
	w.app.st.view(func(s *State) {
		for _, e := range s.inRound[idx] {
			owners[s.owner(s.Editors[e.EditorID]).Handle]++
		}
	})
	if owners["alice"] != 3 || owners["bob"] != 1 || owners["carol"] != 1 {
		t.Fatalf("five curators were waiting, three of them one person's, and the round took %v", owners)
	}
	w.check()
}

// What the operating guide says about the early days, when the only established machines
// are the organisers' own.
func TestTwoOrganisersMachinesAgreeOrGoTwiceAsFast(t *testing.T) {
	for _, runs := range []int{2, 1} {
		pubA, privA := newKey()
		pubB, privB := newKey()
		cfg := testConfig(t, pubA, pubB)
		cfg.RunsPerEntry = runs
		w := startWorld(t, cfg, newMemKV(), dirBlobs{filepath.Join(cfg.DataDir, "blobs")})
		a, b := w.join("anchor-one", privA), w.join("anchor-two", privB)
		alice, bob := w.join("alice", nil), w.join("bob", nil)
		w.submit(alice, "first", "print(1)")
		w.submit(bob, "second", "print(2)")
		idx := w.draw()
		ran := map[string]map[string]bool{"anchor-one": {}, "anchor-two": {}}
		for step := 0; step < 40; step++ {
			busy := false
			for _, who := range []*actor{a, b} {
				c := w.claim(who, true)
				if c.Job == nil {
					continue
				}
				busy = true
				if c.Job.Kind == "edit" {
					ran[who.handle][c.Job.Editor.Name] = true
					// The two machines write different scripts for one entry, as two real runs may.
					if code, status := w.edit(who, c, "{\"doc\": 1, \"by\": \""+c.Job.Editor.Name+"\"}\n"); code != 200 {
						t.Fatal(status)
					}
				} else if code, status := w.report(who, c, 3.0); code != 200 {
					t.Fatalf("HTTP %d %s", code, status)
				}
			}
			if !busy {
				break
			}
		}
		if w.settled(idx) != 2 {
			t.Fatalf("runs per entry %d: the round did not settle with two organisers' machines", runs)
		}
		w.app.st.view(func(s *State) {
			for _, e := range s.inRound[idx] {
				name := s.Editors[e.EditorID].Name
				both := ran["anchor-one"][name] && ran["anchor-two"][name]
				switch {
				case !e.Valid:
					t.Fatalf("runs per entry %d: %s did not score: %s", runs, name, e.Reason)
				// Two machines that agree, and one person's: worth knowing, and not called confirmed.
				case runs == 2 && (!both || e.NRuns != 2 || e.RunsDiffer || e.Confirmed || !e.OneGrader):
					t.Fatalf("runs per entry 2: %s run by both: %v, runs %d, confirmed: %v, one grader: %v", name, both, e.NRuns, e.Confirmed, e.OneGrader)
				case runs == 1 && (both || len(e.Runs) != 1):
					t.Fatalf("runs per entry 1: %s was run %d times", name, len(e.Runs))
				}
			}
		})
		if runs == 1 && (len(ran["anchor-one"]) != 1 || len(ran["anchor-two"]) != 1) {
			t.Fatalf("runs per entry 1: the two machines did not share the entries: %v", ran)
		}
		w.check()
	}
}

// The site has a page for each thing a visitor may have come to do, and each says what to
// type. The home page leads to all three.
func TestEachWayOfTakingPartHasAPageOfItsOwn(t *testing.T) {
	w, _ := demandWorld(t, nil)
	for path, want := range map[string][]string{
		// The first screen says what this is, a competition, and what one enters, by a name
		// that says what it does.
		"/":       {`href="/enter"`, `href="/verify"`, `href="/run"`, "Three ways to take part", "Stet is a competition to make the best training data", "You enter a <strong>curator</strong>", "Enter the competition", "See the leaderboard", ">Compete</a>", ">Run entries</a>"},
		"/enter":  {"stet init my-curator", "stet run", "stet submit", "3 entries in play at once", "submit as often as you like", "/AGENTS.md", "<h1>Enter the competition</h1>", "writing a <b>curator</b>"},
		"/verify": {"stet verify", "stet service install", "--no-upgrade", "STET_AUTO_UPGRADE=0", "stet upgrade", "Nobody else's code runs on your machine", "cleans up after itself", "stet clean"},
		"/run":    {"<h1>Run entries</h1>", "is a curator", "stet verify --edits", "stet service install --edits", "stet bench", "bubblewrap", "strangers' programs", "could reinstall"},
	} {
		code, body := w.page(path)
		if code != 200 {
			t.Fatalf("%s: HTTP %d", path, code)
		}
		for _, s := range want {
			if !strings.Contains(body, s) && !strings.Contains(body, html.EscapeString(s)) {
				t.Errorf("%s does not say %q", path, s)
			}
		}
	}
}

// A script is copies of the round's pages and no more. The pages an entrant reads say so,
// with the season's shortest copy, and promise no allowance of text of a curator's own.
func TestThePagesSayAScriptOnlyCopies(t *testing.T) {
	w, _ := demandWorld(t, nil)
	for path, want := range map[string][]string{
		"/enter":    {"none: a script only copies", "pieces of at least 64 bytes", "so a script holds no text of its own"},
		"/glossary": {"copied byte for byte from the round's pages, and a script holds no text of its own"},
	} {
		code, body := w.page(path)
		if code != 200 {
			t.Fatalf("%s: HTTP %d", path, code)
		}
		for _, s := range want {
			if !strings.Contains(body, s) && !strings.Contains(body, html.EscapeString(s)) {
				t.Errorf("%s does not say %q", path, s)
			}
		}
		for _, old := range []string{"Almost none", "99.99%", "<no value>"} {
			if strings.Contains(body, old) {
				t.Errorf("%s still says %q", path, old)
			}
		}
	}
	if w.app.season.MinCopyBytes != 64 {
		t.Fatalf("the season's shortest copy is %d bytes", w.app.season.MinCopyBytes)
	}
}

// While the organisers' machines are the only established ones, every score is one
// machine's word, and the site says so where a visitor will see it. It stops saying so
// when an established volunteer has been around.
func TestThePagesSayWhenTheOrganisersAreAlone(t *testing.T) {
	w, anchor := demandWorld(t, nil)
	w.claim(anchor, true)
	for _, path := range []string{"/", "/verify"} {
		if _, body := w.page(path); !strings.Contains(body, "note early") {
			t.Fatalf("%s does not say that only the organisers are verifying", path)
		}
	}
	bob := w.join("bob", nil)
	w.established("bob")
	w.claim(bob, false)
	for _, path := range []string{"/", "/verify"} {
		if _, body := w.page(path); strings.Contains(body, "note early") {
			t.Fatalf("%s still says the organisers are alone, with an established volunteer around", path)
		}
	}
}

// Every verifier that upgrades itself runs this script with nobody watching: it has to be
// a script a shell will take, and it must not leave its scratch environment behind.
func TestTheInstallerIsAScriptAShellAcceptsAndClearsUpAfterItself(t *testing.T) {
	w, _ := demandWorld(t, nil)
	w.app.cfg.FilesDir = t.TempDir()
	if err := os.WriteFile(filepath.Join(w.app.cfg.FilesDir, "stet_cli-9.9.9-py3-none-any.whl"), []byte("a wheel"), 0o600); err != nil {
		t.Fatal(err)
	}
	code, body := w.page("/install.sh")
	if code != 200 {
		t.Fatalf("/install.sh: HTTP %d", code)
	}
	for _, s := range []string{`PRE="${STET_CACHE:-$HOME/.cache/stet}/upgrade-env"`, `trap 'rm -rf "$TMP" ${PRE:+"$PRE"}' EXIT`, "stet init my-curator"} {
		if !strings.Contains(body, s) {
			t.Errorf("the installer does not have %q", s)
		}
	}
	for _, sh := range []string{"sh", "dash", "bash"} {
		bin, err := exec.LookPath(sh)
		if err != nil {
			continue
		}
		if !strings.Contains(body, `STET_GRADE_ONLY`) || !strings.Contains(body, `EXTRAS="train"`) {
			t.Fatalf("/install.sh missing STET_GRADE_ONLY lean train extra path")
		}
		path := filepath.Join(t.TempDir(), "install.sh")
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if out, err := exec.Command(bin, "-n", path).CombinedOutput(); err != nil {
			t.Errorf("%s does not accept the installer: %v\n%s", sh, err, out)
		}
	}
}

// Review 16 P2 #6: with STET_GRADE_ONLY=1, a failure installing stet-cli[train] must fail cleanly
// and NEVER fall back to stet-cli[run] or stet-cli[run,cuda]; upgrades with STET_GRADE_ONLY=1
// must keep both prefetch and install strictly on [train].
func TestInstallShGradeOnlyAndCUDA(t *testing.T) {
	pub, _ := newKey()
	w := newWorld(t, pub)
	if err := os.WriteFile(filepath.Join(w.app.cfg.FilesDir, "stet_cli-9.9.9-py3-none-any.whl"), []byte("a wheel"), 0o600); err != nil {
		t.Fatal(err)
	}
	code, body := w.page("/install.sh")
	if code != 200 {
		t.Fatalf("/install.sh: HTTP %d", code)
	}
	scriptPath := filepath.Join(t.TempDir(), "install.sh")
	if err := os.WriteFile(scriptPath, []byte(body), 0o700); err != nil {
		t.Fatal(err)
	}

	code, constraints := w.page("/constraints.txt")
	if code != 200 {
		t.Fatal("could not read installer constraints")
	}
	runStub := func(t *testing.T, extraEnv []string, failToolInstall bool) (error, string) {
		t.Helper()
		binDir := t.TempDir()
		logFile := filepath.Join(t.TempDir(), "uv.log")
		uvFail := ""
		if failToolInstall {
			uvFail = `if [ "${1:-}" = "tool" ]; then exit 1; fi`
		}
		uvScript := fmt.Sprintf(`#!/bin/sh
printf '%%s\n' "$*" >> %q
%s
while [ $# -gt 0 ]; do
  if [ "$1" = --overrides ]; then
    [ "$(cat "$2")" = setuptools==84.2.1 ] || exit 2
  fi
  shift
done
`, logFile, uvFail)
		if err := os.WriteFile(filepath.Join(binDir, "uv"), []byte(uvScript), 0o755); err != nil {
			t.Fatal(err)
		}
		curlScript := "#!/bin/sh\nwhile [ \"$1\" != -o ]; do shift; done\ncat > \"$2\" <<'EOF'\n" + constraints + "\nEOF\n"
		if err := os.WriteFile(filepath.Join(binDir, "curl"), []byte(curlScript), 0o755); err != nil {
			t.Fatal(err)
		}
		// Simulate an NVIDIA Linux host even on a developer's Mac.
		if err := os.WriteFile(filepath.Join(binDir, "uname"), []byte("#!/bin/sh\ncase \"$1\" in -m) echo x86_64;; *) echo Linux;; esac\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(binDir, "nvidia-smi"), []byte("#!/bin/sh\necho 'GPU 0: Fake NVIDIA'\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command("sh", scriptPath)
		cmd.Env = append([]string{
			"PATH=" + binDir + ":/usr/bin:/bin",
			"HOME=" + t.TempDir(),
			"STET_CACHE=" + t.TempDir(),
		}, extraEnv...)
		_, err := cmd.CombinedOutput()
		raw, _ := os.ReadFile(logFile)
		return err, string(raw)
	}

	// 1. Failing [train] install with STET_GRADE_ONLY=1 must exit non-zero and NEVER request [run] or [run,cuda].
	err, logFail := runStub(t, []string{"STET_GRADE_ONLY=1"}, true)
	if err == nil {
		t.Fatalf("expected non-zero exit when STET_GRADE_ONLY=1 [train] install fails; uv log:\n%s", logFail)
	}
	if !strings.Contains(logFail, "stet-cli[train]") {
		t.Fatalf("expected stet-cli[train] call in uv log, got:\n%s", logFail)
	}
	if strings.Contains(logFail, "stet-cli[run") {
		t.Fatalf("STET_GRADE_ONLY=1 escalated to curator extras on failure! uv log:\n%s", logFail)
	}

	// 2. Upgrading with STET_GRADE_ONLY=1 STET_UPGRADE=1 keeps BOTH prefetch and install on [train].
	err, logUp := runStub(t, []string{"STET_GRADE_ONLY=1", "STET_UPGRADE=1"}, false)
	if err != nil {
		t.Fatalf("STET_GRADE_ONLY=1 STET_UPGRADE=1 failed: %v\nuv log:\n%s", err, logUp)
	}
	if strings.Count(logUp, "stet-cli[train]") < 2 {
		t.Fatalf("expected both prefetch and tool install to request stet-cli[train], got:\n%s", logUp)
	}
	if strings.Contains(logUp, "stet-cli[run") {
		t.Fatalf("STET_GRADE_ONLY=1 STET_UPGRADE=1 requested curator extras! uv log:\n%s", logUp)
	}
	if strings.Contains(logFail+logUp, "--overrides") {
		t.Fatal("grade-only install inherited the CUDA workaround")
	}

	// A CUDA upgrade needs the same setuptools pin at both resolution steps.
	err, logCUDA := runStub(t, []string{"STET_UPGRADE=1"}, false)
	if err != nil || strings.Count(logCUDA, "stet-cli[run,cuda]") != 2 || strings.Count(logCUDA, "--overrides ") != 2 {
		t.Fatalf("CUDA upgrade: %v\n%s", err, logCUDA)
	}
	constraints = strings.ReplaceAll(constraints, "vllm==0.34.0 ", "vllm==0.35.0 ")
	if err, log := runStub(t, nil, false); err != nil || strings.Contains(log, "--overrides") {
		t.Fatalf("override leaked to a different vLLM release: %v\n%s", err, log)
	}
}

// The work says an entry is waiting only when a runner turning up would bring its round's
// draw forward: not while a round is open, not once the draw is as early as it can be, and
// never when rounds keep to the clock. A runner rented for anything else would only wait.
func TestTheWorkSaysWaitingOnlyWhenARunnerWouldDrawEarly(t *testing.T) {
	waiting := func(w *world, anchor *actor) bool {
		t.Helper()
		w.app.tick(context.Background())
		var work Work
		if code := anchor.do("GET", "/api/v1/admin/work", nil, &work); code != 200 {
			t.Fatalf("HTTP %d", code)
		}
		return work.Waiting
	}
	w, anchor := demandWorld(t, nil)
	alice := w.join("alice", nil)
	if waiting(w, anchor) {
		t.Fatal("waiting, with no entry")
	}
	w.submit(alice, "first", "print(1)")
	// In the last minutes before the usual draw there is nothing left to bring forward: the
	// draw is already at the first mark on the grid that leaves verifiers their notice.
	room := w.app.season.nextGrid(now()+drawNotice-1) < w.scheduledAt()
	if got := waiting(w, anchor); got != room {
		t.Fatalf("waiting is %v with an entry and nobody around to run it, and the draw %ds off", got, w.scheduledAt()-now())
	}
	// A runner asks: the draw comes forward, and nothing more is gained by another.
	w.claim(anchor, true)
	if waiting(w, anchor) {
		t.Fatalf("still waiting once the draw was brought forward to %d", w.scheduledAt())
	}
	// While its round is open, the next one is not drawn early for anybody.
	w.draw()
	w.submit(alice, "second", "print(2)")
	if waiting(w, anchor) {
		t.Fatal("waiting while a round is open")
	}

	// On the clock alone, an entry waiting brings nothing forward.
	w, anchor = demandWorld(t, func(c *Config) { c.RoundMinGap = 0 })
	w.submit(w.join("bob", nil), "third", "print(3)")
	if waiting(w, anchor) {
		t.Fatal("waiting, with rounds on the clock")
	}
	w.check()
}

// In on-demand-only mode (RoundInterval == 0), no idle round is scheduled while nothing is
// waiting; submitting lights up work.Waiting so stet-cloud spins up a runner; once a runner
// arrives the round is scheduled, rounds chain back-to-back until every entry has qualified,
// and once nothing is waiting no further round is scheduled.
func TestOnDemandOnlyDrawsOnlyWhenEntriesWait(t *testing.T) {
	w, anchor := demandWorld(t, func(c *Config) {
		c.RoundInterval = 0
		c.RoundMinGap = 0
		c.QualifyRounds = 2
	})
	alice := w.join("alice", nil)
	ctx := context.Background()
	work := func() Work {
		t.Helper()
		var out Work
		if code := anchor.do("GET", "/api/v1/admin/work", nil, &out); code != 200 {
			t.Fatalf("HTTP %d", code)
		}
		return out
	}

	// Quiet start: no round scheduled, nothing waiting.
	w.app.tick(ctx)
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("with nobody waiting in on-demand-only mode, round scheduled at %d", at)
	}
	if wk := work(); wk.Waiting || wk.NextDrawAt != 0 {
		t.Fatalf("quiet start: waiting=%v next_draw_at=%d", wk.Waiting, wk.NextDrawAt)
	}

	// Alice submits with no runner around: still no round scheduled, but work.Waiting flips true.
	w.submit(alice, "first", "print(1)")
	w.app.tick(ctx)
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("scheduled at %d before any runner asked for work", at)
	}
	if wk := work(); !wk.Waiting {
		t.Fatal("work.Waiting is false when an entry waits with no runner in on-demand-only mode")
	}

	// Runner arrives and asks for work: tick schedules Round 1 on the grid with drawNotice.
	w.claim(anchor, true)
	w.app.tick(ctx)
	at := w.scheduledAt()
	grid := w.app.season.DrawGrid
	if at == 0 || at < now()+drawNotice-2 || at > now()+drawNotice+grid || at%grid != 0 {
		t.Fatalf("on-demand-only round scheduled at %d (in %ds), want in [%d, %d] on grid %d", at, at-now(), drawNotice, drawNotice+grid, grid)
	}
	if wk := work(); wk.Waiting || wk.NextDrawAt != at {
		t.Fatalf("once scheduled: waiting=%v next_draw_at=%d (want %d)", wk.Waiting, wk.NextDrawAt, at)
	}

	// Round 1 plays and settles: Alice still has 1 of 2 qualifying rounds left, so Round 2 is
	// scheduled immediately on settle!
	loss := func(string, int) float64 { return 3.0 }
	w.play(anchor, 1, loss)
	if at2 := w.scheduledAt(); at2 == 0 {
		t.Fatal("Round 2 was not scheduled after Round 1 settled while Alice still qualifies")
	}

	// Round 2 plays and settles: Alice has completed QualifyRounds, so no Round 3 is scheduled!
	w.play(anchor, 1, loss)
	w.app.tick(ctx)
	if at3 := w.scheduledAt(); at3 != 0 {
		t.Fatalf("Round 3 was scheduled at %d after all qualifying rounds finished", at3)
	}
	if wk := work(); wk.Waiting || wk.NextDrawAt != 0 {
		t.Fatalf("after qualifying finished: waiting=%v next_draw_at=%d", wk.Waiting, wk.NextDrawAt)
	}

	// Manual admin draw still works even when no round is scheduled yet (e.g., an entry sits
	// queued while no runner is around): advance past ActiveWindow so submit() does not
	// auto-schedule, verifying we actually hit bringForward's unscheduled branch.
	w.pass(2 * w.cfg.ActiveWindow)
	w.submit(alice, "second", "print(2)")
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("expected no scheduled round without a runner, got %d", at)
	}
	w.app.st.update(ctx, func(tx *Tx) error {
		for _, e := range tx.s.Editors {
			if e.Name == "second" {
				e.CreatedAt -= 60
				tx.saveEditor(e)
			}
		}
		return nil
	})
	if code := anchor.do("POST", "/api/v1/admin/draw", map[string]any{}, nil); code != 200 {
		t.Fatalf("manual draw in on-demand-only mode: HTTP %d", code)
	}
	w.app.st.view(func(s *State) {
		if s.roundWithStatus("open") == nil {
			t.Fatal("manual draw did not open a round in dev mode")
		}
	})
	w.check()
}

// After two consecutive rounds settle with no baseline (even preceded by an earlier good
// round), on-demand-only mode holds off for emptyBackoff so a transient outage does not spin
// GPUs, then recovers automatically once the backoff expires rather than deadlocking.
func TestOnDemandOnlyRecoversAfterTwoEmptyRoundsBackoff(t *testing.T) {
	w, anchor := demandWorld(t, func(c *Config) {
		c.RoundInterval = 0
		c.RoundMinGap = 0
	})
	alice := w.join("alice", nil)
	ctx := context.Background()
	work := func() Work {
		t.Helper()
		var out Work
		if code := anchor.do("GET", "/api/v1/admin/work", nil, &out); code != 200 {
			t.Fatalf("HTTP %d", code)
		}
		return out
	}

	// Seed [good, empty, empty] (three rounds: the good round 1 MUST NOT reset the streak of
	// two consecutive trailing empty rounds 2 and 3!).
	t0 := now()
	goodLoss := 2.5
	w.app.st.update(ctx, func(tx *Tx) error {
		tx.saveRound(&Round{
			Idx: 1, Status: "settled", Scale: w.cfg.Scale,
			DrawAt: t0 - 7200, DrawnAt: t0 - 7200, SettledAt: t0 - 5400,
			BaselineLoss: &goodLoss, BaselineN: 1, Crawl: w.cfg.FixedCrawl,
		})
		for i := 2; i <= 3; i++ {
			rd := &Round{
				Idx: i, Status: "settled", Scale: w.cfg.Scale,
				DrawAt: t0 - 3600 + int64((i-1)*600), DrawnAt: t0 - 3600 + int64((i-1)*600),
				SettledAt: t0 - 600 + int64((i-3)*600),
				Crawl:     w.cfg.FixedCrawl,
			}
			tx.saveRound(rd)
		}
		return nil
	})
	w.submit(alice, "retry-me", "print(1)")

	// During the backoff window: neither fleet demand nor scheduling fires even with a runner.
	w.claim(anchor, true)
	w.app.tick(ctx)
	if wk := work(); wk.Waiting {
		t.Fatal("work.Waiting is true during empty-round backoff after [good, empty, empty]")
	}
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("round scheduled at %d during empty-round backoff after [good, empty, empty]", at)
	}

	// Once emptyBackoff passes: fleet demand flips true (before runner asks again), and when
	// a runner arrives, the recovery round is scheduled cleanly on the grid.
	shift := int64((emptyBackoff + time.Minute).Seconds())
	w.app.st.update(ctx, func(tx *Tx) error {
		for _, r := range tx.s.Rounds {
			r.DrawAt -= shift
			r.DrawnAt -= shift
			r.SettledAt -= shift
			tx.saveRound(r)
		}
		return nil
	})
	w.pass(emptyBackoff + time.Minute)
	if wk := work(); !wk.Waiting {
		t.Fatal("work.Waiting stayed false after empty-round backoff expired")
	}
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("scheduled at %d before a runner came back after backoff", at)
	}
	w.claim(anchor, true)
	if at := w.scheduledAt(); at == 0 {
		t.Fatal("recovery round was not scheduled atomically when runner arrived after backoff")
	}
	w.check()
}

// Regression tests for Season 3 on-demand-only edge cases:
//  1. Sole waiting entrant leaves (withdraws or resubmits inside commitMargin) before draw:
//     no ladder-only round is drawn.
//  2. Pause spanning a scheduled draw: resuming immediately recovers on the next grid slot
//     (not an hour later).
//  3. Submitting while the fleet is at zero returns a clear on-demand message.
func TestOnDemandOnlyEdgeCasesWithdrawPauseAndSubmitMessage(t *testing.T) {
	w, anchor := demandWorld(t, func(c *Config) {
		c.RoundInterval = 0
		c.RoundMinGap = 0
	})
	alice := w.join("alice", nil)
	ctx := context.Background()

	// 1. Submit while fleet is at zero: response carries an on-demand message.
	var subOut struct {
		Message string `json:"message"`
	}
	if code := alice.do("POST", "/api/v1/editors", bundle(t, "solo", "print(1)"), &subOut); code != 201 {
		t.Fatalf("HTTP %d", code)
	}
	if !strings.Contains(subOut.Message, "on demand") {
		t.Fatalf("expected on-demand submit message with zero fleet, got %q", subOut.Message)
	}

	// Seed a ladder entry (reference) so selectEntrants is non-empty even without Alice.
	w.submit(anchor, "ref", "print('ref')")
	w.app.st.update(ctx, func(tx *Tx) error {
		for _, e := range tx.s.Editors {
			if e.Name == "ref" {
				e.Status = "retired"
				tx.saveEditor(e)
			}
		}
		return nil
	})

	// Runner arrives: Round 1 schedules atomically on claim.
	w.claim(anchor, true)
	draw1 := w.scheduledAt()
	if draw1 == 0 {
		t.Fatal("round did not schedule when runner checked in")
	}

	// 2. Alice resubmits inside the last commitMargin seconds before draw1: the old version is
	// withdrawn, the new version misses draw1's commit cutoff, so maybeDraw must NOT draw a
	// ladder-only round and instead reschedules for Alice's new version.
	w.submit(alice, "solo", "print(2)")
	w.app.st.update(ctx, func(tx *Tx) error {
		r := tx.s.roundWithStatus("scheduled")
		r.DrawAt = now() - 5
		r.DrandRound = w.app.season.Beacon.drandRoundAt(r.DrawAt)
		tx.saveRound(r)
		for _, e := range tx.s.Editors {
			if e.Name == "solo" && e.Status == "queued" {
				e.CreatedAt = r.DrawAt - 5 // inside commitMargin
				tx.saveEditor(e)
			}
		}
		return nil
	})
	if err := w.app.maybeDraw(ctx, false); err == nil {
		t.Fatal("maybeDraw drew a round even though sole waiting entrant missed commitMargin")
	}
	if at := w.scheduledAt(); at <= now() {
		t.Fatalf("expected reschedule to future grid slot for resubmitted entry, got %d", at)
	}

	// 3. Sole waiting entrant withdraws completely before draw: maybeDraw unschedules cleanly.
	w.app.st.update(ctx, func(tx *Tx) error {
		for _, e := range tx.s.Editors {
			if e.Name == "solo" {
				e.Status = "withdrawn"
				tx.saveEditor(e)
			}
		}
		r := tx.s.roundWithStatus("scheduled")
		r.DrawAt = now() - 5
		r.DrandRound = w.app.season.Beacon.drandRoundAt(r.DrawAt)
		tx.saveRound(r)
		return nil
	})
	if err := w.app.maybeDraw(ctx, false); err == nil {
		t.Fatal("maybeDraw drew a ladder-only round after sole waiting entrant withdrew")
	}
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("expected scheduled round to be unscheduled when nobody waits, got %d", at)
	}

	// 4. Pause spanning a scheduled draw: unschedules while paused; resuming with a waiting
	// entry and no runner immediately reports work.Waiting = true (not pushed 1 hour out).
	w.submit(alice, "after-pause", "print(3)")
	w.claim(anchor, true)
	if w.scheduledAt() == 0 {
		t.Fatal("expected round scheduled before pause")
	}
	if code := anchor.do("POST", "/api/v1/admin/pause", map[string]bool{"paused": true}, nil); code != 200 {
		t.Fatalf("pause HTTP %d", code)
	}
	w.app.st.update(ctx, func(tx *Tx) error {
		r := tx.s.roundWithStatus("scheduled")
		r.DrawAt = now() - 5
		r.DrandRound = w.app.season.Beacon.drandRoundAt(r.DrawAt)
		tx.saveRound(r)
		return nil
	})
	w.app.maybeDraw(ctx, false)
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("paused draw in on-demand-only mode should unschedule instead of moving +1h, got %d", at)
	}
	w.pass(2 * w.cfg.ActiveWindow) // fleet went to zero while paused
	if code := anchor.do("POST", "/api/v1/admin/pause", map[string]bool{"paused": false}, nil); code != 200 {
		t.Fatalf("resume HTTP %d", code)
	}
	var wk Work
	if code := anchor.do("GET", "/api/v1/admin/work", nil, &wk); code != 200 {
		t.Fatalf("work HTTP %d", code)
	}
	if !wk.Waiting {
		t.Fatal("after resuming from a pause spanning a draw, work.Waiting must be true")
	}
	w.check()
}

// Positive subsecond round intervals must be rejected rather than truncating to 0s and
// causing integer division by zero in nextSlot.
func TestConfigRejectsSubsecondAndNonGridRoundIntervals(t *testing.T) {
	season := loadSeason()
	base := Config{
		Scale:         season.OfficialScale,
		DBURL:         "https://db.test",
		S3:            S3Config{Bucket: "b", Endpoint: "https://s3.test", KeyID: "k", Secret: "s"},
		RoundInterval: 0,
	}
	for _, ok := range []time.Duration{0, time.Duration(season.DrawGrid) * time.Second, 3 * time.Hour} {
		c := base
		c.RoundInterval = ok
		if err := c.check(season); err != nil {
			t.Errorf("RoundInterval %v unexpectedly rejected: %v", ok, err)
		}
	}
	for _, bad := range []time.Duration{500 * time.Millisecond, 300 * time.Second, time.Duration(season.DrawGrid)*time.Second + 500*time.Millisecond, -10 * time.Minute} {
		c := base
		c.RoundInterval = bad
		if err := c.check(season); err == nil {
			t.Errorf("RoundInterval %v unexpectedly accepted", bad)
		}
	}
}

func TestInstallerFallbacksUsePinnedTrainExtra(t *testing.T) {
	w, _ := demandWorld(t, nil)
	w.app.cfg.FilesDir = t.TempDir()
	if err := os.WriteFile(filepath.Join(w.app.cfg.FilesDir, "stet_cli-9.9.9-py3-none-any.whl"), []byte("a wheel"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"/install.sh", "/install.ps1"} {
		code, body := w.page(path)
		if code != 200 {
			t.Fatalf("%s: HTTP %d", path, code)
		}
		if !strings.Contains(body, "stet-cli[train]") {
			t.Errorf("%s does not install stet-cli[train] in its grading-only fallback", path)
		}
		if strings.Contains(body, `--with "torch==`) {
			t.Errorf("%s still falls back to PyTorch alone without Transformers", path)
		}
	}
}

// A curator that reaches the ladder before finishing its qualifying rounds (RatedRounds <
// QualifyRounds) is deduplicated under the "ladder" label by selectEntrants. On the ordinary
// due-draw path in on-demand-only mode, maybeDraw must check eligibility from editor state
// rather than the display label, so the curator still gets its remaining qualifying rounds.
func TestOnDemandDrawsQualifyingCuratorAlreadyOnLadder(t *testing.T) {
	w, anchor := demandWorld(t, func(c *Config) {
		c.RoundInterval = 0
		c.RoundMinGap = 0
		c.RatedRounds = 1
		c.QualifyRounds = 3
	})
	alice := w.join("alice", nil)
	edID := w.submit(alice, "fast-ladder", "print(1)")
	w.claim(anchor, true)
	makeDue := func() {
		t.Helper()
		w.app.st.update(context.Background(), func(tx *Tx) error {
			r := tx.s.roundWithStatus("scheduled")
			if r == nil {
				t.Fatal("expected a scheduled round")
			}
			r.DrawAt = now() - 5
			r.DrandRound = w.app.season.Beacon.drandRoundAt(r.DrawAt)
			tx.saveRound(r)
			for _, e := range tx.s.Editors {
				if e.Status == "queued" && e.CreatedAt > r.DrawAt-commitMargin {
					e.CreatedAt = r.DrawAt - commitMargin - 10
					tx.saveEditor(e)
				}
			}
			return nil
		})
	}

	makeDue()
	// Draw and settle round 1 via the ordinary due-draw path (force=false).
	ctx := context.Background()
	if err := w.app.maybeDraw(ctx, false); err != nil {
		t.Fatalf("round 1 ordinary draw: %v", err)
	}
	openIdx := func() (idx int) {
		w.app.st.view(func(s *State) {
			if r := s.roundWithStatus("open"); r != nil {
				idx = r.Idx
			}
		})
		return idx
	}
	r1 := openIdx()
	if r1 == 0 {
		t.Fatal("round 1 did not open")
	}
	w.exam(r1)
	for step := 0; step < 10; step++ {
		c := w.claim(anchor, true)
		if c.Job == nil {
			break
		}
		if c.Job.Kind == "edit" {
			if code, status := w.edit(anchor, c, "{\"d\": 0}\n"); code != 200 {
				t.Fatalf("edit HTTP %d %s", code, status)
			}
		} else if code, status := w.report(anchor, c, 3.0); code != 200 {
			t.Fatalf("report HTTP %d %s", code, status)
		}
	}
	if w.settled(r1) != 1 {
		t.Fatalf("round 1 did not settle (settled=%d)", w.settled(r1))
	}

	// Verify the curator is already on the ladder after 1 round AND still waiting for rounds 2..3.
	var onLadder, hasWaiting bool
	w.app.st.view(func(s *State) {
		b := w.app.computeBoard(s)
		for _, row := range b.Ladder {
			if row.ID == edID {
				onLadder = true
			}
		}
		hasWaiting = w.app.waiting(s)
	})
	if !onLadder || !hasWaiting {
		t.Fatalf("expected curator on ladder and still qualifying: onLadder=%v waiting=%v", onLadder, hasWaiting)
	}

	// Advance past round 2's scheduled draw and invoke the ordinary due-draw path (force=false).
	w.claim(anchor, true)
	makeDue()
	if err := w.app.maybeDraw(ctx, false); err != nil {
		t.Fatalf("round 2 ordinary due draw must not stall for a qualifying curator already on the ladder: %v", err)
	}
	r2 := openIdx()
	if r2 <= r1 {
		t.Fatalf("round 2 did not open (got %d, r1=%d)", r2, r1)
	}
	w.check()
}

// In production (Dev=false) with on-demand-only mode, an organiser's `stet draw` (Manual=true)
// must actually open the scheduled round when due, even if only the ladder is present and no
// qualifying/queued entry is waiting.
func TestOrganiserDrawOverridesLadderAloneInProduction(t *testing.T) {
	w, anchor := demandWorld(t, func(c *Config) {
		c.RoundInterval = 0
		c.RoundMinGap = 0
		c.QualifyRounds = 1
		c.RatedRounds = 1
	})
	alice := w.join("alice", nil)
	ctx := context.Background()
	// Play 1 round so alice's entry graduates onto the ladder and nobody is waiting anymore.
	w.submit(alice, "ladder-grad", "print(1)")
	w.claim(anchor, true)
	w.play(anchor, 1, func(string, int) float64 { return 3.0 })
	w.app.cfg.Dev = false // switch to production mode before calling POST /api/v1/admin/draw
	w.app.st.view(func(s *State) {
		if w.app.waiting(s) {
			t.Fatal("expected nobody waiting after QualifyRounds=1 finished")
		}
	})
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("expected no scheduled round when nobody waits, got %d", at)
	}
	if code := anchor.do("POST", "/api/v1/admin/draw", map[string]any{}, nil); code != 200 {
		t.Fatalf("organiser POST /api/v1/admin/draw in production: HTTP %d", code)
	}
	var manual bool
	w.app.st.update(ctx, func(tx *Tx) error {
		r := tx.s.roundWithStatus("scheduled")
		if r == nil {
			t.Fatal("manual draw did not schedule a round in production")
		}
		manual = r.Manual
		r.DrawAt = now() - 5
		r.DrandRound = w.app.season.Beacon.drandRoundAt(r.DrawAt)
		tx.saveRound(r)
		return nil
	})
	if !manual {
		t.Fatal("manual draw did not set Round.Manual = true")
	}
	if err := w.app.maybeDraw(ctx, false); err != nil {
		t.Fatalf("production due draw of Manual=true round failed: %v", err)
	}
	w.app.st.view(func(s *State) {
		if s.roundWithStatus("open") == nil {
			t.Fatal("Manual=true round did not open on ordinary due draw in production")
		}
	})
	w.check()
}

// Empty-round backoff triggers at exactly two trailing empty rounds (not one), lasts emptyBackoff
// (3h), is exposed on /api/v1/season, /api/v1/admin/work, submit replies, and the home page; and
// dropping a scheduled round persists both Meta.UsedSlots (surviving KV reload) and Meta.PendingWas
// (so moved_from carries onto the next scheduled round).
func TestEmptyBackoffStreakSurfacesAndDropPreservesUsedSlotsAndPendingWas(t *testing.T) {
	pub, priv := newKey()
	cfg := testConfig(t, pub)
	cfg.RoundInterval = 0
	cfg.RoundMinGap = 0
	kv := newMemKV()
	w := startWorld(t, cfg, kv, dirBlobs{filepath.Join(cfg.DataDir, "blobs")})
	anchor := w.join("anchor-one", priv)
	alice := w.join("alice", nil)
	ctx := context.Background()

	// 1. Streak off-by-one: a single empty round must NOT trigger backoff.
	t0 := now()
	w.app.st.update(ctx, func(tx *Tx) error {
		tx.saveRound(&Round{
			Idx: 1, Status: "settled", Scale: w.cfg.Scale,
			DrawAt: t0 - 1200, DrawnAt: t0 - 1200, SettledAt: t0 - 600,
			Crawl: w.cfg.FixedCrawl,
		})
		return nil
	})
	w.app.st.view(func(s *State) {
		if until := w.app.backoffUntil(s); until != 0 {
			t.Fatalf("single empty round triggered backoffUntil=%d", until)
		}
	})

	// 2. Two trailing empty rounds trigger an exact emptyBackoff (3h) window surfaced everywhere.
	w.app.st.update(ctx, func(tx *Tx) error {
		tx.saveRound(&Round{
			Idx: 2, Status: "settled", Scale: w.cfg.Scale,
			DrawAt: t0 - 500, DrawnAt: t0 - 500, SettledAt: t0 - 300,
			Crawl: w.cfg.FixedCrawl,
		})
		return nil
	})
	wantRetry := (t0 - 300) + int64(emptyBackoff.Seconds())
	var season map[string]any
	if code := alice.do("GET", "/api/v1/season", nil, &season); code != 200 {
		t.Fatalf("/api/v1/season HTTP %d", code)
	}
	if got, _ := season["backoff_until"].(float64); int64(got) != wantRetry {
		t.Fatalf("/api/v1/season backoff_until=%v, want %d", season["backoff_until"], wantRetry)
	}
	var wk Work
	if code := anchor.do("GET", "/api/v1/admin/work", nil, &wk); code != 200 {
		t.Fatalf("/api/v1/admin/work HTTP %d", code)
	}
	if wk.BackoffUntil != wantRetry || wk.LeaseSeconds != int(w.cfg.Lease.Seconds()) {
		t.Fatalf("/api/v1/admin/work backoff_until=%d lease_seconds=%d, want %d and %d",
			wk.BackoffUntil, wk.LeaseSeconds, wantRetry, int(w.cfg.Lease.Seconds()))
	}
	var subOut struct {
		Message string `json:"message"`
	}
	if code := alice.do("POST", "/api/v1/editors", bundle(t, "queued-during-backoff", "print(1)"), &subOut); code != 201 {
		t.Fatalf("submit HTTP %d", code)
	}
	if !strings.Contains(subOut.Message, "Automatic draws are backed off until") || !strings.Contains(subOut.Message, "stet draw") {
		t.Fatalf("submit message during backoff did not explain backoff: %q", subOut.Message)
	}
	if code, home := w.page("/"); code != 200 || !strings.Contains(home, "Draws backed off") || !strings.Contains(home, "Automatic draws are held back until") {
		t.Fatalf("home page during backoff (HTTP %d) did not show backoff notice", code)
	}

	// 3. Drop a scheduled round, reload Store from KV, and verify UsedSlots & PendingWas survived.
	shift := int64((emptyBackoff + time.Minute).Seconds())
	w.app.st.update(ctx, func(tx *Tx) error {
		for _, r := range tx.s.Rounds {
			r.DrawAt -= shift
			r.DrawnAt -= shift
			r.SettledAt -= shift
			tx.saveRound(r)
		}
		return nil
	})
	w.claim(anchor, true)
	var droppedSlot int64
	w.app.st.update(ctx, func(tx *Tx) error {
		r := tx.s.roundWithStatus("scheduled")
		if r == nil {
			t.Fatal("expected scheduled round before drop")
		}
		droppedSlot = r.DrandRound
		tx.dropRound(r)
		return nil
	})
	reloaded, err := openStore(ctx, kv, dirBlobs{filepath.Join(cfg.DataDir, "blobs")}, map[string]bool{hexOf(pub): true})
	if err != nil {
		t.Fatalf("reopen store from KV: %v", err)
	}
	var hasUsed, hasPending bool
	reloaded.view(func(s *State) {
		for _, sl := range s.Meta.UsedSlots {
			if sl == droppedSlot {
				hasUsed = true
			}
		}
		for _, sl := range s.Meta.PendingWas {
			if sl == droppedSlot {
				hasPending = true
			}
		}
	})
	if !hasUsed || !hasPending {
		t.Fatalf("after KV reload: UsedSlots has %d=%v, PendingWas has %d=%v", droppedSlot, hasUsed, droppedSlot, hasPending)
	}
	// Scheduling the next round must skip droppedSlot and inherit droppedSlot into Round.Was (moved_from).
	w.app.st.update(ctx, func(tx *Tx) error {
		w.app.schedule(tx)
		return nil
	})
	w.app.st.view(func(s *State) {
		r := s.roundWithStatus("scheduled")
		if r == nil {
			t.Fatal("expected rescheduled round after drop")
		}
		if r.DrandRound == droppedSlot {
			t.Fatalf("rescheduled round reused dropped drand slot %d", droppedSlot)
		}
		foundWas := false
		for _, sl := range r.Was {
			if sl == droppedSlot {
				foundWas = true
			}
		}
		if !foundWas {
			t.Fatalf("rescheduled round lost dropped slot %d in Was=%v", droppedSlot, r.Was)
		}
		if len(s.Meta.PendingWas) != 0 {
			t.Fatalf("PendingWas not cleared after consumption: %v", s.Meta.PendingWas)
		}
	})
	w.check()
}

// In on-demand-only mode: /admin/work Waiting is false while paused or while a round is open;
// resuming with a runner around schedules immediately; and the second ladder-alone guard inside
// maybeDraw's post-beacon transaction blocks a draw if the sole waiting entrant leaves mid-beacon.
func TestOnDemandWaitingGuardsResumeAndMidBeaconWithdraw(t *testing.T) {
	w, anchor := demandWorld(t, func(c *Config) {
		c.RoundInterval = 0
		c.RoundMinGap = 0
	})
	alice := w.join("alice", nil)
	ctx := context.Background()
	w.submit(alice, "only-entrant", "print(1)")
	// Seed a retired ladder reference so selectEntrants stays non-empty if Alice withdraws.
	w.submit(anchor, "ref-only", "print('ref')")
	w.app.st.update(ctx, func(tx *Tx) error {
		for _, e := range tx.s.Editors {
			if e.Name == "ref-only" {
				e.Status = "retired"
				tx.saveEditor(e)
			}
		}
		return nil
	})

	// 1. Waiting must be false while paused.
	if code := anchor.do("POST", "/api/v1/admin/pause", map[string]bool{"paused": true}, nil); code != 200 {
		t.Fatalf("pause HTTP %d", code)
	}
	var wk Work
	if code := anchor.do("GET", "/api/v1/admin/work", nil, &wk); code != 200 || wk.Waiting {
		t.Fatalf("while paused: HTTP %d waiting=%v (want false)", code, wk.Waiting)
	}

	// 2. Resuming with an active runner schedules immediately without needing tick().
	w.claim(anchor, true)
	if code := anchor.do("POST", "/api/v1/admin/pause", map[string]bool{"paused": false}, nil); code != 200 {
		t.Fatalf("resume HTTP %d", code)
	}
	if at := w.scheduledAt(); at == 0 {
		t.Fatal("resuming with an active runner did not schedule immediately")
	}

	// 3. Second ladder-alone guard: withdraw Alice during the beacon fetch between tx1 and tx2.
	w.app.st.update(ctx, func(tx *Tx) error {
		r := tx.s.roundWithStatus("scheduled")
		r.DrawAt = now() - 5
		r.DrandRound = w.app.season.Beacon.drandRoundAt(r.DrawAt)
		tx.saveRound(r)
		for _, e := range tx.s.Editors {
			if e.Name == "only-entrant" {
				e.CreatedAt = r.DrawAt - commitMargin - 10
				tx.saveEditor(e)
			}
		}
		return nil
	})
	origBeacon := beaconSource
	t.Cleanup(func() { beaconSource = origBeacon })
	beaconSource = func(c context.Context, b Beacon, round int64) (string, error) {
		_ = w.app.st.update(c, func(tx *Tx) error {
			for _, e := range tx.s.Editors {
				if e.Name == "only-entrant" {
					e.Status = "withdrawn"
					tx.saveEditor(e)
				}
			}
			return nil
		})
		return origBeacon(c, b, round)
	}
	if err := w.app.maybeDraw(ctx, false); err == nil {
		t.Fatal("maybeDraw opened a ladder-only round even though sole waiting entrant withdrew mid-beacon")
	}
	if at := w.scheduledAt(); at != 0 {
		t.Fatalf("post-beacon guard did not drop scheduled round, still at %d", at)
	}
	beaconSource = origBeacon

	// 4. Waiting must also be false while a round is open.
	w.submit(alice, "fresh-one", "print(2)")
	w.draw()
	w.submit(alice, "second-while-open", "print(3)")
	if code := anchor.do("GET", "/api/v1/admin/work", nil, &wk); code != 200 || wk.Waiting {
		t.Fatalf("while a round is open: HTTP %d waiting=%v (want false)", code, wk.Waiting)
	}
	w.check()
}
