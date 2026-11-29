package main

import (
	"encoding/base64"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

// worker runs the pod's script as RunPod would, with curl, stet and sleep replaced by
// stand-ins that write down what they were asked. Nothing reaches the network.
type workerRun struct {
	dir, home, bin string
	env            []string
}

func newWorkerRun(t *testing.T, stet string) *workerRun {
	t.Helper()
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("no bash")
	}
	dir := t.TempDir()
	w := &workerRun{dir: dir, home: filepath.Join(dir, "root"), bin: filepath.Join(dir, "bin")}
	os.MkdirAll(w.home, 0o755)
	os.MkdirAll(w.bin, 0o755)
	write := func(name, body string) {
		if err := os.WriteFile(filepath.Join(w.bin, name), []byte("#!/bin/bash\n"+body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	// RunPod: a DELETE of this pod with this pod's key is taken.
	write("curl", `echo "$*" >> "$LOG/curl"
case "$*" in
  *"-X DELETE"*"Bearer pod-key"*"/v2/pods/pod-123"*) printf 204 ;;
  *"-X DELETE"*"Bearer container-key"*"console.vast.ai/api/v0/instances/77/"*) printf 200 ;;
  *"169.254.169.254/v1/reallocate"*) echo reallocated ;;
  *install.sh*) echo 'mkdir -p "$UV_TOOL_BIN_DIR" && cp "$STAND_IN" "$UV_TOOL_BIN_DIR/stet"' ;;
  *) printf 401 ;;
esac
`)
	write("sleep", `echo "$*" >> "$LOG/sleep"`)
	write("stet-stand-in", stet)
	k, _ := newKey("stet-rp-01")
	w.env = []string{
		"PATH=" + w.bin + ":/usr/bin:/bin", "LOG=" + dir, "STAND_IN=" + filepath.Join(w.bin, "stet-stand-in"),
		"STET_WORKER_HOME=" + w.home, "STET_WORKER_KEY=" + base64.StdEncoding.EncodeToString(k.file()),
		"STET_API=https://api.stet.test", "STET_INSTALL=https://www.stet.test/install.sh", "STET_IDLE_MINUTES=7",
		"RUNPOD_POD_ID=pod-123", "RUNPOD_API_KEY=pod-key", "STET_WORKER_OPT=" + filepath.Join(dir, "opt"),
	}
	return w
}

func (w *workerRun) cmd() *exec.Cmd {
	c := exec.Command("bash", "-c", workerScript)
	c.Env, c.Dir = w.env, w.dir
	return c
}

func (w *workerRun) log(name string) string {
	raw, _ := os.ReadFile(filepath.Join(w.dir, name))
	return string(raw)
}

func TestTheWorkerGradesUntilIdleAndEndsItsOwnPod(t *testing.T) {
	// The stand-in for stet: what it was run with, whether it can read its key, and
	// whether the key was left in its environment.
	w := newWorkerRun(t, `case "$1" in
  --version) echo "stet 0.0.0" ;;
  verify) echo "$* key=$(stat -c %a "$HOME/.config/stet/key.json") env=${STET_WORKER_KEY:-none}" >> "$LOG/stet" ;;
esac
`)
	out, err := w.cmd().CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	// It installed stet (it had none), ran it to stop when idle, and ended its own pod.
	if !strings.Contains(w.log("curl"), "https://www.stet.test/install.sh") {
		t.Fatalf("stet was not installed from the site:\n%s\n%s", w.log("curl"), out)
	}
	if got := strings.TrimSpace(w.log("stet")); got != "verify --exit-when-idle 7 key=600 env=none" {
		t.Fatalf("stet was run as %q\n%s", got, out)
	}
	if !strings.Contains(w.log("curl"), "-X DELETE -H Authorization: Bearer pod-key https://api.runpod.io/v2/pods/pod-123") {
		t.Fatalf("the pod did not end itself:\n%s", w.log("curl"))
	}
	if !strings.Contains(w.log("sleep"), "infinity") || !strings.Contains(string(out), "this pod is ending") {
		t.Fatalf("it should wait for the end it asked for:\n%s", out)
	}
	key, _ := os.ReadFile(filepath.Join(w.home, ".config", "stet", "key.json"))
	if !strings.Contains(string(key), `"handle":"stet-rp-01"`) {
		t.Fatalf("the key file: %s", key)
	}

	// RunPod starts the container again: it ends the pod again, and grades nothing.
	os.Remove(filepath.Join(w.dir, "stet"))
	if out, err := w.cmd().CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if w.log("stet") != "" || strings.Count(w.log("curl"), "-X DELETE") != 2 {
		t.Fatalf("started again, it ran stet (%q) or did not end the pod:\n%s", w.log("stet"), w.log("curl"))
	}
}

func TestAWorkerWithNoKeyGradesNothing(t *testing.T) {
	w := newWorkerRun(t, `echo "$*" >> "$LOG/stet"`)
	for i, e := range w.env {
		if strings.HasPrefix(e, "STET_WORKER_KEY=") {
			w.env[i] = "STET_WORKER_KEY="
		}
	}
	out, err := w.cmd().CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if w.log("stet") != "" || !strings.Contains(string(out), "not given a key") || !strings.Contains(w.log("curl"), "-X DELETE") {
		t.Fatalf("with no key:\n%s", out)
	}
}

// Ended from outside, the pod's process is told to stop, and passes that on to stet, which
// hands back the job it holds.
func TestAWorkerToldToStopTellsStet(t *testing.T) {
	w := newWorkerRun(t, `case "$1" in
  --version) echo "stet 0.0.0" ;;
  verify) trap 'echo "handed the job back" >> "$LOG/stet"; exit 0' TERM; echo started >> "$LOG/stet"; while :; do /bin/sleep 0.05; done ;;
esac
`)
	c := w.cmd()
	if err := c.Start(); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(10 * time.Second)
	for !strings.Contains(w.log("stet"), "started") {
		if time.Now().After(deadline) {
			c.Process.Kill()
			t.Fatal("stet never started")
		}
		time.Sleep(20 * time.Millisecond)
	}
	c.Process.Signal(syscall.SIGTERM)
	done := make(chan error, 1)
	go func() { done <- c.Wait() }()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		c.Process.Kill()
		t.Fatal("the worker did not stop when told to")
	}
	if !strings.Contains(w.log("stet"), "handed the job back") {
		t.Fatalf("stet was not told to stop: %q", w.log("stet"))
	}
	if _, err := os.Stat(filepath.Join(w.home, ".stet-worker-done")); err != nil {
		t.Fatal("a worker that was stopped would grade again if its container were started again")
	}
}

// A machine that runs curators runs them in the container sandbox, with stet installed
// where the curator's user can read it; where it cannot run them, it grades.
func TestAWorkerRunsCuratorsAndFallsBackToGrading(t *testing.T) {
	w := newWorkerRun(t, `case "$1" in
  --version) echo "stet 0.0.0" ;;
  verify) echo "$* tools=$UV_TOOL_DIR python=$UV_PYTHON_INSTALL_DIR tmp=$TMPDIR" >> "$LOG/stet"; case "$*" in *--edits*) exit 3 ;; esac ;;
esac
`)
	// Keep this test hermetic on Go-only CI hosts that lack a system C/C++ compiler toolchain.
	for _, cc := range []string{"gcc", "g++"} {
		if err := os.WriteFile(filepath.Join(w.bin, cc), []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	opt := filepath.Join(w.dir, "opt")
	w.env = append(w.env, "STET_WORKER_EDITS=1")
	out, err := w.cmd().CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	runs := strings.Split(strings.TrimSpace(w.log("stet")), "\n")
	want := []string{
		"verify --edits --sandbox container --exit-when-idle 7 tools=" + opt + "/tools python=" + opt + "/python tmp=" + w.home + "/.cache/stet-tmp",
		"verify --exit-when-idle 7 tools=" + opt + "/tools python=" + opt + "/python tmp=" + w.home + "/.cache/stet-tmp",
	}
	if len(runs) != 2 || runs[0] != want[0] || runs[1] != want[1] {
		t.Fatalf("stet was run as\n%s\nwant\n%s\n%s", strings.Join(runs, "\n"), strings.Join(want, "\n"), out)
	}
	if !strings.Contains(string(out), "grading only") || !strings.Contains(w.log("curl"), "-X DELETE") {
		t.Fatalf("%s", out)
	}
}

// On Vast it ends itself with the key Vast gives the instance; on a market that gives none, it
// waits for stet-cloud to end it, and asks nothing of any market.
func TestTheWorkerEndsItselfWhereItsMarketLetsIt(t *testing.T) {
	stand := `case "$1" in --version) echo "stet 0.0.0" ;; verify) echo "$*" >> "$LOG/stet" ;; esac
`
	w := newWorkerRun(t, stand)
	w.env = append(w.env, "STET_MARKET=vast", "CONTAINER_ID=77", "CONTAINER_API_KEY=container-key")
	out, err := w.cmd().CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(w.log("curl"), "-X DELETE -H Authorization: Bearer container-key https://console.vast.ai/api/v0/instances/77/") ||
		!strings.Contains(string(out), "Vast has it; this instance is ending") || strings.Contains(w.log("curl"), "runpod.io") {
		t.Fatalf("on Vast:\n%s\n%s", w.log("curl"), out)
	}
	w = newWorkerRun(t, stand)
	w.env = append(w.env, "STET_MARKET=lium")
	out, err = w.cmd().CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if strings.Contains(w.log("curl"), "DELETE") || !strings.Contains(string(out), "lium gives it no key to end itself with") || !strings.Contains(w.log("sleep"), "infinity") {
		t.Fatalf("on Lium:\n%s\n%s", w.log("curl"), out)
	}
}

// On Salad, a host whose driver is older than 580 is asked to be moved, and grades nothing.
func TestOnSaladAnOldDriverAsksForAnotherMachine(t *testing.T) {
	w := newWorkerRun(t, `case "$1" in --version) echo "stet 0.0.0" ;; verify) echo "$*" >> "$LOG/stet" ;; esac
`)
	if err := os.WriteFile(filepath.Join(w.bin, "nvidia-smi"), []byte("#!/bin/bash\necho 570.86.10\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	w.env = append(w.env, "STET_MARKET=salad")
	out, err := w.cmd().CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(w.log("curl"), "169.254.169.254/v1/reallocate") || w.log("stet") != "" || !strings.Contains(string(out), "driver 570.86.10 is older than 580") {
		t.Fatalf("an old driver on Salad:\n%s\n%s", w.log("curl"), out)
	}
}

// A probe says what the machine is and what stet doctor says, runs the sandbox's check, takes
// no work, and waits to be ended: in pieces in its environment, as Clore has them.
func TestAProbeRunsTheSandboxCheckAndTakesNoWork(t *testing.T) {
	w := newWorkerRun(t, `case "$1" in
  --version) echo "stet 0.4.4" ;;
  doctor) echo "container sandbox: ok" ;;
  verify) echo "verify $*" >> "$LOG/stet" ;;
esac
`)
	// The stand-in's interpreter is bash, so the check here is a bash script.
	check := gzipB64("echo held  memory\necho every case held\nexit 0\n")
	env := map[string]string{}
	splitEnv(env, "STET_PROBE_", check)
	for k, v := range env {
		w.env = append(w.env, k+"="+v)
	}
	out, err := w.cmd().CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	said := string(out)
	for _, want := range []string{"[probe] machine:", "[probe] kernel:", "[probe] doctor: container sandbox: ok", "[probe] cage: every case held", "[probe] done: cage_check exit 0", "probe finished; waiting to be ended"} {
		if !strings.Contains(said, want) {
			t.Fatalf("a probe did not say %q:\n%s", want, said)
		}
	}
	if w.log("stet") != "" || !strings.Contains(w.log("sleep"), "infinity") {
		t.Fatalf("a probe took work (%q), or did not wait", w.log("stet"))
	}
	kept, _ := os.ReadFile(filepath.Join(w.home, "probe.txt"))
	if !strings.Contains(string(kept), "[probe] cage: every case held") {
		t.Fatalf("not kept in probe.txt:\n%s", kept)
	}
}

// On a minimal root apt container without a complete C/C++ toolchain, a curator worker
// (STET_WORKER_EDITS=1) installs gcc, g++ and libc6-dev for Triton/vLLM/FLA JIT kernels and ends
// the pod loudly if any part of the toolchain (gcc, g++, or libc/libstdc++ headers) is still
// missing or broken, whereas a grade-only worker (STET_WORKER_EDITS=0) skips it and sets
// STET_GRADE_ONLY=1.
func TestWorkerInstallsCompilerPackagesAndFailsLoudlyIfMissing(t *testing.T) {
	runWithApt := func(aptBody string, edits string, preBins map[string]string) (string, string, string) {
		w := newWorkerRun(t, `case "$1" in --version) echo "stet 0.0.0" ;; verify) echo "$*" >> "$LOG/stet" ;; esac`)
		w.env = append(w.env, "STET_WORKER_EDITS="+edits)
		// Minimal PATH containing only our fake tools + basic coreutils directory without gcc/g++.
		shim := filepath.Join(w.dir, "shim")
		os.MkdirAll(shim, 0o755)
		for _, tool := range []string{"bash", "sh", "mkdir", "chmod", "touch", "rm", "date", "printf", "grep", "cat", "cp", "base64", "stat", "sed", "head", "awk", "df", "free", "nproc", "uname"} {
			if p, err := exec.LookPath(tool); err == nil {
				os.Symlink(p, filepath.Join(shim, tool))
			}
		}
		writeShim := func(name, body string) {
			if err := os.WriteFile(filepath.Join(w.bin, name), []byte("#!/bin/bash\n"+body), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		writeShim("id", `echo 0`)
		writeShim("apt-get", aptBody)
		for name, body := range preBins {
			writeShim(name, body)
		}
		for i, e := range w.env {
			if strings.HasPrefix(e, "PATH=") {
				w.env[i] = "PATH=" + w.bin + ":" + shim
			}
		}
		out, err := w.cmd().CombinedOutput()
		if err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		return string(out), w.log("apt"), w.log("stet")
	}

	// Curator success case: apt-get installs gcc, g++, libc6-dev and provides working gcc and g++
	// supporting shared-library linking (-shared -fPIC) required by Triton/torch cpp_extension.
	ccProbe := "case \"$*\" in *-shared*-fPIC*|*-fPIC*-shared*) exit 0 ;; *) exit 1 ;; esac\n"
	out, aptLog, stetLog := runWithApt(`echo "$*" >> "$LOG/apt"
if [ "$1" = "install" ]; then
  printf '#!/bin/sh\ncase "$*" in *-shared*-fPIC*|*-fPIC*-shared*) exit 0 ;; *) exit 1 ;; esac\n' > "$LOG/bin/gcc" && chmod +x "$LOG/bin/gcc"
  printf '#!/bin/sh\ncase "$*" in *-shared*-fPIC*|*-fPIC*-shared*) exit 0 ;; *) exit 1 ;; esac\n' > "$LOG/bin/g++" && chmod +x "$LOG/bin/g++"
fi
exit 0`, "1", nil)
	for _, pkg := range []string{"gcc", "g++", "libc6-dev"} {
		if !strings.Contains(aptLog, pkg) {
			t.Fatalf("apt-get install did not request %q:\n%s\n%s", pkg, aptLog, out)
		}
	}
	if !strings.Contains(stetLog, "verify") {
		t.Fatalf("expected stet verify to run once gcc and g++ installed:\n%s", out)
	}

	// Review 29 P2 #4: gcc already on PATH while g++ is absent MUST run apt-get and install g++;
	// if g++ is still absent afterward, worker MUST end_pod loudly and NEVER start stet verify --edits.
	outGpp, aptGpp, stetGpp := runWithApt(`echo "$*" >> "$LOG/apt"
if [ "$1" = "install" ]; then
  printf '#!/bin/sh\ncase "$*" in *-shared*-fPIC*|*-fPIC*-shared*) exit 0 ;; *) exit 1 ;; esac\n' > "$LOG/bin/g++" && chmod +x "$LOG/bin/g++"
fi
exit 0`, "1", map[string]string{"gcc": ccProbe})
	if !strings.Contains(aptGpp, "g++") || !strings.Contains(stetGpp, "verify --edits") {
		t.Fatalf("gcc without g++ must invoke apt-get for g++ and then run verify --edits; apt=%q stet=%q\nout=%s", aptGpp, stetGpp, outGpp)
	}
	outNoGpp, aptNoGpp, stetNoGpp := runWithApt(`echo "$*" >> "$LOG/apt"; exit 0`, "1", map[string]string{"gcc": ccProbe})
	if !strings.Contains(aptNoGpp, "g++") || stetNoGpp != "" || !strings.Contains(outNoGpp, "C/C++ compiler toolchain") {
		t.Fatalf("missing g++ after apt-get must fail loudly without starting verify; apt=%q stet=%q\nout=%s", aptNoGpp, stetNoGpp, outNoGpp)
	}

	// Review 29 P2 #4: gcc and g++ present on PATH but headers/linker missing (shared probe exits 1)
	// MUST invoke apt-get and fail loudly if the shared-library link probe still fails.
	outNoHdr, aptNoHdr, stetNoHdr := runWithApt(`echo "$*" >> "$LOG/apt"; exit 0`, "1", map[string]string{
		"gcc": "exit 1\n",
		"g++": ccProbe,
	})
	if !strings.Contains(aptNoHdr, "libc6-dev") || stetNoHdr != "" || !strings.Contains(outNoHdr, "C/C++ compiler toolchain") {
		t.Fatalf("broken libc headers/linker (failing gcc probe) must run apt-get and fail loudly; apt=%q stet=%q\nout=%s", aptNoHdr, stetNoHdr, outNoHdr)
	}

	// Review 29 Gate 4 P2 #4: non-root curator container (id -u != 0, cannot run apt-get) missing g++
	// MUST STILL fail loudly and NEVER start stet verify --edits!
	outNonRoot, aptNonRoot, stetNonRoot := runWithApt(`echo "$*" >> "$LOG/apt"; exit 0`, "1", map[string]string{
		"id":  "echo 1000\n",
		"gcc": ccProbe,
	})
	if aptNonRoot != "" || stetNonRoot != "" || !strings.Contains(outNonRoot, "C/C++ compiler toolchain") {
		t.Fatalf("non-root curator missing g++ must fail loudly without starting verify; apt=%q stet=%q\nout=%s", aptNonRoot, stetNonRoot, outNonRoot)
	}

	// Curator failure case: apt-get fails (even though curl exists); worker must end_pod loudly
	// instead of continuing without a compiler.
	outFail, _, stetFail := runWithApt(`echo "$*" >> "$LOG/apt"; exit 1`, "1", nil)
	if stetFail != "" || !strings.Contains(outFail, "C/C++ compiler toolchain") {
		t.Fatalf("expected loud failure when compiler toolchain install fails; stet=%q\nout=%s", stetFail, outFail)
	}

	// Grade-only case: skips compiler installation completely and uses the lean grade-only installer.
	outGrade, aptGrade, stetGrade := runWithApt(`echo "$*" >> "$LOG/apt"; exit 1`, "0", nil)
	if aptGrade != "" || !strings.Contains(outGrade, "installing grade-only stet") || !strings.Contains(stetGrade, "verify") {
		t.Fatalf("grade-only worker should skip compiler toolchain and run verify; apt=%q stet=%q\nout=%s", aptGrade, stetGrade, outGrade)
	}
}

// When archive.ubuntu.com / security.ubuntu.com is unreachable, worker.sh runs apt-get with
// TMPDIR=/tmp (readable by _apt) and rewrites Ubuntu apt sources across fallback mirrors until
// update + install succeed.
func TestWorkerAptUsesPublicTmpdirAndFallsBackAcrossUbuntuMirrors(t *testing.T) {
	w := newWorkerRun(t, `case "$1" in --version) echo "stet 0.0.0" ;; verify) echo "$*" >> "$LOG/stet" ;; esac`)
	sources := filepath.Join(w.dir, "ubuntu.sources")
	initial := "Types: deb\nURIs: http://archive.ubuntu.com/ubuntu/\nSuites: noble\n\nTypes: deb\nURIs: http://security.ubuntu.com/ubuntu/\nSuites: noble-security\n"
	if err := os.WriteFile(sources, []byte(initial), 0o644); err != nil {
		t.Fatal(err)
	}
	w.env = append(w.env, "STET_WORKER_EDITS=1", "STET_APT_SOURCES="+sources)

	shim := filepath.Join(w.dir, "shim")
	os.MkdirAll(shim, 0o755)
	for _, tool := range []string{"bash", "sh", "mkdir", "chmod", "touch", "rm", "date", "printf", "grep", "cat", "cp", "base64", "stat", "sed", "head", "awk", "df", "free", "nproc", "uname"} {
		if p, err := exec.LookPath(tool); err == nil {
			os.Symlink(p, filepath.Join(shim, tool))
		}
	}
	writeShim := func(name, body string) {
		if err := os.WriteFile(filepath.Join(w.bin, name), []byte("#!/bin/bash\n"+body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	writeShim("id", `echo 0`)
	// Fail default archive.ubuntu.com AND the first fallback mirror (azure), then succeed on
	// the second fallback mirror (mirrors.ocf.berkeley.edu) while checking TMPDIR=/tmp.
	writeShim("apt-get", `echo "TMPDIR=$TMPDIR $*" >> "$LOG/apt"
if [ "$TMPDIR" != "/tmp" ]; then
  echo "unexpected TMPDIR=$TMPDIR" >&2
  exit 1
fi
if ! grep -q "http://mirrors.ocf.berkeley.edu/ubuntu/" "$STET_APT_SOURCES"; then
  exit 1
fi
if [ "$1" = "install" ]; then
  printf '#!/bin/sh\ncase "$*" in *-shared*-fPIC*|*-fPIC*-shared*) exit 0 ;; *) exit 1 ;; esac\n' > "$LOG/bin/gcc" && chmod +x "$LOG/bin/gcc"
  printf '#!/bin/sh\ncase "$*" in *-shared*-fPIC*|*-fPIC*-shared*) exit 0 ;; *) exit 1 ;; esac\n' > "$LOG/bin/g++" && chmod +x "$LOG/bin/g++"
fi
exit 0`)
	for i, e := range w.env {
		if strings.HasPrefix(e, "PATH=") {
			w.env[i] = "PATH=" + w.bin + ":" + shim
		}
	}

	out, err := w.cmd().CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	rewritten, err := os.ReadFile(sources)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(rewritten), "archive.ubuntu.com") || strings.Contains(string(rewritten), "security.ubuntu.com") {
		t.Fatalf("expected both archive and security URIs to be rewritten:\n%s", rewritten)
	}
	if strings.Count(string(rewritten), "http://mirrors.ocf.berkeley.edu/ubuntu/") != 2 {
		t.Fatalf("expected both stanzas rewritten to second fallback mirror:\n%s", rewritten)
	}
	if !strings.Contains(w.log("apt"), "TMPDIR=/tmp install") {
		t.Fatalf("expected apt-get install to receive TMPDIR=/tmp:\n%s", w.log("apt"))
	}
	if !strings.Contains(w.log("stet"), "verify --edits") {
		t.Fatalf("expected stet verify --edits after mirror fallback:\n%s", out)
	}
}
