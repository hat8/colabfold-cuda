"""The shared-scratch proof (af3/src/common.cuh, SHARED SCRATCH) for AF2, AF3 and ESMFold2 (--port=, default af2): the
port's gate's fold cases through TEST builds of cf-<port> compiled with -DLF_SCRATCH_PROOF (build.sh --define=), cold
and on a resident server, held atom for atom to the unshared control build. Every port that names SHARED_FAMILIES
(af2.cu, af3.cu, ef2.cu) shares by the same rule, and each one's own families are what its folds prove.

  mode 0   the unshared control (no buffer takes a slot)
  mode 1   the scribble: every slot filled at each change of family
  mode 2   the scribble with every family buffer over 64 KB shared (a long fold's sharing on a short one)
  ship     the shipped build (no define): sharing without the scribble

A family's large buffer that outlives its family's turn reads the scribble's bytes, and the fold moves. Served, the
cases run in the gate's order (and its first again) and, for AF2, in the order that exposed 5476ba9 (an 816-residue
job, the deep alignment, the 816-residue job again): a resident server keeps each buffer's slot from whichever job first made
it large. Folds are compared by their ATOM records' bytes - coordinates and pLDDT - so "identical" means bit-identical.
Run where the path under proof runs: the FP8 path only on sm_89 and newer (an L4, an RTX PRO 6000).

    python3 dev/scratch_proof.py                        # build 0, 1, 2 and ship, fold, compare
    python3 dev/scratch_proof.py --port=af3             # AF3's lineage (--port=ef2: ESMFold2)
    python3 dev/scratch_proof.py --modes=0,1 --no-build # binaries already at <tmp>/cf-<port>.<mode>
    python3 dev/scratch_proof.py --only=5caj-msa,6mrr   # some cases (the served orders keep only these)
    python3 dev/scratch_proof.py --port=af3 --skip-models=af3   # without a model's cases (weights not fetched here)
    python3 dev/scratch_proof.py --tmp=<dir>            # default /tmp/<port>-scratch-proof

Leaves cf-<port> as the shipped build when it built one (it builds 'ship' last).
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def arg(name, default):
    got = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith(f"--{name}=")]
    return got[-1] if got else default


PORT = arg("port", "af2")
if PORT not in ("af2", "af3", "ef2"):
    sys.exit(f"--port={PORT}: af2, af3 or ef2")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, PORT))
import gate  # noqa: E402  (the port's gate's fold cases)
from served import split, weights  # noqa: E402

TMP = arg("tmp", f"/tmp/{PORT}-scratch-proof")
if not TMP:
    sys.exit("--tmp= needs a directory")
TMP = os.path.abspath(TMP)
SKIP = set(filter(None, arg("skip-models", "").split(",")))
MODES = arg("modes", "0,1,2,ship").split(",")
ONLY = arg("only", None)
ONLY = set(ONLY.split(",")) if ONLY is not None else None
BUILD = "--no-build" not in sys.argv
REPEAT = "--repeat" in sys.argv     # the control twice: is a fold even deterministic here?


def binary(mode):
    return os.path.join(TMP, f"cf-{PORT}.{mode}")


def build(mode):
    flags = [] if mode == "ship" else [f"--define=LF_SCRATCH_PROOF={mode}"]
    t = time.time()
    p = subprocess.run(["bash", os.path.join(REPO, "build.sh"), PORT, *flags], cwd=REPO, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"build {mode} failed: {(p.stdout + p.stderr)[-2000:]}")
    shutil.copy2(os.path.join(REPO, f"cf-{PORT}"), binary(mode))
    print(f"built mode {mode} in {time.time() - t:.0f} s", flush=True)


def fold_cases():
    """[(name, model, the cold fold's flags after the binary)] - the port's gate's fold cases."""
    if PORT == "af3":
        return [(c[0], c[1], [f"--model={c[1]}", *c[2], *c[3]]) for c in gate.cases()]
    if PORT == "ef2":
        return [(c[0], "ef2-fast-600m", list(c[1])) for c in gate.fold_cases()]
    return [(n, next((f.split("=", 1)[1] for f in i if f.startswith("--model=")), "model_1_ptm"), i)
            for n, i, _ in gate.fold_cases()]


def server_for(model):
    """(the server's flags after its binary, the featuriser's argv before the case's own flags with "{dir}" for its
    input directory, the flags a served job drops) - the gate's served arm's."""
    dirs = weights(model)
    if PORT == "af3":
        return (["-", f"--weights={dirs[0]}", f"--family={model}",
                 *([f"--esm-weights={dirs[1]}"] if len(dirs) > 1 else []), "--fold"],
                [os.path.join(REPO, "cpp", "featurise", "af3-featurise"), "{dir}", "--no-weights", f"--family={model}"],
                ("--model=",))
    if PORT == "ef2":
        return (["-", f"--weights={dirs[0]}", f"--esmc-weights={dirs[1]}", "--warm=96,800"],
                [os.path.join(REPO, "cpp", "featurise", "ef2-featurise"), "{dir}", f"--weights={dirs[0]}"], ())
    return (["-", f"--weights={dirs[0]}", "--warm=64,8,8,0"],
            [os.path.join(REPO, "cpp", "featurise", "af2-featurise"), "{dir}", f"--weights={dirs[0]}"], ("--seed=",))


def atom_lines(pdb):
    with open(pdb, "rb") as f:
        return [line for line in f if line.startswith((b"ATOM", b"HETATM"))]


def cold(mode, run, name, inputs):
    """`run` names the output directory: the mode, or the control's repeat."""
    out = os.path.join(TMP, run, "cold", name + ".pdb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    t = time.time()
    p = subprocess.run([binary(mode), f"--out={out}", *inputs], cwd=REPO, capture_output=True, text=True)
    with open(out[:-4] + ".log", "w") as f:     # (a -DLF_SCRIBBLE_LOG build's slot map is in it)
        f.write(p.stdout + p.stderr)
    if p.returncode or not os.path.exists(out):
        return None, f"exit {p.returncode}: {(p.stdout + p.stderr).strip()[-400:]}"
    return out, f"{time.time() - t:.1f} s"


def _read_text(path):
    if not os.path.exists(path):
        return ""
    with open(path) as f:
        return f.read()


def served_run(mode, run, model, order, tag, startup_timeout=300):
    """One resident server (the gate's served arm's flags) folding `order` [(name, inputs)] back to back: their PDBs."""
    root = os.path.join(TMP, run, f"served-{tag}")
    shutil.rmtree(root, ignore_errors=True)
    jobs = os.path.join(root, "jobs")
    os.makedirs(jobs)
    flags, featuriser, dropped = server_for(model)
    for name, inputs in {n: i for n, i in order}.items():
        featurise, _ = split(inputs)
        p = subprocess.run([a.replace("{dir}", os.path.join(root, name)) for a in featuriser] + featurise, cwd=REPO,
                           capture_output=True, text=True)
        if p.returncode:
            return None, f"featurising {name}: {(p.stdout + p.stderr)[-300:]}"
    server = [binary(mode), *flags, f"--serve={jobs}"]
    log = open(os.path.join(root, "server.log"), "w")
    proc = subprocess.Popen(server, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    outs = []
    try:
        deadline = time.monotonic() + startup_timeout
        while "serving" not in _read_text(log.name):
            if proc.poll() is not None:
                return None, "server exited: " + _read_text(log.name)[-400:]
            if time.monotonic() > deadline:
                return None, f"server did not start within {startup_timeout}s: " + _read_text(log.name)[-400:]
            time.sleep(0.05)
        for k, (name, inputs) in enumerate(order):
            _, fold = split(inputs)
            out = os.path.join(root, f"{k:02d}-{name}.pdb")
            job = os.path.join(jobs, f"{k:03d}")
            with open(job + ".tmp", "w") as f:
                f.write("\n".join([os.path.join(root, name), f"--out={out}",
                                   *[x for x in fold if not x.startswith(dropped)]]) + "\n")
            os.rename(job + ".tmp", job + ".job")
            while not os.path.exists(job + ".done"):
                if proc.poll() is not None:
                    return None, f"server died at {name} (#{k + 1}): " + _read_text(log.name)[-400:]
                time.sleep(0.01)
            raw_code = _read_text(job + ".done").strip()
            try:
                code = int(raw_code)
            except ValueError:
                return None, f"{name} (#{k + 1}): invalid exit status {raw_code!r}: " + _read_text(job + ".log")[-300:]
            if code or not os.path.exists(out):
                return None, f"{name} (#{k + 1}) exit {code}: " + _read_text(job + ".log")[-300:]
            outs.append((f"#{k + 1} {name}", out))
    finally:
        if proc.poll() is None:
            with open(os.path.join(jobs, "~quit.tmp"), "w") as f:
                f.write("quit\n")
            os.rename(os.path.join(jobs, "~quit.tmp"), os.path.join(jobs, "~quit.job"))
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()
    return outs, None


def main():
    if any(m not in ("0", "1", "2", "ship") for m in MODES) or len(set(MODES)) != len(MODES):
        sys.exit("use distinct --modes from 0,1,2,ship (use --repeat to repeat the control)")
    if len(MODES) < 2 and not REPEAT:
        sys.exit("need at least two modes or --repeat for a comparison")
    available = fold_cases()
    unknown = (ONLY or set()) - {n for n, _, _ in available}
    if unknown:
        sys.exit("unknown --only case(s): " + ", ".join(sorted(unknown)))
    picked = [(n, m, i) for n, m, i in available if (not ONLY or n in ONLY) and m not in SKIP]
    if not picked:
        sys.exit("no fold cases selected")
    os.makedirs(TMP, exist_ok=True)
    if BUILD:
        for mode in sorted(MODES, key=lambda m: m == "ship"):     # ship last: cf-<port> is left the shipped build
            build(mode)
    cases = [(n, i) for n, _, i in picked]
    by_model = {}
    for name, model, inputs in picked:
        by_model.setdefault(model, []).append((name, inputs))
    orders = [(f"gate-{model}", model, cs + cs[:1]) for model, cs in by_model.items()]
    named = dict(cases)
    if PORT == "af2" and all(n in named for n in ("6mrr-x12-monomer", "5caj-msa")):
        orders.append(("x12-msa-x12", "model_1_ptm", [(n, named[n]) for n in ("6mrr-x12-monomer", "5caj-msa",
                                                                            "6mrr-x12-monomer")]))
    control, failed = MODES[0], 0
    runs = MODES + ([control + "r"] if REPEAT else [])
    results = {}            # mode -> {key: pdb}
    for mode in runs:
        bmode = mode.rstrip("r")
        got = {}
        for name, inputs in cases:
            out, said = cold(bmode, mode, name, inputs)
            print(f"[{mode}] cold {name:24s} {said}", flush=True)
            if out:
                got["cold " + name] = out
            else:
                failed += 1
        for tag, model, order in orders:
            outs, err = served_run(bmode, mode, model, order, tag)
            if err:
                print(f"[{mode}] served {tag}: FAILED {err}", flush=True)
                failed += 1
                continue
            for key, out in outs:
                got[f"served {tag} {key}"] = out
            print(f"[{mode}] served {tag}: {len(outs)} folds", flush=True)
        results[mode] = got
    print(f"\nagainst the control (mode {control}), ATOM records byte for byte:")
    for mode in runs[1:]:
        for key, ref in results[control].items():
            out = results[mode].get(key)
            if not out:
                print(f"  [{mode}] {key:48s} MISSING"); failed += 1; continue
            a, b = atom_lines(ref), atom_lines(out)
            if not a or not b:
                print(f"  [{mode}] {key:48s} missing ATOM/HETATM records ({len(a)} vs {len(b)})")
                failed += 1
                continue
            same = sum(x == y for x, y in zip(a, b))
            total = max(len(a), len(b))
            ok = a == b
            failed += not ok
            print(f"  [{mode}] {key:48s} " + ("identical" if ok else f"DIFFERS ({total - same} of {total} atoms)"),
                  flush=True)
    print(f"\n{failed} problem(s)" if failed else "\nall identical", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
