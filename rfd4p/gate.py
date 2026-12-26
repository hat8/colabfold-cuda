#!/usr/bin/env python3
"""RFD4-Proteina's gate, natively: every job through ./cf-rfd4p --job=<spec> from af3-any-model's int8 weights alone - no
JavaScript, no float checkpoint.

    python3 rfd4p/gate.py [--write] [--only=<case or arm>] [--weights=<weights dir>] [--tmp=<dir>]

Four arms:

  designs    the converged jobs (40-60 steps): each must be a chain (CA-CA mean 3.4-4.1 A, no step under 2.8) where it
             has protein, must keep its motif (the design's all-atom motif RMSD under 1 A, where it has one), and is
             held to its recorded signature - residues, atoms, CA-CA mean, motif RMSD, the pre-oracle filters
  coverage   the short jobs (3-25 steps) that each reach one part of the featuriser - conditions, raw and binary CIF
             inputs, partial diffusion, inverse folding, mixed polymer chains, upstream's YAML shape: each must fold
             and is held to its residue and atom counts (not converged, so not scored as a chain)
  checks     a two-chain design comes out as chains A and B in PDB and in mmCIF; --designs=3 gives three different
             chains; an unindexed motif writes its 72 indexed residues only, no UNK, and the binary's own count
             matches its file
  refusals   inputs the featuriser must refuse, each naming why

🔴 WHAT THIS DOES NOT DO: hold the port to the JavaScript. That is LocalFold's - its RFD4-Proteina gate holds the
featuriser to export_input.mjs byte for byte and every trunk stage to the CPU reference. This gate is what a change
here must not move: the designs this binary makes from these jobs at seed 0.

🔴 A BASELINE IS ONE MACHINE'S. The sampler is chaotic: another GPU (or a Mac, whose baseline is its chip's:
gate_baseline.py) lands on another member of the distribution, so a moved number on a different card is a question,
not a failure. --write re-records after a deliberate change - only then.

The weights are nvidia/RFD4-Proteina's (BSD 3-Clause, the Institute for Protein Design), as af3-any-model publishes
them: rfd4p.int8.bin.zst and config.json, read from --weights=<dir>, else fetched (cpp/featurise/fetch-weights rfd4p)
into ~/.cache/localfold/af3am-rfd4p.
"""
from decimal import Decimal
import glob
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
JOBS = os.path.join(REPO, "cpp", "rfd4p", "featurise")      # the job files (their inputs relative to here)
BINARY = os.path.join(REPO, "cf-rfd4p")
BASELINE = os.path.join(HERE, "gate-baseline.json")
def tmp_dir(default):
    """--tmp=<dir>: where the gate's folds write their files (default: a fixed directory under /tmp)."""
    named = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--tmp=")]
    if any(a == "--tmp" for a in sys.argv) or (named and not named[-1]):
        sys.exit("--tmp= names a directory: --tmp=<dir>")
    return named[-1] if named else default


TMP = tmp_dir("/tmp/rfd4p-gate")
# On a Mac the same jobs run through colabfold-metal's ./cf-rfd4p (this file is the same in both repositories), held
# to this chip's own baseline (gate_baseline.py)
METAL = sys.platform == "darwin"
if METAL:
    sys.path.insert(0, REPO)
    import gate_baseline  # noqa: E402
    BASELINE = gate_baseline.baseline(HERE, write="--write" in sys.argv)
    TMP = tmp_dir("/tmp/metal-native-rfd4p-gate")
TOL_CACA, TOL_MOTIF = 0.02, 0.05          # (A) a --fast fold reorders sums; a right change still moves last digits

# the converged jobs, scored as designs
DESIGNS = ["gate-fold", "gate-structure", "gate-structure-fold", "gate-structure-contig", "gate-unindexed",
           "gate-metrics", "gate-groups-5o45", "gate-partial-1brs", "gate-oracle-apo", "gate-oracle-apo-mono",
           "gate-oracle-binder", "gate-oracle-both", "gate-oracle-disco", "gate-oracle-dna", "gate-oracle-groups",
           "gate-oracle-motif", "gate-oracle-ppi", "gate-oracle-sm", "gate-oracle-uncond"]
# the short jobs: each reaches a part of the featuriser and must fold, not converge
COVERAGE = ["gate-chains", "gate-chirality", "gate-conditions", "gate-conditions-interactions",
            "gate-conditions-termini", "gate-flat", "gate-inverse", "gate-mixed", "gate-order", "gate-partial",
            "gate-partial-couple", "gate-partial-t", "gate-ranged", "gate-raw-1brs", "gate-raw-6mrr", "gate-raw-7m5w",
            "gate-raw-bcif", "gate-sampling", "gate-structure-fold2", "gate-crdgroups",
            "gate-examples:binder", "gate-examples:monomer"]   # (upstream's YAML shape: one example by name)

# Each must be refused, naming the thing it cannot take (a condition quietly matched to nothing is a different job
# folded under the right name). Paths are relative to the probe file, which sits with the jobs.
PPI = "../../../fixtures/examples/ppi_pdl1.cif.zst"
REFUSALS = [
    ('{"contig":"a1:5-5P,A16-35"}', "matched no atoms"),
    ('{"contig":"a1:5-5X"}', "Malformed expandable-segment token"),
    ('{"contig":"a1:5-5P","conditions":{"C_SEQ":{"ALA":[{"select":"sel(\'*/a1/*/*\')"}]}}}', "drops silently"),
    # (a centroid needs an input structure AND specMode to reach its own refusal, rather than an earlier one)
    ('{"input":"%s","specMode":true,"conditions":{"C_CENTROID":{"1.5,-2.25":[{"select":"sel(\'B/*/*/*\')"}]}}}' % PPI,
     "exactly 3 components"),
    ('{"input":"%s","contig":"B2-10,B5-20"}' % PPI, "overlap"),
    ('{"input":"%s","contig":"B2-400"}' % PPI, "runs outside chain"),
    ('{"contig":"a:5-5,a:6-6"}', "Duplicate expandable-segment name"),
    ('{"input":"%s","contig":"50-50"}' % PPI, "no preserved segments"),
    ('{"input":"%s","contig":"B2-40,5-5D"}' % PPI, "disagrees"),
    ('{"input":"%s","contig":"B2-40","conditions":{"C_SEQ":{"ALA":[{"select":"sel(\'B\')"}]}}}' % PPI,
     "expected a boolean"),
    ('{"input":"%s","contig":"B2-40","conditions":{"C_CENTROID":{"1,2,3,4":[{"select":"sel(\'B\')"}]}}}' % PPI,
     "exactly 3 components"),
    ('{"input":"%s","contig":"B2-40","conditions":{"C_CATH":{"3.40.50.20":[{"select":"sel(\'B\')"}]}}}' % PPI,
     "Unknown CAT label"),
    ('{"input":"%s","contig":"B2-40","conditions":{"C_INTCRD":{"true":[{"select":"sel(\'B\')"}]}}}' % PPI,
     "saved payload"),
    ('{"input":"%s","contig":"B2-40","conditions":{"C_CRDGRP":{"0":[{"select":"sel(\'B\')"}]}}}' % PPI,
     "integer ID from 1"),
    ('{"input":"%s","contig":"B2-40","conditions":{"C_HOT":{"true":[{"select":"sel(\'B\')","group":"g"}]}}}' % PPI,
     "only meaningful for C_IDX"),
    ('{"input":"%s","contig":"B2-40","conditions":{"C_SEC":{"7":[{"select":"sel(\'B\')"}]}}}' % PPI,
     "Invalid enum value"),
    ('{"input":"%s","contig":"B2-40","conditions":{"C_BP":{"PAIR":[{"select":"sel(\'B\')"}]}}}' % PPI,
     "2-body condition"),
    ('{"a":{"input":"../../../fixtures/rcsb/6mrr.cif.zst"},"b":{"input":"../../../fixtures/rcsb/1brs.cif.zst"}}',
     "name one with --example="),
    ('{"a":{"input":"../../../fixtures/rcsb/6mrr.cif.zst","contigg":"A1-5"}}', "unrecognized condition_spec field"),
    ('{"input":["../../../fixtures/rcsb/6mrr.cif.zst","../../../fixtures/rcsb/1brs.cif.zst"],"contig":"A1-5"}',
     "appears in both"),
    ('{"input":"../../../fixtures/examples/motif_idx_1prw.cif.zst","contig":"A1-5"}', "Unresolved link valence"),
    ('{"input":"../../../fixtures/rcsb/6mrr.cif.zst","contig":"A1-20, 8-8, A29-68","conditions":'
     '{"C_CRD":{"true":[{"select":"sel(\'A/*/[29-68]\')"}]},"C_CRDGRP":{"1":[{"select":"sel(\'A/*/[29-45]\')"}]}}}',
     "must match absolute coordinate conditioning"),
    ('{"input":"../../../fixtures/rcsb/6mrr.cif.zst","contig":"A1-20, 8-8, A29-68","conditions":'
     '{"C_CRDGRP":{"1":[{"select":"sel(\'A/*/[29-45]\')"}]}}}', "needs finite live coordinates"),
    # (upstream's UnindexFlaggedTokens assert: a ligand or ion cannot be unindexed - 1PRW's calcium; the same job
    # with C_IDX left out builds, upstream's and this port's)
    ('{"input":"../../../fixtures/rcsb/1prw.cif.zst","contig":"A5-75, /0, B377","conditions":'
     '{"C_CRD":{"true":[{"select":"sel(\'B\')"}]},"C_IDX":{"false":[{"select":"sel(\'B\')","group":"g"}]}}}',
     "Cannot unindex non-polymers"),
]


def option(name, default=""):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


def job_path(job):
    for ext in (".json", ".yaml"):
        if os.path.exists(os.path.join(JOBS, job + ext)):
            return os.path.join(JOBS, job + ext)
    sys.exit(f"no job {job} in {os.path.relpath(JOBS, REPO)}")


def design_outputs(out):
    """Return this case's own numbered structure outputs (out plus out's stem_* siblings)."""
    stem, ext = os.path.splitext(out)
    return sorted(([out] if os.path.isfile(out) else []) + glob.glob(f"{glob.escape(stem)}_*{glob.escape(ext)}"))


def cleanup_outputs(out, metrics=None):
    """Remove only this case's own numbered structure/metrics outputs, never sibling prefix-matching cases."""
    targets = design_outputs(out)
    if metrics:
        mstem, mext = os.path.splitext(metrics)
        targets += [metrics] + glob.glob(f"{glob.escape(mstem)}_*{glob.escape(mext)}")
    for f in targets:
        if os.path.isfile(f):
            os.remove(f)


def design(bundle, job, out, *flags, metrics=None):
    """One job through the binary; (its stdout + stderr, its exit code)."""
    cleanup_outputs(out, metrics)
    cmd = [BINARY, f"--job={job}", f"--weights={bundle}", f"--work-dir={os.path.splitext(out)[0]}-work",
           f"--out={out}", "--seed=0", *flags] + ([f"--metrics={metrics}"] if metrics else [])
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.stdout + p.stderr, p.returncode


def atoms(pdb):
    return [ln for ln in open(pdb).read().splitlines() if ln.startswith(("ATOM", "HETATM"))] if os.path.exists(pdb) else []


def ca_steps(pdb):
    """Consecutive CA-CA distances within each chain: whether the protein in a design is a chain at all."""
    ca, steps = {}, []
    for ln in atoms(pdb):
        if ln[12:16].strip() == "CA" and ln.startswith("ATOM"):
            ca.setdefault(ln[21], []).append(tuple(float(ln[30 + 8 * k:38 + 8 * k]) for k in range(3)))
    for chain in ca.values():
        for a, b in zip(chain, chain[1:]):
            steps.append(sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5)
    return steps


def signature(pdb, metrics):
    rows = atoms(pdb)
    steps = ca_steps(pdb)
    got = {"residues": len({(ln[21], ln[22:27]) for ln in rows}), "atoms": len(rows)}
    if steps:
        if all(math.isfinite(s) for s in steps):
            got["caca_mean"], got["caca_min"] = round(sum(steps) / len(steps), 3), round(min(steps), 3)
        else:
            got["caca_mean"], got["caca_min"] = math.nan, math.nan
    if metrics and os.path.exists(metrics):
        m = json.load(open(metrics))
        rmsd = m.get("metrics", {}).get("design_motif_allatom_rmsd.rmsd")
        if type(rmsd) in (int, float):
            got["motif_rmsd"] = round(rmsd, 3) if math.isfinite(rmsd) else math.nan
        if "preOracle" in m:
            got["pre_oracle"] = bool(m["preOracle"].get("pass"))
    return got


def held(got, want):
    """Whether a signature is its baseline's: counts and filters exactly, distances finite and within tolerances."""
    for k, v in want.items():
        if k not in got:
            return False
        if k in ("caca_mean", "caca_min"):
            tol = TOL_CACA if k == "caca_mean" else 5 * TOL_CACA
            if (type(got[k]) not in (int, float) or type(v) not in (int, float)
                    or not math.isfinite(got[k]) or not math.isfinite(v)
                    or abs(Decimal(str(got[k])) - Decimal(str(v))) > Decimal(str(tol))):
                return False
        elif k == "motif_rmsd":
            if (type(got[k]) not in (int, float) or type(v) not in (int, float)
                    or not math.isfinite(got[k]) or not math.isfinite(v)
                    or abs(Decimal(str(got[k])) - Decimal(str(v))) > Decimal(str(TOL_MOTIF))):
                return False
        elif got[k] != v:
            return False
    return True


def case_name(job):
    job, _, example = job.partition(":")
    return job[len("gate-"):] + (f"-{example}" if example else "")


def validate_only(only):
    if only is None:
        return
    if not only:
        sys.exit("empty --only target")
    valid = {"designs", "coverage", "checks", "refusals"} | {case_name(j) for j in DESIGNS + COVERAGE}
    unknown = [x for x in only if x not in valid]
    if unknown:
        sys.exit(f"unknown --only target(s): {', '.join(unknown)}")


def parse_only(argv):
    flags = [a for a in argv[1:] if a == "--only" or a.startswith("--only=")]
    if not flags:
        return None
    if len(flags) > 1:
        sys.exit("duplicate --only flag")
    if flags[0] == "--only":
        sys.exit("--only requires a value (--only=name[,name...])")
    raw = flags[0].split("=", 1)[1]
    parts = raw.split(",")
    if not raw or any(not p for p in parts):
        sys.exit(f"invalid --only target(s): {raw!r}")
    validate_only(parts)
    return parts


def main():
    write = "--write" in sys.argv
    only = parse_only(sys.argv)
    bundle = option("weights", os.path.expanduser("~/.cache/localfold/af3am-rfd4p"))
    if not option("weights"):    # (the default: fetched as a user's first run fetches it)
        subprocess.run([os.path.join(REPO, "cpp", "featurise", "fetch-weights"), "rfd4p"], check=True)
    if not os.path.exists(os.path.join(bundle, "config.json")) or not glob.glob(os.path.join(glob.escape(bundle), "*.bin.zst")):
        sys.exit(f"no RFD4-Proteina weights at {bundle} (af3-any-model's rfd4p*.bin.zst and config.json)")
    if not os.access(BINARY, os.X_OK):
        sys.exit(f"{os.path.relpath(BINARY, REPO)} is not built - bash build.sh rfd4p")
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    os.makedirs(TMP, exist_ok=True)
    wanted = lambda name, arm: not only or arm in only or name in only
    failed = 0

    def report(name, got, extra_ok=True, extra=""):
        nonlocal failed
        want = base.get(name)
        if write:
            if extra_ok:
                base[name] = got
                verdict = "recorded"
            else:
                verdict = "not recorded: " + extra
        elif want is None:
            verdict = "NEW (no baseline)"
        else:
            ok = held(got, want)
            verdict = ("ok" if ok else f"MOVED (baseline {json.dumps(want, sort_keys=True)})")
            failed += not ok
        if not extra_ok:
            failed += 1
            verdict = extra + "  " + verdict
        print(f"{name:32s} {json.dumps(got, sort_keys=True)}  {verdict}", flush=True)

    for arm, jobs in (("designs", DESIGNS), ("coverage", COVERAGE)):
        for job in jobs:
            job, _, example = job.partition(":")
            name = job[len("gate-"):] + (f"-{example}" if example else "")
            if not wanted(name, arm):
                continue
            out, metrics = os.path.join(TMP, name + ".pdb"), os.path.join(TMP, name + ".metrics.json")
            text, code = design(bundle, job_path(job), out, *([f"--example={example}"] if example else []),
                                metrics=metrics if arm == "designs" else None)
            if code or not atoms(out):
                failed += 1
                print(f"{name:32s} FAILED: {text.strip().splitlines()[-1] if text.strip() else f'exit {code}'}", flush=True)
                continue
            got = signature(out, metrics if arm == "designs" else None)
            ok, why = True, ""
            unfinite = sorted(k for k, v in got.items() if type(v) is float and not math.isfinite(v))
            if unfinite:      # (either arm: a NaN coordinate is no signature, and never a baseline)
                ok, why = False, "NOT FINITE (" + ", ".join(unfinite) + ")"
            elif arm == "designs":
                if "caca_mean" in got and not (math.isfinite(got["caca_mean"]) and math.isfinite(got["caca_min"])
                                               and 3.4 <= got["caca_mean"] <= 4.1 and got["caca_min"] > 2.8):
                    ok, why = False, "NOT A CHAIN"
                elif "motif_rmsd" in got and not (math.isfinite(got["motif_rmsd"]) and got["motif_rmsd"] <= 1.0):
                    ok, why = False, f"MOTIF NOT KEPT ({got['motif_rmsd']} A)"
            report(name, got, ok, why)

    if wanted("checks", "checks"):
        # two chains, in both formats (the writer once put every atom in chain A)
        seen, pair_ok = {}, True
        for ext in ("pdb", "cif"):
            out = os.path.join(TMP, f"pair.{ext}")
            _, code = design(bundle, job_path("gate-pair"), out)
            pair_ok = pair_ok and code == 0
            text = open(out).read() if os.path.exists(out) else ""
            seen[ext] = sorted({ln[21] for ln in text.splitlines() if ln.startswith("ATOM")} if ext == "pdb" else
                               {ln.split()[6] for ln in text.splitlines() if ln.startswith("ATOM ")})
        ok = pair_ok and seen.get("pdb") == ["A", "B"] and seen.get("cif") == ["A", "B"]
        failed += not ok
        print(f"{'chains':32s} a two-chain job writes {seen.get('pdb')} as PDB and {seen.get('cif')} as mmCIF  "
              f"{'ok' if ok else 'WRONG'}", flush=True)
        # --designs=3: three different proteins, each a chain (one noise stream replayed would pass every geometry check)
        out = os.path.join(TMP, "campaign.pdb")
        _, code = design(bundle, job_path("gate-fold"), out, "--designs=3")
        made = design_outputs(out)
        chains = all((lambda s: s and 3.4 <= sum(s) / len(s) <= 4.1)(ca_steps(f)) for f in made)
        texts = [open(f).read() for f in made]
        ok = code == 0 and len(made) == 3 and chains and len(set(texts)) == 3
        failed += not ok
        print(f"{'designs=3':32s} wrote {len(made)} structures, "
              f"{'all different and all chains  ok' if ok else 'NOT 3 DIFFERENT CHAINS  WRONG'}", flush=True)
        # an unindexed motif: only its 72 indexed tokens are written, none UNK, and the binary says what it wrote
        out = os.path.join(TMP, "unindexed-count.pdb")
        text, code = design(bundle, job_path("gate-unindexed"), out)
        rows = [ln for ln in atoms(out) if ln.startswith("ATOM")]
        residues = len({ln[22:26] for ln in rows})
        unk = sum(1 for ln in rows if ln[17:20].strip() == "UNK")
        m = re.search(r"generated (\d+) residues, (\d+) atoms", text)
        said = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
        ok = code == 0 and residues == 72 and unk == 0 and said == (residues, len(rows))
        failed += not ok
        print(f"{'unindexed':32s} {residues} residues, {unk} UNK, said {said} wrote {(residues, len(rows))}  "
              f"{'ok' if ok else 'WRONG'}", flush=True)

    if wanted("refusals", "refusals"):
        probe, bad = os.path.join(JOBS, "gate-refusal.json"), []
        try:
            for text, why in REFUSALS:
                open(probe, "w").write(text)
                out, code = design(bundle, probe, os.path.join(TMP, "refused.pdb"))
                if code == 0 or why not in out:
                    bad.append(why)
        finally:
            if os.path.exists(probe):
                os.remove(probe)
        failed += bool(bad)
        print(f"{'refusals':32s} {len(REFUSALS)} inputs, each refused by name  "
              f"{'ok' if not bad else 'NOT REFUSED: ' + '; '.join(bad)}", flush=True)

    if write:
        if failed:
            print(f"not writing {os.path.relpath(BASELINE, REPO)} ({failed} case(s) failed)")
        else:
            text = json.dumps(base, indent=1, sort_keys=True, allow_nan=False) + "\n"   # (whole, before the file opens)
            with open(BASELINE, "w") as f:
                f.write(text)
            print(f"wrote {os.path.relpath(BASELINE, REPO)}")
    print(f"{failed} case(s) failed" if failed else "rfd4p gate: ok")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
