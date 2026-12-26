"""CPU regressions for bioemu2/gate.py and dev/scratch_proof.py.

Run from the repository root: python3 -m unittest dev/test_gate_and_scratch_proof.py
"""
import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = next(p for p in (Path.cwd(), *Path(__file__).resolve().parents) if (p / "bioemu2/gate.py").is_file())


def load(path, *args, **modules):
    spec = importlib.util.spec_from_file_location("subject", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.object(sys, "argv", [path, *args]), patch.object(sys, "path", sys.path[:]):
        spec.loader.exec_module(module)
    return module


def cli(module, *args):
    output = io.StringIO()
    with contextlib.redirect_stdout(output), patch.object(sys, "argv", [module.__file__, *map(str, args)]):
        try:
            module.main()
        except SystemExit as exc:
            status = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
            return status, output.getvalue()
    return 0, output.getvalue()


def atom(num, x, name="CA", code="ALA", ins=" ", alt=" ", chain="A"):
    return (f"ATOM  {num:5} {(' ' + name):4}{alt}{code:>3} {chain}{num:4}{ins}   "
            f"{x:8.3f}{0:8.3f}{0:8.3f}  1.00 20.00           C\n")


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.pdb = self.tmp / "input.pdb"


class GateTests(Files):
    def setUp(self):
        super().setUp()
        self.base = self.tmp / "baseline.json"
        stub = SimpleNamespace(cuda_baseline=lambda *a, **kw: str(self.base))
        self.g = load("bioemu2/gate.py", f"--tmp={self.tmp}", gate_baseline=stub)

    def test_decimal_limits_and_next_increment(self):
        for key, base, edge in [("rmsd", 1.15, 1.30), ("mean", 1, 1.1), ("caca", 3.8, 3.85),
                                ("nucleic", .03, .04), ("ligand", .04, .03)]:
            with self.subTest(key=key), contextlib.redirect_stdout(io.StringIO()):
                want = {"case": {key: base}}
                self.assertEqual(self.g.report("case", {key: edge}, want, False), 0)
                beyond = round(edge + math.copysign(.001, edge - base), 3)
                self.assertEqual(self.g.report("case", {key: beyond}, want, False), 1)

    def test_missing_metric_cannot_replace_baseline(self):
        self.g.fold = lambda *a: ([str(self.pdb)] * 5, "", None)
        original = '{"rna-dna":{"nucleic":0.02}}'
        for value in ("-", "NaN (1)"):
            self.base.write_text(original)
            child = subprocess.CompletedProcess([], 0, f"nucleic {value}  ligand -\n", "")
            with self.subTest(value=value), patch.object(subprocess, "run", return_value=child):
                self.assertEqual(cli(self.g, "--only=rna-dna", "--write")[0], 1)
                self.assertEqual(self.base.read_text(), original)

    def test_sample_count_before_scoring(self):
        child = subprocess.CompletedProcess([], 0, "nucleic 0.020 (1)  ligand -\n", "")
        for n, status in ((1, 1), (5, 0)):
            self.g.fold = lambda *a: ([str(self.pdb)] * n, "", None)
            with self.subTest(n=n), patch.object(subprocess, "run", return_value=child):
                self.assertEqual(cli(self.g, "--only=rna-dna", "--write")[0], status)
        self.assertEqual(json.loads(self.base.read_text()), {"rna-dna": {"nucleic": .02}})

    def test_sample_numbers_cannot_skip_a_frame(self):
        def child(cmd, **kwargs):
            (self.tmp / "case.pdb").touch()
            for k in (1, 2, 3, 7):
                (self.tmp / f"case_sample-{k}.pdb").touch()
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with patch.object(subprocess, "run", side_effect=child):
            self.assertIsNone(self.g.fold("case", [])[0])

    def test_every_propagation_frame_is_checked(self):
        start = self.tmp / "6mrr.pdb"
        start.write_text(atom(1, 0) + atom(2, 3.8))
        bad_median = self.tmp / "bad_median.pdb"
        bad_median.write_text(atom(1, 0) + atom(2, 10.0))
        self.pdb.write_text("END\n")
        self.g.kabsch_rmsd = lambda *a: 0.0
        for frames in ([start] * 3, [start, self.pdb] + [start] * 8, [start, bad_median] + [start] * 8):
            with self.subTest(n=len(frames)):
                self.g.fold = lambda *a: (frames, "", None)
                self.assertIn("error", self.g.propagation(""))

    def test_literal_temp_directory(self):
        self.g.TMP = str(self.tmp / "run[1]")
        for folder in ("run[1]", "run1"):
            (self.tmp / folder).mkdir()
            (self.tmp / folder / "case_sample-1.pdb").touch()
        child = subprocess.CompletedProcess([], 1, "", "")
        with patch.object(os, "remove") as remove, patch.object(subprocess, "run", return_value=child):
            self.g.fold("case", [])
        remove.assert_called_once_with(str(self.tmp / "run[1]" / "case_sample-1.pdb"))

    def test_oracle_exports_shared_only_within_one_run(self):
        job, dump = self.tmp / "job.json", self.tmp / "dump.json"
        self.g.oracle_cases = lambda: [("case", str(job), str(dump), [], [])]
        exports, inputs = [], []

        def child(cmd, **kw):
            if cmd[1].endswith("oracle_input.py"):
                idx = Path(cmd[3]) / "model.idx"
                text = f"t o/{dump.read_text()} 0 1"
            elif cmd[0].endswith("bioemu2-featurise"):
                idx = Path(cmd[1]) / "model.idx"
                text = job.read_text()
            else:
                data = (Path(cmd[1]) / "model.idx").read_text()
                stage = (Path(cmd[3].split("=", 1)[1]) / "model.idx").read_text().split()[1][2:]
                inputs.append((data, stage))
                return subprocess.CompletedProcess(cmd, 0, f"  {stage} relRMS 1e-7", "")
            idx.parent.mkdir(exist_ok=True)
            idx.write_text(text)
            exports.append(text)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        cases = [("first", "s_init"), ("second", "z_init")]
        with patch.object(subprocess, "run", side_effect=child):
            for data, stage in cases:
                job.write_text(data)
                dump.write_text(stage)
                self.assertEqual(cli(self.g, "--only=oracles", f"--weights-f32={self.tmp}")[0], 0)
        self.assertEqual(inputs, [cases[0]] * 2 + [cases[1]] * 2)
        self.assertEqual(len(exports), 4)


class ScratchProofTests(Files):
    def subject(self, *args):
        gate = SimpleNamespace(fold_cases=lambda: [("known", [], None)])
        served = SimpleNamespace(split=None, weights=None)
        return load("dev/scratch_proof.py", "--no-build", f"--tmp={self.tmp}", *args, gate=gate, served=served)

    def run_proof(self, *args, first=b"ATOM  a\n", second=b"ATOM  a\n"):
        m = self.subject(*args)
        ref = self.tmp / "ref.pdb"
        ref.write_bytes(first)
        self.pdb.write_bytes(second)
        m.cold = lambda _, run, *rest: (ref if run == "0" else self.pdb, "ok")
        m.served_run = lambda *a: ([("case", ref)], None)
        return cli(m)

    def test_no_comparison_cannot_pass(self):
        for arg in ("--only=absent", "--only=known,absent", "--only=", "--skip-models=model_1_ptm",
                    "--modes=0", "--modes=0,0"):
            with self.subTest(arg=arg):
                code, out = self.run_proof(arg)
                self.assertNotEqual(code, 0)
                self.assertNotIn("all identical", out)
        self.assertEqual(self.run_proof("--modes=0", "--repeat")[0], 0)

    def test_compare_nonempty_bytes(self):
        for a, b in [(b"END\n", b"REMARK\n"), (b"ATOM  a\r\n", b"ATOM  a\n"),
                     (b"HETATM  a\n", b"HETATM  b\n")]:
            with self.subTest(a=a, b=b):
                self.assertEqual(self.run_proof("--modes=0,1", first=a, second=b)[0], 1)
        self.assertEqual(self.run_proof("--modes=0,1", first=b"HETATM  x\n", second=b"HETATM  x\n")[0], 0)

    def test_relative_temp_for_child_with_different_cwd(self):
        m = self.subject("--tmp=" + os.path.relpath(self.tmp))
        child_dir = self.tmp / "checkout"
        child_dir.mkdir()
        self.assertEqual((child_dir / m.binary("0")).resolve(), self.tmp.resolve() / "cf-af2.0")

    def test_extra_atom_is_counted(self):
        status, out = self.run_proof("--modes=0,1", second=b"ATOM  a\nATOM  b\n")
        self.assertEqual(status, 1)
        self.assertIn("DIFFERS (1 of 2 atoms)", out)

    def test_served_run_times_out_and_reaps_killed_server(self):
        m = self.subject()
        m.split = lambda inputs: ([], [])
        m.server_for = lambda model: ([], ["true", "{dir}"], ())

        class HungProc:
            def __init__(self):
                self.rc = None
                self.killed = False
                self.waits = []
            def poll(self):
                return self.rc
            def wait(self, timeout=None):
                self.waits.append(timeout)
                if timeout is not None:
                    raise subprocess.TimeoutExpired("server", timeout)
                self.rc = -9
                return -9
            def kill(self):
                self.killed = True

        proc = HungProc()
        ok = subprocess.CompletedProcess([], 0, "", "")
        with patch.object(subprocess, "run", return_value=ok), patch.object(subprocess, "Popen", return_value=proc):
            outs, err = m.served_run("0", "0", "model_1_ptm", [("c1", [])], "t", startup_timeout=0.05)
        self.assertIsNone(outs)
        self.assertIn("did not start", err)
        self.assertTrue(proc.killed)
        self.assertEqual(proc.waits, [60, None])

    def test_served_run_handles_corrupt_done_and_missing_log(self):
        m = self.subject()
        m.split = lambda inputs: ([], [])
        m.server_for = lambda model: ([], ["true", "{dir}"], ())
        ok = subprocess.CompletedProcess([], 0, "", "")
        for done_text, expected in (("", "invalid exit status"), ("1\n", "exit 1")):
            with self.subTest(done_text=done_text):
                def fake_popen(cmd, stdout=None, **kw):
                    jobs = next(a.split("=", 1)[1] for a in cmd if a.startswith("--serve="))
                    stdout.write("serving\n")
                    stdout.flush()
                    (Path(jobs) / "000.done").write_text(done_text)
                    class DoneProc:
                        def poll(self):
                            return 0
                        def wait(self, timeout=None):
                            return 0
                    return DoneProc()
                with patch.object(subprocess, "run", return_value=ok), patch.object(subprocess, "Popen", side_effect=fake_popen):
                    outs, err = m.served_run("0", "0", "model_1_ptm", [("c1", [])], "t", startup_timeout=1.0)
                self.assertIsNone(outs)
                self.assertIn(expected, err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
