"""Pure-CPU unit tests for grad/make_of3_dataset.py."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

GRAD_DIR = Path(__file__).resolve().parent


def load_mod():
    spec = importlib.util.spec_from_file_location("make_of3_dataset_under_test", GRAD_DIR / "make_of3_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    fake_gemmi = types.ModuleType("gemmi")
    with mock.patch.dict(sys.modules, {"gemmi": fake_gemmi}):
        spec.loader.exec_module(mod)
    return mod


MOD = load_mod()


class MakeOf3DatasetTests(unittest.TestCase):
    def test_nan_and_nonpositive_resolution_filtered_out(self):
        res_map = {"1NAN": float("nan"), "1NEG": -1.5}
        fake_gemmi = types.SimpleNamespace(
            read_structure=lambda p: types.SimpleNamespace(resolution=res_map[Path(p).stem.upper()])
        )

        with tempfile.TemporaryDirectory() as tmp:
            called = []
            with mock.patch.object(MOD, "gemmi", fake_gemmi), \
                    mock.patch.object(MOD, "fetch", side_effect=lambda pdb, raw: os.path.join(raw, f"{pdb}.cif")), \
                    mock.patch.object(MOD, "release_date", return_value="2020-01-01"), \
                    mock.patch.object(subprocess, "run", side_effect=lambda *a, **k: called.append(a)), \
                    mock.patch.object(sys, "argv", ["make_of3_dataset.py", "--ids=1NAN,1NEG", f"--out={tmp}"]):
                MOD.main()
            self.assertEqual(called, [])

    def test_empty_stdout_and_mmseqs_skipped_when_no_long_proteins(self):
        fake_gemmi = types.SimpleNamespace(
            read_structure=lambda p: types.SimpleNamespace(resolution=2.0)
        )

        with tempfile.TemporaryDirectory() as tmp:
            mmseqs_called = []

            def fake_run(cmd, **kw):
                if cmd[0] == "/fake/mmseqs":
                    mmseqs_called.append(cmd)
                    raise AssertionError("mmseqs must not be invoked when there are no >=10-aa proteins")
                out_dir = Path(cmd[3])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "job.json").write_text(json.dumps({"sequences": [{"rna": {"sequence": "AUGC"}}]}))
                (out_dir / "example.txt").write_text("job.json preferred=1\n")
                # Empty stdout must not raise IndexError.
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(MOD, "gemmi", fake_gemmi), \
                    mock.patch.object(MOD, "fetch", side_effect=lambda pdb, raw: os.path.join(raw, f"{pdb}.cif")), \
                    mock.patch.object(MOD, "release_date", return_value="2020-01-01"), \
                    mock.patch.object(subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(sys, "argv", [
                        "make_of3_dataset.py", "--ids=1RNA", f"--out={tmp}", "--mmseqs=/fake/mmseqs"
                    ]):
                MOD.main()

            self.assertEqual(mmseqs_called, [])
            clusters = (Path(tmp) / "clusters.txt").read_text()
            self.assertIn("1RNA 1 rna:AUGC", clusters)


if __name__ == "__main__":
    unittest.main()
