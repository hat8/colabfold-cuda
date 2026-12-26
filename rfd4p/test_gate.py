import json
import math
import os
import sys
import tempfile
import unittest

import gate


class Rfd4pGateTests(unittest.TestCase):
    def test_held_rejects_nan_metrics(self):
        want = {"residues": 72, "atoms": 500, "caca_mean": 3.8, "caca_min": 3.7, "motif_rmsd": 0.4}
        self.assertTrue(gate.held(dict(want), want))
        for key in ("caca_mean", "caca_min", "motif_rmsd"):
            bad = dict(want)
            bad[key] = float("nan")
            self.assertFalse(gate.held(bad, want), f"NaN {key} must fail held()")

    def test_signature_marks_nan_steps_and_motif_rmsd(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdb = os.path.join(tmp, "bad.pdb")
            metrics = os.path.join(tmp, "bad.metrics.json")
            with open(pdb, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      3  CA  ALA A   3         nan   0.000   0.000  1.00  0.00           C\n")
            with open(metrics, "w") as f:
                f.write('{"metrics": {"design_motif_allatom_rmsd.rmsd": NaN}}')
            sig = gate.signature(pdb, metrics)
            self.assertTrue(math.isnan(sig["caca_mean"]))
            self.assertTrue(math.isnan(sig["caca_min"]))
            self.assertTrue(math.isnan(sig["motif_rmsd"]))

    def test_cleanup_preserves_sibling_prefix_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "structure.pdb")
            extra = os.path.join(tmp, "structure_2.pdb")
            sibling = os.path.join(tmp, "structure-fold.pdb")
            for p in (out, extra, sibling):
                open(p, "w").close()
            gate.cleanup_outputs(out)
            self.assertFalse(os.path.exists(out))
            self.assertFalse(os.path.exists(extra))
            self.assertTrue(os.path.exists(sibling))

    def test_validate_only_rejects_unknown_target(self):
        gate.validate_only(["designs", "fold", "examples-binder"])
        with self.assertRaises(SystemExit):
            gate.validate_only(["not-a-real-case"])

    def test_write_refuses_a_nan_coverage_case_and_keeps_the_baseline(self):
        # A coverage case's NaN CA-CA was recorded, and json.dump(allow_nan=False) then raised half way through a
        # baseline file it had already truncated.
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "config.json"), "w").write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()
            baseline = os.path.join(tmp, "baseline.json")
            before = json.dumps({"chains": {"atoms": 2, "residues": 2}, "fold": {"atoms": 1}}, indent=1)
            open(baseline, "w").write(before)

            def fake_design(bundle, job, out, *flags, metrics=None):
                with open(out, "w") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                    f.write("ATOM      2  CA  ALA A   2         nan   0.000   0.000  1.00  0.00           C\n")
                return "", 0

            argv = ["gate.py", "--write", "--only=chains", f"--weights={tmp}"]
            with mock.patch.object(gate, "BASELINE", baseline), mock.patch.object(gate, "TMP", tmp), \
                    mock.patch.object(gate, "BINARY", "/bin/true"), mock.patch.object(gate, "design", fake_design), \
                    mock.patch.object(gate, "job_path", lambda job: job), mock.patch.object(gate.sys, "argv", argv):
                with self.assertRaises(SystemExit) as e:
                    gate.main()
            self.assertEqual(e.exception.code, 1)
            self.assertEqual(open(baseline).read(), before)


    def test_checks_fail_on_nonzero_exit_codes(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "config.json"), "w").write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()

            def write_chain(path, shift=0.0):
                with open(path, "w") as f:
                    f.write(f"ATOM      1  CA  ALA A   1    {shift:8.3f}   0.000   0.000  1.00  0.00           C\n")
                    f.write(f"ATOM      2  CA  ALA A   2    {shift + 3.8:8.3f}   0.000   0.000  1.00  0.00           C\n")

            def fake_design(bundle, job, out, *flags, metrics=None):
                gate.cleanup_outputs(out, metrics)
                if out.endswith("pair.pdb"):
                    with open(out, "w") as f:
                        f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                        f.write("ATOM      2  CA  ALA B   1       3.800   0.000   0.000  1.00  0.00           C\n")
                    return "", 1
                if out.endswith("pair.cif"):
                    with open(out, "w") as f:
                        f.write("ATOM 1 C CA . ALA A 1 1 ? 0 0 0 1 0\n")
                        f.write("ATOM 2 C CA . ALA B 2 1 ? 3.8 0 0 1 0\n")
                    return "", 1
                if out.endswith("campaign.pdb"):
                    write_chain(out, 0.0)
                    write_chain(os.path.join(tmp, "campaign_2.pdb"), 1.0)
                    write_chain(os.path.join(tmp, "campaign_3.pdb"), 2.0)
                    return "", 1
                with open(out, "w") as f:
                    for i in range(1, 73):
                        f.write(f"ATOM  {i:5d}  CA  ALA A{i:4d}       0.000   0.000   0.000  1.00  0.00           C\n")
                return "generated 72 residues, 72 atoms\n", 1

            argv = ["gate.py", "--only=checks", f"--weights={tmp}"]
            with mock.patch.object(gate, "TMP", tmp), mock.patch.object(gate, "BINARY", sys.executable), \
                    mock.patch.object(gate, "design", fake_design), mock.patch.object(gate, "job_path", lambda job: job), \
                    mock.patch.object(gate.sys, "argv", argv):
                with self.assertRaises(SystemExit) as e:
                    gate.main()
            self.assertEqual(e.exception.code, 1)

    def test_designs_check_ignores_stale_sibling_campaign_files(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "config.json"), "w").write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()
            # Unrelated sibling file matching campaign*.pdb must not be counted as a design output.
            stale = os.path.join(tmp, "campaign-stale.pdb")
            with open(stale, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       9.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2      12.800   0.000   0.000  1.00  0.00           C\n")

            def write_chain(path, shift):
                with open(path, "w") as f:
                    f.write(f"ATOM      1  CA  ALA A   1    {shift:8.3f}   0.000   0.000  1.00  0.00           C\n")
                    f.write(f"ATOM      2  CA  ALA A   2    {shift + 3.8:8.3f}   0.000   0.000  1.00  0.00           C\n")

            def fake_design(bundle, job, out, *flags, metrics=None):
                gate.cleanup_outputs(out, metrics)
                if out.endswith("pair.pdb"):
                    with open(out, "w") as f:
                        f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                        f.write("ATOM      2  CA  ALA B   1       3.800   0.000   0.000  1.00  0.00           C\n")
                    return "", 0
                if out.endswith("pair.cif"):
                    with open(out, "w") as f:
                        f.write("ATOM 1 C CA . ALA A 1 1 ? 0 0 0 1 0\n")
                        f.write("ATOM 2 C CA . ALA B 2 1 ? 3.8 0 0 1 0\n")
                    return "", 0
                if out.endswith("campaign.pdb"):
                    # Only write 2 files: must fail even though campaign-stale.pdb exists.
                    write_chain(out, 0.0)
                    write_chain(os.path.join(tmp, "campaign_2.pdb"), 1.0)
                    return "", 0
                with open(out, "w") as f:
                    for i in range(1, 73):
                        f.write(f"ATOM  {i:5d}  CA  ALA A{i:4d}       0.000   0.000   0.000  1.00  0.00           C\n")
                return "generated 72 residues, 72 atoms\n", 0

            argv = ["gate.py", "--only=checks", f"--weights={tmp}"]
            with mock.patch.object(gate, "TMP", tmp), mock.patch.object(gate, "BINARY", sys.executable), \
                    mock.patch.object(gate, "design", fake_design), mock.patch.object(gate, "job_path", lambda job: job), \
                    mock.patch.object(gate.sys, "argv", argv):
                with self.assertRaises(SystemExit) as e:
                    gate.main()
            self.assertEqual(e.exception.code, 1)

    def test_only_flag_rejects_empty_missing_and_duplicate_values(self):
        from unittest import mock
        for bad_argv in (
            ["gate.py", "--only="],
            ["gate.py", "--only=,"],
            ["gate.py", "--only", "bogus"],
            ["gate.py", "--only=fold", "--only=bogus"],
        ):
            with mock.patch.object(gate.sys, "argv", bad_argv):
                with self.assertRaises(SystemExit, msg=f"expected exit for {bad_argv}"):
                    gate.main()


    def test_glob_metacharacters_in_tmp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            bracket = os.path.join(tmp, "run[1]")
            sibling = os.path.join(tmp, "run1")
            os.makedirs(bracket)
            os.makedirs(sibling)
            b_pdb = os.path.join(bracket, "campaign_2.pdb")
            s_pdb = os.path.join(sibling, "campaign_2.pdb")
            b_met = os.path.join(bracket, "fold.metrics_2.json")
            s_met = os.path.join(sibling, "fold.metrics_2.json")
            for p in (b_pdb, s_pdb, b_met, s_met):
                open(p, "w").close()
            out = os.path.join(bracket, "campaign.pdb")
            met = os.path.join(bracket, "fold.metrics.json")
            self.assertEqual(gate.design_outputs(out), [b_pdb])
            gate.cleanup_outputs(out, met)
            self.assertFalse(os.path.exists(b_pdb))
            self.assertFalse(os.path.exists(b_met))
            self.assertTrue(os.path.exists(s_pdb))
            self.assertTrue(os.path.exists(s_met))

    def test_held_inclusive_decimal_tolerance_boundaries(self):
        for key, base, edge, beyond in (
            ("caca_mean", 3.80, 3.82, 3.821),
            ("caca_min", 3.80, 3.90, 3.901),
            ("motif_rmsd", 0.50, 0.55, 0.551),
        ):
            with self.subTest(key=key):
                self.assertTrue(gate.held({key: edge}, {key: base}))
                self.assertFalse(gate.held({key: beyond}, {key: base}))


if __name__ == "__main__":
    unittest.main()
