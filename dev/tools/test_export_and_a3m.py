"""Pure-CPU unit tests for dev/tools/export_mfold.py, add_chai1_structure_to_blob.py, and grad/synth_a3m.py."""
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ExportAndA3mTests(unittest.TestCase):
    def test_export_mfold_rejects_space_flag_and_finds_cached_step(self):
        mod = load_module("export_mfold_under_test", TOOLS_DIR / "export_mfold.py")
        with self.assertRaises(SystemExit):
            mod.parse_args(["--weights", "/some/dir"])
        with self.assertRaises(SystemExit):
            mod.parse_args(["--bogus=1"])

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prefix = "checkpoints/test-model/hf"
            (base / prefix / "step-10").mkdir(parents=True)
            (base / prefix / "step-200").mkdir(parents=True)
            (base / prefix / "step-10" / "model.safetensors").write_bytes(b"x")
            (base / prefix / "step-200" / "model.safetensors").write_bytes(b"y")
            # Must pick cached step-200 offline without importing huggingface_hub.
            with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
                found = mod.find_checkpoint(str(base), prefix=prefix)
            self.assertEqual(Path(found), base / prefix / "step-200")

    def test_export_msap_rejects_space_unknown_and_extra_flags(self):
        # Must be importable without torch and reject space-separated/unknown/empty/extra args.
        with mock.patch.dict(sys.modules, {"torch": None}):
            mod = load_module("export_msap_under_test", TOOLS_DIR / "export_msap.py")
        for bad in (["--weights", "/ckpt"], ["--bogus=1"], ["--weights="], ["out1", "out2"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                mod.parse_args(bad)
        out_dir, src = mod.parse_args(["out_dir", "--weights=/ckpt"])
        self.assertEqual((out_dir, src), ("out_dir", "/ckpt"))

    def test_add_chai1_verifies_before_overwriting_blob(self):
        mod = load_module("add_chai1_under_test", TOOLS_DIR / "add_chai1_structure_to_blob.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bundle = tmp / "bundle"
            bundle.mkdir()
            manifest = {"tensors": {}}
            shard = bundle / "w.bin"
            offset = 0
            raw_buf = bytearray()
            for name, shape in mod.SHAPES.items():
                arr = np.ones(shape, dtype="<f4")
                manifest["tensors"][name] = {
                    "dtype": "float32", "shape": list(arr.shape), "file": "w.bin", "byteOffset": offset,
                }
                raw_buf.extend(arr.tobytes())
                offset += arr.nbytes
            shard.write_bytes(bytes(raw_buf))
            (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            blob = tmp / "chai1.bin.zst"
            original_bytes = b"ORIGINAL_BLOB_PAYLOAD"
            blob.write_bytes(original_bytes)

            # Fake zstandard + alphafold3.model.params where round-trip returns truncated record list.
            fake_zstd = types.ModuleType("zstandard")

            class FakeDecomp:
                def stream_reader(self, handle):
                    return handle

            class FakeComp:
                def __init__(self, **kwargs):
                    pass

                def compress(self, data):
                    return b"NEW_CORRUPT_PAYLOAD"

            fake_zstd.ZstdDecompressor = FakeDecomp
            fake_zstd.ZstdCompressor = FakeComp

            calls = {"read": 0}
            fake_params = types.ModuleType("alphafold3.model.params")

            def fake_read_records(_bio):
                calls["read"] += 1
                if calls["read"] == 1:
                    return [("trunk", "norm/bias", np.zeros((2,), dtype=np.float32))]
                return []  # Simulate round-trip truncation.

            fake_params.read_records = fake_read_records
            fake_params.encode_record = lambda s, n, a: b"R"

            fake_af3 = types.ModuleType("alphafold3")
            fake_model = types.ModuleType("alphafold3.model")
            fake_model.params = fake_params
            fake_af3.model = fake_model

            with mock.patch.dict(sys.modules, {
                "zstandard": fake_zstd,
                "alphafold3": fake_af3,
                "alphafold3.model": fake_model,
                "alphafold3.model.params": fake_params,
            }), mock.patch.object(sys, "argv", [
                "add_chai1_structure_to_blob.py", f"--bundle={bundle}", f"--reference={tmp}", str(blob)
            ]), mock.patch.object(sys, "path", sys.path.copy()):
                with self.assertRaisesRegex(RuntimeError, r"round-trip record count mismatch \(0 != 4\)"):
                    mod.main()

            # Original blob must remain untouched when round-trip validation fails.
            self.assertEqual(calls["read"], 2)
            self.assertEqual(blob.read_bytes(), original_bytes)
            self.assertFalse(blob.with_name(blob.name + ".part").exists())

    def test_synth_a3m_filters_nucleic_polymers_and_checks_count(self):
        fake_gemmi = types.ModuleType("gemmi")
        fake_gemmi.EntityType = types.SimpleNamespace(Polymer=1, NonPolymer=2)
        fake_gemmi.PolymerType = types.SimpleNamespace(PeptideL=1, PeptideD=2, Dna=3, Rna=4)

        class FakeSub:
            def __init__(self, sid, ent):
                self._sid = sid
                self._ent = ent

            def subchain_id(self):
                return self._sid

        class FakeChain:
            def __init__(self, subs):
                self._subs = subs

            def subchains(self):
                return self._subs

        class FakeStruct:
            def __init__(self, subs):
                self._subs = subs

            def setup_entities(self):
                pass

            def __getitem__(self, idx):
                return [FakeChain(self._subs)]

            def get_entity_of(self, sub):
                return sub._ent

        dna_ent = types.SimpleNamespace(entity_type=fake_gemmi.EntityType.Polymer, polymer_type=fake_gemmi.PolymerType.Dna)
        prot_ent = types.SimpleNamespace(entity_type=fake_gemmi.EntityType.Polymer, polymer_type=fake_gemmi.PolymerType.PeptideL)
        fake_gemmi.read_structure = lambda p: FakeStruct([FakeSub("A_DNA", dna_ent), FakeSub("B_PROT", prot_ent)])

        with mock.patch.dict(sys.modules, {"gemmi": fake_gemmi}):
            mod = load_module("synth_a3m_under_test", REPO_DIR / "grad" / "synth_a3m.py")
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                out_dir = tmp / "out"
                job = tmp / "job.json"
                job.write_text(json.dumps({"sequences": [{"protein": {"sequence": "ACDEF"}}]}), encoding="utf-8")
                subs = mod.synth_a3m("dummy.cif", str(out_dir), str(job))
                self.assertEqual(subs, ["B_PROT"])
                self.assertTrue((out_dir / "B_PROT.a3m").exists())
                self.assertFalse((out_dir / "A_DNA.a3m").exists())

                # Extra protein sequence in job must raise SystemExit instead of silent zip truncation.
                job2 = tmp / "job2.json"
                job2.write_text(
                    json.dumps({"sequences": [{"protein": {"sequence": "ACDEF"}}, {"protein": {"sequence": "GHIKL"}}]}),
                    encoding="utf-8",
                )
                with self.assertRaises(SystemExit):
                    mod.synth_a3m("dummy.cif", str(out_dir), str(job2))


if __name__ == "__main__":
    unittest.main()
