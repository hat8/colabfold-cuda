#!/usr/bin/env python3
"""Pure-Python unit tests for date, resolution, and --n-clust guards in grad/make_of3_example.py."""
import importlib.util
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

GRAD_DIR = os.path.dirname(os.path.abspath(__file__))


def _install_stubs():
    """Install lightweight stubs for optional native deps (gemmi, numpy, rdkit) if absent."""
    if "gemmi" not in sys.modules:
        gemmi = types.ModuleType("gemmi")
        gemmi.cif = types.SimpleNamespace(read=None, read_string=None)
        gemmi.read_structure = None
        gemmi.EntityType = types.SimpleNamespace(Polymer=1, NonPolymer=2)
        gemmi.PolymerType = types.SimpleNamespace(PeptideL=1, PeptideD=2, Dna=3, Rna=4)
        gemmi.ConnectionType = types.SimpleNamespace(Covale=1, Disulf=2)
        gemmi.Entity = types.SimpleNamespace(first_mon=lambda m: m.split(",")[0])
        gemmi.find_tabulated_residue = lambda _mon: None
        sys.modules["gemmi"] = gemmi
    if "numpy" not in sys.modules:
        np_mod = types.ModuleType("numpy")
        np_mod.array = lambda x: list(x)
        np_mod.zeros = lambda shape: []
        sys.modules["numpy"] = np_mod
    if "rdkit" not in sys.modules:
        rdkit = types.ModuleType("rdkit")
        rdkit.Chem = types.SimpleNamespace()
        rdkit.RDLogger = types.SimpleNamespace(DisableLog=lambda *_a, **_kw: None)
        sys.modules["rdkit"] = rdkit


def _load_example(grad_dir):
    _install_stubs()
    path = os.path.join(grad_dir, "make_of3_example.py")
    spec = importlib.util.spec_from_file_location("_tested_make_of3_example", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeBlock:
    def __init__(self, dates=None, methods=None, poly_seq=None):
        self._dates = list(dates or [])
        self._methods = list(methods or [])
        self._poly_seq = list(poly_seq or [])

    def find_values(self, tag):
        if tag == "_pdbx_audit_revision_history.revision_date":
            return list(self._dates)
        if tag == "_exptl.method":
            return list(self._methods)
        return []

    def find(self, prefix, _cols):
        if prefix == "_entity_poly_seq.":
            return list(self._poly_seq)
        return []


class _FakeDoc:
    def __init__(self, block):
        self._block = block

    def sole_block(self):
        return self._block


class _FakeAtom:
    def __init__(self, name, x, y, z, element="C"):
        self.name = name
        self.altloc = "\0"
        self.occ = 1.0
        self.pos = types.SimpleNamespace(x=x, y=y, z=z)
        self.b_iso = 10.0
        self.element = types.SimpleNamespace(name=element)


class _FakeResidue(list):
    def __init__(self, name, atoms, subchain="A", seqid=1, label_seq=1, entity_type=2):
        super().__init__(atoms)
        self.name = name
        self.subchain = subchain
        self.seqid = seqid
        self.label_seq = label_seq
        self.entity_type = entity_type


class _FakeSubchain(list):
    def __init__(self, sub_id, residues):
        super().__init__(residues)
        self._sub_id = sub_id

    def subchain_id(self):
        return self._sub_id


class _FakeChain(list):
    def __init__(self, subchains):
        super().__init__([r for sc in subchains for r in sc])
        self._subchains = subchains

    def subchains(self):
        return self._subchains


class _FakeModel(list):
    def find_cra(self, *_a, **_kw):
        return types.SimpleNamespace(residue=None, atom=None)


class _FakeStructure:
    def __init__(self, resolution, subchains=None, entities=None):
        self.resolution = resolution
        self._entities = entities or []
        self._ent_by_sub = {}
        chain = _FakeChain(subchains or [])
        self._model = _FakeModel([chain])
        self.connections = []

    @property
    def entities(self):
        return self._entities

    def __getitem__(self, idx):
        return self._model

    def setup_entities(self):
        pass

    def remove_hydrogens(self):
        pass

    def remove_waters(self):
        pass

    def assign_label_seq_id(self, force=False):
        pass

    def get_entity_of(self, sub):
        return self._ent_by_sub.get(sub.subchain_id())


class TestMakeOf3ExampleGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ex = _load_example(GRAD_DIR)

    def _run_example_stub(self, resolution, dates, rcsb_templates=False):
        with tempfile.TemporaryDirectory() as tmp:
            cif = os.path.join(tmp, "1tst.cif")
            open(cif, "w").close()
            out = os.path.join(tmp, "out")
            res = _FakeResidue("LIG", [_FakeAtom("C1", 0.0, 0.0, 0.0), _FakeAtom("C2", 1.5, 0.0, 0.0)])
            sub = _FakeSubchain("A", [res])
            ent = types.SimpleNamespace(
                name="1",
                entity_type=self.ex.gemmi.EntityType.NonPolymer,
                polymer_type=None,
                full_sequence=[],
            )
            st = _FakeStructure(resolution=resolution, subchains=[sub], entities=[ent])
            st._ent_by_sub["A"] = ent
            block = _FakeBlock(dates=dates, methods=["X-RAY DIFFRACTION"])

            def fake_run(cmd, **_kw):
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            argv = ["make_of3_example.py", cif, out, "--whole", f"--ccd={os.path.join(tmp, 'missing.cif')}"]
            if rcsb_templates:
                argv.append("--rcsb-templates")
            with mock.patch.object(self.ex.gemmi, "read_structure", return_value=st), \
                 mock.patch.object(self.ex.gemmi.cif, "read", return_value=_FakeDoc(block)), \
                 mock.patch.object(self.ex.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(sys, "argv", argv):
                self.ex.main()
            with open(os.path.join(out, "example.txt")) as f:
                return f.read()

    def test_example_rejects_invalid_n_clust(self):
        for bad in ("0", "-1", "nan", "inf", "-inf"):
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "out")
                with mock.patch.object(
                    self.ex.gemmi, "read_structure", side_effect=AssertionError(f"--n-clust={bad} reached read_structure")
                ), mock.patch.object(
                    sys, "argv", ["make_of3_example.py", "dummy.cif", out, f"--n-clust={bad}"]
                ):
                    with self.assertRaises(SystemExit, msg=f"--n-clust={bad} was not rejected"):
                        self.ex.main()

    def test_example_rcsb_templates_ignores_non_iso_dates(self):
        line = self._run_example_stub(
            resolution=2.0, dates=[".", "?", "2024-02-30", "2020-05-10", "2021-01-01"], rcsb_templates=True
        )
        self.assertIn("resolution=2.00", line)
        with self.assertRaises(SystemExit):
            self._run_example_stub(resolution=2.0, dates=[".", "?", "not-a-date"], rcsb_templates=True)

    def test_example_omits_nonfinite_resolution(self):
        for bad_res in (float("inf"), float("nan"), 0.0, -2.0, None):
            line = self._run_example_stub(resolution=bad_res, dates=["2020-05-10"])
            self.assertNotIn("resolution=", line, f"emitted resolution= for {bad_res}: {line}")
        good_line = self._run_example_stub(resolution=2.15, dates=["2020-05-10"])
        self.assertIn("resolution=2.15", good_line)


if __name__ == "__main__":
    unittest.main()
