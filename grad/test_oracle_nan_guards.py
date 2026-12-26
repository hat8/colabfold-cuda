#!/usr/bin/env python3
"""Pure-Python regression tests for NaN-propagating aggregation in grad oracle scripts."""
import ast
import math
import os
import py_compile
import sys
import unittest

GRAD_DIR = os.path.dirname(os.path.abspath(__file__))
if GRAD_DIR not in sys.path:
    sys.path.insert(0, GRAD_DIR)


class _Vec:
    """Minimal pure-Python vector supporting the numpy ops used in oracle check helpers."""

    def __init__(self, vals):
        self.vals = [float(v) for v in vals]

    def ravel(self):
        return self

    def reshape(self, *_args):
        return self

    def __sub__(self, other):
        return _Vec([a - b for a, b in zip(self.vals, other.vals)])

    def __pow__(self, exp):
        return _Vec([a ** exp for a in self.vals])


class _NumpyShim:
    float64 = float

    class linalg:
        @staticmethod
        def norm(v):
            return math.sqrt(sum(x * x for x in v.vals))

    @staticmethod
    def asarray(v, _dtype=None):
        return v if isinstance(v, _Vec) else _Vec(v)

    @staticmethod
    def sqrt(v):
        return math.sqrt(v)

    @staticmethod
    def sum(v):
        return sum(v.vals)

    @staticmethod
    def mean(v):
        return sum(v.vals) / len(v.vals)

    @staticmethod
    def array_equal(a, b):
        return list(a) == list(b)


class _SysShim:
    def __init__(self):
        self.code = None

    def exit(self, code=0):
        self.code = code


def _parse_file(name):
    path = os.path.join(GRAD_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    return path, ast.parse(src, filename=path)


def _exec_nodes(path, nodes, ns):
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, path, "exec"), ns)


def _find_top_nodes(tree, predicate):
    return [n for n in tree.body if predicate(n)]


def _is_nan_guard_import(node):
    return isinstance(node, ast.ImportFrom) and node.module == "_nan_guard"


def _assign_targets(node):
    if not isinstance(node, ast.Assign):
        return set()
    names = set()
    for t in node.targets:
        if isinstance(t, ast.Name):
            names.add(t.id)
        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
            names.add(t.value.id)
        elif isinstance(t, ast.Tuple):
            for elt in t.elts:
                if isinstance(elt, ast.Name):
                    names.add(elt.id)
    return names


def _base_ns():
    return {
        "__builtins__": __builtins__,
        "math": math,
        "np": _NumpyShim,
        "sys": _SysShim(),
        "print": lambda *a, **kw: None,
    }


def _load_oracle_helpers(filename, fn_names):
    """Extract and execute the real helper definitions and final verdict from an oracle script."""
    path, tree = _parse_file(filename)
    ns = _base_ns()
    selected = _find_top_nodes(
        tree,
        lambda n: _is_nan_guard_import(n)
        or (isinstance(n, ast.FunctionDef) and n.name in fn_names)
        or (bool(_assign_targets(n) & {"worst", "bar"})
            and isinstance(n.value, (ast.Constant, ast.List))),
    )
    _exec_nodes(path, selected, ns)
    # Final verdict block: the last ok=... (if any) and sys.exit(...) at module end.
    verdict = [
        n for n in tree.body[-4:]
        if (isinstance(n, ast.Assign) and "ok" in _assign_targets(n))
        or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "exit")
    ]
    return path, tree, ns, verdict


class TestOracleNanGuards(unittest.TestCase):
    ORACLE_FILES = [
        "boltz2_loss_oracle.py",
        "of3_loss_oracle.py",
        "of3_loss_reference.py",
        "protenix_loss_reference.py",
        "rf3_loss_reference.py",
        "boltz2_sym_oracle.py",
        "protenix_perm_oracle.py",
        "af2sm_oracle.py",
    ]

    def test_all_oracle_scripts_compile(self):
        for name in self.ORACLE_FILES:
            py_compile.compile(os.path.join(GRAD_DIR, name), doraise=True)

    def test_nan_guard_helper_semantics(self):
        from _nan_guard import nan_first_key, worst_of

        self.assertTrue(math.isnan(worst_of(0.0, float("nan"))))
        self.assertTrue(math.isnan(worst_of(float("nan"), 0.0)))
        self.assertTrue(math.isnan(worst_of(float("nan"), 2.0)))
        self.assertEqual(worst_of(0.0, float("inf")), float("inf"))
        self.assertEqual(worst_of(1e-7, 1e-6), 1e-6)
        self.assertEqual(worst_of(1e-5, 1e-6), 1e-5)

        items = [(1e-6, "a"), (float("nan"), "b"), (1e-7, "c"), (float("inf"), "d")]
        items.sort(key=nan_first_key, reverse=True)
        self.assertTrue(math.isnan(items[0][0]))
        self.assertEqual(items[0][1], "b")
        self.assertEqual(items[1], (float("inf"), "d"))
        self.assertEqual(items[2], (1e-6, "a"))

    def test_boltz2_loss_oracle_nan_fails_closed(self):
        path, _, ns, verdict = _load_oracle_helpers("boltz2_loss_oracle.py", {"report", "grad_report"})
        ns["report"]("ok_term", 1.0, 1.0)
        ns["report"]("nan_term", float("nan"), 1.0)
        self.assertTrue(math.isnan(ns["worst"][0]), "NaN scalar error dropped by boltz2_loss_oracle.report")
        _exec_nodes(path, verdict, ns)
        self.assertEqual(ns["sys"].code, 1)

        path, _, ns2, verdict2 = _load_oracle_helpers("boltz2_loss_oracle.py", {"report", "grad_report"})
        ns2["grad_report"]("nan_grad", [float("nan"), 1.0], [1.0, 1.0])
        self.assertTrue(math.isnan(ns2["worst"][0]), "NaN grad error dropped by boltz2_loss_oracle.grad_report")
        _exec_nodes(path, verdict2, ns2)
        self.assertEqual(ns2["sys"].code, 1)

        # Positive finite control passes.
        path, _, ns3, verdict3 = _load_oracle_helpers("boltz2_loss_oracle.py", {"report", "grad_report"})
        ns3["report"]("ok_term", 1.0, 1.0)
        ns3["grad_report"]("ok_grad", [1.0, 2.0], [1.0, 2.0])
        _exec_nodes(path, verdict3, ns3)
        self.assertEqual(ns3["sys"].code, 0)

    def test_of3_loss_oracle_nan_fails_closed(self):
        for fn, args in (("check", ("nan_term", float("nan"), 1.0)),
                         ("grad_check", ("nan_grad", _Vec([float("nan")]), _Vec([1.0])))):
            path, _, ns, verdict = _load_oracle_helpers("of3_loss_oracle.py", {"check", "grad_check"})
            ns["check"]("ok", 1.0, 1.0)
            ns[fn](*args)
            self.assertTrue(math.isnan(ns["worst"]), f"NaN dropped in of3_loss_oracle.{fn}")
            _exec_nodes(path, verdict, ns)
            self.assertEqual(ns["sys"].code, 1)

    def test_of3_loss_reference_nan_fails_closed(self):
        for fn, args in (("check", ("nan_term", float("nan"), 1.0)),
                         ("grad_check", ("nan_grad", _Vec([float("nan")]), _Vec([1.0])))):
            path, _, ns, verdict = _load_oracle_helpers("of3_loss_reference.py", {"check", "grad_check"})
            ns["check"]("ok", 1.0, 1.0)
            ns[fn](*args)
            self.assertTrue(math.isnan(ns["worst"]), f"NaN dropped in of3_loss_reference.{fn}")
            _exec_nodes(path, verdict, ns)
            self.assertEqual(ns["sys"].code, 1)

    def test_protenix_loss_reference_nan_fails_closed(self):
        for fn, args in (("check", ("nan_term", float("nan"), 1.0, 1e-6)),
                         ("grad_check", ("nan_grad", _Vec([float("nan")]), _Vec([1.0]), 1e-6))):
            path, _, ns, verdict = _load_oracle_helpers("protenix_loss_reference.py", {"check", "grad_check"})
            ns["check"]("ok", 1.0, 1.0, 1e-6)
            ns[fn](*args)
            self.assertTrue(math.isnan(ns["worst"]), f"NaN dropped in protenix_loss_reference.{fn}")
            _exec_nodes(path, verdict, ns)
            self.assertEqual(ns["sys"].code, 1)

    def test_rf3_loss_reference_nan_fails_closed(self):
        for fn, args in (("check", ("nan_term", float("nan"), 1.0, 1e-6)),
                         ("grad_check", ("nan_grad", _Vec([float("nan")]), _Vec([1.0]), 1e-6))):
            path, _, ns, verdict = _load_oracle_helpers("rf3_loss_reference.py", {"check", "grad_check"})
            ns["check"]("ok", 1.0, 1.0, 1e-6)
            ns[fn](*args)
            self.assertTrue(math.isnan(ns["worst"]), f"NaN dropped in rf3_loss_reference.{fn}")
            _exec_nodes(path, verdict, ns)
            self.assertEqual(ns["sys"].code, 1)

        # Also exercise every inline `worst = ...` and `worst_ch = ...` assignment in rf3_loss_reference.py.
        path, tree, ns, verdict = _load_oracle_helpers("rf3_loss_reference.py", {"check", "grad_check"})
        inline_assigns = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and (_assign_targets(n) & {"worst", "worst_ch"})
            and not isinstance(n.value, ast.Constant)
        ]
        # Filter to the module-level/if-block inline updates (excluding check/grad_check bodies tested above).
        fn_nodes = {id(sub) for n in tree.body if isinstance(n, ast.FunctionDef) for sub in ast.walk(n)}
        inline_updates = [n for n in inline_assigns if id(n) not in fn_nodes]
        self.assertGreaterEqual(len(inline_updates), 6)
        for node in inline_updates:
            ns_i = _base_ns()
            _exec_nodes(path, _find_top_nodes(tree, _is_nan_guard_import), ns_i)
            ns_i.update({
                "worst": 0.0, "worst_ch": 0.0,
                "e": float("nan"), "e1": float("nan"), "e2": float("nan"),
                "e1m": 0, "e2m": 0, "bad": float("nan"),
            })
            if "worst_ch" in _assign_targets(node):
                _exec_nodes(path, [node], ns_i)
                self.assertTrue(math.isnan(ns_i["worst_ch"]), f"NaN dropped at line {node.lineno}")
            else:
                ns_i["worst_ch"] = float("nan")
                _exec_nodes(path, [node], ns_i)
                self.assertTrue(math.isnan(ns_i["worst"]), f"NaN dropped at line {node.lineno}")

    def test_boltz2_sym_oracle_nan_fails_closed(self):
        path, tree = _parse_file("boltz2_sym_oracle.py")
        ns = _base_ns()
        _exec_nodes(path, _find_top_nodes(tree, _is_nan_guard_import), ns)
        ns.update({"worst": 0, "e": float("nan"), "ours_m": [1.0], "theirs_m": [1.0]})
        updates = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and "worst" in _assign_targets(n)
                   and not isinstance(n.value, ast.Constant)]
        self.assertEqual(len(updates), 1)
        _exec_nodes(path, updates, ns)
        self.assertTrue(math.isnan(ns["worst"]), "NaN coordinate error dropped in boltz2_sym_oracle.py")
        verdict = [n for n in tree.body[-2:] if isinstance(n, ast.Expr)]
        _exec_nodes(path, verdict, ns)
        self.assertEqual(ns["sys"].code, 1)

    def test_protenix_perm_oracle_nan_propagates_worst(self):
        path, tree = _parse_file("protenix_perm_oracle.py")
        ns = _base_ns()
        _exec_nodes(path, _find_top_nodes(tree, _is_nan_guard_import), ns)
        ns.update({"worst": 0.0, "e": float("nan"), "same_mask": True})
        updates = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and "worst" in _assign_targets(n)
                   and not isinstance(n.value, ast.Tuple)]
        self.assertEqual(len(updates), 1)
        _exec_nodes(path, updates, ns)
        self.assertTrue(math.isnan(ns["worst"]), "NaN coordinate error dropped in protenix_perm_oracle.py")

    def test_af2sm_oracle_sorts_nan_first(self):
        path, tree = _parse_file("af2sm_oracle.py")
        ns = _base_ns()
        setup = _find_top_nodes(
            tree,
            lambda n: _is_nan_guard_import(n)
            or (isinstance(n, ast.FunctionDef) and n.name == "held")
            or ("worst" in _assign_targets(n)),
        )
        _exec_nodes(path, setup, ns)
        self.assertTrue(ns["held"]("finite_hi", [1.0 + 1e-6], [1.0], 1e-4))
        self.assertFalse(ns["held"]("nan_entry", [float("nan")], [1.0], 1e-4))
        self.assertTrue(ns["held"]("finite_lo", [1.0 + 1e-7], [1.0], 1e-4))
        sort_stmts = [
            n for n in tree.body
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "sort"
        ]
        self.assertEqual(len(sort_stmts), 1)
        _exec_nodes(path, sort_stmts, ns)
        self.assertTrue(math.isnan(ns["worst"][0][0]), f"NaN not sorted first in af2sm_oracle.py: {ns['worst']}")
        self.assertEqual(ns["worst"][0][1], "nan_entry")

    def test_no_bare_max_with_worst_remains(self):
        for name in self.ORACLE_FILES:
            _, tree = _parse_file(name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "max":
                    for arg in node.args:
                        if isinstance(arg, ast.Name) and arg.id in ("worst", "worst_ch"):
                            self.fail(f"{name}:{node.lineno}: bare max({arg.id}, ...) drops NaN")
                        if (isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name)
                                and arg.value.id == "worst"):
                            self.fail(f"{name}:{node.lineno}: bare max(worst[...], ...) drops NaN")


if __name__ == "__main__":
    unittest.main()
