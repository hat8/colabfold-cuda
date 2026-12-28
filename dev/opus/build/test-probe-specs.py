#!/usr/bin/env python3
"""Check probe declarations against the current token signature without CUDA."""
from pathlib import Path
import runpy
import shutil
import subprocess
import unittest


HERE = Path(__file__).resolve().parent
QUICK = runpy.run_path(str(HERE / "warp-quick.py"))
KEY = "af3/src/tok90.cuh"
KERNEL = "tok90_5s2qK"


class ProbeSpecs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (HERE.parents[2] / KEY).read_text()

    def declaration(self, arguments, source=None):
        files = {KEY: (self.source if source is None else source).encode()}
        specs = QUICK["probe_specs"](files, {"tok90": [KERNEL]}, [f"{KERNEL}<{arguments}>"])
        return specs[KERNEL][0]

    def test_qg8_parameter_selection(self):
        cases = [
            ("false,16", "Params"),
            ("false,16,true", "Params"),
            ("false,16,true,2", "Params"),
            ("false,16,true,2,true", "Params"),
            ("false,16,true,2,true,false", "Params"),
            ("false,16,true,2,true,true", "ParamsQg8"),
            ("false,16,true,2,true,0", "Params"),
            ("false,16,true,2,true,1", "ParamsQg8"),
        ]
        for arguments, parameter in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(
                    self.declaration(arguments),
                    f"template __global__ void tk90::{KERNEL}<{arguments.replace(',', ', ')}>"
                    f"(const __grid_constant__ tk90::{parameter});",
                )

    def test_legacy_plain_parameter(self):
        source = self.source.replace("std::conditional_t<QG8, ParamsQg8, Params>", "Params")
        self.assertNotEqual(source, self.source)
        self.assertIn("tk90::Params);", self.declaration("false,16", source))

    def test_unknown_conditional_rejected(self):
        for conditional in (
            "std::conditional_t<B8, ParamsQg8, Params>",
            "std::conditional_t<QG8, Params, ParamsQg8>",
            "std::conditional_t<QG8, NewParams, Params>",
        ):
            with self.subTest(conditional=conditional):
                source = self.source.replace("std::conditional_t<QG8, ParamsQg8, Params>", conditional)
                with self.assertRaisesRegex(ValueError, "Unsupported kernel arguments"):
                    self.declaration("false,16,true,2,true,true", source)

    def test_invalid_qg8_arguments_rejected(self):
        for arguments in ("false", "false,16,true,2,true,2", "false,16,true,2,true,-1",
                          "false,16,true,2,true,true,0"):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, "boolean QG8"):
                self.declaration(arguments)

    def test_unknown_default_rejected(self):
        source = self.source.replace("bool QG8 = false", "bool QG8 = true")
        self.assertNotEqual(source, self.source)
        with self.assertRaisesRegex(ValueError, "Unknown default QG8"):
            self.declaration("false,16", source)

    @unittest.skipUnless(shutil.which("g++"), "g++ is needed for the C++ signature check")
    def test_cpp_instantiations_match_source_signature(self):
        start, body, _ = QUICK["span"](self.source, KERNEL)
        signature = self.source[start:body]
        prefix = (
            "#include <type_traits>\n#define __global__\n#define __grid_constant__\n#define __launch_bounds__(...)\n"
            "namespace tk90 { struct Params {}; struct ParamsQg8 : Params {};\n"
            + signature + " {}\n}\n"
        )
        for arguments, parameter in (("false,16", "Params"),
                                     ("false,16,true,2,true,false", "Params"),
                                     ("false,16,true,2,true,true", "ParamsQg8"),
                                     ("false,16,true,2,true,0", "Params"),
                                     ("false,16,true,2,true,1", "ParamsQg8")):
            with self.subTest(arguments=arguments):
                code = prefix + self.declaration(arguments) + "\n"
                code += (f"static_assert(std::is_same_v<decltype(&tk90::{KERNEL}<{arguments}>), "
                         f"void (*)(tk90::{parameter})>);\n")
                result = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-x", "c++", "-"],
                                        input=code, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
