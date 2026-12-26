"""Pure-CPU unit tests for bioemu2/oracle_input.py."""
import base64
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

import oracle_input


class OracleInputTests(unittest.TestCase):
    def test_decode_rejects_unsupported_dtype_and_shape_mismatch(self):
        f64_b64 = base64.b64encode(struct.pack("<d", 1.5)).decode("ascii")
        with self.assertRaises(ValueError):
            oracle_input.decode({"dtype": "f64", "shape": [1], "b64": f64_b64})

        f32_two = base64.b64encode(struct.pack("<2f", 1.0, 2.0)).decode("ascii")
        with self.assertRaises(ValueError):
            oracle_input.decode({"dtype": "f32", "shape": [3], "b64": f32_two})

        # Valid f32 and i32 still decode cleanly.
        self.assertEqual(list(oracle_input.decode({"dtype": "f32", "shape": [2], "b64": f32_two})), [1.0, 2.0])
        i32_two = base64.b64encode(struct.pack("<2i", 7, -3)).decode("ascii")
        self.assertEqual(list(oracle_input.decode({"dtype": "i32", "shape": [2], "b64": i32_two})), [7, -3])

    def test_failed_export_preserves_existing_model_bin_and_idx(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            bin_path = os.path.join(out_dir, "model.bin")
            idx_path = os.path.join(out_dir, "model.idx")
            orig_bin = struct.pack("<2f", 42.0, 99.0)
            orig_idx = "t o/prev 0 2\n"
            with open(bin_path, "wb") as f:
                f.write(orig_bin)
            with open(idx_path, "w") as f:
                f.write(orig_idx)

            dump_path = os.path.join(tmp, "dump.json")
            bad_dump = {
                "stages": {
                    "first": [1.0, 2.0],
                    "second": {"dtype": "f64", "shape": [1], "b64": base64.b64encode(struct.pack("<d", 1.5)).decode("ascii")},
                }
            }
            with open(dump_path, "w") as f:
                json.dump(bad_dump, f)

            with mock.patch.object(sys, "argv", ["oracle_input.py", dump_path, out_dir]):
                with self.assertRaises(ValueError):
                    oracle_input.main()

            self.assertEqual(open(bin_path, "rb").read(), orig_bin)
            self.assertEqual(open(idx_path).read(), orig_idx)
            self.assertFalse(os.path.exists(os.path.join(out_dir, "model.bin.tmp")))
            self.assertFalse(os.path.exists(os.path.join(out_dir, "model.idx.tmp")))


if __name__ == "__main__":
    unittest.main()
