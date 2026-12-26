"""A dump_bioemu2.py dump (LocalFold's tools/oracle: af3-any-model's own BioEmu2 port, stage by stage) as an oracle
directory the native port loads beside its input (`cf-bioemu2 <input> --oracle=<dir>`): every stage as
`o/<stage>` in af3's model.idx/model.bin format, a scalar stage (each denoiser level's noise level) as `m o/<stage>`.

    python3 bioemu2/oracle_input.py <dump.json> <out dir>

A dump's array is {shape, dtype, b64}, little-endian float32 or int32 - written here as float32 either way, as
LocalFold's tools/bioemu2-dump.js and oracle_input.mjs did before this replaced them.
"""
import array
import base64
import json
import math
import os
import sys


def js_number(v):
    """A number as JavaScript prints it: 160 not 160.0, 1e-7 not 1e-07."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(v)
    if isinstance(v, int) or (v == v and abs(v) != float("inf") and v.is_integer() and abs(v) < 1e21):
        return str(int(v))
    text = repr(v)
    if "e" in text:
        mant, exp = text.split("e")
        text = f"{mant}e{'-' if exp.startswith('-') else '+'}{exp.lstrip('+-').lstrip('0') or '0'}"
    return text


def js_float_of(c):
    """Number() of one character, as Float32Array.from(<string>) takes it."""
    return float(c) if c.isdigit() else (0.0 if c.isspace() else float("nan"))


def decode(entry):
    dtype = entry.get("dtype")
    if dtype not in ("i32", "f32"):
        raise ValueError(f"unsupported oracle array dtype: {dtype!r}")
    raw = base64.b64decode(entry["b64"], validate=True)
    a = array.array("i" if dtype == "i32" else "f")
    if len(raw) % a.itemsize != 0:
        raise ValueError(f"oracle payload length {len(raw)} is not a multiple of {a.itemsize}")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    if "shape" in entry:
        shape = entry["shape"]
        if (not isinstance(shape, list)
                or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape)):
            raise ValueError(f"invalid oracle array shape: {shape!r}")
        expected = math.prod(shape) if shape else 1
        if len(a) != expected:
            raise ValueError(f"oracle payload length {len(a)} does not match shape {shape!r} ({expected})")
    return a


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: oracle_input.py <dump.json> <out dir>")
    dump_path, out = sys.argv[1:]
    with open(dump_path) as f:
        stages = json.load(f)["stages"]
    os.makedirs(out, exist_ok=True)
    lines, offset = [], 0
    bin_tmp = os.path.join(out, "model.bin.tmp")
    idx_tmp = os.path.join(out, "model.idx.tmp")
    try:
        with open(bin_tmp, "wb") as fd:
            for key, value in stages.items():
                if key.startswith(("feats.", "smiles.")) or key == "atom_keys":
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    lines.append(f"m o/{key} {js_number(value)}")
                    continue
                if isinstance(value, dict) and "b64" in value:
                    data = decode(value)
                elif isinstance(value, list):
                    data = array.array("f", value)
                elif isinstance(value, str):   # (a string has a length too: the reference wrote its characters' Number())
                    data = array.array("f", [js_float_of(c) for c in value])
                else:
                    continue
                if data.typecode != "f":
                    data = array.array("f", data)
                lines.append(f"t o/{key} {offset} {len(data)}")
                if sys.byteorder != "little":
                    data.byteswap()
                fd.write(data.tobytes())
                offset += len(data)
        with open(idx_tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(bin_tmp, os.path.join(out, "model.bin"))
        os.replace(idx_tmp, os.path.join(out, "model.idx"))
    except BaseException:
        for tmp_path in (bin_tmp, idx_tmp):
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        raise
    print(f"{len(lines)} oracle entries -> {out}")


if __name__ == "__main__":
    main()
