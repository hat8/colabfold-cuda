#!/usr/bin/env python3
"""Build and run the standalone C++ regression for AF3_COV loading & setup without CUDA.

Run from the repository root. Uses a temporary directory under the checkout by default
unless --build-dir is set. Use --revision HEAD to reproduce failures on unpatched HEAD.
"""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def extract(common):
    def span(source, start, end):
        i = source.index(start)
        j = source.index(end, i)
        return source[i:j]

    sites = span(common, "inline constexpr int COV_R", "__global__ void covRoundK(")
    setup = span(common, "struct CovTmp {", "inline LF_TLS int COV_BLOCK")
    setup, count = re.subn(r"covRoundK<<<[^\n]*?>>>", "covRoundK", setup)
    if count != 1:
        raise ValueError(f"Expected exactly one covRoundK launch, got {count}")
    return sites + setup


def run_in(build_dir: Path, src: str, emit_only: bool) -> int:
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "cov-source.inc").write_text(extract(src))
    if emit_only:
        return 0
    binary = (build_dir / "test_cov").resolve()
    compile_env = dict(os.environ, TMPDIR=str(build_dir.resolve()))
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
         "-I" + str(build_dir), "dev/opus/test_cov.cpp", "-o", str(binary)],
        check=True, env=compile_env,
    )
    return subprocess.run([str(binary), str(build_dir)]).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Read af3/src/common.cuh from a local git revision")
    parser.add_argument("--build-dir", type=Path, help="Optional relative directory for generated files")
    parser.add_argument("--emit-only", action="store_true", help="Only emit the extracted header")
    args = parser.parse_args()
    if args.build_dir is not None and (args.build_dir.is_absolute() or ".." in args.build_dir.parts):
        parser.error("Use a relative build directory inside the checkout")
    if args.emit_only and args.build_dir is None:
        parser.error("--emit-only requires --build-dir")

    path = "af3/src/common.cuh"
    src = (
        subprocess.check_output(["git", "show", args.revision + ":" + path], universal_newlines=True)
        if args.revision else Path(path).read_text()
    )
    if args.build_dir is not None:
        return run_in(args.build_dir, src, args.emit_only)
    with tempfile.TemporaryDirectory(prefix=".cov-test-", dir=Path.cwd(), ignore_cleanup_errors=True) as tmp:
        return run_in(Path(tmp), src, False)


if __name__ == "__main__":
    raise SystemExit(main())
