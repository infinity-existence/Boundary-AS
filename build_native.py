"""Build strictly ordered floating-point kernels; no package installations."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import sysconfig
import time
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Also rebuild the four reference libraries (automatic on Linux)")
    args = parser.parse_args()
    native = HERE / "native"
    native.mkdir(exist_ok=True)
    cc, cxx = os.environ.get("CC", "gcc"), os.environ.get("CXX", "g++")
    includes = ["-I" + sysconfig.get_path("include"), "-I" + np.get_include()]
    strict = ["-shared", "-O3", "-fno-fast-math", "-ffp-contract=off"]
    if os.name != "nt":
        strict.append("-fPIC")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    py_link = []
    if os.name == "nt":
        py_link = ["-L" + str(Path(sys.base_prefix) / "libs"),
                   "-lpython" + str(sys.version_info.major) + str(sys.version_info.minor)]
    jobs = []
    if args.all or os.name != "nt":
        jobs += [
            ("_domirank_loop", cc, strict + includes + ["native/src/domirank_loop_native.c"] + py_link,
             "native/_domirank_loop" + suffix),
            ("_domirank_batch", cc, strict + ["-mavx2"] + includes + ["native/src/domirank_batch_native.c"] + py_link,
             "native/_domirank_batch" + suffix),
            ("reverse_lcc", cc, strict + ["native/src/reverse_lcc_native.c"],
             "native/reverse_lcc." + ("dll" if os.name == "nt" else "so")),
            ("greedy_cnm", cxx, strict + ["-std=c++17", "native/src/greedy_native.cpp"],
             "native/greedy_cnm." + ("dll" if os.name == "nt" else "so")),
        ]
    jobs.append(("_domirank_unit_batch", cc, strict + ["-mavx2"] + includes +
                 ["native/src/domirank_unit_batch_native.c"] + py_link,
                 "native/_domirank_unit_batch" + suffix))
    records = []
    for name, compiler, flags, target in jobs:
        command = [compiler, *flags, "-o", target]
        start = time.perf_counter()
        proc = subprocess.run(command, cwd=HERE, capture_output=True, text=True, timeout=600)
        log_path = HERE / ("build_" + name + ".log")
        output = proc.stdout + proc.stderr
        if output or proc.returncode:
            log_path.write_text(
                output or f"Compiler exited with code {proc.returncode} without output.\n",
                encoding="utf-8")
        else:
            log_path.unlink(missing_ok=True)
        if proc.returncode:
            raise RuntimeError(f"Build failed: {name}; see build_{name}.log")
        file = HERE / target
        records.append(dict(name=name, command=command, target=target,
            seconds=time.perf_counter() - start,
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(), bytes=file.stat().st_size))
        print("BUILT " + target, flush=True)
    metadata = dict(status="complete", python=sys.version, platform=platform.platform(),
        numpy=np.__version__, fastmath=False, fma_contract=False, avx2_required=True,
        reference_libraries_rebuilt=bool(args.all or os.name != "nt"), builds=records)
    (HERE / ("build_windows.json" if os.name == "nt" else "build_linux.json")).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
