#!/usr/bin/env python3
"""
Drive the SCMR `run-scir` solver for one (circuit, arch, config) job on CHTC.

This is the SCMR analog of the qmrl `runner.py` in ../chtc-example. Instead of
calling a Python solver (wisq), it invokes the compiled Rust binary `run-scir`
the same way ../bench.py does, and records the parallel depth (reported as
`cost`, matching bench.py's `--depth` metric), the raw sequential cost, and the
wall-clock time.

Output: results_<circuit>/<config>-<run_id>.json           (metadata)
        results_<circuit>/<config>-solution-<run_id>.json  (full SCIR solution)
where <config> is derived from the arch/mode/chunks/reconcile args, mirroring how
../chtc-example/runner.py names its output after args.solver.

Note on verification: `run-scir --check` validates the *sequential* solution,
but it runs after `--depth` compression and so cannot be combined with `--depth`
(the compressed form is not a valid sequential schedule). The solver is also not
fully deterministic under a fixed seed (the seed only fixes the initial map), so
a separate `--check` pass would validate a *different* solution than the one we
report. We therefore match bench.py: `--depth` only. Pass `--verify` to run an
extra standalone `--check` pass that sanity-checks the solver on this circuit
(records `verify_passed`; does not re-verify the reported solution).
"""

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import time


DONE_RE = re.compile(r"done\s+steps=(\d+)\s+cost=([0-9.]+)")
DEPTH_RE = re.compile(r"depth=(\d+)")


def parse_stderr(text):
    """Pull raw cost / step count and parallel depth out of run-scir's stderr."""
    raw_cost = raw_steps = depth = None
    for line in text.splitlines():
        line = line.strip()
        m = DONE_RE.search(line)
        if m:
            raw_steps = int(m.group(1))
            raw_cost = float(m.group(2))
            continue
        m = DEPTH_RE.fullmatch(line)
        if m:
            depth = int(m.group(1))
    return raw_cost, raw_steps, depth


def run_scir(bin_path, circuit, arch, mode, chunks, reconcile, seed, timeout,
             extra_flags, out_json):
    cmd = [bin_path, circuit, arch, mode]
    if chunks is not None:
        cmd += ["--chunks", str(chunks)]
    if reconcile is not None:
        cmd += ["--reconcile", reconcile]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    cmd += extra_flags
    if out_json is not None:
        cmd += ["--output", out_json]

    print("running:", " ".join(cmd), flush=True)
    start = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        timed_out = True
        stdout = e.stdout or ""
        stderr = e.stderr or ""
        code = None
    elapsed = time.perf_counter() - start
    # run-scir logs progress to stderr; surface the tail for debugging.
    print(stderr[-2000:], flush=True)
    return {
        "elapsed": elapsed,
        "stdout": stdout,
        "stderr": stderr,
        "returncode": code,
        "timed_out": timed_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("circuit", help="path to the .qasm circuit (transferred into cwd)")
    parser.add_argument("--arch", required=True,
                        choices=["compact", "test-compact", "square-sparse"])
    parser.add_argument("--mode", default="chunked",
                        choices=["onepass", "parallel", "joint-optimize-par",
                                 "chunked", "chunked-alternating"])
    parser.add_argument("--chunks", type=int, default=None)
    parser.add_argument("--reconcile", default=None,
                        choices=["reversal", "reversal-compressed", "maps", "sabre"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("-rid", "--run_id", default="0",
                        help="ID to uniquely identify this run")
    parser.add_argument("-to", "--timeout", type=int, default=3600,
                        help="maximum run time in seconds")
    parser.add_argument("--bin", default="run-scir",
                        help="path to (or name on PATH of) the run-scir binary")
    parser.add_argument("--verify", action="store_true",
                        help="run an extra standalone --check pass (sanity check only)")
    args = parser.parse_args()

    # A solver-like identifier for output filenames, derived from the config
    # (analogous to args.solver in ../chtc-example/runner.py).
    config = "-".join(str(p) for p in [
        "scmr", args.arch, args.mode,
        f"c{args.chunks}" if args.chunks is not None else None,
        args.reconcile,
    ] if p is not None)
    circ_base = os.path.basename(args.circuit)
    out_dir = f"results_{circ_base}"
    os.makedirs(out_dir, exist_ok=True)
    sol_path = os.path.join(out_dir, f"{config}-solution-{args.run_id}.json")

    result = run_scir(
        bin_path=args.bin, circuit=args.circuit, arch=args.arch, mode=args.mode,
        chunks=args.chunks, reconcile=args.reconcile, seed=args.seed,
        timeout=args.timeout, extra_flags=["--depth"], out_json=sol_path,
    )

    sol_json = None
    if os.path.exists(sol_path):
        with open(sol_path) as f:
            sol_json = json.load(f)

    cost = sol_json["cost"] if sol_json else None
    pre_compress_depth = sol_json.get("pre_compress_depth") if sol_json else None

    data = {
        # config echo
        "circuit": circ_base,
        "arch": args.arch,
        "mode": args.mode,
        "chunks": args.chunks,
        "reconcile": args.reconcile,
        "seed": args.seed,
        "config": config,
        "run_id": args.run_id,
        "timeout": args.timeout,
        # results
        "time": result["elapsed"],
        "timed_out": result["timed_out"],
        "returncode": result["returncode"],
        "cost": cost,
        "pre_compress_depth": pre_compress_depth,
    }

    if result["timed_out"]:
        print(f"run-scir timed out after {args.timeout}s", flush=True)
    elif result["returncode"] not in (0, None):
        print(f"run-scir exited non-zero: {result['returncode']}", flush=True)

    # Optional standalone verification pass (different solution than reported).
    if args.verify and not result["timed_out"]:
        check = run_scir(
            bin_path=args.bin, circuit=args.circuit, arch=args.arch, mode=args.mode,
            chunks=args.chunks, reconcile=args.reconcile, seed=args.seed,
            timeout=args.timeout, extra_flags=["--check"], out_json=None,
        )
        data["verify_passed"] = (check["returncode"] == 0
                                 and "check passed" in check["stderr"])

    meta_path = os.path.join(out_dir, f"{config}-{args.run_id}.json")
    with open(meta_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {meta_path}: cost={cost} pre_compress_depth={pre_compress_depth} "
          f"time={result['elapsed']:.2f}s", flush=True)

    # Gzip the (potentially large) solution file so it's cheap to transfer back.
    # compresslevel=9 matches `gzip -9` (maximum compression).
    if os.path.exists(sol_path):
        gz_path = sol_path + ".gz"
        with open(sol_path, "rb") as f_in, \
                gzip.open(gz_path, "wb", compresslevel=9) as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(sol_path)
        print(f"compressed solution: {gz_path}", flush=True)


if __name__ == "__main__":
    main()
