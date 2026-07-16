#!/usr/bin/env python3
"""
Generate the HTCondor `queue ... from` args file for the SCMR chunk-size sweep.

Each output line is:  <circuit.qasm> <runner.py flags...>
and is consumed by scmr.sub via `queue Program, args from scmr.args`, where
HTCondor assigns the first whitespace token to $(Program) and the remainder to
$(args).

Experiment: tune the *chunk size* (cx/t/tdg gates per chunk) rather than a fixed
chunk count, deriving the count per circuit as

    chunks = ceil(cx_t_tdg_gates / chunk_size)

Sweeping a fixed set of chunk *sizes* holds the hypothesised-optimal quantity
constant across circuits and lets the count scale per circuit. chunks=1 (the whole
circuit) is always included as the quality ceiling.

NOTE: the compiler physically splits a circuit into `--chunks` contiguous pieces
*by depth* (solver/src/utils.rs::chunk_circuit divides the layer list evenly), so
"gates per chunk" is an average, not exact, and the count can't exceed the layer
depth (beyond that chunks would be empty) -- we clamp chunks <= depth.

Circuits are read from ../circuits (override with --circuit-dir). Pass --min-size /
--max-size to keep only circuits whose size (number of cx, t, tdg gates) is in that
inclusive range -- the same metric used for the chunk math. depth (qc.depth()) is
only used to clamp the count; both come from one load.

Per (kept) circuit the sweep is:
    {test-compact} x {chunk sizes -> chunk counts} x {RECONCILES} x {SEEDS}
Each run records its chunk *count* in the output JSON; recover the chunk size in
analysis as chunk_size ~= full_depth / chunks.
"""

import argparse
import math
import os

from qiskit import qasm2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CIRCUIT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "circuits"))
ARCHS = ["test-compact"]

# --- experiment knobs -------------------------------------------------------
# Target chunk sizes in cx/t/tdg GATES. Per circuit, chunks = ceil(gates/size),
# clamped to [1, depth]. Small sizes -> many chunks (fast, more seams); large
# sizes -> few chunks (slow, higher quality).
CHUNK_SIZES = [100, 500, 1000, 2000, 3000]
# Reconcile strategy(ies) for the chunked runs. Fixed to one to bound job count;
# add "reversal" / "sabre" here to sweep it too.
RECONCILES = ["reversal-compressed"]
# Seeds per configuration (>1 gives error bars; the solver is not deterministic).
SEEDS = [1]
# Always include the whole-circuit (chunks=1) baseline as the quality ceiling.
INCLUDE_WHOLE_CIRCUIT_BASELINE = True
# Upper bound on chunk count: a small chunk size on a huge circuit can otherwise
# ask for tens of thousands of 1-layer chunks (the degenerate low-quality extreme,
# and a runtime hog). ~10x the 40-core budget keeps the tiny-chunk end meaningful.
MAX_CHUNKS = 128
# ---------------------------------------------------------------------------

OUT = "scmr.args"

# Size == number of these gates in the original circuit (used only for filtering).
_SIZE_GATES = {"cx", "t", "tdg"}


def _counts_toward_size(instr):
    """True for cx / t / tdg instructions (robust across qiskit versions)."""
    op = getattr(instr, "operation", None)
    if op is None and isinstance(instr, (tuple, list)):
        op = instr[0]
    return getattr(op, "name", None) in _SIZE_GATES


def circuit_metrics(path):
    """Return (size, depth): cx/t/tdg gate count for filtering, and full layer
    depth for computing chunk counts. One load per circuit."""
    qc = qasm2.load(path, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    return qc.size(filter_function=_counts_toward_size), qc.depth()


def chunk_counts_for(gates, depth):
    """Per-circuit chunk counts realising the swept chunk sizes (deduped).

    chunks = ceil(cx_t_tdg_gates / chunk_size), clamped to [1, depth].
    """
    cap = min(depth, MAX_CHUNKS)
    counts = set()
    for chunk_size in CHUNK_SIZES:
        counts.add(max(1, min(cap, math.ceil(gates / chunk_size))))
    if INCLUDE_WHOLE_CIRCUIT_BASELINE:
        counts.add(1)
    return sorted(counts)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--circuit-dir", default=DEFAULT_CIRCUIT_DIR,
                        help="directory of .qasm circuits (default: %(default)s)")
    parser.add_argument("--min-size", type=int, default=None,
                        help="keep only circuits whose size (cx/t/tdg gate count) "
                             "is >= this value")
    parser.add_argument("--max-size", type=int, default=None,
                        help="keep only circuits whose size (cx/t/tdg gate count) "
                             "is <= this value")
    parser.add_argument("--out", default=OUT,
                        help="output args file (default: %(default)s)")
    args = parser.parse_args()

    lo = args.min_size if args.min_size is not None else float("-inf")
    hi = args.max_size if args.max_size is not None else float("inf")
    filtering = args.min_size is not None or args.max_size is not None

    all_circuits = sorted(
        f for f in os.listdir(args.circuit_dir) if f.endswith(".qasm")
    )

    n = 0
    kept = 0
    min_chunks = math.inf
    max_chunks = 0
    with open(args.out, "w") as out:
        for circuit in all_circuits:
            size, depth = circuit_metrics(os.path.join(args.circuit_dir, circuit))
            if size < lo or size > hi:
                continue
            kept += 1
            counts = chunk_counts_for(size, depth)
            min_chunks = min(min_chunks, counts[0])
            max_chunks = max(max_chunks, counts[-1])
            for arch in ARCHS:
                for chunks in counts:
                    for reconcile in RECONCILES:
                        for seed in SEEDS:
                            flags = (
                                f"--arch {arch} --mode chunked "
                                f"--chunks {chunks} --reconcile {reconcile} "
                                f"--seed {seed}"
                            )
                            out.write(f"{circuit} {flags}\n")
                            n += 1

    scope = (f"{args.min_size if args.min_size is not None else 0} <= size <= "
             f"{args.max_size if args.max_size is not None else 'inf'}") if filtering \
        else "no size filter"
    print(f"kept {kept}/{len(all_circuits)} circuits ({scope}) from {args.circuit_dir}")
    print(f"chunk sizes {CHUNK_SIZES} -> per-circuit chunk counts in "
          f"[{min_chunks}, {max_chunks}]")
    per_circ = n / kept if kept else 0
    print(f"wrote {n} job lines to {args.out} "
          f"({kept} circuits x {len(RECONCILES)} reconcile x {len(SEEDS)} seeds "
          f"x per-circuit chunk counts; avg {per_circ:.1f} jobs/circuit)")


if __name__ == "__main__":
    main()
