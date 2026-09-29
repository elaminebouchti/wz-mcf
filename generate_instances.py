"""
generate_instances.py -- reproduce the Kiraly-Kovacs NETGEN-8 benchmark family.

Specification (Kiraly & Kovacs, "Efficient implementations of minimum-cost
flow algorithms", Acta Univ. Sapientiae Informatica 4(1), 2012, Section 4.1):

    NETGEN-8 : m = 8n
               arc costs      uniform in [1, 10000]
               arc capacities uniform in [1, 1000]
               sources        ~ sqrt(n)
               sinks          ~ sqrt(n)
               total supply   = 1000 * sqrt(n)   (avg 1000 per supply node)
               sizes tested   n = 2^10, 2^12, 2^14, 2^16, 2^18, 2^20, 2^22

The paper does not publish its random seeds (it averages three instances per
size), so the seed is a free parameter here; 13502460 is netgen's classic
default and is used by default for reproducibility.

The remaining two dimacs netgen parameters are set to the standard convention:
hicost = 100 (all skeleton arcs at maximum cost) and capacitated = 100 (all
arcs capacitated).

Requires:  pip install pynetgen

Usage:
    python generate_instances.py                       # default size ladder
    python generate_instances.py --sizes 1024 4096 8192
    python generate_instances.py --seeds 13502460 271828 42
    python generate_instances.py --out instances --sizes 16384
"""

import argparse
import math
import os
import sys

# The ladder used for the thesis benchmark.  1024 / 4096 / 16384 are the
# n = 2^10 / 2^12 / 2^14 rows of the Kiraly-Kovacs table, the intermediate
# sizes fill in the region where the interior point methods cross over.
DEFAULT_SIZES = [1024, 2048, 4096, 5793, 8192, 11585, 16384]

# Approximate cost of one Wallacher-Zimmermann solve.
COST_HINT = {
    1024:  "~15 s",
    2048:  "~1 min",
    4096:  "~3.5 min",
    5793:  "~7 min",
    8192:  "~18 min",
    11585: "~40 min",
    16384: "> 1 h",
}


def build(n, seed, outdir, prefix):
    from pynetgen import netgen_generate

    st = int(math.sqrt(n))                 # sources = sinks = floor(sqrt(n))
    m = 8 * n                              # NETGEN-8
    fname = os.path.join(outdir, f"{prefix}_{n}.min")

    netgen_generate(
        seed=seed,
        nodes=n,
        sources=st,
        sinks=st,
        density=m,
        mincost=1,
        maxcost=10000,
        supply=1000 * st,
        tsources=0,
        tsinks=0,
        hicost=100,
        capacitated=100,
        mincap=1,
        maxcap=1000,
        fname=fname,
    )
    return fname, m


def main():
    ap = argparse.ArgumentParser(
        description="Generate the Kiraly-Kovacs NETGEN-8 instance family.")
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES,
                    help="node counts n (arcs are m = 8n)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[13502460],
                    help="random seeds; one instance is produced per (size, seed)")
    ap.add_argument("--out", default="instances",
                    help="output directory (default: instances)")
    ap.add_argument("--prefix", default="netgen8_kk",
                    help="file name prefix (default: netgen8_kk)")
    ap.add_argument("--force", action="store_true",
                    help="regenerate instances that already exist")
    args = ap.parse_args()

    try:
        import pynetgen  # noqa: F401
    except ImportError:
        sys.exit("pynetgen is not installed.  Run:  pip install pynetgen")

    os.makedirs(args.out, exist_ok=True)
    multi_seed = len(args.seeds) > 1

    for seed in args.seeds:
        for n in sorted(args.sizes):
            prefix = args.prefix if not multi_seed else f"{args.prefix}_s{seed}"
            fname = os.path.join(args.out, f"{prefix}_{n}.min")
            if os.path.exists(fname) and not args.force:
                print(f"exists, skipped : {fname}")
                continue
            hint = COST_HINT.get(n, "")
            print(f"generating n={n:>6}  m={8*n:>7}  seed={seed}"
                  f"{'   (W-Z solve ' + hint + ')' if hint else ''} ...",
                  end="", flush=True)
            try:
                built, m = build(n, seed, args.out, prefix)
            except Exception as exc:                      # noqa: BLE001
                print(f"  FAILED: {exc}")
                continue
            size_mb = os.path.getsize(built) / 1e6
            print(f"  -> {built}  ({size_mb:.1f} MB)")

    print("\nDone.  Run the benchmark with:")
    print(f"  ./benchmark.exe results/final.csv {args.out}/*.min "
          f"--solvers ns,wz,mrcfast")


if __name__ == "__main__":
    main()
