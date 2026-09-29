#!/usr/bin/env python
"""
Generate the full benchmark suite: seven generated families, three sizes
each, three seeds per size.  Written for the defence-robustness argument:
the point is structural diversity across families, not more rows of the
same family.

    python gen_families.py                 # everything, into instances_all/
    python gen_families.py --families netgen8,transport
    python gen_families.py --seeds 13502460

Families
    netgen8    m = 8n,  supply 1000/source        the reference profile
    netgen_sr  m ~ n*sqrt(n)                      dense
    netgen_lo8 m = 8n,  supply 10/source          loosely constrained
    netgen_deg n = 4096, degree 2/8/32            density sweep
    netgen_sp  m = 2n                             very sparse
    transport  no transshipment nodes             bipartite topology
    gridgen    two-way grid via grid_generate     grid topology

Not generated here (fixed files already on disk):
    grid   -- Instances/goto/grid*.min      4-connected grid, one src/sink
    goto   -- instances_benchmark/goto_*    generator source unavailable
"""
import argparse
import math
import os
import sys

SEEDS = [13502460, 271828, 42]
OUT = "instances_all"


def netgen(fname, seed, n, m, supply_per_source, srcs=None):
    from pynetgen import netgen_generate
    st = srcs if srcs is not None else int(math.sqrt(n))
    netgen_generate(
        seed=seed, nodes=n, sources=st, sinks=st, density=m,
        mincost=1, maxcost=10000, supply=supply_per_source * st,
        tsources=0, tsinks=0, hicost=0, capacitated=100,
        mincap=1, maxcap=1000, rng=0, type=0, fname=fname)


def gridgen(fname, seed, rows, cols):
    from pynetgen import grid_generate
    grid_generate(
        seed=seed, rows=rows, columns=cols, skeleton=1, diagonal=1,
        reverse=0, wrap=0, mincost=1, maxcost=10000,
        supply=1000 * rows, hicost=0, capacitated=100,
        mincap=1, maxcap=1000, rng=0, type=0, fname=fname)


def build(fam, seed):
    """Return a list of (filename, callable) for one family and seed."""
    jobs = []
    tag = "s%d" % seed
    if fam == "netgen8":
        for n in (1024, 4096, 16384):
            jobs.append(("netgen8_n%d_%s.min" % (n, tag),
                         lambda f, n=n: netgen(f, seed, n, 8 * n, 1000)))
    elif fam == "netgen_sr":
        for n, m in ((1024, 32768), (2048, 92160), (4096, 262144)):
            jobs.append(("netgen_sr_n%d_%s.min" % (n, tag),
                         lambda f, n=n, m=m: netgen(f, seed, n, m, 1000)))
    elif fam == "netgen_lo8":
        for n in (1024, 4096, 16384):
            jobs.append(("netgen_lo8_n%d_%s.min" % (n, tag),
                         lambda f, n=n: netgen(f, seed, n, 8 * n, 10)))
    elif fam == "netgen_deg":
        for d in (2, 8, 32):
            jobs.append(("netgen_deg_n4096_d%d_%s.min" % (d, tag),
                         lambda f, d=d: netgen(f, seed, 4096, 4096 * d, 1000)))
    elif fam == "netgen_sp":
        for n in (4096, 16384, 65536):
            jobs.append(("netgen_sp_n%d_%s.min" % (n, tag),
                         lambda f, n=n: netgen(f, seed, n, 2 * n, 1000)))
    elif fam == "transport":
        # Many terminals rather than the sqrt(n) of the other families:
        # n/16 sources and n/16 sinks.  netgen needs density >= 512*sources
        # to build its skeleton, which fixes m = 32n at this terminal count.
        for n in (1024, 2048, 4096):
            jobs.append(("transport_n%d_%s.min" % (n, tag),
                         lambda f, n=n: netgen(f, seed, n, 32 * n, 1000,
                                               srcs=n // 16)))
    elif fam == "gridgen":
        for r in (32, 64, 128):
            jobs.append(("gridgen_%dx%d_%s.min" % (r, r, tag),
                         lambda f, r=r: gridgen(f, seed, r, r)))
    else:
        raise SystemExit("unknown family: " + fam)
    return jobs


ALL = ["netgen8", "netgen_sr", "netgen_lo8", "netgen_deg",
       "netgen_sp", "transport", "gridgen"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(ALL))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    fams = [f.strip() for f in a.families.split(",") if f.strip()]
    seeds = [int(s) for s in a.seeds.split(",")]

    made = skipped = failed = 0
    for fam in fams:
        for seed in seeds:
            for name, fn in build(fam, seed):
                path = os.path.join(a.out, name)
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    skipped += 1
                    continue
                try:
                    fn(path)
                    made += 1
                    print("  %-40s ok" % name)
                except Exception as e:
                    failed += 1
                    print("  %-40s FAILED %s" % (name, e), file=sys.stderr)
    print("\ngenerated %d, skipped %d existing, %d failed"
          % (made, skipped, failed))
