"""Flow-size distribution (packets per flow) of the real batch and of the
synthetic inputs, as complementary cumulative distributions for the report.

    python python/flow_sizes.py ../data/mawi_60s.pkt > ../results/flow_sizes.json
"""
import json
import sys

import numpy as np

import flowlib


def ccdf(sizes):
    """Fraction of flows with at least k packets, at log-spaced k."""
    s = np.sort(sizes)
    ks = np.unique(np.round(np.logspace(0, np.log10(s[-1]), 60)).astype(np.int64))
    frac = 1.0 - np.searchsorted(s, ks, side="left") / len(s)
    return {"k": ks.tolist(), "ccdf": frac.tolist(), "flows": int(len(s)), "packets": int(s.sum()),
            "max": int(s[-1])}


out = {}
for path in sys.argv[1:]:
    recs, _, _, _ = flowlib.extract(flowlib.read_pkt(path), "omp-part")
    out["real, 60 s"] = ccdf(recs["n"].astype(np.int64))
for s in (0.0, 1.0, 1.5):
    recs, _, _, _ = flowlib.extract(flowlib.generate(1 << 24, 1 << 20, s, 1), "omp-part")
    out["synthetic, s = %g" % s] = ccdf(recs["n"].astype(np.int64))
json.dump(out, sys.stdout)
print()
