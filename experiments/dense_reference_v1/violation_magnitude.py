"""Size of per-user violations for Part B arms (paper: 'The violations are not marginal').

Usage: python violation_magnitude.py <dir with partB_seeds/*.csv.gz>
"""
import glob, sys
import pandas as pd

d = pd.concat(pd.read_csv(f) for f in glob.glob(sys.argv[1] + "/partB_seeds/*.csv.gz"))
d["excess"] = d.avg_conflict - d.bc_avg_conflict
for arm in ["IQL", "G-conf", "G-acc", "PU"]:
    x = d[d.arm == arm]
    v = x[x.excess > 1e-12].excess
    print(f"{arm:7s} n={len(x)} viol={(x.excess > 1e-12).mean():.3f} "
          f">0.01={(x.excess > 0.01).mean():.3f} >0.05={(x.excess > 0.05).mean():.3f} "
          f"median_excess={v.median():.4f} p90={v.quantile(.9):.4f}")
