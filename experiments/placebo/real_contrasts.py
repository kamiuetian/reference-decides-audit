import sys, glob
import pandas as pd
import robust_criterion as rc

ds_dir = sys.argv[1]  # e.g. results_robust_kuairec_v1/rid
out = sys.argv[2]
FAM = ((("PU", "G-conf"), ("own", "c_b", "r_tau", "ndcg@10")), (("PU", "G-acc"), ("own", "c_b", "r_tau", "ndcg@10")))
files = sorted(glob.glob(ds_dir + "/seeds/seed_*.csv.gz"))
print(len(files), "seed files")
rows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
c = rc.contrasts(rows, FAM, n_draws=10000)
c.to_csv(out, index=False)
print(c.to_string())
