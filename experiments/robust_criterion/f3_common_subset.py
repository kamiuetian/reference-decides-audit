import sys, glob, pandas as pd
sys.path.insert(0, '.')
import robust_criterion as rc
rows = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results_robust_kuairand_v1/tag/seeds/seed_*.csv.gz'))], ignore_index=True)
arms = ['BC', 'IQL', 'PU', 'G-conf', 'G-acc']
rows = rows[rows.arm.isin(arms)].copy()
ok = rows.pivot_table(index=['seed', 'user_id'], columns='arm', values='r_tau', aggfunc='first').notna().all(axis=1)
print('pairs with r_tau defined for all arms:', ok.sum(), 'of', len(ok), f'({ok.mean():.3f})')
keep = set(ok[ok].index)
mask = [(s, u) in keep for s, u in zip(rows.seed, rows.user_id)]
sub = rows[mask]
fam = ((("PU", "G-conf"), ("own", "c_b", "r_tau", "ndcg@10")), (("PU", "G-acc"), ("own", "c_b", "r_tau")), (("IQL", "BC"), ("own", "c_b", "r_tau")))
print(rc.contrasts(sub, fam, n_draws=10000).round(4).to_string())
print(sub.groupby('arm')[['own', 'c_b', 'r_tau', 'ndcg@10']].mean().round(4))
