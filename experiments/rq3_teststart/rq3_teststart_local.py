"""Local part of EXPERIMENT_PLAN_rq3_teststart.md: state robustness against the archived pipeline-state runs, and the
placebo cross-evaluation on the test-start seed files.
Usage: python rq3_teststart_local.py <dataset> <teststart_results_dir> <out_dir>
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "repo" / "src"), str(HERE)]
import robust_criterion as rc  # noqa: E402
import rq3_teststart as rt3  # noqa: E402

ds, ts_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
PIPE = {"kuairec": {"rid": HERE / "results_robust_kuairec_v1/rid/seeds", "cat": HERE / "dl_catref_kuairec/results/kuairec/cat/seeds",
                    "perm": HERE / "dl_placebo_kuairec/results/kuairec/perm/seeds",
                    "gauss": HERE / "dl_placebo_kuairec/results/kuairec/gauss/seeds"},
        "kuairand": {"rid": HERE / "results_robust_kuairand_v1/rid/seeds", "tags": HERE / "results_robust_kuairand_v1/tag/seeds",
                     "perm": HERE / "dl_placebo_kuairand/perm/seeds", "gauss": HERE / "dl_placebo_kuairand/gauss/seeds"}}[ds]


def load(d):
    return pd.concat([pd.read_csv(f) for f in sorted(Path(d).glob("seed_*.csv.gz"))], ignore_index=True)


rep = {"dataset": ds}
for name, pdir in PIPE.items():
    ts = pd.read_csv(ts_dir / name / "primary_contrasts.csv")
    pipe = rc.contrasts(load(pdir), rt3.FAMILY, n_draws=10_000)
    pipe.to_csv(out / f"pipeline_{name}_contrasts.csv", index=False)
    rep[name] = {"state": rt3.state_robustness(ts, pipe),
                 "teststart": ts[["contrast", "measure", "effect", "ci_low", "ci_high", "holm_tail"]].round(5).to_dict(orient="records"),
                 "pipeline": pipe[["contrast", "measure", "effect", "ci_low", "ci_high"]].round(5).to_dict(orient="records")}
    n = sum(r["verdict"] == "state-robust" for r in rep[name]["state"])
    print(name, f"state-robust {n}/{len(rep[name]['state'])}")
    for r in rep[name]["state"]:
        print("  ", r["contrast"], r["measure"], round(r["pipeline"], 4), "->", round(r["teststart"], 4), r["verdict"])
(out / "rq3_teststart_local.json").write_text(json.dumps(rep, indent=1, default=float))
subprocess.run([sys.executable, str(HERE / "repo/experiments/placebo/cross_eval.py"), str(ts_dir / "rid" / "seeds"), str(ts_dir),
                str(out / "cross_eval")], check=True, cwd=str(HERE),
               env=dict(__import__("os").environ, PYTHONPATH=str(HERE / "repo" / "src") + ";" + str(HERE)))
