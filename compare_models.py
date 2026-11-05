#!/usr/bin/env python3
"""
Compare the two Gurobi formulations of iqcp/gurobi_model.py on the benchmark
instances, before re-running the solver comparison:

  basic : the model of Appendix A (one big-M for the whole tree,
          c~ * w = sigma in both settings -> nonconvex MIQCP)
  tight : big-M of its own for every constraint, and c~ * w >= sigma
          (convex cone) in the augmentation setting -> convex MISOCP

Both must give the same optimum as our algorithms; the script reports times
and every disagreement.  PyCharm: right-click compare_models.py -> Run.
Results: COMPARE_MODELS.txt (summary) and results/compare_models.jsonl.
"""
import json
import os
import sys
from statistics import mean, median

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ============================================================== SETTINGS
SIZES = [500, 1000, 2000, 5000]
FAMILIES = ["rrt", "cat", "rrt-hc", "cat-hc"]
SEEDS = [0, 1]            # instances per family and size (same as the benchmark)
TIME_LIMIT = 30           # seconds per Gurobi run
# ======================================================================

from iqcp.instance import generate, INF           # noqa: E402
from iqcp.gurobi_model import solve_gurobi        # noqa: E402
import run_bench                                  # noqa: E402

OUT = os.path.join(HERE, "results", "compare_models.jsonl")


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                r = json.loads(line)
                done.add((r["family"], r["n"], r["seed"], r["setting"], r["formulation"]))
            except json.JSONDecodeError:
                pass
    for n in SIZES:
        for fam in FAMILIES:
            for seed in SEEDS:
                inst = generate(fam, n, seed)
                for setting in ("reduction", "augmentation"):
                    ours = None
                    for form in ("basic", "tight"):
                        if (fam, n, seed, setting, form) in done:
                            continue
                        if ours is None:
                            ours, _, _ = run_bench._alg_solve(inst, setting)
                        r = solve_gurobi(inst, setting, time_limit=TIME_LIMIT, formulation=form)
                        rec = dict(family=fam, n=n, seed=seed, setting=setting, formulation=form,
                                   ours=None if ours == INF else ours, status=r["status"],
                                   obj=None if r["obj"] == INF else r["obj"], time=r["time"],
                                   gap=None if r["gap"] == INF else r["gap"], nodes=r["nodes"])
                        with open(OUT, "a") as f:
                            f.write(json.dumps(rec, default=float) + "\n")
                        print(f"{setting:12s} n={n:5d} {fam:7s} seed={seed} {form:5s} "
                              f"{r['status']:10s} time={r['time']:7.2f}s obj={rec['obj']} ours={rec['ours']}",
                              flush=True)
    summary()


def summary():
    recs = [json.loads(l) for l in open(OUT) if l.strip()]
    lines = ["COMPARISON OF THE GUROBI FORMULATIONS (time limit %d s)" % TIME_LIMIT, "",
             "setting       n     | basic: solved  mean[s] median[s] | tight: solved  mean[s] median[s] | speed-up (median, both solved)"]
    bad = []
    for setting in ("reduction", "augmentation"):
        for n in sorted({r["n"] for r in recs}):
            row = {}
            for form in ("basic", "tight"):
                R = [r for r in recs if r["setting"] == setting and r["n"] == n and r["formulation"] == form]
                sol = [r for r in R if r["status"] in ("optimal", "infeasible")]
                row[form] = (R, sol)
                for r in sol:
                    if r["status"] == "infeasible" and r["ours"] is not None:
                        bad.append(r)
                    if r["status"] == "optimal" and (r["ours"] is None or rel(r["obj"], r["ours"]) > 1e-5):
                        bad.append(r)
            key = lambda r: (r["family"], r["seed"])
            tb = {key(r): r["time"] for r in row["basic"][1]}
            tt = {key(r): r["time"] for r in row["tight"][1]}
            sp = [tb[k] / max(tt[k], 1e-9) for k in tb if k in tt]
            def cell(form):
                R, sol = row[form]
                if not R:
                    return "   --                       "
                ts = [r["time"] for r in sol]
                return (f"   {len(sol):2d}/{len(R):2d}   {mean(ts) if ts else float('nan'):7.2f}  "
                        f"{median(ts) if ts else float('nan'):7.2f}  ")
            lines.append(f"{setting:12s} {n:5d}  |{cell('basic')}|{cell('tight')}|  "
                         + (f"{median(sp):.2f}x" if sp else "--"))
    lines += ["", "DISAGREEMENTS WITH OUR ALGORITHMS: %d" % len(bad)]
    for r in bad:
        lines.append(f"  {r['setting']} n={r['n']} {r['family']} seed={r['seed']} {r['formulation']}: "
                     f"gurobi={r['obj']} ({r['status']}) ours={r['ours']}")
    txt = "\n".join(lines) + "\n"
    print("\n" + txt)
    with open(os.path.join(HERE, "COMPARE_MODELS.txt"), "w") as f:
        f.write(txt)


if __name__ == "__main__":
    main()
