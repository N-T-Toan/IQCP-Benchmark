"""Paired augmentation benchmark. Run directly for a small test, --paper for 140 pairs.

Every pair consists of two instances built from the same random data: a restricted
one (ybar+ = 0 on T_2, as in the paper's runs) and a full one (ybar+ > 0 on T_2).
Lemma noT2cap says that both have the same optimal value and that every optimum of
the full instance leaves the capacities of T_2 unchanged.

Checks per pair
  agree            both Gurobi runs optimal, values agree with each other and with the
                   algorithm, and the full run spends (almost) nothing on T_2 capacities
  both_infeasible  both Gurobi runs and the algorithm report infeasibility
  bounds_ok        a run hit the time limit, but every available bound and incumbent
                   is consistent with the algorithm's value
  unresolved       nothing could be checked (no incumbent and no finite bound)
  review           some check failed: inspect the record
  error            an exception was raised (recorded, the run goes on)
"""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean
import traceback

from iqcp.instance import generate, paper_example
from iqcp.gurobi_model import solve_gurobi
from iqcp.algorithms import EPS_DEFAULT
from run_bench import _alg_solve, SOLVER_FAMILIES, SOLVER_SIZES

# PyCharm users can change this to True for the manuscript grid.
PAPER = False
ROOT = Path(__file__).resolve().parent / "results_t2"
MIP_GAP = 1e-6
REL_TOL = 1e-5           # screening tolerance for scaled differences
ABS_TOL = 1e-6


def pair(family, n, seed):
    def make(restricted):
        if family == "example":
            return paper_example("augmentation", restrict_t2=restricted)
        return generate(family, n, seed, restrict_t2=restricted)
    restricted, full = make(True), make(False)
    for field in ("n", "parent", "primary", "sigma", "l", "c", "xp", "ap", "bp",
                  "xm", "ym", "am", "bm"):
        if getattr(restricted, field) != getattr(full, field):
            raise ValueError("Mismatched instances: " + field)
    for v in range(1, full.n):
        expected = full.yp[v] if full.in_T1(v) else 0.0
        if restricted.yp[v] != expected:
            raise ValueError(f"Unexpected bound on edge {v}")
    if not any(full.yp[v] > 0 and not full.in_T1(v) for v in range(1, full.n)):
        raise ValueError("No positive T2 bounds. Check iqcp/instance.py.")
    return restricted, full


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def solve(family, n, seed, limit):
    restricted, full = pair(family, n, seed)
    obj, seconds, winner = _alg_solve(restricted, "augmentation")
    # The algorithms read ybar+ only on T_1, so the full instance must give the same value.
    obj_full = _alg_solve(full, "augmentation")[0]
    alg = dict(obj=obj, time=seconds, winner=winner if finite(obj) else None,
               status="feasible" if finite(obj) else "infeasible", obj_full=obj_full)

    def run(inst):
        return solve_gurobi(inst, "augmentation", time_limit=limit,
                            threads=1, formulation="basic", mip_gap=MIP_GAP)
    r, u = run(restricted), run(full)
    if r["t2_free"] != 0 or u["t2_free"] <= 0:
        raise RuntimeError("The two Gurobi models do not differ in T2 bounds.")
    rec = dict(family=family, n=n, seed=seed, limit=limit, eps=EPS_DEFAULT,
               proposed=alg, restricted=r, unrestricted=u, check="unresolved", reasons=[])
    reasons = rec["reasons"]
    scale = max([1.0] + [abs(x) for x in (obj, r["obj"], u["obj"]) if finite(x)])

    # 1. The algorithms must not depend on the bounds of T_2.
    if not ((obj == obj_full == math.inf) or
            (finite(obj) and finite(obj_full) and abs(obj - obj_full) <= ABS_TOL * scale)):
        reasons.append("algorithm value changes with the T2 bounds")

    # 2. Checks that hold for every incumbent and bound, optimal or not.
    #    proposed is feasible for both models, so obj >= OPT >= any Gurobi bound;
    #    proposed <= OPT + Lambda*eps, and OPT <= any incumbent (full: by Lemma noT2cap).
    bounds = [x["bound"] for x in (r, u) if finite(x.get("bound"))]
    incumbents = [x["obj"] for x in (r, u) if finite(x["obj"])]
    if finite(obj):
        if bounds and obj < max(bounds) - REL_TOL * scale:
            reasons.append("algorithm value below a Gurobi lower bound")
        if incumbents and obj > min(incumbents) + REL_TOL * scale:
            reasons.append("algorithm value above a Gurobi incumbent")
    elif incumbents:
        reasons.append("algorithm infeasible but Gurobi found a solution")
    for name, x in (("restricted", r), ("full", u)):
        if x["status"] == "infeasible" and finite(obj):
            reasons.append(f"algorithm feasible but the {name} model is infeasible")
    # cost spent on T_2 capacities can be removed (Lemma noT2cap): t2_cost <= obj - bound
    if finite(u["obj"]) and u.get("t2_cost") is not None:
        slack = u["obj"] - u["bound"] if finite(u.get("bound")) else math.inf
        if u["t2_cost"] > max(0.0, slack) + ABS_TOL * scale:
            reasons.append("full model spends more on T2 capacities than its gap allows")

    # 3. Classification.
    statuses = {r["status"], u["status"]}
    if r["status"] == u["status"] == "optimal":
        rec["solver_scaled_diff"] = abs(r["obj"] - u["obj"]) / scale
        rec["algorithm_scaled_diff"] = (abs(obj - u["obj"]) / scale if finite(obj) else math.inf)
        if max(rec["solver_scaled_diff"], rec["algorithm_scaled_diff"]) > REL_TOL:
            reasons.append("optimal values differ")
        rec["check"] = "review" if reasons else "agree"
    elif r["status"] == u["status"] == "infeasible":
        rec["check"] = "review" if reasons else "both_infeasible"
    elif statuses == {"infeasible", "optimal"}:
        reasons.append("restricted and full models disagree on feasibility")
        rec["check"] = "review"
    elif "infeasible" in statuses and incumbents:
        reasons.append("one model infeasible, the other has a solution")
        rec["check"] = "review"
    elif reasons:
        rec["check"] = "review"
    elif finite(obj) and (bounds or incumbents):
        rec["check"] = "bounds_ok"
    return clean(rec)


def summarize(folder, rows):
    lines = ["Augmentation | basic MIQCP | one thread",
             "Only pairs with two optimal statuses enter the time means (seconds).",
             "n   total  paired_opt  proposed  restricted  unrestricted  max_solver_diff  max_alg_diff"]
    solved = [r for r in rows if r["check"] != "error"]
    for n in sorted({r["n"] for r in rows}):
        group = [r for r in solved if r["n"] == n]
        ok = [r for r in group if r["restricted"]["status"] == r["unrestricted"]["status"] == "optimal"]
        times = [f"{mean(r[k]['time'] for r in ok):.6g}" if ok else "-"
                 for k in ("proposed", "restricted", "unrestricted")]
        diffs = []
        for k in ("solver_scaled_diff", "algorithm_scaled_diff"):
            vals = [r[k] for r in ok if r.get(k) is not None]
            diffs.append(f"{max(vals):.6g}" if vals else "-")
        total = sum(r["n"] == n for r in rows)
        lines.append("  ".join(map(str, [n, total, len(ok), *times, *diffs])))
    lines.append("Checks: " + str(dict(Counter(r["check"] for r in rows))))
    for k in ("restricted", "unrestricted"):
        lines.append(k + ": " + str(dict(Counter(r[k]["status"] for r in solved))))
    for r in rows:
        if r["check"] in ("review", "error"):
            lines.append(f"{r['check'].upper()}: {r['family']} n={r['n']} seed={r['seed']} "
                         f"{r.get('reasons') or r.get('error')}")
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", action="store_true", default=PAPER)
    ap.add_argument("--sizes", type=int, nargs="+")
    ap.add_argument("--families", nargs="+", choices=SOLVER_FAMILIES)
    ap.add_argument("--reps", type=int)
    ap.add_argument("--time-limit", type=float, default=30.0)
    args = ap.parse_args()
    sizes = args.sizes or (SOLVER_SIZES if args.paper else [100])
    families = args.families or SOLVER_FAMILIES
    reps = args.reps if args.reps is not None else (5 if args.paper else 1)
    if min(sizes) < 10 or reps < 1 or not (0 < args.time_limit < math.inf):
        ap.error("Use sizes >= 10, reps >= 1 and a finite positive time limit.")
    jobs = [(f, n, s) for n in sizes for f in families for s in range(reps)]
    if not (args.paper or args.sizes or args.families or args.reps):
        jobs.insert(0, ("example", 15, 0))
    folder = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("Output:", folder, flush=True)
    rows = []
    with (folder / "pairs.jsonl").open("x", encoding="utf-8") as stream:
        for i, job in enumerate(jobs, 1):
            try:
                row = solve(*job, args.time_limit)
                info = " ".join(f"{k}={row[k]['obj']} ({row[k]['status']})"
                                for k in ("proposed", "restricted", "unrestricted"))
            except Exception as ex:        # record and go on with the next pair
                row = dict(family=job[0], n=job[1], seed=job[2], limit=args.time_limit,
                           check="error", error=repr(ex), trace=traceback.format_exc())
                info = repr(ex)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            print(f"{i}/{len(jobs)} {job} {row['check']} {info}", flush=True)
    summarize(folder, rows)
    return int(any(r["check"] in ("review", "error") for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
