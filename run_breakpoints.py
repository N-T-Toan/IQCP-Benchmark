#!/usr/bin/env python3
"""Number of breakpoints K of D_1^- (Theorem theo:A2minus, Remark rem:K).

  python run_breakpoints.py            run all instances, then tables + figures
  python run_breakpoints.py --plot     only tables + figures from results/breakpoints.jsonl
  python run_breakpoints.py --max-n 2000 --reps 5     smaller run

For every instance Algorithm alg:A2 is run and its breakpoint counters are
appended to results/breakpoints.jsonl (finished records are skipped, so an
interrupted run continues).  Every record carries a certificate that no
breakpoint of D_1^- was missed (slopes from the dynamic programme).  For
n <= --lp-max-n (default 1000) this is confirmed independently by linear
programming (scipy/HiGHS): at the midpoint of every two consecutive candidate
points, the LP value of D_1^- must equal the chord (relative tolerance 1e-9).
A convex function that meets its chord at an interior point is affine there,
so a failure of this test would reveal a missed breakpoint.

Output
  latex/table_breakpoints.tex      K per family and size
  latex/iqcp_breakpoints.pdf/.png  (a) K versus n, (b) K versus |B^c in [lo,hi]|
  latex/iqcp_D1_profile.pdf/.png   D_1^- with its breakpoints (Example 2 and
                                   the instance with the largest K)
  BREAKPOINTS_REPORT.txt           summary used in Remark rem:K
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from statistics import mean

from iqcp.breakpoints import d1_profile
from iqcp.instance import generate, paper_example, INF
from run_bench import SCALING_SIZES, SCALING_A2_SIZES, _append

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "breakpoints.jsonl")
OUT = os.path.join(HERE, "latex")
REPORT = os.path.join(HERE, "BREAKPOINTS_REPORT.txt")

PLAN = [  # families on which Algorithm alg:A2 is run in the paper
    ("rrt", SCALING_SIZES), ("cat", SCALING_SIZES),
    ("rrt-hc", SCALING_SIZES), ("cat-hc", SCALING_SIZES),
    ("catA2", SCALING_A2_SIZES),
]
FAMS = [f for f, _ in PLAN]
REPS = 10


# ------------------------------------------------------------------ run
def lp_chord_check(inst, points):
    """Independent LP test that D_1^- is affine between consecutive candidates."""
    from tests.validate_lp import cover_lp
    from iqcp.algorithms import _A2Data
    A2 = _A2Data(inst)
    T1e = [e for e in range(1, inst.n) if inst.in_T1(e)]
    worst = 0.0
    for p, q in zip(points[:-1], points[1:]):
        if p["D"] == INF or q["D"] == INF:
            continue
        mid = 0.5 * (p["tau"] + q["tau"])
        lp = cover_lp(inst, inst.L1, {t: max(A2.C[t], A2.A[t] - mid) for t in inst.L1},
                      T1e, inst.am, inst.xm)
        chord = 0.5 * (p["D"] + q["D"])
        gap = INF if lp == INF else abs(lp - chord) / max(1.0, abs(chord))
        worst = max(worst, gap)
    return worst <= 1e-9, worst


def run(reps, max_n, families, lp_max_n=1000):
    done = set()
    if os.path.exists(RES):
        for line in open(RES):
            try:
                r = json.loads(line)
                done.add((r["family"], r["n"], r["seed"]))
            except (json.JSONDecodeError, KeyError):
                pass
    for fam, sizes in PLAN:
        if families and fam not in families:
            continue
        for n in sizes:
            if max_n and n > max_n:
                continue
            for seed in range(reps):
                if (fam, n, seed) in done:
                    continue
                inst = generate(fam, n, seed)
                t0 = time.perf_counter()
                rec = d1_profile(inst, keep_points=True)
                rec.update(family=fam, seed=seed, time=time.perf_counter() - t0)
                pts = rec.pop("points", None)
                rec.pop("Bc_points", None)
                if pts and n <= lp_max_n:
                    rec["lp_ok"], rec["lp_gap"] = lp_chord_check(inst, pts)
                _append(RES, rec)
                if rec["status"] == "ok":
                    flag = "" if rec["certified"] else "  NOT CERTIFIED"
                    if rec.get("lp_ok") is False:
                        flag += f"  LP CHECK FAILED (gap {rec['lp_gap']:.1e})"
                    print(f"[K] {fam:7s} n={n:5d} seed={seed:2d}  K={rec['K']:3d} "
                          f"(B^c:{rec['K_c']:3d}, cut:{rec['K_cut']:3d})  "
                          f"|B^c in I|={rec['Bc_in']:4d}  {rec['time']:7.2f}s{flag}")
                else:
                    print(f"[K] {fam:7s} n={n:5d} seed={seed:2d}  no solution of A2 type")


def load():
    rs = []
    if os.path.exists(RES):
        for line in open(RES):
            try:
                rs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    last = {(r["family"], r["n"], r["seed"]): r for r in rs}     # keep the last record
    return [r for r in last.values() if r["status"] == "ok"]


# ------------------------------------------------------------------ table + report
def table(rs):
    by = defaultdict(list)
    for r in rs:
        by[(r["family"], r["n"])].append(r)
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"family & $n$ & inst. & $|\mathcal B^c\cap I|$ & $K$ mean & $K$ max"
             r" & $K_{\mathrm{cut}}$ max & $\max K/n$\\", r"\midrule"]
    for fam in FAMS:
        ns = sorted(n for f, n in by if f == fam)
        for i, n in enumerate(ns):
            g = by[(fam, n)]
            lines.append(f"{fam if i == 0 else ''} & {n} & {len(g)} & "
                         f"{mean(r['Bc_in'] for r in g):.1f} & {mean(r['K'] for r in g):.2f} & "
                         f"{max(r['K'] for r in g)} & {max(r['K_cut'] for r in g)} & "
                         f"{max(r['K'] / n for r in g):.4f}\\\\")
        if ns and fam != FAMS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "table_breakpoints.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    allK = [r["K"] for r in rs]
    worst = max(rs, key=lambda r: (r["K"], r["n"]))
    txt = [
        "Breakpoints of D_1^- (Remark rem:K)",
        f"instances with a solution of A2 type : {len(rs)}",
        f"all certified (no breakpoint missed) : {all(r['certified'] for r in rs)}",
        f"independent LP check passed          : "
        f"{sum(r.get('lp_ok') is True for r in rs)} / {sum('lp_ok' in r for r in rs)} checked"
        + (f", largest relative chord gap {max(r['lp_gap'] for r in rs if 'lp_gap' in r):.1e}"
           if any('lp_gap' in r for r in rs) else ""),
        f"largest K                            : {max(allK)}  "
        f"({worst['family']}, n={worst['n']}, seed={worst['seed']})",
        f"mean K                               : {mean(allK):.2f}",
        f"largest K - |B^c in I|               : {max(r['K'] - r['Bc_in'] for r in rs)}",
        f"largest K_cut (not in B^c)           : {max(r['K_cut'] for r in rs)}",
        f"largest K / n                        : {max(r['K'] / r['n'] for r in rs):.4f}",
        f"share of B^c kinks that are breakpoints : "
        f"{sum(r['K_c'] for r in rs) / max(1, sum(r['Bc_in'] for r in rs)):.3f}",
        "",
        "family    n   inst  K mean  K max  |B^c in I| mean",
    ]
    by_f = defaultdict(list)
    for r in rs:
        by_f[(r["family"], r["n"])].append(r)
    for fam in FAMS:
        for n in sorted(n for f, n in by_f if f == fam):
            g = by_f[(fam, n)]
            txt.append(f"{fam:7s} {n:6d} {len(g):4d} {mean(r['K'] for r in g):7.2f} "
                       f"{max(r['K'] for r in g):5d} {mean(r['Bc_in'] for r in g):9.1f}")
    with open(REPORT, "w") as f:
        f.write("\n".join(txt) + "\n")
    print("\n".join(txt))
    return worst


# ------------------------------------------------------------------ figures
COL = {"rrt": "#2a78d6", "cat": "#1baf7a", "rrt-hc": "#eb6834", "cat-hc": "#eda100",
       "catA2": "#7b4fc9"}
MK = {"rrt": "o", "cat": "s", "rrt-hc": "o", "cat-hc": "s", "catA2": "D"}


def _style(plt):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
                         "xtick.color": "#444444", "ytick.color": "#444444",
                         "lines.linewidth": 1.4})


def figures(rs, worst):
    """Both figures; a plotting problem must not stop the run (numbers are saved)."""
    for f, args in ((fig_K, (rs,)), (fig_profile, (worst,))):
        try:
            f(*args)
        except Exception as e:                       # e.g. an old matplotlib
            print(f"WARNING: figure {f.__name__} not produced: {type(e).__name__}: {e}")


def fig_K(rs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import random
    _style(plt)
    jit = random.Random(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.0))

    # (a) K versus n: points = instances, line = mean, dotted = n/100 for scale
    for fam in FAMS:
        g = [r for r in rs if r["family"] == fam]
        if not g:
            continue
        a.scatter([r["n"] * 10 ** jit.uniform(-0.04, 0.04) for r in g],
                  [r["K"] + jit.uniform(-0.12, 0.12) for r in g],
                  s=9, marker=MK[fam], color=COL[fam], alpha=0.35, lw=0)
        ns = sorted({r["n"] for r in g})
        a.plot(ns, [mean(r["K"] for r in g if r["n"] == n) for n in ns], "-", marker=MK[fam],
               ms=3, color=COL[fam], label=fam)
    kmax = max(rs, key=lambda r: r["K"])
    a.annotate(f"max $K={kmax['K']}$ ({kmax['family']})", (kmax["n"], kmax["K"]),
               xytext=(-70, 4), textcoords="offset points", fontsize=7, color="#555555")
    a.set_xscale("log")
    a.set_xlabel("number of vertices $n$")
    a.set_ylabel("breakpoints $K$ of $D_1^-$")
    a.set_title("(a) $K$ versus $n$ (points: instances, lines: mean)", loc="left", fontsize=8)
    a.legend(frameon=False, fontsize=7)

    # (b) K versus the number of requirement kinks in the interval
    for fam in FAMS:
        g = [r for r in rs if r["family"] == fam]
        if g:
            b.scatter([r["Bc_in"] + jit.uniform(-0.15, 0.15) for r in g],
                      [r["K"] + jit.uniform(-0.15, 0.15) for r in g],
                      s=10, marker=MK[fam], color=COL[fam], alpha=0.5, lw=0, label=fam)
    mx = max([1] + [r["Bc_in"] for r in rs])
    xs = [0, mx]
    b.plot(xs, xs, ":", color="#999999", lw=1)
    b.text(mx, mx, " $K=|\\mathcal{B}^c\\cap I|$", color="#777777", fontsize=7, va="center")
    b.set_xscale("symlog", linthresh=10)
    b.set_yscale("symlog", linthresh=10)
    b.legend(frameon=False, fontsize=7, loc="upper left")
    b.set_xlabel("kinks of the requirements in the target interval I")
    b.set_ylabel("$K$")
    b.set_title("(b) $K$ versus $|\\mathcal{B}^c\\cap I|$", loc="left", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"iqcp_breakpoints.{ext}"), dpi=200)
    plt.close(fig)


def fig_profile(worst):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    cases = [("Example 2", paper_example("reduction"))]
    if worst is not None:
        cases.append((f"{worst['family']}, $n={worst['n']}$, seed {worst['seed']}",
                      generate(worst["family"], worst["n"], worst["seed"])))
    fig, axs = plt.subplots(2, len(cases), figsize=(3.3 * len(cases), 4.4), squeeze=False,
                            sharex="col", gridspec_kw=dict(height_ratios=[1.3, 1]))
    for j, (title, inst) in enumerate(cases):
        p = d1_profile(inst, keep_points=True)
        pts = p["points"]
        ax, sx = axs[0][j], axs[1][j]
        ax.plot([q["tau"] for q in pts], [q["D"] for q in pts], "-", color="#2a78d6", lw=1.3,
                label="$D_1^-$")
        # slope as a step function: right slope on [tau_k, tau_{k+1})
        X, Y = [], []
        for q, r in zip(pts[:-1], pts[1:]):
            X += [q["tau"], r["tau"]]
            Y += [q["sr"], q["sr"]]
        sx.plot(X, Y, "-", color="#2a78d6", lw=1.3)
        for a_ in (ax, sx):
            for q in p["Bc_points"]:
                a_.axvline(q, color="#dddddd", lw=0.7, zorder=0)
        bc = [q for q in pts if q["is_bp"] and q["in_Bc"]]
        ct = [q for q in pts if q["is_bp"] and not q["in_Bc"]]
        for grp, mk, col, lab in ((bc, "o", "#eb6834", "breakpoint in $\\mathcal{B}^c$"),
                                  (ct, "D", "#7b4fc9", "breakpoint found by Eisner--Severance")):
            ax.plot([q["tau"] for q in grp], [q["D"] for q in grp], mk, ms=4.5, color=col, label=lab)
            sx.vlines([q["tau"] for q in grp], [q["sl"] for q in grp], [q["sr"] for q in grp],
                      color=col, lw=2.2)
        ax.set_title(f"{title}: $K={p['K']}$, $|\\mathcal{{B}}^c\\cap I|={p['Bc_in']}$",
                     loc="left", fontsize=8)
        ax.set_ylabel("$D_1^-(\\tau)$")
        sx.set_ylabel("slope $(D_1^-)'(\\tau^+)$")
        sx.set_xlabel(r"target $\tau$ (target interval I)")
    axs[0][0].legend(frameon=False, fontsize=6.5)
    fig.text(0.01, 0.005, "grey lines: kinks of the requirements ($\\mathcal{B}^c$); "
             "each jump of the slope is one breakpoint", fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"iqcp_D1_profile.{ext}"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="only tables and figures")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--lp-max-n", type=int, default=1000,
                    help="independent LP check for n up to this size (0 = off)")
    a = ap.parse_args()
    if not a.plot:
        run(a.reps, a.max_n, a.families, a.lp_max_n)
    rs = load()
    if not rs:
        print("no results yet")
        return
    worst = table(rs)
    figures(rs, worst)
    print(f"\n-> {OUT}/table_breakpoints.tex, iqcp_breakpoints.pdf, iqcp_D1_profile.pdf, {REPORT}")


if __name__ == "__main__":
    main()
