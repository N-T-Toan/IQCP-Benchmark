"""Breakpoint profile of D_1^- (Theorem theo:A2minus, Remark rem:K).

d1_profile(inst) runs Algorithm alg:A2 (alg2 in iqcp/algorithms.py) and
returns one flat record with the breakpoint counters of alg2's stats:
K, K_c (in B^c), K_cut (found by Eisner--Severance), Bc_in, Bc_all,
n_B0, n_B, n_D1_evals and the certificate that no breakpoint was missed.
"""
from __future__ import annotations

from typing import Dict

from .algorithms import alg2
from .instance import INF, Instance


def d1_profile(inst: Instance, keep_points: bool = False) -> Dict:
    r = alg2(inst, keep_points=keep_points)
    st = dict(r["stats"])
    lo, hi = st.pop("interval")
    rec = dict(n=inst.n, lo=lo, hi=hi, value=r["value"], tau=r["tau"], **st)
    rec["status"] = "ok" if r["value"] < INF else "infeasible"
    if keep_points and "points" in r:
        rec["points"], rec["Bc_points"] = r["points"], r["Bc_points"]
    return rec
