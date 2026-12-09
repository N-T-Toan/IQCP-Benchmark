"""Exact mathematical programming model of the full IQCP, solved by Gurobi.

The relation w = sigma / c~ is imposed by the bilinear equality c~ * w = sigma
(nonconvex MIQCP, Gurobi NonConvex=2); in the augmentation setting the
"tight" formulation uses the convex cone c~ * w >= sigma instead (see
build_model).  Gurobi's optimum is the exact IQCP optimum in all cases.

The model uses the supplied edge bounds. Augmentation can be restricted
(yp=0 on T_2) or unrestricted (the full input yp). In both cases any
branch of v* may become the primary subtree. The
optimality of v* is imposed through Theorem 1 (Assumption 1 OR Assumption 2).

Variables (per edge e = (parent(v), v), indexed by v):
  x_v     lead-time modification,   l~_v = l_v -/+ x_v
  ct_v    modified capacity,        bounds [c - ybar^-, c] or [c, c + ybar^+]
  w_v     = sigma / ct_v            via the bilinear equality ct_v * w_v = sigma
  D_v     = l~(P_{v* v})            (linear recursion)
  W_v     = max_{e in P_{v* v}} w_e (exact, one binary s_v per vertex)
  Q_t     = D_t + W_t for leaves t  (quickest distance after modification)
  Z       = max_t Q_t               (exact, binaries a_t)
Theorem 1:
  A1 (binary m1): at least two branches contain a leaf attaining Z;
  A2 (binary m2): some branch b attains Z (binary p_b) and some leaf t outside
                  b satisfies Z <= D_t + w_{e*_b}  (binary g_{b,t}),
                  where e*_b is the edge from v* into branch b.
"""
from __future__ import annotations

import time
from typing import Dict


FORMULATIONS = ("tight", "basic")


def build_model(inst, setting: str, gp, GRB, name: str = "iqcp", formulation: str = "basic"):
    """formulation = "basic" (default, used in the paper): the model of Appendix A, with one big-M constant
    M_w and one M_Z for the whole tree and the bilinear equality ct*w = sigma
    in both settings (nonconvex MIQCP).
    formulation = "tight": the same model with
      * a big-M constant of its own for every constraint, computed from bounds
        of the variables involved (stronger LP relaxation), and
      * in the augmentation setting the convex constraint ct*w >= sigma
        (rotated second-order cone) instead of ct*w = sigma.  The cost
        beta*(ct - c) increases with ct, so ct = sigma/w at every optimum and
        the optimal value is unchanged; the model is a convex MISOCP.
    "tight" is experimental and is not used in the paper: it was not faster on
    the benchmark instances, and on one of them (augmentation, rrt, n=5000,
    seed 0) Gurobi returned 330.0094 versus the optimum 330.0 (see
    COMPARE_MODELS.txt)."""
    assert formulation in FORMULATIONS, formulation
    tight = formulation == "tight"
    red = setting == "reduction"
    n, sig = inst.n, inst.sigma
    par, ch = inst.parent, inst.children
    m = gp.Model(name)
    E = list(range(1, n))
    x, ct, w = {}, {}, {}
    caplo, caphi = {}, {}
    sq = None
    for v in E:
        xb = inst.xm[v] if red else inst.xp[v]
        x[v] = m.addVar(lb=0.0, ub=xb, name=f"x[{v}]")
        if red:
            lo, hi = inst.c[v] - inst.ym[v], inst.c[v]
        else:
            lo, hi = inst.c[v], inst.c[v] + inst.yp[v]
        caplo[v], caphi[v] = lo, hi
        if hi > lo + 1e-12:                       # modifiable capacity
            ct[v] = m.addVar(lb=lo, ub=hi, name=f"ct[{v}]")
            w[v] = m.addVar(lb=sig / hi, ub=sig / lo, name=f"w[{v}]")
            if tight and not red:
                if sq is None:                    # sq = sqrt(sigma): sq^2 <= ct*w is a rotated cone
                    sq = m.addVar(lb=sig ** 0.5, ub=sig ** 0.5, name="sqrt_sigma")
                m.addQConstr(sq * sq <= ct[v] * w[v], name=f"soc[{v}]")
            else:
                m.addQConstr(ct[v] * w[v] == sig, name=f"bil[{v}]")
        else:                                       # fixed capacity
            ct[v] = None
            w[v] = sig / inst.c[v]
    wlo = {v: sig / caphi[v] for v in E}            # bounds of w_v
    whi = {v: sig / caplo[v] for v in E}
    wmin, wmax = min(wlo.values()), max(whi.values())
    Mw = wmax - wmin
    # bounds of D_v and W_v along the paths
    sign = -1.0 if red else 1.0
    Dlb, Dub = {0: 0.0}, {0: 0.0}
    Wlb, Wub = {}, {}
    for v in inst.order[1:]:
        p = par[v]
        Dub[v] = Dub[p] + inst.l[v] + (0.0 if red else inst.xp[v])
        Dlb[v] = Dlb[p] + inst.l[v] - (inst.xm[v] if red else 0.0)
        Wlb[v] = wlo[v] if p == 0 else max(Wlb[p], wlo[v])
        Wub[v] = whi[v] if p == 0 else max(Wub[p], whi[v])
    D, W, s = {0: 0.0}, {}, {}
    for v in inst.order[1:]:
        p = par[v]
        D[v] = m.addVar(lb=Dlb[v] if tight else 0.0, ub=Dub[v], name=f"D[{v}]")
        m.addConstr(D[v] == D[p] + inst.l[v] + sign * x[v], name=f"Ddef[{v}]")
        if p == 0:
            W[v] = w[v]
        else:
            W[v] = m.addVar(lb=Wlb[v] if tight else wmin, ub=Wub[v] if tight else wmax, name=f"W[{v}]")
            s[v] = m.addVar(vtype=GRB.BINARY, name=f"s[{v}]")
            M1 = Wub[v] - Wlb[p] if tight else Mw
            M2 = Wub[v] - wlo[v] if tight else Mw
            m.addConstr(W[v] >= W[p], name=f"Wge1[{v}]")
            m.addConstr(W[v] >= w[v], name=f"Wge2[{v}]")
            m.addConstr(W[v] <= W[p] + M1 * (1 - s[v]), name=f"Wle1[{v}]")
            m.addConstr(W[v] <= w[v] + M2 * s[v], name=f"Wle2[{v}]")
    L = inst.leaves
    Qlb = {t: Dlb[t] + Wlb[t] for t in L}
    Qub = {t: Dub[t] + Wub[t] for t in L}
    if tight:
        Zlb, Zub = max(Qlb.values()), max(Qub.values())
    else:
        Zlb, Zub = 0.0, max(Dub[t] for t in L) + wmax
    MZ = max(Dub[t] for t in L) + 2 * wmax          # basic formulation
    Z = m.addVar(lb=Zlb, ub=Zub, name="Z")
    a = {}
    for t in L:
        m.addConstr(Z >= D[t] + W[t], name=f"Zge[{t}]")
        a[t] = m.addVar(vtype=GRB.BINARY, name=f"a[{t}]")
        Mt = Zub - Qlb[t] if tight else MZ
        m.addConstr(D[t] + W[t] >= Z - Mt * (1 - a[t]), name=f"att[{t}]")
    B = ch[0]
    leaves_of = {b: [t for t in L if inst.branch[t] == b] for b in B}
    u = {b: m.addVar(vtype=GRB.BINARY, name=f"u[{b}]") for b in B}
    for b in B:
        m.addConstr(u[b] <= gp.quicksum(a[t] for t in leaves_of[b]), name=f"ub[{b}]")
    m1 = m.addVar(vtype=GRB.BINARY, name="mode_A1")
    m2 = m.addVar(vtype=GRB.BINARY, name="mode_A2")
    m.addConstr(m1 + m2 >= 1, name="mode")
    m.addConstr(gp.quicksum(u[b] for b in B) >= 2 * m1, name="A1")
    pb, g = {}, {}
    for b in B:
        pb[b] = m.addVar(vtype=GRB.BINARY, name=f"p[{b}]")
        m.addConstr(pb[b] <= u[b], name=f"pb[{b}]")
        others = [t for t in L if inst.branch[t] != b]
        for t in others:
            g[b, t] = m.addVar(vtype=GRB.BINARY, name=f"g[{b},{t}]")
            Mbt = max(0.0, Zub - Dlb[t] - wlo[b]) if tight else MZ
            m.addConstr(Z <= D[t] + w[b] + Mbt * (1 - g[b, t]), name=f"A2ii[{b},{t}]")
        m.addConstr(gp.quicksum(g[b, t] for t in others) >= pb[b], name=f"A2t[{b}]")
    m.addConstr(gp.quicksum(pb[b] for b in B) >= m2, name="A2")
    # objective
    obj = gp.quicksum((inst.am[v] if red else inst.ap[v]) * x[v] for v in E)
    for v in E:
        if ct[v] is not None:
            if red:
                obj += inst.bm[v] * (inst.c[v] - ct[v])
            else:
                obj += inst.bp[v] * (ct[v] - inst.c[v])
    m.setObjective(obj, GRB.MINIMIZE)
    vars_ = dict(x=x, ct=ct, w=w, D=D, W=W, s=s, Z=Z, a=a, u=u, m1=m1, m2=m2, p=pb, g=g, sq=sq)
    return m, vars_


def solve_gurobi(inst, setting: str, time_limit: float = 3600.0, threads: int = 1,
                 mip_gap: float = 1e-6, verbose: bool = False, formulation: str = "basic") -> Dict:
    import gurobipy as gp
    from gurobipy import GRB

    t0 = time.perf_counter()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 1 if verbose else 0)
    env.start()
    with env:
        m, variables = build_model(inst, setting, _EnvGp(gp, env), GRB, formulation=formulation)
        m.Params.TimeLimit = time_limit
        m.Params.Threads = threads
        m.Params.MIPGap = mip_gap
        if setting == "reduction" or formulation == "basic":
            m.Params.NonConvex = 2             # needed for the equality c~ * w = sigma
        m.Params.FeasibilityTol = 1e-8
        m.Params.IntFeasTol = 1e-8
        m.Params.NumericFocus = 1
        build = time.perf_counter() - t0
        m.optimize()
        st = m.Status
        res = dict(
            status={GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit",
                    GRB.INFEASIBLE: "infeasible",
                    # Every variable is bounded, so the model cannot be unbounded:
                    # INF_OR_UNBD means infeasible (legacy mapping, kept for run_bench/make_tables).
                    GRB.INF_OR_UNBD: "infeasible"}.get(st, str(st)),
            obj=m.ObjVal if m.SolCount > 0 else float("inf"),
            bound=m.ObjBound if st in (GRB.OPTIMAL, GRB.TIME_LIMIT) else float("nan"),
            gap=m.MIPGap if m.SolCount > 0 else float("inf"),
            time=m.Runtime, build_time=build, nodes=m.NodeCount,
            nvars=m.NumVars, ncons=m.NumConstrs + m.NumQConstrs, nbin=m.NumBinVars,
            formulation=formulation)
        if setting == "augmentation":
            outside = [v for v in range(1, inst.n) if not inst.in_T1(v)
                       and variables["ct"][v] is not None]
            res["t2_free"] = len(outside)
            res["max_t2_increase"] = (max([0.0] + [
                variables["ct"][v].X - inst.c[v] for v in outside
            ]) if m.SolCount else None)
            # Cost spent on capacity increases in T_2. By Lemma noT2cap it can be
            # removed without loss, so it is at most obj - bound at any incumbent.
            res["t2_cost"] = (sum(
                inst.bp[v] * max(0.0, variables["ct"][v].X - inst.c[v]) for v in outside
            ) if m.SolCount else None)
        m.dispose()
    return res


class _EnvGp:
    """Thin wrapper so that build_model creates the model in a given Env."""

    def __init__(self, gp, env):
        self._gp, self._env = gp, env

    def Model(self, name):
        return self._gp.Model(name, env=self._env)

    def quicksum(self, it):
        return self._gp.quicksum(it)
