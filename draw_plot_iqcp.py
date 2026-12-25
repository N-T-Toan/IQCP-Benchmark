# -*- coding: utf-8 -*-
"""
Vẽ lại hai hình của Mục 5:
    iqcp_scaling.pdf      (Figure 2)
    iqcp_breakpoints.pdf  (Figure 3)

CÁCH DÙNG
    1. Đặt file này trong thư mục iqcp_bench (cùng cấp với thư mục results).
    2. Sửa PHẦN A bên dưới.
    3. Chạy:  python ve_hinh_iqcp.py
    4. Chép hai file PDF mới đè lên file cũ cạnh file .tex rồi biên dịch lại.

Chỉ cần sửa PHẦN A. PHẦN B đọc số liệu và vẽ, không chạy lại thuật toán.
"""
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

# ####################################################################
#                     PHẦN A.  CHỈNH Ở ĐÂY
# ####################################################################

# ---------- A1. File ----------
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "results"        # chứa scaling.jsonl, solvers.jsonl, breakpoints.jsonl
OUT_DIR = HERE                     # nơi ghi hai file PDF
SHOW = True                        # True: mở cửa sổ xem hình sau khi vẽ; False: chỉ ghi PDF

# ---------- A2. Phông và cỡ chữ (pt) ----------
FONT = "DejaVu Sans"               # ví dụ: "Arial", "Times New Roman"
MATH_FONT = "dejavusans"           # đi với Times New Roman thì dùng "stix"
SIZE_AXIS = 8                      # tên trục và số trên trục
SIZE_TITLE = 8                     # tiêu đề (a), (b)
SIZE_LEGEND = 7                    # chú giải
SIZE_NOTE = 7                      # chữ ghi trong hình: n^2, time limit, diagonal, max K

# ---------- A3. Kích thước hình (inch: rộng, cao) và nét ----------
FIGSIZE_SCALING = (6.6, 3.4)
FIGSIZE_BREAKPOINTS = (6.6, 3.2)
LINE_WIDTH = 1.4
MARKER_SIZE = 3.2

# ---------- A4. Màu: mã "#rrggbb" hoặc tên như "black", "tab:blue" ----------
COLOR_ALG = {                      # Figure 2(a): mỗi thuật toán một màu
    "alg1": "#2a78d6",
    "alg2": "#eb6834",
    "alg3": "#1baf7a",
    "alg4": "#eda100",
}
COLOR_SOLVER = {                   # Figure 2(b)
    "alg": "#c2255c",              # thuật toán của mình
    "gurobi": "#1baf7a",
}
COLOR_FAMILY = {                   # Figure 3: mỗi họ cây một màu
    "rrt": "#2a78d6",
    "cat": "#1baf7a",
    "rrt-hc": "#eb6834",
    "cat-hc": "#eda100",
    "catA2": "#7b4fc9",
}
COLOR_GUIDE = "#bbbbbb"            # hai đường tham chiếu n^2, n^3
COLOR_LIMIT = "#999999"            # đường time limit và đường chéo
COLOR_NOTE = "#6b6b6b"             # chữ ghi trong hình
COLOR_MAXK = "#555555"             # chữ "max K = 14"
COLOR_AXIS = "#888888"             # khung trục
COLOR_TICK = "#444444"             # số trên trục
COLOR_LABEL = "#222222"            # tên trục
ALPHA_A = 0.35                     # độ đậm của điểm ở Figure 3(a), từ 0 đến 1
ALPHA_B = 0.50                     # độ đậm của điểm ở Figure 3(b)

# ---------- A5. Kiểu nét và kiểu điểm ----------
# Nét:  "-" liền   "--" gạch   ":" chấm   "-." gạch chấm
# Điểm: "o" tròn   "s" vuông   "D" thoi   "^" tam giác lên   "v" tam giác xuống
LINE_FAMILY = {"rrt": ":", "rrt-hc": ":", "cat": "-", "cat-hc": "-", "catA2": "--"}
MARKER_SCALING = {"rrt": "o", "rrt-hc": "o", "cat": "s", "cat-hc": "s", "catA2": "D"}
MARKER_BREAKPOINTS = {"rrt": "o", "cat": "s", "rrt-hc": "^", "cat-hc": "v", "catA2": "D"}
LINE_SETTING = {"reduction": "-", "augmentation": "--"}
MARKER_SETTING = {"reduction": "o", "augmentation": "s"}

# ---------- A6. Chữ ----------
# Công thức viết trong $...$ như LaTeX. Chuỗi có dấu \ thì giữ chữ r ở trước: r"..."
NAME_ALG = {"alg1": "Alg. 1", "alg2": "Alg. 2", "alg3": "Alg. 3", "alg4": "Alg. 4"}
NAME_FAMILY = {"rrt": "rrt", "cat": "cat", "rrt-hc": "rrt-hc", "cat-hc": "cat-hc", "catA2": "catA2"}
NAME_SOLVER = {"alg": "ours", "gurobi": "Gurobi"}
NAME_SETTING = {"reduction": "reduction", "augmentation": "augmentation"}

# Figure 2 (iqcp_scaling)
S_TITLE_A = "(a) running time"
S_TITLE_B = "(b) our algorithms vs Gurobi"
S_XLABEL = "number of vertices $n$"
S_YLABEL = "mean time [s]"
S_LEGEND_TITLE = "panel (a): color = algorithm, line style = family"
S_LIMIT = "time limit"

# Figure 3 (iqcp_breakpoints)
B_TITLE_A = "(a) points: instances, lines: mean"
B_TITLE_B = r"(b) $K$ against points of $\mathcal{B}^c$"
B_XLABEL_A = "number of vertices $n$"
B_XLABEL_B = r"points of $\mathcal{B}^c$ in the search interval"
B_YLABEL = "breakpoints $K$ of $D_1^-$"
B_DIAGONAL = "diagonal"
B_MAXK = "max $K={K}$ ({family})"   # {K} và {family} lấy tự động từ số liệu

# ---------- A7. Vị trí chữ ghi trong hình (đổi khi chữ đè lên điểm) ----------
POS_LIMIT = (100, 36)              # (n, giây) của chữ "time limit"
POS_DIAGONAL = (30, 60)            # tọa độ của chữ "diagonal"
SHIFT_MAXK = (-84, 2)              # dịch chữ "max K" so với điểm cao nhất, theo pt (ngang, dọc)

# ####################################################################
#            PHẦN B.  ĐỌC SỐ LIỆU VÀ VẼ (không cần sửa)
# ####################################################################
import matplotlib.pyplot as plt

TIME_LIMIT = 30
SERIES = [("alg1", "rrt"), ("alg1", "cat"), ("alg2", "rrt-hc"), ("alg2", "cat-hc"), ("alg2", "catA2"),
          ("alg3", "rrt"), ("alg3", "cat"), ("alg4", "rrt-hc"), ("alg4", "cat-hc")]
FAMILIES = ["rrt", "cat", "rrt-hc", "cat-hc", "catA2"]


def read(name):
    path = DATA_DIR / name
    if not path.exists():
        raise SystemExit(f"Khong thay file so lieu: {path}\nKiem tra lai DATA_DIR o muc A1.")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(fig, name):
    path = OUT_DIR / name
    try:
        fig.savefig(path)
    except PermissionError:
        raise SystemExit(f"Khong ghi duoc {path}\nDong file PDF nay trong trinh doc PDF roi chay lai.")
    print("Da ghi", path)


def set_style():
    plt.rcParams.update({
        "font.family": FONT, "mathtext.fontset": MATH_FONT, "font.size": SIZE_AXIS,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": COLOR_AXIS, "axes.labelcolor": COLOR_LABEL,
        "xtick.color": COLOR_TICK, "ytick.color": COLOR_TICK,
        "lines.linewidth": LINE_WIDTH, "pdf.fonttype": 42,
    })


def draw_scaling():
    times = defaultdict(list)
    for r in read("scaling.jsonl"):
        times[r["alg"], r["family"], r["n"]].append(r["time"])
    curves = {(alg, fam): [(n, mean(times[alg, fam, n]))
                           for n in sorted(k[2] for k in times if k[:2] == (alg, fam))]
              for alg, fam in SERIES}
    last = {(r["family"], r["n"], r["seed"], r["setting"], r["solver"]): r
            for r in read("solvers.jsonl")
            if r["solver"] != "gurobi" or r["status"] in ("optimal", "infeasible", "time_limit")}
    runs = list(last.values())

    fig, (a, b) = plt.subplots(1, 2, figsize=FIGSIZE_SCALING, gridspec_kw={"width_ratios": [1.2, 1]})

    # (a) bốn thuật toán theo họ cây
    for (alg, fam), pts in curves.items():
        a.plot([n for n, _ in pts], [t for _, t in pts], LINE_FAMILY[fam], marker=MARKER_SCALING[fam],
               ms=MARKER_SIZE, color=COLOR_ALG[alg], label=f"{NAME_ALG[alg]} {NAME_FAMILY[fam]}")
    t0 = min(t for pts in curves.values() for _, t in pts)
    for k in (2, 3):
        a.plot([100, 10000], [t0, t0 * 100 ** k], color=COLOR_GUIDE, lw=0.8, zorder=0)
        a.text(10000, t0 * 100 ** k, f" $n^{k}$", color=COLOR_NOTE, fontsize=SIZE_NOTE, va="center")
    a.set_title(S_TITLE_A, loc="left", fontsize=SIZE_TITLE)

    # (b) so với Gurobi
    for solver in ("alg", "gurobi"):
        for setting in ("reduction", "augmentation"):
            rs = [r for r in runs if r["solver"] == solver and r["setting"] == setting]
            ns = sorted({r["n"] for r in rs})
            b.plot(ns, [mean(r["time"] for r in rs if r["n"] == n) for n in ns], LINE_SETTING[setting],
                   marker=MARKER_SETTING[setting], ms=MARKER_SIZE - 0.2, color=COLOR_SOLVER[solver],
                   label=f"{NAME_SOLVER[solver]}, {NAME_SETTING[setting]}")
    b.axhline(TIME_LIMIT, color=COLOR_LIMIT, lw=0.8, ls=":")
    b.text(*POS_LIMIT, S_LIMIT, fontsize=SIZE_NOTE, color=COLOR_NOTE)
    b.set_title(S_TITLE_B, loc="left", fontsize=SIZE_TITLE)

    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(S_XLABEL)
        ax.set_ylabel(S_YLABEL)
    lo, hi = b.get_ylim()
    b.set_ylim(lo / 40, hi * 1.3)          # chừa chỗ cho chú giải ở góc dưới
    b.legend(fontsize=SIZE_LEGEND, frameon=False, loc="lower right")
    fig.tight_layout(rect=(0, 0.2, 1, 1))  # chừa 20% phía dưới cho chú giải chung
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=SIZE_LEGEND, frameon=False,
               title=S_LEGEND_TITLE, title_fontsize=SIZE_LEGEND)
    save(fig, "iqcp_scaling.pdf")


def draw_breakpoints():
    last = {(r["family"], r["n"], r["seed"]): r for r in read("breakpoints.jsonl")}
    recs = [r for r in last.values() if r["status"] == "ok"]
    groups = {fam: [r for r in recs if r["family"] == fam] for fam in FAMILIES}
    jit = random.Random(0)                 # xê dịch nhẹ để các điểm không chồng nhau

    fig, (a, b) = plt.subplots(1, 2, figsize=FIGSIZE_BREAKPOINTS)

    # (a) K theo n
    for fam, g in groups.items():
        if not g:
            continue
        a.scatter([r["n"] * 10 ** jit.uniform(-0.04, 0.04) for r in g],
                  [r["K"] + jit.uniform(-0.12, 0.12) for r in g],
                  s=9, marker=MARKER_BREAKPOINTS[fam], color=COLOR_FAMILY[fam], alpha=ALPHA_A, lw=0)
        ns = sorted({r["n"] for r in g})
        a.plot(ns, [mean(r["K"] for r in g if r["n"] == n) for n in ns], "-", marker=MARKER_BREAKPOINTS[fam],
               ms=MARKER_SIZE, color=COLOR_FAMILY[fam], label=NAME_FAMILY[fam])
    top = max(recs, key=lambda r: r["K"])
    text = B_MAXK.replace("{K}", str(top["K"])).replace("{family}", NAME_FAMILY[top["family"]])
    a.annotate(text, (top["n"], top["K"]), xytext=SHIFT_MAXK, textcoords="offset points",
               fontsize=SIZE_NOTE, color=COLOR_MAXK)
    a.set_xscale("log")
    a.set_ylim(-0.8, top["K"] + 1.5)
    a.set_xlabel(B_XLABEL_A)
    a.set_ylabel(B_YLABEL)
    a.set_title(B_TITLE_A, loc="left", fontsize=SIZE_TITLE)

    # (b) K theo số điểm của B^c trong khoảng tìm kiếm
    for fam, g in groups.items():
        if g:
            b.scatter([r["Bc_in"] + jit.uniform(-0.15, 0.15) for r in g],
                      [r["K"] + jit.uniform(-0.15, 0.15) for r in g],
                      s=10, marker=MARKER_BREAKPOINTS[fam], color=COLOR_FAMILY[fam], alpha=ALPHA_B, lw=0)
    m = max(r["Bc_in"] for r in recs)
    b.plot([0, m], [0, m], ":", color=COLOR_LIMIT, lw=1)
    b.text(*POS_DIAGONAL, B_DIAGONAL, color=COLOR_NOTE, fontsize=SIZE_NOTE, ha="right")
    b.set_xscale("symlog", linthresh=10)
    b.set_yscale("symlog", linthresh=10)
    b.set_xlabel(B_XLABEL_B)
    b.set_ylabel(B_YLABEL)
    b.set_title(B_TITLE_B, loc="left", fontsize=SIZE_TITLE)

    fig.tight_layout(rect=(0, 0.09, 1, 1))  # chừa 9% phía dưới cho chú giải chung
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=SIZE_LEGEND, frameon=False)
    save(fig, "iqcp_breakpoints.pdf")


if __name__ == "__main__":
    set_style()
    draw_scaling()
    draw_breakpoints()
    if SHOW:
        plt.show()
