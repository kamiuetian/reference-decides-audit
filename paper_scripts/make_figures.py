"""Result charts and method diagrams for the audit paper (vector PDFs in figures/).

Every number is read from the archived result files in the project repository or from the generated LaTeX tables
(which are themselves built from those files); nothing is typed in by hand except the two R_ANN coverage counts,
which come from the data audit (dense_reference_v1/data_audit/REVIEW_IEEE_ACCESS_20261207.md: 6,471/7,176 and
995/1,000 lists). Method diagrams that use example values say so in the figure.
Usage: python paper_scripts/make_figures.py [--png DIR]   (writes paper_scripts/figures/)
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
TABLES = HERE / "generated_tables"
REPO = HERE.parent / "experiments"
TS = REPO / "rq3_teststart"
PNG = Path(sys.argv[sys.argv.index("--png") + 1]) if "--png" in sys.argv else None

# ------------------------------------------------------------------ style
BLUE, ORANGE, PURPLE, GREEN, RED = "#174BD1", "#E07B00", "#7040B0", "#138544", "#D62728"
INK, MUTED, GRID, BAND = "#1a1a1a", "#666666", "#e3e3e3", "#f1f1f1"
CAT = [BLUE, ORANGE, PURPLE, GREEN]          # validated order (dataviz validator: all checks pass)
MARK = ["o", "s", "D", "^"]
W1, W2 = 3.45, 7.05                           # single / double column width (in)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
MEAS = {"own": "Conf", "c_b": "$C_b$", "r_tau": r"$R_\tau$", "c_q": "$C_q$"}


def subset_fonts(path):
    """Keep only the glyphs used (matplotlib embeds whole fonts). Needs PyMuPDF; skipped when it is not installed."""
    try:
        import fitz
    except ImportError:
        return
    tmp = path.with_suffix(".tmp")
    with fitz.open(path) as d:
        d.subset_fonts()
        d.save(tmp, garbage=4, deflate=True)
    tmp.replace(path)


def save(fig, name):
    for ax in fig.axes:   # an axes without any mark means its data source was not read
        assert ax.has_data() or ax.texts or ax.patches or not ax.axison, f"{name}: empty axes"
    fig.savefig(OUT / f"{name}.pdf")
    subset_fonts(OUT / f"{name}.pdf")
    if PNG:
        fig.savefig(PNG / f"{name}.png", dpi=110)
    plt.close(fig)
    print("wrote", name)


def grid_x(ax):
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def cell(s):
    """'$+0.0132$ [$+0.0099$, $+0.0164$]' or '0.489 [0.487, 0.491]' -> (est, lo, hi)."""
    v = [float(x) for x in re.findall(r"[-+]?\d*\.\d+", s.replace("$-$", "-"))]
    return (v[0], v[1], v[2]) if len(v) >= 3 else (v[0], None, None)


def table_rows(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if " & " in line and line.rstrip().endswith("\\\\"):
            rows.append([c.strip() for c in line.rstrip()[:-2].split(" & ")])
    return rows


def readcsv(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def forest(ax, ys, est, lo, hi, color, marker, label=None, size=4.2, filled=True):
    for y, e, a, b in zip(ys, est, lo, hi):
        if a is not None:
            ax.plot([a, b], [y, y], color=color, lw=1.0, solid_capstyle="round", zorder=2)
    ax.plot(est, ys, linestyle="none", marker=marker, ms=size, color=color, mec="white", mew=0.6,
            label=label, zorder=3, fillstyle="full" if filled else "none")


# =================================================================== RESULT CHARTS
def fig_coverage():
    """Check 1: share of evaluated lists on which the reference is constant (range across arms)."""
    cs = readcsv(REPO / "review_v9/results/constant_list_share.csv")
    cat = json.load(open(REPO / "cat_reference/results/cat_decision.json"))["Q1_constant_share"]
    mind = json.load(open(REPO / "mind_replication/results/record.json"))["constant_share"]

    def rng(ds, ref):
        v = [float(r["constant_share"]) for r in cs if r["dataset"] == ds and r["reference"] == ref]
        return min(v), max(v)
    rows = [
        ("KuaiRec", r"$R_{\mathrm{ANN}}$ (retrieval-derived)", (6471 / 7176, 6471 / 7176)),
        ("KuaiRec", r"$R_{\mathrm{ID}}$", rng("kuairec", "real")),
        ("KuaiRec", r"$R_{\mathrm{cat}}$", (min(c["constant_share"] for c in cat), max(c["constant_share"] for c in cat))),
        ("KuaiRand", r"$R_{\mathrm{ANN}}$ (retrieval-derived)", (995 / 1000, 995 / 1000)),
        ("KuaiRand", r"$R_{\mathrm{ID}}$", rng("kuairand", "real")),
        ("KuaiRand", r"$R_{\mathrm{tag}}$", rng("kuairand", "tag")),
        ("MIND", r"$R_{\mathrm{ret}}$ (synthetic sparse)", (min(mind["ret"].values()), max(mind["ret"].values()))),
        ("MIND", r"$R_{\mathrm{text}}$", (min(mind["text"].values()), max(mind["text"].values()))),
        ("MIND", r"$R_{\mathrm{cat}}$", (min(mind["cat"].values()), max(mind["cat"].values()))),
    ]
    fig, ax = plt.subplots(figsize=(W1, 2.55))
    y = list(range(len(rows)))[::-1]
    for yy, (ds, lab, (a, b)) in zip(y, rows):
        ax.barh(yy, 100 * b, height=0.55, color=BLUE if b > 0.05 else "#9fb4ea", zorder=2)
        if b - a > 1e-4:
            ax.plot([100 * a, 100 * b], [yy, yy], color=INK, lw=0.8, zorder=3)
            ax.plot([100 * a], [yy], "|", color=INK, ms=4, zorder=3)
        txt = f"{100*a:.1f}–{100*b:.1f}%" if b - a > 1e-3 else f"{100*b:.1f}%"
        ax.text(100 * b + 1.5, yy, txt, va="center", fontsize=6.5, color=INK)
    ax.axvline(5, color=RED, lw=0.9, ls="--", zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{ds}: {lab}" for ds, lab, _ in rows])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Lists on which the reference is constant (%); dashed: Check 1 limit (5%)")
    grid_x(ax)
    for yy in (2.5, 5.5):
        ax.axhline(yy + 0.5 - 0.5, color=GRID, lw=0.6)
    save(fig, "res_coverage")


def fig_rq1():
    """EV - BC under each reference (two panels)."""
    rc = readcsv(REPO / "rq1_rescore/results/rescore_contrasts.csv")

    def get(ref, m):
        r = next(x for x in rc if x["reference"] == ref and x["contrast"] == "EV - BC" and x["measure"] == m)
        return float(r["effect"]), float(r["ci_low"]), float(r["ci_high"])
    rec = [(r"$R_{\mathrm{ID}}$, pipeline", "rid"), (r"$R_{\mathrm{ID}}$, test start", "rid_ts"),
           (r"$R_{\mathrm{cat}}$, pipeline", "cat"), (r"$R_{\mathrm{cat}}$, test start", "cat_ts"),
           (r"$R_{\mathrm{text-ml}}$, pipeline", "mml12"), (r"$R_{\mathrm{text-ml}}$, test start", "mml12_ts"),
           (r"$R_{\mathrm{text-bge}}$, pipeline", "bgezh"), (r"$R_{\mathrm{text-bge}}$, test start", "bgezh_ts"),
           ("Permuted placebo", "perm")]
    pl = {r[1]: r for r in table_rows(TABLES / "rq1_placebo_table.tex")}
    kr = table_rows(TABLES / "rq1_placebo_table.tex")
    rand = []
    lab = None
    for r in kr:
        if r[0] == "KuaiRand":
            lab = "KuaiRand"
        if lab == "KuaiRand" and r[1] in ("$R_{\\mathrm{ID}}$", "$R_{\\mathrm{tag}}$", "Permuted", "Gaussian"):
            rand.append((r[1].replace("$R_{\\mathrm{ID}}$", r"$R_{\mathrm{ID}}$").replace("$R_{\\mathrm{tag}}$", r"$R_{\mathrm{tag}}$")
                         + ("" if r[1].startswith("$") else " placebo"), [cell(c) for c in r[2:5]]))
    ann = {r[0]: r for r in table_rows(TABLES / "rq1_table.tex")}
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.75), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.55})
    for k, (ax, rows, title) in enumerate([
            (axes[0], [(n, [get(ref, m) for m in ("own", "c_b", "r_tau")]) for n, ref in rec], "(a) KuaiRec"),
            (axes[1], rand, "(b) KuaiRand")]):
        n = len(rows)
        ys = list(range(n))[::-1]
        for j, m in enumerate(("own", "c_b", "r_tau")):
            off = (1 - j) * 0.22
            forest(ax, [y + off for y in ys], [r[1][j][0] for r in rows], [r[1][j][1] for r in rows],
                   [r[1][j][2] for r in rows], CAT[j], MARK[j], label=MEAS[m])
        ax.axvline(0, color=MUTED, lw=0.7)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("EV $-$ BC (positive: EV lists more conflicted)")
        grid_x(ax)
        for yy in ys[::2]:
            ax.axhspan(yy - 0.45, yy + 0.45, color=BAND, zorder=0, lw=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.55, 1.06), ncol=3, handletextpad=0.3, columnspacing=1.2)
    save(fig, "res_rq1")


def fig_validity():
    """Check 3: AUCs of controls, references and popularity in every validity setting."""
    vt = {r[1]: r for r in table_rows(TABLES / "validity_table.tex") if r[0] == "KuaiRec"}
    pc = table_rows(TABLES / "pc2_table.tex")
    rnd = json.load(open(TS / "results/kuairand/run_record.json"))["random"]["warm"]["summary"]
    mind = json.load(open(REPO / "mind_replication/results/record.json"))["validity"]["auc"]
    warm = json.load(open(REPO / "mind_replication/addendum2/results/addendum2_record.json"))["auc"] \
        if (REPO / "mind_replication/addendum2/results/addendum2_record.json").exists() else None
    a3 = json.load(open(REPO / "mind_replication/addendum3/results/addendum3_record.json"))["auc"]

    def pcrow(block, name):
        on = False
        for r in pc:
            if len(r) == 1:
                continue
        # pc2 rows after section headers; locate by order
        return None
    # pc2 table: parse rows in order with their block header
    blocks, cur = {}, None
    for line in (TABLES / "pc2_table.tex").read_text(encoding="utf-8").splitlines():
        m = re.search(r"\\emph\{([^}]*)\}", line)
        if m and "multicolumn" in line:
            cur = m.group(1)
            blocks[cur] = []
        elif cur and " & " in line and line.rstrip().endswith("\\\\"):
            blocks[cur].append([c.strip() for c in line.rstrip()[:-2].split(" & ")])

    def pick(bname, key, col):
        b = next(v for k, v in blocks.items() if k.startswith(bname))
        r = next(r for r in b if key in r[0])
        return cell(r[col])
    groups = []
    # KuaiRec, pipeline history (V2-pop column = index 5 after dropping strict)
    groups.append(("KuaiRec, pipeline history\n(vs popularity-matched)", [
        ("SVD-64 control", "control", cell(vt["Positive control (SVD-64 of training interactions)"][5])),
        (r"$R_{\mathrm{ID}}$", "ref", cell(vt["$R_{\\mathrm{ID}}$ (MiniLM, category-ID strings)"][5])),
        (r"$R_{\mathrm{text-ml}}$", "ref", cell(vt["$R_{\\mathrm{text\\text{-}ml}}$ (multilingual)"][5])),
        (r"$R_{\mathrm{text-bge}}$", "ref", cell(vt["$R_{\\mathrm{text\\text{-}bge}}$ (Chinese)"][5]))]))
    tb = "History ending at the test start"
    groups.append(("KuaiRec, test-start history\n(vs popularity-matched)", [
        ("SVD-64 control", "control", pick(tb, "SVD", 2)), ("MF control", "control", pick(tb, "MF", 2)),
        (r"$R_{\mathrm{ID}}$", "ref", pick(tb, "R_{\\mathrm{ID}}", 2)),
        (r"$R_{\mathrm{text-ml}}$", "ref", pick(tb, "text\\text{-}ml", 2)),
        (r"$R_{\mathrm{text-bge}}$", "ref", pick(tb, "text\\text{-}bge", 2))]))

    def rj(k):
        return rnd[k]["auc"], rnd[k]["ci"][0], rnd[k]["ci"][1]
    groups.append(("KuaiRand, random exposure\n(warm items)", [
        ("SVD-64 control", "control", rj("svd64")), ("MF control", "control", rj("mf")),
        (r"$R_{\mathrm{ID}}$", "ref", rj("minilm_id")), (r"$R_{\mathrm{tag}}$", "ref", rj("tags")),
        ("Popularity", "pop", rj("pop"))]))

    def mj(d, k):
        return d[k]["effect"], d[k]["ci_low"], d[k]["ci_high"]
    groups.append(("MIND, all shown items\n(clicked vs not clicked)", [
        ("SVD-64 control", "control", mj(mind, "svd")), ("MF control", "control", mj(mind, "mf")),
        (r"$R_{\mathrm{text}}$", "ref", mj(mind, "text")), ("Training popularity", "pop", mj(mind, "pop"))]))
    if warm:
        groups.append(("MIND, items with earlier clicks\n(post hoc)", [
            ("SVD-64 control", "control", mj(warm, "svd")), ("MF control", "control", mj(warm, "mf")),
            (r"$R_{\mathrm{text}}$", "ref", mj(warm, "text")), ("Training popularity", "pop", mj(a3, "train_pop"))]))
    style = {"control": (BLUE, "o", "Positive control"), "ref": (ORANGE, "s", "Reference"),
             "pop": (MUTED, "^", "Popularity")}
    n = sum(len(g[1]) for g in groups) + len(groups) - 1
    fig, ax = plt.subplots(figsize=(W2, 3.3))
    y = n
    yt, yl, seen = [], [], set()
    for gi, (gname, items) in enumerate(groups):
        top = y
        for name, role, (e, a, b) in items:
            c, mk, lab = style[role]
            forest(ax, [y], [e], [a], [b], c, mk, label=None if role in seen else lab)
            seen.add(role)
            yt.append(y)
            yl.append(name)
            y -= 1
        bot = y + 1
        if gi % 2 == 0:
            ax.axhspan(bot - 0.5, top + 0.5, color=BAND, zorder=0, lw=0)
        ax.text(0.765, (top + bot) / 2, gname, va="center", ha="left", fontsize=6.8, color=INK)
        y -= 1
    ax.axvline(0.5, color=MUTED, lw=0.8)
    ax.axvline(0.55, color=RED, lw=0.9, ls="--")
    ax.text(0.497, n + 0.9, "chance", ha="right", fontsize=6.3, color=MUTED)
    ax.text(0.553, n + 0.9, "Check 3 bound", ha="left", fontsize=6.3, color=INK)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.set_xlim(0.44, 0.76)
    ax.set_ylim(y + 0.5, n + 1.6)
    ax.set_xlabel("Per-user AUC of held-out (or clicked) items against negatives, 95% interval")
    grid_x(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=3)
    fig.subplots_adjust(right=0.78)
    save(fig, "res_validity")


def fig_positive_control():
    """Diagnosis of the failed positive control: AUC vs popularity-matched negatives across repairs."""
    blocks, cur = {}, None
    for line in (TABLES / "pc2_table.tex").read_text(encoding="utf-8").splitlines():
        m = re.search(r"\\emph\{([^}]*)\}", line)
        if m and "multicolumn" in line:
            cur = m.group(1)
            blocks[cur] = []
        elif cur and " & " in line and line.rstrip().endswith("\\\\"):
            blocks[cur].append([c.strip() for c in line.rstrip()[:-2].split(" & ")])
    vt = {r[1]: r for r in table_rows(TABLES / "validity_table.tex") if r[0] == "KuaiRec"}
    steps = [("Pipeline\nhistory", None), ("Random holdout\n(sanity)", "Random holdout"),
             ("Model\nscore", "Main split, model score"), ("Warm\nitems", "Main split, items"),
             ("Test-start\nhistory", "History ending"), ("Test start,\nweek-matched", "Test start, negatives")]
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    xs = range(len(steps))
    series = {"SVD": [], "MF": [], "ref": []}
    for x, (lab, key) in zip(xs, steps):
        if key is None:
            series["SVD"].append((x, cell(vt["Positive control (SVD-64 of training interactions)"][5])))
            refs = [cell(vt[k][5]) for k in vt if k.startswith("$R_")]
        else:
            b = next(v for k, v in blocks.items() if k.startswith(key))
            col = 2
            for r in b:
                if "SVD" in r[0] and r[col] != "--":
                    series["SVD"].append((x, cell(r[col])))
                if "MF" in r[0] and r[col] != "--":
                    series["MF"].append((x, cell(r[col])))
            refs = [cell(r[col]) for r in b if r[0].startswith("$R_") and r[col] != "--"]
        if refs:
            lo, hi = min(r[0] for r in refs), max(r[0] for r in refs)
            ax.add_patch(Rectangle((x - 0.18, lo), 0.36, max(hi - lo, 0.002), color=ORANGE, alpha=0.85, lw=0, zorder=3))
    for k, (c, mk, lab) in {"SVD": (BLUE, "o", "SVD-64 control"), "MF": (PURPLE, "D", "MF control")}.items():
        pts = series[k]
        ax.plot([p[0] for p in pts], [p[1][0] for p in pts], color=c, lw=0.8, ls=":", zorder=2)
        forest(ax, [p[1][0] for p in pts], [p[0] for p in pts], [None] * len(pts), [None] * len(pts), c, mk, label=lab)
    # forest() is horizontal; draw markers directly instead
    ax.cla()
    for x, (lab, key) in zip(xs, steps):
        pass
    # redraw cleanly
    for k, (c, mk, lab) in {"SVD": (BLUE, "o", "SVD-64 control"), "MF": (PURPLE, "D", "MF control")}.items():
        pts = series[k]
        ax.plot([p[0] for p in pts], [p[1][0] for p in pts], linestyle="none", marker=mk, ms=4.5, color=c,
                mec="white", mew=0.6, label=lab, zorder=4)
    for x, (lab, key) in zip(xs, steps):
        if key is None:
            refs = [cell(vt[k][5]) for k in vt if k.startswith("$R_{\\mathrm{ID}}$") or k.startswith("$R_{\\mathrm{text")]
        else:
            b = next(v for k, v in blocks.items() if k.startswith(key))
            refs = [cell(r[2]) for r in b if r[0].startswith("$R_") and r[2] != "--"]
        if refs:
            lo, hi = min(r[0] for r in refs), max(r[0] for r in refs)
            ax.add_patch(Rectangle((x - 0.17, lo), 0.34, max(hi - lo, 0.003), color=ORANGE, lw=0, zorder=3,
                                   label="References (range)" if x == 0 else None))
    ax.axhline(0.5, color=MUTED, lw=0.7)
    ax.axhline(0.55, color=RED, lw=0.9, ls="--")
    ax.text(len(steps) - 0.5, 0.553, "Check 3 bound", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([s[0] for s in steps], fontsize=6.3)
    ax.set_ylabel("AUC vs popularity-matched items")
    ax.set_ylim(0.44, 0.82)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=6.3, handletextpad=0.3)
    save(fig, "res_positive_control")


def fig_violation_alpha():
    rows = readcsv(REPO / "review_v8/results/violation_by_alpha.csv")
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for j, (ds, name) in enumerate((("kuairec", "KuaiRec"), ("kuairand", "KuaiRand"))):
        r = [x for x in rows if x["dataset"] == ds and x["reference"] == "real"]
        xs = [float(x["alpha"]) for x in r]
        ys = [100 * float(x["viol_own"]) for x in r]
        ax.plot(xs, ys, color=CAT[j], lw=1.4, marker=MARK[j], ms=3, mec="white", mew=0.4)
        ax.text(xs[-1] + 0.02, ys[-1], name, color=INK, va="center", fontsize=7)
    ax.axhline(0, color=RED, lw=1.4)
    ax.text(0.5, 2.0, "Per-user gate: 0% at every $\\alpha_{\\max}$ (by construction)", ha="center", fontsize=6.6)
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"Global mixing weight $\alpha$ (0 = BC, 1 = EV)")
    ax.set_ylabel("User–seed pairs above own BC list (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    save(fig, "res_violation_alpha")


def fig_frontier():
    # data: the original pgfplots source; fig_frontier.tex itself only includes the PDF drawn here
    src = (TABLES / "fig_frontier_pgf.tex").read_text(encoding="utf-8")
    panels = src.split("\\nextgroupplot")[1:]
    assert len(panels) == 2, "frontier data not found in fig_frontier_pgf.tex"
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw={"wspace": 0.28})
    for ax, p, title in zip(axes, panels, ("(a) KuaiRec", "(b) KuaiRand")):
        plots = re.findall(r"\\addplot\[([^\]]*)\] coordinates \{(.*?)\};", p, re.S)
        for opts, coords in plots:
            pts = [tuple(map(float, c.split(","))) for c in re.findall(r"\(([^)]*)\)", coords)]
            xs, ys = [a for a, _ in pts], [b for _, b in pts]
            if "salGray" in opts:
                ax.plot(xs, ys, color=MUTED, lw=1.0, ls="--", marker="s", ms=2.2, label=r"Global mixing, $\alpha\in\{0,0.05,\ldots,1\}$")
            elif "star" in opts:
                ax.plot(xs, ys, linestyle="none", marker="*", ms=9, color=RED, mec="white", mew=0.5, label=r"Gate (validation-selected $\alpha_{\max}$)", zorder=5)
            elif "salPurple" in opts:
                ax.plot(xs, ys, linestyle="none", marker="D", ms=4, color=PURPLE, label="G-conf, G-acc", zorder=4)
            elif "salBlue" in opts:
                ax.plot(xs, ys, color=BLUE, lw=1.4, marker="o", ms=3.2, label=r"Per-user gate, $\alpha_{\max}$ sweep", zorder=3)
            elif "salOrange" in opts:
                ax.axvline(xs[0], color=ORANGE, lw=0.8, ls=":")
        for lab, x, y in re.findall(r"\\node\[[^\]]*\] at \(axis cs:([^,]*),([^)]*)\) \{([^}]*)\}", p) and [] or []:
            pass
        for m in re.finditer(r"\\node\[([^\]]*)\] at \(axis cs:([^,]*),([^)]*)\) \{([^}]*)\}", p):
            opt, t = m.group(1), m.group(4).replace("$=$", "=")
            ha = "right" if "east" in opt else ("left" if "west" in opt else "center")
            va = "top" if "north" in opt else ("bottom" if "south" in opt else "center")
            dx = -3 if ha == "right" else (3 if ha == "left" else 0)
            ax.annotate(t, (float(m.group(2)), float(m.group(3))), xytext=(dx, 0), textcoords="offset points",
                        fontsize=6.5, ha=ha, va=va)
        lims = re.search(r"xmin=([\d.]+), xmax=([\d.]+), ymin=([\d.]+), ymax=([\d.]+)", p)
        if lims:
            ax.set_xlim(float(lims.group(1)), float(lims.group(2)))
            ax.set_ylim(float(lims.group(3)), float(lims.group(4)))
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(r"Mean list conflict under $R_{\mathrm{ID}}$ (lower is better)")
        ax.set_ylabel("NDCG@10")
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4)
    save(fig, "res_frontier")


def fig_gate_contrasts():
    d = json.load(open(TS / "v16_control_cb_rtau.json"))
    comps = [("G-conf", "G-conf"), ("G-acc", "G-acc"), ("G-grid@1.00", "EV"), ("BC", "BC")]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 1.9), gridspec_kw={"wspace": 0.35})
    for ax, ds, title in zip(axes, ("kuairec", "kuairand"), ("(a) KuaiRec", "(b) KuaiRand")):
        con = d[ds]["contrasts"]
        rows = [(lab, [next(e for e in con if e["contrast"] == f"PU - {c}" and e["measure"] == m) for m in ("own", "c_b", "r_tau")])
                for c, lab in comps if not (ds == "kuairand" and c == "G-grid@1.00")]
        ys = list(range(len(rows)))[::-1]
        for j, m in enumerate(("own", "c_b", "r_tau")):
            off = (1 - j) * 0.22
            forest(ax, [y + off for y in ys], [r[1][j]["effect"] for r in rows], [r[1][j]["ci_low"] for r in rows],
                   [r[1][j]["ci_high"] for r in rows], CAT[j], MARK[j], label=MEAS[m])
        ax.axvline(0, color=MUTED, lw=0.7)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"Gate $-$ {r[0]}" + (" (= EV)" if ds == "kuairand" and r[0] == "G-conf" else "") for r in rows])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Difference in conflict (negative: Gate lists less conflicted)")
        grid_x(ax)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.3), ncol=3)
    save(fig, "res_gate_contrasts")


def fig_placebo_ratios():
    rows = readcsv(REPO / "review_v8/results/placebo_ratios.csv")
    keys = []
    for r in rows:
        k = (r["dataset"], r["comparator"], r["measure"])
        if k not in keys and r["measure"] in ("own", "c_b", "r_tau"):
            keys.append(k)
    fig, ax = plt.subplots(figsize=(W1, 3.5))
    ys = list(range(len(keys)))[::-1]
    lo_clip, hi_clip = -1.0, 3.5
    ax.axvspan(0.75, hi_clip, color="#e8eefb", lw=0, zorder=0)
    ax.axvspan(lo_clip, 0.25, color=BAND, lw=0, zorder=0)
    for j, (pl, lab) in enumerate((("perm", "Permuted"), ("gauss", "Gaussian"))):
        for y, k in zip(ys, keys):
            r = next((x for x in rows if (x["dataset"], x["comparator"], x["measure"]) == k and x["placebo"] == pl), None)
            yy = y + (0.17 if j == 0 else -0.17)
            if r is None or r["real_excludes_0"] != "True" or r["ratio"] in ("", "nan"):
                if j == 0:
                    ax.text(lo_clip + 0.05, y, "n/a: real effect includes 0", fontsize=5.8, va="center", color=MUTED)
                continue
            e, a, b = float(r["ratio"]), float(r["ratio_ci_low"]), float(r["ratio_ci_high"])
            ax.plot([max(a, lo_clip), min(b, hi_clip)], [yy, yy], color=CAT[j], lw=1.0)
            if b > hi_clip:
                ax.annotate("", (hi_clip, yy), (hi_clip - 0.25, yy), arrowprops=dict(arrowstyle="->", color=CAT[j], lw=0.8))
            ax.plot([min(max(e, lo_clip), hi_clip)], [yy], marker=MARK[j], ms=4, color=CAT[j], mec="white", mew=0.5,
                    linestyle="none", label=lab if y == ys[0] else None)
    ax.axvline(1, color=MUTED, lw=0.6, ls=":")
    ax.text(hi_clip - 0.05, len(keys) - 0.35, "agnostic zone (≥0.75)", fontsize=6.2, color=INK, ha="right")
    ax.text(0.2, len(keys) - 0.35, "dependent (<0.25)", fontsize=6.2, color=INK, ha="right")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{'KuaiRec' if k[0]=='kuairec' else 'KuaiRand'}: Gate $-$ {k[1]}, {MEAS[k[2]]}" for k in keys], fontsize=6.4)
    for yy in ys:
        if keys[len(keys) - 1 - yy][1] != keys[max(len(keys) - 2 - yy, 0)][1] and yy > 0:
            pass
    ax.set_xlim(lo_clip, hi_clip)
    ax.set_ylim(-0.7, len(keys) + 0.4)
    ax.set_xlabel("Placebo effect / real-reference effect (95% interval)")
    grid_x(ax)
    ax.axhline(5.5, color=MUTED, lw=0.6)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, "res_placebo_ratios")


def fig_protection():
    """What is protected: violation rate under the real reference, by list type (pipeline and test start)."""
    out = {}
    for ds, sub in (("kuairec", "kuairec"), ("kuairand", "kuairand")):
        ce = json.load(open(REPO / f"placebo/results_{sub}/cross_eval/cross_eval.json"))
        ts = json.load(open(TS / f"results/{ds}/local/cross_eval/cross_eval.json"))
        arm = {r["arm"]: r for r in readcsv(REPO / f"robust_criterion/results_{sub}/rid/arm_summary.csv")}
        out[ds] = [("Gate (real reference)", 0.0, 0.0),
                   ("Gate (permuted)", ce["perm"]["summary"]["PU"]["viol_own"], ts["perm"]["summary"]["PU"]["viol_own"]),
                   ("Gate (Gaussian)", ce["gauss"]["summary"]["PU"]["viol_own"], ts["gauss"]["summary"]["PU"]["viol_own"]),
                   ("G-conf", float(arm["G-conf"]["viol_own_mean"]), None),
                   ("G-acc", float(arm["G-acc"]["viol_own_mean"]), None),
                   ("EV (ungated)", float(arm["IQL"]["viol_own_mean"]) if "IQL" in arm else None, None)]
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    labels = [r[0] for r in out["kuairec"]]
    ys = list(range(len(labels)))[::-1]
    for j, (ds, name) in enumerate((("kuairec", "KuaiRec"), ("kuairand", "KuaiRand"))):
        for y, (lab, v, vts) in zip(ys, out[ds]):
            yy = y + (0.18 if j == 0 else -0.18)
            if v is None:
                continue
            ax.barh(yy, 100 * v, height=0.32, color=CAT[j], label=name if y == ys[0] else None, zorder=2)
            if vts is not None and lab != "Gate (real reference)":
                ax.plot([100 * vts], [yy], marker="|", ms=7, mew=1.4, color=INK, zorder=3,
                        label="Test-start history" if (j == 0 and lab == "Gate (permuted)") else None)
            ax.text(100 * v + 1, yy, f"{100*v:.1f}", va="center", fontsize=6.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 78)
    ax.set_xlabel("User–seed pairs above own BC list under real $R_{\\mathrm{ID}}$ (%)")
    grid_x(ax)
    ax.legend(loc="upper right", fontsize=6.3)
    save(fig, "res_protection")


def fig_teststart():
    fig, ax = plt.subplots(figsize=(W1, 2.9))
    allv = []
    for j, (ds, name) in enumerate((("kuairec", "KuaiRec"), ("kuairand", "KuaiRand"))):
        loc = json.load(open(TS / f"results/{ds}/local/rq3_teststart_local.json"))
        first = True
        for ref, r in loc.items():
            if ref == "dataset":
                continue
            for s in r["state"]:
                x, y = s["pipeline"], s["teststart"]
                lo, hi = s["teststart_ci"]
                sig = lo > 0 or hi < 0
                ax.plot([x, x], [lo, hi], color=CAT[j], lw=0.5, alpha=0.6)
                ax.plot([x], [y], marker=MARK[j], ms=3.6, color=CAT[j], mec=CAT[j] if sig else CAT[j],
                        mfc=CAT[j] if sig else "white", mew=0.7, linestyle="none",
                        label=name if first else None)
                first = False
                allv += [x, y]
    m = max(abs(v) for v in allv) * 1.08
    ax.plot([-m, m], [-m, m], color=MUTED, lw=0.6, ls="--")
    ax.axhline(0, color=GRID, lw=0.6)
    ax.axvline(0, color=GRID, lw=0.6)
    ax.set_xlim(-m, m)
    ax.set_ylim(-m, m)
    ax.set_xlabel("Gate contrast, pipeline history")
    ax.set_ylabel("Same contrast, test-start history (95% interval)")
    ax.text(0.98 * m, 0.92 * m, "$y=x$", ha="right", fontsize=6.5, color=MUTED)
    ax.plot([], [], marker="o", ms=3.6, mfc="white", mec=MUTED, linestyle="none", label="interval includes 0")
    ax.legend(loc="lower right", fontsize=6.5)
    save(fig, "res_teststart")


def fig_decomposition():
    rows = readcsv(REPO / "review_v8/results/decomposition.csv")
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    keys = [(ds, ref, comp) for ds in ("kuairec",) for comp in ("G-conf", "G-acc") for ref in ("real", "perm", "gauss")]
    ys = list(range(len(keys)))[::-1]
    for y, (ds, ref, comp) in zip(ys, keys):
        g = {r["component"]: float(r["effect"]) for r in rows if (r["dataset"], r["reference"], r["comparator"]) == (ds, ref, comp)}
        a = g.get("A_excess_removed", 0)
        tot = -g.get("PU-G", 0)
        share = a / tot if tot else 0
        ax.barh(y, 100 * share, color=BLUE, height=0.55, zorder=2)
        ax.barh(y, 100 * (1 - share), left=100 * share, color="#c9d6f5", height=0.55, zorder=2)
        ax.text(100 * share - 2, y, f"{share:.2f}", va="center", ha="right", color="white", fontsize=6.3)
    ax.set_yticks(ys)
    RN = {"real": r"real $R_{\mathrm{ID}}$", "perm": "permuted", "gauss": "Gaussian"}
    ax.set_yticklabels(["Gate $-$ " + c + ", " + RN[r] for _, r, c in keys])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the Gate's Conf advantage over global mixing (%), KuaiRec")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Excess above BC removed by the gate"),
                       Patch(color="#c9d6f5", label="Difference in slack below BC")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.3)
    grid_x(ax)
    save(fig, "res_decomposition")


def fig_mind():
    rows = readcsv(REPO / "mind_replication/results/contrasts.csv")
    rec = json.load(open(REPO / "mind_replication/results/record.json"))
    fig, axes = plt.subplots(1, 2, figsize=(W2, 1.9), gridspec_kw={"wspace": 0.55, "width_ratios": [1.1, 1]})
    refs = [("ret", r"$R_{\mathrm{ret}}$ (sparse)"), ("text", r"$R_{\mathrm{text}}$"), ("perm", "Permuted"), ("gauss", "Gaussian")]
    ax = axes[0]
    ys = list(range(len(refs)))[::-1]
    for j, m in enumerate(("own", "c_b", "r_tau")):
        off = (1 - j) * 0.22
        vals = [next(r for r in rows if r["scored_ref"] == k and r["contrast"] == "EV - BC" and r["measure"] == m) for k, _ in refs]
        forest(ax, [y + off for y in ys], [float(v["effect"]) for v in vals], [float(v["ci_low"]) for v in vals],
               [float(v["ci_high"]) for v in vals], CAT[j], MARK[j], label=MEAS[m])
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in refs])
    ax.set_title("(a) EV $-$ BC by scoring reference", loc="left", fontweight="bold")
    ax.set_xlabel("Difference in conflict")
    grid_x(ax)
    ax.legend(loc="lower left", fontsize=6.3, ncol=3, bbox_to_anchor=(0, 1.08))
    ax = axes[1]
    cells = rec["placebo_decision"]["cells"]
    keys = list(cells)
    ys = list(range(len(keys)))[::-1]
    ax.axvspan(0.75, 1.6, color="#e8eefb", lw=0, zorder=0)
    for j, pl in enumerate(("perm", "gauss")):
        forest(ax, [y + (0.15 if j == 0 else -0.15) for y in ys], [cells[k]["placebo"][pl]["ratio"] for k in keys],
               [None] * len(keys), [None] * len(keys), CAT[j], MARK[j], label="Permuted" if j == 0 else "Gaussian")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"Gate $-$ {k.split('/')[0]}, {MEAS[k.split('/')[1]]}" for k in keys])
    ax.set_xlim(0, 1.6)
    ax.axvline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_title("(b) Placebo/real ratio of the gate's advantage", loc="left", fontweight="bold")
    ax.set_xlabel("Ratio (shaded: ≥0.75)")
    grid_x(ax)
    ax.legend(loc="lower left", fontsize=6.3)
    save(fig, "res_mind")


# =================================================================== METHOD DIAGRAMS
def box(ax, x, y, w, h, text, fc="#ffffff", ec=MUTED, fs=7, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, color=MUTED, style="-|>", lw=0.9):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0))


def meth_conflict():
    """How list conflict is computed and why a sparse reference measures score shape (example values)."""
    f = [0.92, 0.85, 0.80, 0.71, 0.66, 0.60, 0.52, 0.47, 0.41, 0.35]
    a_sparse = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    a_full = [0.31, 0.64, 0.22, 0.58, 0.47, 0.70, 0.29, 0.66, 0.40, 0.55]

    def nrm(v):
        lo, hi = min(v), max(v)
        return [0.0] * len(v) if hi - lo < 1e-12 else [(x - lo) / (hi - lo) for x in v]
    nf = nrm(f)
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.15), gridspec_kw={"wspace": 0.45, "width_ratios": [1, 1, 0.9]})
    pos = list(range(1, 11))
    for ax, a, title in ((axes[0], a_sparse, "(a) Retrieval-derived reference:\nzero for every listed item"),
                         (axes[1], a_full, "(b) Item-complete reference")):
        na = nrm(a)
        ax.bar([p - 0.18 for p in pos], nf, width=0.34, color=BLUE, label=r"$\mathcal{N}_L(f)$ (policy score)")
        ax.bar([p + 0.18 for p in pos], na, width=0.34, color=ORANGE, label=r"$\mathcal{N}_L(a)$ (reference)")
        conf = sum(abs(x - y) for x, y in zip(nf, na)) / len(nf)
        ax.set_title(title, loc="left", fontsize=7.2, fontweight="bold")
        ax.text(0.98, 0.96, f"Conf $=$ {conf:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_xticks(pos)
        ax.set_xlabel("List position (top-10)")
        ax.set_ylim(0, 1.18)
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Min–max normalized within list")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.06, -0.02), ncol=2, fontsize=6.6)
    ax = axes[2]
    ax.axis("off")
    ax.text(0, 1.0, "Three conflict measures", fontsize=7.2, fontweight="bold", va="top")
    lines = [r"Conf: $\frac{1}{|L|}\sum_i |\mathcal{N}_L(f_i)-\mathcal{N}_L(a_i)|$, own scores $f$",
             r"$C_b$: same, with BC's score $b$ for every policy",
             r"$R_\tau=(1-\tau_b)/2$: rank disagreement",
             "", "If $a\\equiv 0$ in a list, $\\mathcal{N}_L(a)\\equiv0$ and",
             "Conf = mean normalized score:", "a property of the policy's score",
             "shape, not of semantics (Check 1)."]
    for k, t in enumerate(lines):
        ax.text(0, 0.86 - 0.115 * k, t, fontsize=6.6, va="top")
    save(fig, "meth_conflict")


# ---- pipeline-figure style (matches fig_method_overview_v3): dashed panels, pastel boxes, icons
P_GREEN, P_PEACH, P_LAV, P_BLUE, P_SAND = "#dbe9d6", "#f6e3cc", "#e5dcec", "#d3e8ee", "#efe6b6"
E_GREEN, E_PEACH, E_LAV, E_BLUE, E_SAND = "#8aa886", "#c9a27c", "#9d8bb0", "#7fa9b8", "#b9a85a"
LINE, PANEL = "#4b6b84", "#8a96a3"


def panel(ax, x, y, w, h, title, bottom=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc="none",
                                ec=PANEL, lw=0.9, ls=(0, (4, 3))))
    if bottom:
        ax.text(x + 0.12, y + 0.08, title, ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
    else:
        ax.text(x + 0.12, y + h - 0.1, title, ha="left", va="top", fontsize=7.4, fontweight="bold", color=INK)


def sbox(ax, x, y, w, h, text, fc, ec, fs=6.6, bold_first=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.8))
    if bold_first and "\n" in text:
        head, rest = text.split("\n", 1)
        ax.text(x + w / 2, y + h - 0.16, head, ha="center", va="top", fontsize=fs + 0.4, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + (h - 0.42) / 2, rest, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.15)


def conn(ax, pts, dashed=False, color=LINE, head=True):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=0.9, ls=(0, (3, 2)) if dashed else "-",
            solid_capstyle="round")
    if head:
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7,
                                                          shrinkA=0, shrinkB=0))


def icon_db(ax, cx, cy, w=0.42, h=0.5):
    from matplotlib.patches import Ellipse
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec="#6b7280", lw=0.7))
    for yy in (cy + h / 2, cy + h / 6, cy - h / 6):
        ax.add_patch(Ellipse((cx, yy), w, 0.12, fc="white", ec="#6b7280", lw=0.7))
    ax.add_patch(Ellipse((cx, cy - h / 2), w, 0.12, fc="white", ec="#6b7280", lw=0.7))


def icon_grid(ax, cx, cy, w=0.55, h=0.45, fills=None, rows=3, cols=4):
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            fc = fills[r][c] if fills else "white"
            ax.add_patch(Rectangle((cx - w / 2 + c * cw, cy - h / 2 + r * ch), cw, ch, fc=fc, ec="#6b7280", lw=0.5))


def icon_list(ax, cx, cy, w=0.42, h=0.55):
    ax.add_patch(Rectangle((cx - w / 2 + 0.07, cy - h / 2 - 0.05), w, h, fc="#eef0f2", ec="#6b7280", lw=0.5))
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec="#6b7280", lw=0.6))
    for k in range(4):
        yy = cy + h / 2 - 0.12 - k * 0.11
        ax.plot([cx - w / 2 + 0.08, cx + w / 2 - 0.08], [yy, yy], color="#4b5563", lw=0.6)


def icon_bars(ax, cx, cy, w=0.5, h=0.45):
    vals = [0.95, 0.75, 0.6, 0.42, 0.3]
    bw = w / len(vals)
    for k, v in enumerate(vals):
        ax.add_patch(Rectangle((cx - w / 2 + k * bw + 0.01, cy - h / 2), bw - 0.03, h * v, fc=P_BLUE, ec=E_BLUE, lw=0.5))
    ax.plot([cx - w / 2, cx + w / 2], [cy - h / 2, cy - h / 2], color="#6b7280", lw=0.6)


def sbox2(ax, x, y, w, h, head, body, fc, ec, fs=5.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 0.12, head, ha="center", va="top", fontsize=fs + 0.5, fontweight="bold", color=INK,
            linespacing=1.05)
    ax.text(x + w / 2, y + 0.12, body, ha="center", va="bottom", fontsize=fs, color=INK, linespacing=1.15)


def meth_audit():
    fig, ax = plt.subplots(figsize=(W2, 2.9))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.35)
    ax.axis("off")
    panel(ax, 0.05, 0.1, 1.95, 4.15, "(a) Inputs")
    items = [(icon_list, "Ranked lists"), (icon_bars, "Policy scores"),
             (lambda a, x, y: icon_grid(a, x, y, w=0.5, h=0.4, fills=[[P_GREEN, "white", P_LAV, "white"],
                                                                       ["white", P_BLUE, "white", P_GREEN],
                                                                       [P_LAV, "white", P_SAND, "white"]]),
              "Reference\nscores $a$"),
             (icon_db, "Interaction\nlogs")]
    for k, (fn, lab) in enumerate(items):
        y = 3.4 - k * 0.9
        fn(ax, 0.45, y)
        ax.text(0.85, y, lab, va="center", fontsize=6.6, color=INK)
    checks = [("1  Coverage", "non-constant in\n≥95% of lists", P_BLUE, E_BLUE),
              ("2  Category\nvalidity", "categories >3×\nchance, no names", P_LAV, E_LAV),
              ("3  Engagement\nvalidity", "control passes;\n>0.55, > placebos", P_SAND, E_SAND),
              ("4  Anchors", "semantic list\nbelow random", P_GREEN, E_GREEN),
              ("5  Placebo\nreference", "permuted and\nGaussian rerun", P_PEACH, E_PEACH)]
    fails = ["no conflict claim\nunder that\nreference", "no semantic\nreading of\nconflict",
             "conflict read as\ncategory\ncoherence", "measure dropped;\nnear-null:\nno claim",
             "advantage is not\nevidence of\nsemantics"]
    bw, gap, x0 = 1.15, 0.12, 2.42
    panel(ax, 2.28, 2.0, 6.5, 2.25, "(b) Five checks on the reference")
    panel(ax, 2.28, 0.1, 6.5, 1.75, "(c) What a failure licenses", bottom=True)
    yb, bh = 2.15, 1.65
    for k, ((head, body, fc, ec), fl) in enumerate(zip(checks, fails)):
        x = x0 + k * (bw + gap)
        sbox2(ax, x, yb, bw, bh, head, body, fc, ec)
        if k < 4:
            conn(ax, [(x + bw, yb + bh / 2), (x + bw + gap, yb + bh / 2)])
        sbox(ax, x, 0.5, bw, 1.05, fl, "white", "#9aa3ad", fs=5.7)
        conn(ax, [(x + bw / 2, yb), (x + bw / 2, 1.55)], dashed=True)
    conn(ax, [(2.0, yb + bh / 2), (x0, yb + bh / 2)])
    xe = x0 + 4 * (bw + gap) + bw
    sbox(ax, 8.95, 2.0, 1.6, 2.25, "Conflict claim\nstated with its\nreference,\nmeasure, and\nhistory state",
         P_PEACH, E_PEACH, fs=6.2)
    conn(ax, [(xe, yb + bh / 2), (8.95, yb + bh / 2)])
    ax.text((xe + 8.95) / 2, yb + bh / 2 + 0.07, "pass", fontsize=5.6, color=LINE, ha="center", va="bottom")
    save(fig, "meth_audit")


def meth_gate():
    """Per-user gate vs one global weight (example values for six users)."""
    bc = [0.42, 0.35, 0.50, 0.30, 0.46, 0.38]
    glob = [0.47, 0.31, 0.55, 0.27, 0.44, 0.43]       # conflict of each user's list at one global alpha
    gate = [0.40, 0.31, 0.49, 0.27, 0.44, 0.36]       # per-user largest feasible alpha
    fig, ax = plt.subplots(figsize=(W1, 2.25))
    xs = list(range(1, 7))
    ax.bar(xs, bc, width=0.6, color="#e4e4e4", label="User's BC list (bound)", zorder=1)
    for x, b, g in zip(xs, bc, glob):
        viol = g > b
        ax.plot([x - 0.18], [g], marker="s", ms=5, color=ORANGE, mec="white", mew=0.5, linestyle="none", zorder=3)
        if viol:
            ax.annotate("", (x - 0.18, g + 0.004), (x - 0.18, b), arrowprops=dict(arrowstyle="-", color=RED, lw=1.2))
    ax.plot([x + 0.18 for x in xs], gate, marker="o", ms=5, color=BLUE, mec="white", mew=0.5, linestyle="none", zorder=3)
    ax.plot([], [], marker="s", ms=5, color=ORANGE, linestyle="none", label=r"One global weight $\alpha$")
    ax.plot([], [], marker="o", ms=5, color=BLUE, linestyle="none", label=r"Per-user gate: largest feasible $\alpha_u$")
    ax.plot([], [], color=RED, lw=1.2, label="Violation (above own BC list)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"user {x}" for x in xs])
    ax.set_ylabel("List conflict")
    ax.set_ylim(0.2, 0.64)
    ax.legend(loc="lower left", fontsize=6.1, ncol=2, bbox_to_anchor=(-0.02, 1.0), columnspacing=0.8)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    save(fig, "meth_gate")


def meth_placebo():
    fig, ax = plt.subplots(figsize=(W1, 3.15))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    # (a) references
    panel(ax, 0.1, 6.25, 9.8, 2.85, "(a) Reference given to the gate")
    real = [[P_GREEN, P_GREEN, P_LAV, P_LAV], [P_BLUE, P_BLUE, P_SAND, P_SAND], [P_PEACH, P_PEACH, P_GREEN, P_GREEN]]
    perm = [[P_SAND, P_GREEN, P_BLUE, P_LAV], [P_GREEN, P_PEACH, P_LAV, P_BLUE], [P_PEACH, P_SAND, P_GREEN, P_GREEN]]
    noise = [["#d7d7d7", "#eeeeee", "#c4c4c4", "#e2e2e2"], ["#efefef", "#cfcfcf", "#e6e6e6", "#d0d0d0"],
             ["#dadada", "#f1f1f1", "#cbcbcb", "#e9e9e9"]]
    labs = [("Gaussian noise", noise), ("Permuted", perm), ("Real $R_{\\mathrm{ID}}$", real)]
    xs = [1.85, 5.0, 8.15]
    for x, (lab, f) in zip(xs, labs):
        icon_grid(ax, x, 7.55, w=1.5, h=1.05, fills=f)
        ax.text(x, 6.55, lab, ha="center", fontsize=6.8, color=INK)
    # pipeline rerun
    sbox(ax, 0.9, 4.5, 8.2, 1.25, "Same pipeline, rerun on each reference:\nre-select $\\alpha_{\\max}$, G-conf, and G-acc on validation",
         P_GREEN, E_GREEN, fs=6.3)
    for x in xs:
        conn(ax, [(x, 6.25), (x if abs(x - 5.0) < 0.1 else (3.0 if x < 5 else 7.0), 5.7)])
    sbox(ax, 2.6, 3.05, 4.8, 1.05, "Per-user gate", P_PEACH, E_PEACH, fs=7)
    conn(ax, [(5.0, 4.55), (5.0, 4.1)])
    # (b) read-outs
    panel(ax, 0.1, 0.1, 9.8, 2.55, "(b) Read-outs")
    sbox(ax, 0.4, 0.3, 4.3, 1.75, "Check 5: ratio of the\nplacebo to the real\nadvantage over\nglobal mixing", P_LAV, E_LAV, fs=6.1)
    sbox(ax, 5.2, 0.3, 4.2, 1.75, "Cross-evaluation:\nplacebo-chosen lists\nscored under the\nreal reference", P_BLUE, E_BLUE, fs=6.1)
    conn(ax, [(4.0, 3.05), (2.55, 2.05)])
    conn(ax, [(6.0, 3.05), (7.3, 2.05)])
    conn(ax, [(8.15 + 0.78, 7.55), (9.68, 7.55), (9.68, 1.18), (9.4, 1.18)], dashed=True)
    ax.text(9.58, 3.9, "real reference", rotation=90, fontsize=5.6, color=LINE, ha="right", va="center")
    save(fig, "meth_placebo")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for fn in (fig_coverage, fig_rq1, fig_validity, fig_positive_control, fig_violation_alpha, fig_frontier,
               fig_gate_contrasts, fig_placebo_ratios, fig_protection, fig_teststart, fig_decomposition, fig_mind,
               meth_conflict, meth_audit, meth_gate, meth_placebo):
        fn()
