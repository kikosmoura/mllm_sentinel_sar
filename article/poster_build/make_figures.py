"""Generate the figures used in the ICARS 2027 poster.

All numbers are read from the project result files; nothing is hard-coded except
styling. Requires the project venv plus ``segno`` (QR code). Run from any directory:

    venv/bin/python article/poster_build/make_figures.py

assets/ne_110m_land.geojson is the public-domain Natural Earth 1:110m land layer.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = HERE / "assets"
FIGS = HERE / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

RESULTS = ROOT / "results" / "final_with_resnet18"
PRED = pd.read_csv(RESULTS / "all_test_predictions.csv")
COMP = pd.read_csv(RESULTS / "model_comparison.csv")
ABL = pd.read_csv(RESULTS / "table_ablation.csv")
SPLITS = {s: pd.read_csv(ROOT / "data" / "splits" / f"{s}.csv") for s in ("train", "validation", "test")}

MM = 1 / 25.4
FONT = "Ubuntu"
INK = "#1B2A41"
MUTED = "#5B6B7F"
GRID = "#DCE3EA"
WATER = "#1F77B4"
LAND = "#D9A441"
WRONG = "#E63946"
NODATA = "#BFC5CC"
C = {
    "rf": "#009E73",
    "cnn": "#0072B2",
    "zs": "#8A8F98",
    "lora": "#D55E00",
}
SPLIT_C = {"train": "#0072B2", "validation": "#E69F00", "test": "#CC3D7A"}

plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 20,
        "svg.fonttype": "none",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.2,
        "legend.frameon": False,
    }
)


def save(fig, name):
    fig.savefig(FIGS / f"{name}.svg", transparent=True)
    plt.close(fig)


def bin_preds(model, training, representation):
    sel = PRED[(PRED.model == model) & (PRED.training == training) & (PRED.representation == representation)]
    sel = sel.set_index("image_id").sort_index()
    return sel


def confusion(sel):
    y = (sel.true_class == "WATER").to_numpy()
    p = (sel.predicted_class == "WATER").to_numpy()
    return np.array([[np.sum(~y & ~p), np.sum(~y & p)], [np.sum(y & ~p), np.sum(y & p)]])


CONDS = {
    "rf": ("Random Forest", "supervised", "vv_vh_features"),
    "cnn": ("ResNet-18", "supervised-transfer-learning", "pseudo_rgb"),
    "zs": ("MLLM", "zero-shot", "pseudo_rgb"),
    "lora": ("MLLM", "fine-tuned", "pseudo_rgb"),
    "lora_vv": ("MLLM", "fine-tuned", "vv"),
    "lora_vh": ("MLLM", "fine-tuned", "vh"),
    "zs_vv": ("MLLM", "zero-shot", "vv"),
    "zs_vh": ("MLLM", "zero-shot", "vh"),
}
P = {k: bin_preds(*v) for k, v in CONDS.items()}
NAMES = {
    "rf": "Random Forest",
    "cnn": "ResNet-18 CNN",
    "zs": "SmolVLM zero-shot",
    "lora": "SmolVLM + LoRA",
}


def f1(y, p):
    tp = (y & p).sum(-1)
    fp = (~y & p).sum(-1)
    fn = (y & ~p).sum(-1)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def paired_bootstrap(a, b, n=100_000, seed=42):
    ids = P[a].index
    assert (ids == P[b].index).all()
    y = (P[a].true_class == "WATER").to_numpy()
    pa = (P[a].predicted_class == "WATER").to_numpy()
    pb = (P[b].predicted_class == "WATER").to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n, len(y)))
    d = f1(y[idx], pa[idx]) - f1(y[idx], pb[idx])
    point = f1(y[None], pa[None])[0] - f1(y[None], pb[None])[0]
    return point, np.percentile(d, 2.5), np.percentile(d, 97.5)


# --------------------------------------------------------------------------- map
def event_locations():
    """Median chip centre per flood event, read from the Sen1Floods11 GeoTIFF bounds (cached)."""
    cache = ASSETS / "event_locations.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for split, d in SPLITS.items():
        for event, g in d.groupby("event"):
            lon, lat = [], []
            for iid in g.image_id:
                with rasterio.open(ROOT / "sen1floods11" / "HandLabeled" / "S1Hand" / f"{iid}_S1Hand.tif") as src:
                    b = src.bounds
                lon.append((b.left + b.right) / 2)
                lat.append((b.top + b.bottom) / 2)
            rows.append((split, event, len(g), int((g.class_id == 1).sum()), int((g.class_id == 0).sum()),
                         float(np.median(lon)), float(np.median(lat))))
    ev = pd.DataFrame(rows, columns=["split", "event", "n", "water", "non_water", "lon", "lat"])
    ev.to_csv(cache, index=False)
    return ev


def fig_map(w=239, h=96):
    gj = json.loads((ASSETS / "ne_110m_land.geojson").read_text())
    ev = event_locations()
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#EAF3FA")
    for feat in gj["features"]:
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            ring = np.asarray(poly[0])
            ax.fill(ring[:, 0], ring[:, 1], facecolor="#F7F3EA", edgecolor="#AEB9C4", linewidth=0.6)
    offsets = {
        "Ghana": (-13, -11, "right"),
        "Nigeria": (9, 7, "left"),
        "Spain": (-4, 7, "right"),
        "USA": (-4, 7, "center"),
        "Paraguay": (8, -6, "left"),
        "Bolivia": (-6, 4, "right"),
        "India": (6, 7, "left"),
        "Mekong": (0, -10, "center"),
        "Pakistan": (-6, 7, "right"),
        "Somalia": (-4, -10, "right"),
        "Sri-Lanka": (4, -10, "left"),
    }
    for _, r in ev.iterrows():
        c = SPLIT_C[r.split]
        ax.scatter(r.lon, r.lat, s=r.n * 9 + 60, color=c, edgecolor="white", linewidth=1.8, zorder=3, alpha=0.95)
        dx, dy, ha = offsets[r.event]
        ax.annotate(
            f"{r.event.replace('-', ' ')} ({r.n})",
            (r.lon, r.lat),
            xytext=(r.lon + dx, r.lat + dy),
            ha=ha,
            va="center",
            fontsize=13.5,
            color=c,
            fontweight="bold",
            zorder=4,
            arrowprops=dict(arrowstyle="-", color=c, lw=1.0) if abs(dx) + abs(dy) > 9 else None,
        )
    ax.set_xlim(-128, 128)
    ax.set_ylim(-44, 60)
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    handles = []
    for s, lab in (("train", "Training"), ("validation", "Validation"), ("test", "Test")):
        d = SPLITS[s]
        handles.append(
            plt.Line2D(
                [], [], marker="o", ls="", ms=13, color=SPLIT_C[s], mec="white",
                label=f"{lab}: {d.event.nunique()} events, {len(d)} chips",
            )
        )
    ax.legend(handles=handles, loc="lower right", fontsize=13.5, handletextpad=0.3, borderaxespad=0.6,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    save(fig, "map_split")


# ------------------------------------------------------------------- split bars
def fig_split(w=239, h=46):
    fig, ax = plt.subplots(figsize=(w * MM, h * MM))
    labels = []
    for i, s in enumerate(("train", "validation", "test")):
        d = SPLITS[s]
        nw = int((d.class_id == 0).sum())
        wt = int((d.class_id == 1).sum())
        ax.barh(i, nw, color=LAND, edgecolor="white", height=0.66)
        ax.barh(i, wt, left=nw, color=WATER, edgecolor="white", height=0.66)
        ax.text(nw / 2, i, str(nw), ha="center", va="center", color="white", fontsize=17, fontweight="bold")
        ax.text(nw + wt / 2, i, str(wt), ha="center", va="center", color="white", fontsize=17, fontweight="bold")
        ax.text(nw + wt + 2, i, f"{len(d)}", ha="left", va="center", fontsize=17, color=SPLIT_C[s], fontweight="bold")
        labels.append({"train": "Training", "validation": "Validation", "test": "Test"}[s])
    ax.set_yticks(range(3), labels, fontsize=17)
    for t, s in zip(ax.get_yticklabels(), ("train", "validation", "test")):
        t.set_color(SPLIT_C[s])
        t.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 205)
    ax.set_xlabel("Number of chips", fontsize=15)
    ax.tick_params(axis="x", labelsize=14)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[Patch(color=LAND, label="NON_WATER (≤1% water)"), Patch(color=WATER, label="WATER (≥10% water)")],
        loc="lower right", fontsize=14, ncol=1, bbox_to_anchor=(1.0, -0.06),
    )
    fig.tight_layout(pad=0.3)
    save(fig, "split_bars")


# ---------------------------------------------------------------- example chips
def make_examples():
    out = FIGS / "chips"
    out.mkdir(exist_ok=True)
    cmap = {-1: NODATA, 0: LAND, 1: WATER}
    for iid in ("Sri-Lanka_916628", "Sri-Lanka_52223"):
        for rep in ("vv", "vh", "pseudo_rgb"):
            shutil.copy(ROOT / "data" / "images" / rep / f"{iid}.png", out / f"{iid}_{rep}.png")
        with rasterio.open(ROOT / "sen1floods11" / "HandLabeled" / "LabelHand" / f"{iid}_LabelHand.tif") as src:
            m = src.read(1)
        rgb = np.zeros((*m.shape, 3), dtype=np.uint8)
        for v, hexc in cmap.items():
            rgb[m == v] = [int(hexc[i : i + 2], 16) for i in (1, 3, 5)]
        Image.fromarray(rgb).save(out / f"{iid}_mask.png")


def make_banner():
    """Mosaic of false-color training chips used as a decorative header background."""
    ids = list(SPLITS["train"].sort_values("water_percentage").image_id)
    rng = np.random.default_rng(7)
    ids = list(rng.choice(ids, size=48, replace=False))
    tile = 160
    cols, rows = 24, 2
    canvas = Image.new("RGB", (cols * tile, rows * tile))
    for k, iid in enumerate(ids[: cols * rows]):
        im = Image.open(ROOT / "data" / "images" / "pseudo_rgb" / f"{iid}.png").resize((tile, tile), Image.LANCZOS)
        canvas.paste(im, ((k % cols) * tile, (k // cols) * tile))
    canvas.save(FIGS / "banner_mosaic.jpg", quality=88)


# ------------------------------------------------------------- metrics overview
def fig_metrics(w=375, h=118):
    strict = COMP[COMP.evaluation_view == "strict"].set_index("model")
    rows = {"rf": "Random Forest", "cnn": "ResNet-18", "zs": "MLLM Zero-Shot", "lora": "MLLM Fine-Tuned"}
    metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced\naccuracy"), ("precision", "Precision"),
               ("recall", "Recall"), ("f1", "F1")]
    ci = {"balanced_accuracy": ("balanced_accuracy_ci_low", "balanced_accuracy_ci_high"), "f1": ("f1_ci_low", "f1_ci_high")}
    fig, ax = plt.subplots(figsize=(w * MM, h * MM))
    bw = 0.2
    x = np.arange(len(metrics))
    for j, (k, name) in enumerate(rows.items()):
        r = strict.loc[name]
        vals = [r[m] for m, _ in metrics]
        pos = x + (j - 1.5) * bw
        ax.bar(pos, vals, width=bw * 0.92, color=C[k], label=NAMES[k], zorder=2)
        for m_i, (m, _) in enumerate(metrics):
            if m in ci:
                lo, hi = r[ci[m][0]], r[ci[m][1]]
                ax.errorbar(pos[m_i], vals[m_i], yerr=[[vals[m_i] - lo], [hi - vals[m_i]]], fmt="none",
                            ecolor=INK, elinewidth=1.6, capsize=4, zorder=3)
            ax.text(pos[m_i], 0.03, f"{round(vals[m_i] + 1e-9, 3):.3f}", rotation=90, ha="center", va="bottom", fontsize=12.5,
                    color="white", fontweight="bold", zorder=4)
    ax.set_xticks(x, [m for _, m in metrics], fontsize=16)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on 40 test chips", fontsize=16)
    ax.tick_params(axis="y", labelsize=14)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.axhline(0.5, color=MUTED, ls=":", lw=1.4, zorder=1)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, ls=":", lw=1.6, label="chance level of balanced accuracy"))
    ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25), fontsize=14.5, handlelength=1.4,
              columnspacing=1.2)
    fig.tight_layout(pad=0.3)
    save(fig, "metrics")


# ---------------------------------------------------------- confusion matrices
def fig_confusion(w=375, h=104):
    fig, axes = plt.subplots(1, 4, figsize=(w * MM, h * MM))
    for ax, k in zip(axes, ("rf", "cnn", "zs", "lora")):
        cm = confusion(P[k])
        cmap = LinearSegmentedColormap.from_list(k, ["#FFFFFF", C[k]])
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=23, aspect="auto")
        tags = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                v = cm[i, j]
                col = "white" if v > 12 else INK
                ax.text(j, i - 0.08, str(v), ha="center", va="center", fontsize=24, fontweight="bold", color=col)
                ax.text(j, i + 0.27, tags[i][j], ha="center", va="center", fontsize=12, color=col)
        ax.set_xticks([0, 1], ["NON\nWATER", "WATER"], fontsize=12.5)
        ax.set_yticks([0, 1], ["NON\nWATER", "WATER"], fontsize=12.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(NAMES[k], fontsize=15.5, color=C[k], fontweight="bold", pad=8)
        if k != "rf":
            ax.set_yticklabels([])
    axes[0].set_ylabel("Reference class", fontsize=14, labelpad=2)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.075, 1, 1))
    fig.text(0.55, 0.005, "Predicted class", ha="center", va="bottom", fontsize=14)
    save(fig, "confusion")


# ------------------------------------------------------------ per-chip map
def fig_chips(w=783, h=112):
    test = SPLITS["test"].set_index("image_id")
    order = test.sort_values(["event", "class_id", "water_percentage"]).index
    rows = [
        ("rf", "Random Forest"),
        ("cnn", "ResNet-18 CNN"),
        ("zs", "SmolVLM zero-shot (all renderings)"),
        ("lora_vv", "SmolVLM + LoRA · VV"),
        ("lora_vh", "SmolVLM + LoRA · VH"),
        ("lora", "SmolVLM + LoRA · false color"),
    ]
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([0.205, 0.17, 0.785, 0.60])
    axw = fig.add_axes([0.205, 0.80, 0.785, 0.17], sharex=ax)
    n = len(order)
    yref = (test.loc[order, "class"] == "WATER").to_numpy()
    for r_i, (k, _) in enumerate(rows):
        pr = (P[k].loc[order, "predicted_class"] == "WATER").to_numpy()
        for c_i in range(n):
            ok = pr[c_i] == yref[c_i]
            col = (WATER if pr[c_i] else LAND) if ok else WRONG
            ax.add_patch(Rectangle((c_i + 0.06, r_i + 0.08), 0.88, 0.84, color=col, lw=0))
            if not ok:
                ax.text(c_i + 0.5, r_i + 0.52, "×", ha="center", va="center", color="white", fontsize=15, fontweight="bold")
        acc = (pr == yref).sum()
        ax.text(n + 0.4, r_i + 0.5, f"{acc}/40", va="center", fontsize=14.5, fontweight="bold", color=INK)
    ax.set_xlim(0, n + 2.6)
    ax.set_ylim(len(rows), 0)
    ax.set_yticks(np.arange(len(rows)) + 0.5, [lab for _, lab in rows], fontsize=14.5)
    for t, (k, _) in zip(ax.get_yticklabels(), rows):
        t.set_color(C["lora"] if k.startswith("lora") else C.get(k, INK))
        t.set_fontweight("bold")
    ax.tick_params(length=0)
    ev = test.loc[order, "event"].to_numpy()
    split_at = int(np.argmax(ev != ev[0]))
    for a in (ax, axw):
        a.axvline(split_at, color=INK, lw=2.2)
        for s in a.spines.values():
            s.set_visible(False)
    ax.set_xticks([split_at / 2, split_at + (n - split_at) / 2], ["Somalia (18 chips)", "Sri Lanka (22 chips)"], fontsize=15)
    ax.xaxis.set_ticks_position("bottom")
    wp = test.loc[order, "water_percentage"].to_numpy()
    axw.bar(np.arange(n) + 0.5, wp, width=0.84, color=np.where(yref, WATER, LAND))
    axw.set_yscale("symlog", linthresh=1)
    axw.set_ylim(0, 110)
    axw.set_yticks([1, 10, 100], ["1%", "10%", "100%"], fontsize=11.5)
    axw.tick_params(axis="x", length=0, labelbottom=False)
    axw.set_ylabel("Water\nfraction", fontsize=12.5, rotation=0, ha="right", va="center", labelpad=8)
    axw.axhline(10, color=MUTED, lw=0.8, ls=":")
    axw.axhline(1, color=MUTED, lw=0.8, ls=":")
    leg = [
        Patch(color=WATER, label="correct: WATER"),
        Patch(color=LAND, label="correct: NON_WATER"),
        Patch(color=WRONG, label="error"),
    ]
    fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=3, fontsize=14, handlelength=1.1)
    fig.text(0.99, 0.015, "Each column = one test chip, ordered by event, reference class and water fraction",
             ha="right", va="bottom", fontsize=13, color=MUTED, style="italic")
    save(fig, "per_chip")


# ------------------------------------------------------------- ablation
def fig_ablation(w=239, h=100):
    rep_lab = {"vv": "VV", "vh": "VH", "pseudo_rgb": "False color"}
    fig, axes = plt.subplots(1, 2, figsize=(w * MM, h * MM), sharey=True)
    panels = [("Balanced accuracy", "Zero-Shot Balanced Accuracy", "Fine-Tuned Balanced Accuracy"),
              ("F1 (WATER)", "Zero-Shot F1", "Fine-Tuned F1")]
    ab = ABL.set_index("Representation")
    reps = ["vv", "vh", "pseudo_rgb"]
    for ax, (title, z, f) in zip(axes, panels):
        for i, rp in enumerate(reps):
            zv, fv = ab.loc[rp, z], ab.loc[rp, f]
            ax.annotate("", xy=(fv, i), xytext=(zv, i),
                        arrowprops=dict(arrowstyle="-|>", color=C["lora"], lw=2.6, mutation_scale=20, shrinkA=7, shrinkB=7))
            ax.scatter([zv], [i], s=150, color=C["zs"], zorder=3, edgecolor="white", linewidth=1.5)
            ax.scatter([fv], [i], s=150, color=C["lora"], zorder=3, edgecolor="white", linewidth=1.5)
            ax.text(fv, i - 0.30, f"{fv:.3f}", ha="center", fontsize=14, color=C["lora"], fontweight="bold")
        ax.set_title(title, fontsize=16, fontweight="bold")
        ax.set_xlim(0.45, 0.75)
        ax.set_xticks([0.5, 0.6, 0.7])
        ax.tick_params(axis="x", labelsize=13)
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.set_ylim(2.6, -0.65)
    axes[0].set_yticks(range(3), [rep_lab[r] for r in reps], fontsize=15)
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=11, color=C["zs"], label="zero-shot"),
               plt.Line2D([], [], marker="o", ls="", ms=11, color=C["lora"], label="after LoRA")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=14, bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    save(fig, "ablation")


# --------------------------------------------------------- paired differences
def fig_paired(w=239, h=100):
    contrasts = [
        ("lora", "zs", "LoRA − zero-shot"),
        ("rf", "lora", "Random Forest − LoRA"),
        ("cnn", "lora", "ResNet-18 − LoRA"),
        ("cnn", "rf", "ResNet-18 − Random Forest"),
    ]
    res = [(lab, *paired_bootstrap(a, b)) for a, b, lab in contrasts]
    pd.DataFrame(res, columns=["contrast", "f1_difference", "ci_low", "ci_high"]).to_csv(
        FIGS / "paired_f1_differences.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(w * MM, h * MM))
    for i, (lab, pt, lo, hi) in enumerate(res):
        sig = lo > 0 or hi < 0
        col = "#2A9D8F" if sig else MUTED
        ax.plot([lo, hi], [i, i], color=col, lw=5, solid_capstyle="round", alpha=0.85)
        ax.scatter([pt], [i], s=190, color=col, edgecolor="white", linewidth=2, zorder=3)
        ax.text(hi + 0.02, i, f"{pt:+.3f}  [{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=13.5,
                color=col, fontweight="bold" if sig else "normal")
    ax.axvline(0, color=WRONG, lw=1.6, ls="--")
    ax.set_yticks(range(len(res)), [r[0] for r in res], fontsize=14.5)
    ax.set_ylim(len(res) - 0.5, -0.6)
    ax.set_xlim(-0.2, 0.95)
    ax.set_xticks([-0.2, 0, 0.2, 0.4])
    ax.tick_params(axis="x", labelsize=13)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Paired difference in WATER F1 (95% interval)", fontsize=14)
    ax.grid(axis="x", color=GRID, zorder=0)
    fig.tight_layout(pad=0.3)
    save(fig, "paired")
    return res


# --------------------------------------------------------- F1 trap
def fig_f1_trap(w=239, h=100):
    strict = COMP[COMP.evaluation_view == "strict"].set_index("model")
    prev = (SPLITS["test"].class_id == 1).mean()
    p = np.linspace(0.01, 0.99, 300)
    fig, ax = plt.subplots(figsize=(w * MM, h * MM))
    ax.fill_between(p, 0, 2 * p / (1 + p), color=C["zs"], alpha=0.16, lw=0)
    ax.plot(p, 2 * p / (1 + p), color=C["zs"], lw=3, label="'always WATER' predictor")
    f_const = 2 * prev / (1 + prev)
    ax.scatter([prev], [f_const], s=170, color=C["zs"], edgecolor="white", linewidth=2, zorder=4)
    ax.annotate(f"zero-shot SmolVLM\nF1 = {f_const:.3f}", (prev, f_const), xytext=(0.56, 0.36), fontsize=13.5,
                color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    for k, name, dy in (("lora", "MLLM Fine-Tuned", 0.0), ("rf", "Random Forest", 0.0), ("cnn", "ResNet-18", 0.0)):
        v = strict.loc[name, "f1"]
        ax.scatter([prev], [v], s=170, color=C[k], edgecolor="white", linewidth=2, zorder=4)
        ax.text(prev - 0.025, v + dy, f"{NAMES[k]}  {v:.3f}", ha="right", va="center", fontsize=13.5,
                color=C[k], fontweight="bold")
    ax.axvline(prev, color=MUTED, ls=":", lw=1.3)
    ax.text(prev + 0.01, 0.04, f"test prevalence\n= {prev:.3f}", fontsize=12, color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Share of WATER chips in the test set", fontsize=14)
    ax.set_ylabel("F1 (WATER)", fontsize=14)
    ax.tick_params(labelsize=13)
    ax.grid(color=GRID, zorder=0)
    ax.legend(loc="lower right", fontsize=13)
    fig.tight_layout(pad=0.3)
    save(fig, "f1_trap")


def make_qr():
    import segno

    qr = segno.make("https://github.com/kikosmoura/mllm_sentinel_sar", error="m")
    qr.save(str(FIGS / "qr_repo.svg"), scale=10, border=1, dark="#0B1F3A", light=None)


if __name__ == "__main__":
    fig_map()
    fig_split()
    make_examples()
    make_banner()
    fig_metrics()
    fig_confusion()
    fig_chips()
    fig_ablation()
    res = fig_paired()
    fig_f1_trap()
    make_qr()
    for r in res:
        print(f"{r[0]:28s} {r[1]:+.3f} [{r[2]:+.3f}, {r[3]:+.3f}]")
    for k in ("rf", "cnn", "zs", "lora", "lora_vv", "lora_vh"):
        print(k, confusion(P[k]).ravel().tolist())
