"""Figures for the paper (vector PDF + PNG previews).

Usage: python figures.py <output_dir> <ext_dir> <figure_dir>
"""
import json
import sys

import glob
import os

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Patch
from matplotlib.path import Path
from shapely.geometry import shape

OUT, EXT, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
# Inter, converted to TrueType (ext/fonts) so it embeds cleanly in PDF
for _p in glob.glob(os.path.join(EXT, "fonts", "*.ttf")):
    fm.fontManager.addfont(_p)
R = json.load(open(f"{OUT}/results.json"))
sba = pd.read_csv(f"{OUT}/sba_panel.csv", index_col="sba_id")

# ---- style (validated palette: dataviz reference instance, light surface) ----
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
ORD3 = ["#86b6ef", "#2a78d6", "#104281"]                    # ordinal: low -> high
SEQ6 = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"]
SHADE = "#f1f0ed"
mpl.rcParams.update({
    "font.family": "InterTT", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "lines.solid_capstyle": "round",
})
W = 6.3   # text width in inches


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf")
    fig.savefig(f"{FIG}/{name}.png", dpi=200)
    plt.close(fig)


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontweight="bold", pad=6)


# ---------------------------------------------------------------------------
# Figure 1: RGB renewal guidelines, Orders #39-#50
# Source: NYC Rent Guidelines Board, apartment orders chart (2025).
# ---------------------------------------------------------------------------
orders = pd.DataFrame({
    "order": range(39, 51),
    "label": ["07–08", "08–09", "09–10", "10–11", "11–12", "12–13", "13–14", "14–15", "15–16",
              "16–17", "17–18", "18–19"],
    "one": [3.0, 4.5, 3.0, 2.25, 3.75, 2.0, 4.0, 1.0, 0.0, 0.0, 1.25, 1.5],
    "two": [5.75, 8.5, 6.0, 4.5, 7.25, 4.0, 7.75, 2.75, 2.0, 2.0, 2.0, 2.5],
})
fig, ax = plt.subplots(figsize=(W, 2.75))
x = np.arange(len(orders))
bw = 0.36
ax.axvspan(7.5, 9.5, color=SHADE, zorder=0, lw=0)
ax.bar(x - bw / 2, orders.one, bw, color=BLUE, edgecolor="white", linewidth=1.0, label="One-year renewal", zorder=2)
ax.bar(x + bw / 2, orders.two, bw, color=ORANGE, edgecolor="white", linewidth=1.0, label="Two-year renewal", zorder=2)
for i in (8, 9):
    ax.text(x[i] - bw / 2, 0.12, "0%", ha="center", va="bottom", fontsize=7.5, color=INK, fontweight="bold")
ax.text(8.5, 4.6, "Freeze\nyears", ha="center", va="top", fontsize=7.5, color=INK2)
for i, lab in [(0, "2008"), (3, "2011"), (6, "2014"), (9, "2017")]:
    ax.annotate(f"HVS\n{lab}", xy=(x[i], 9.15), ha="center", va="bottom", fontsize=7, color=MUTED,
                annotation_clip=False)
ax.set_xticks(x, [f"{l}\n#{o}" for l, o in zip(orders.label, orders.order)])
ax.set_ylim(0, 9.1)
ax.set_yticks(range(0, 10, 2), [f"{v}%" for v in range(0, 10, 2)])
ax.set_ylabel("Allowed increase")
ax.set_xlabel("Lease year (leases starting Oct 1 to Sep 30) and order number", labelpad=4)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", ncol=1, bbox_to_anchor=(1.0, 1.0), handlelength=1.0)
save(fig, "fig1_rgb")

# ---------------------------------------------------------------------------
# Figure 2: map of 2014 stabilized share by sub-borough area
# ---------------------------------------------------------------------------
geo = json.load(open(f"{EXT}/PUMA_or_Subborough.geo.json"))
boro_geo = json.load(open(f"{EXT}/borough.geo.json"))
share = sba.set_index("puma").S14
bins = [0, .20, .35, .45, .55, .70, 1.01]
labels = ["Under 20%", "20–35%", "35–45%", "45–55%", "55–70%", "70% or more"]


def polys(geom):
    g = shape(geom)
    return list(g.geoms) if g.geom_type == "MultiPolygon" else [g]


def poly_path(p):
    verts, codes = [], []
    for ring in [p.exterior] + list(p.interiors):
        xy = np.asarray(ring.coords)
        verts.extend(xy.tolist())
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY])
    return Path(verts, codes)


fig, ax = plt.subplots(figsize=(W * 0.72, W * 0.72))
for f in geo["features"]:
    s = share.get(f["properties"]["PUMA"], np.nan)
    k = np.digitize([s], bins)[0] - 1
    for p in polys(f["geometry"]):
        ax.add_patch(PathPatch(poly_path(p), facecolor=SEQ6[k], edgecolor="white", linewidth=0.5))
for f in boro_geo["features"]:
    for p in polys(f["geometry"]):
        ax.add_patch(PathPatch(poly_path(p), facecolor="none", edgecolor=INK2, linewidth=0.7))
for name, (lx, ly) in {"Bronx": (-73.87, 40.885), "Manhattan": (-74.06, 40.80),
                       "Queens": (-73.80, 40.68), "Brooklyn": (-74.02, 40.615),
                       "Staten Island": (-74.205, 40.525)}.items():
    ax.text(lx, ly, name, fontsize=8, color=INK, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.set_xlim(-74.27, -73.69)
ax.set_ylim(40.49, 40.92)
ax.set_aspect(1 / np.cos(np.radians(40.7)))
ax.axis("off")
handles = [Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(SEQ6, labels)]
ax.legend(handles=handles, title="Stabilized share of\nrenter households, 2014", loc="upper left",
          bbox_to_anchor=(0.0, 0.98), title_fontsize=8, alignment="left", handlelength=1.1)
save(fig, "fig2_map")

# ---------------------------------------------------------------------------
# Figure 3: unregulated rents by stabilized-share tercile, relative to 2014
# ---------------------------------------------------------------------------
years = [2008, 2011, 2014, 2017]


def path(dct):
    b = [dct["2008"][0], dct["2011"][0], 0.0, dct["2017"][0]]
    s = [dct["2008"][1], dct["2011"][1], 0.0, dct["2017"][1]]
    return 100 * np.array(b), 100 * np.array(s)


tS = R["tercile_S"]["mean"]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)


def end_labels(ax, ys, names, x0=2017.0, x1=2017.55, gap=1.7):
    """Direct end labels; collisions are resolved with short leader lines."""
    order = np.argsort(ys)
    pos = np.array(ys, float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    for k, i in enumerate(order):
        ax.plot([x0 + 0.12, x1 - 0.08], [ys[i], pos[k]], color=MUTED, lw=0.5, zorder=2)
        ax.text(x1, pos[k], names[i], va="center", fontsize=7.5, color=INK2)


for ax, key, ttl in [(axes[0], "tercile_paths", "A. All unregulated apartments"),
                     (axes[1], "tercile_paths_small", "B. Unregulated, 1–5 unit buildings")]:
    ax.axvspan(2015.75, 2017.3, color=SHADE, lw=0, zorder=0)
    ends = []
    for g, c in zip(["Low", "Middle", "High"], ORD3):
        b, s_ = path(R[key][g])
        ax.plot(years, b, color=c, lw=1.8, marker="o", ms=4.5, mec="white", mew=1.0, zorder=3,
                label=f"{g} tercile (mean {100 * tS[g]:.0f}% stabilized)")
        ends.append(b[-1])
    end_labels(ax, ends, ["Low", "Middle", "High"])
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_xticks(years)
    ax.set_xlim(2007.4, 2018.9)
    ax.set_yticks(range(-10, 15, 5))
    title(ax, ttl)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Log points relative to 2014")
axes[0].text(2016.52, -9.6, "freeze\nleases", ha="center", va="bottom", fontsize=7, color=MUTED)
axes[0].set_ylim(-10.5, 12)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), handlelength=1.6)
fig.subplots_adjust(bottom=0.2, wspace=0.12)
save(fig, "fig3_trends")

# ---------------------------------------------------------------------------
# Figure 4: first stage, stabilized vs unregulated rents relative to 2014
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W * 0.8, 2.7))
ax.axvspan(2015.75, 2017.3, color=SHADE, lw=0, zorder=0)
ends, names_ = [], []
for key, c, lab, off in [("unregulated", BLUE, "Unregulated", -0.16),
                         ("stabilized", ORANGE, "Stabilized, all tenants", 0.0),
                         ("stabilized_pre1990", AQUA, "Stabilized, in unit since before 1990", 0.16)]:
    b, s_ = path(R["year_effects"][key])
    xx = np.array(years) + off
    ax.errorbar(xx, b, yerr=1.96 * s_, fmt="none", ecolor=c, elinewidth=1.0, capsize=0, zorder=2)
    ax.plot(xx, b, color=c, lw=1.8, marker="o", ms=4.5, mec="white", mew=1.0, zorder=3, label=lab)
    ends.append(b[-1])
    names_.append(lab.replace("Stabilized, in unit since before 1990", "Stabilized, pre-1990"))
end_labels(ax, ends, names_, x0=2017.1, x1=2017.65, gap=2.4)
ax.axhline(0, color=INK2, lw=0.6, zorder=1)
ax.set_xticks(years)
ax.set_xlim(2007.4, 2020.6)
ax.set_ylabel("Real log rent relative to 2014 (×100)")
ax.grid(axis="x", visible=False)
ax.legend(loc="lower right", handlelength=1.6)
save(fig, "fig4_first_stage")

# ---------------------------------------------------------------------------
# Figure 5: event study coefficients
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
for ax, key, ttl in [(axes[0], "all", "A. All unregulated apartments"),
                     (axes[1], "small", "B. Unregulated, 1–5 unit buildings")]:
    e = R["event"][key]
    b = np.array([e["b"]["2008"], e["b"]["2011"], 0.0, e["b"]["2017"]])
    s = np.array([e["se"]["2008"], e["se"]["2011"], 0.0, e["se"]["2017"]])
    ax.axvspan(2015.75, 2017.3, color=SHADE, lw=0, zorder=0)
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.errorbar(years, b, yerr=1.96 * s, fmt="none", ecolor=BLUE, elinewidth=1.2, capsize=0, zorder=2)
    ax.plot(years, b, color=BLUE, lw=0, marker="o", ms=5.5, mec="white", mew=1.0, zorder=3)
    ax.text(2017.0, b[-1] + 1.96 * s[-1] + 0.015, f"{b[-1]:.3f}", ha="center", fontsize=7.5, color=INK)
    ax.text(2008.0, 0.31, f"Pre-period joint test p = {e['pre_p']:.2f}", fontsize=7.5, color=INK2)
    ax.set_xticks(years)
    ax.set_xlim(2007.2, 2018.0)
    ax.grid(axis="x", visible=False)
    title(ax, ttl)
axes[0].set_ylabel("Coefficient on stabilized share")
axes[0].set_ylim(-0.25, 0.35)
save(fig, "fig5_event")

# ---------------------------------------------------------------------------
# Figure 6: SBA-level partial regression plots (within borough)
# ---------------------------------------------------------------------------
def partial(dy, wts):
    x = pd.DataFrame({"S": sba.S14, "dy": dy, "w": wts, "boro": sba.boro, "name": sba.sb_name}).dropna()
    for c in ("S", "dy"):
        x[c + "_d"] = x[c] - x.groupby("boro").apply(
            lambda g: np.average(g[c], weights=g.w)).reindex(x.boro).values
    slope = np.sum(x.w * x.S_d * x.dy_d) / np.sum(x.w * x.S_d ** 2)
    return x, slope


n1417 = sba.n_unreg14 + sba.n_unreg17
YL = 42
fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True)
for ax, (a, b_, ttl) in zip(axes, [("adj2014", "adj2017", "A. 2014 to 2017 (freeze period)"),
                                   ("adj2011", "adj2014", "B. 2011 to 2014 (placebo period)")]):
    x, slope = partial(100 * (sba[b_] - sba[a]), n1417)
    inside = x.dy_d.abs() <= YL
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.scatter(100 * x.S_d[inside], x.dy_d[inside], s=(6 + x.w / 6)[inside], color=BLUE, alpha=0.75,
               edgecolor="white", linewidth=0.8, zorder=3)
    for j in x.index[~inside]:                       # off-scale points drawn at the edge
        yv = np.sign(x.loc[j, "dy_d"]) * (YL - 1.5)
        ax.scatter([100 * x.loc[j, "S_d"]], [yv], marker="^" if yv > 0 else "v", s=28, color=BLUE,
                   edgecolor="white", linewidth=0.8, zorder=4)
        nm = x.loc[j, "name"].split("/")[0]
        lbl = f"{nm} ({x.loc[j, 'dy_d']:+.0f}, off scale)".replace("-", "−")
        ax.annotate(lbl, (100 * x.loc[j, "S_d"], yv),
                    xytext=(6, 0), textcoords="offset points", fontsize=6.8,
                    color=INK2, va="center", ha="left")
    xs = np.linspace(100 * x.S_d.min(), 100 * x.S_d.max(), 10)
    ax.plot(xs, slope * xs / 100, color=INK, lw=1.4, zorder=5)
    ax.text(0.03, 0.05, f"Slope = {slope / 100:.3f}", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=7.5, color=INK, fontweight="bold")
    ax.set_ylim(-YL, YL)
    title(ax, ttl)
    if a == "adj2014":
        lab = {310: ("Washington Heights", (14, 22)), 104: ("University Heights", (2, 30)),
               105: ("Kingsbridge Heights", (8, -24)), 209: ("South Crown Heights", (4, -32)),
               410: ("Howard Beach", (-37, 10))}
        for j, (nm, (tx, ty)) in lab.items():
            ax.annotate(nm, (100 * x.loc[j, "S_d"], x.loc[j, "dy_d"]), xytext=(tx, ty),
                        textcoords="data", fontsize=6.8, color=INK2, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3))
axes[0].set_ylabel("Change in adjusted log rent (×100),\nrelative to borough mean")
fig.supxlabel("Stabilized share in 2014 (percentage points, relative to borough mean)", fontsize=8.5,
              color=INK2, y=0.0)
fig.subplots_adjust(wspace=0.08, bottom=0.17)
save(fig, "fig6_scatter")

# ---------------------------------------------------------------------------
# Figure A1: leave-one-SBA-out estimates and randomization inference
# ---------------------------------------------------------------------------
jk = pd.Series(R["extra"]["jackknife"]).sort_values()
ri = np.load(f"{OUT}/ri_draws.npy")
b0 = R["main"]["c3_baseline"]["beta"]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.5))
ax = axes[0]
ax.plot(range(len(jk)), jk.values, lw=0, marker="o", ms=3.8, color=BLUE, mec="white", mew=0.6)
ax.axhline(b0, color=INK, lw=1.0)
ax.text(1, b0 + 0.002, f"Full sample {b0:.3f}", fontsize=7.5, color=INK, va="bottom")
ax.set_ylim(0, 0.2)
ax.set_xlabel("Sub-borough left out (sorted by estimate)")
ax.set_ylabel("Coefficient on stabilized share")
ax.set_xticks([])
title(ax, "A. Leave one sub-borough out")
ax = axes[1]
ax.hist(ri, bins=50, color=BLUE, edgecolor="white", linewidth=0.4)
ax.axvline(b0, color=INK, lw=1.2)
ax.axvline(-b0, color=INK, lw=0.8, ls=(0, (2, 2)))
p = R["main"]["c3_baseline"]["p_ri"]
ax.text(b0 + 0.005, ax.get_ylim()[1] * 0.9, f"Actual {b0:.3f}\ntwo-sided p = {p:.3f}",
        fontsize=7.5, color=INK, va="top")
ax.set_xlabel("Coefficient with shares shuffled within borough")
ax.set_ylabel("Permutations")
ax.grid(axis="x", visible=False)
title(ax, "B. Randomization inference (5,000 draws)")
fig.tight_layout(w_pad=2)
save(fig, "figA1_inference")
print("figures written")
