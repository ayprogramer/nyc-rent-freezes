"""Week 10 results check-in exhibits.

Builds, from the cleaned HVS household file:
  Table 1   summary statistics
  Figure 1  histogram of the outcome (log monthly rent, unregulated units)
  Table 2   main regression table (6 specifications, R-squared, N)
  Figure 2  event-study coefficients (2008, 2011, 2017 relative to 2014)
plus results_week10.json and numbers_week10.tex (every number quoted in the
write-up and slides).

Usage: python week10_exhibits.py <hvs_households.csv> <out_dir> [font_dir]

Units: the outcome is 100 x ln(monthly contract rent, 2017 dollars), and the
stabilized share S_j is measured in units of 10 percentage points, so a
coefficient of 1.00 means about 1 percent faster unregulated rent growth per
10 extra points of stabilized share.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estimators import WLSFE, dummies, weighted_quantile as wq  # noqa: E402

IN, OUT = sys.argv[1], sys.argv[2]
FONTS = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(OUT, exist_ok=True)

CPI = {2008: 235.782, 2011: 247.718, 2014: 260.230, 2017: 268.520}  # BLS CUURA101SA0
CAP = 4800 * CPI[2017] / CPI[2011]          # 2011 top-code in 2017 dollars ($5,203)
R = {"cap": CAP}

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
d = pd.read_csv(IN, low_memory=False)
d = d[d.fw > 0].copy()
for c in ["owner", "recent", "small_bldg", "cash_rent", "topcoded", "rent_alloc"]:
    d[c] = d[c].astype(bool)
ren = d[~d.owner]


def wmean(x, w):
    return float(np.average(x, weights=w))


# Exposure: 2014 share of renter households living in stabilized units
S14 = ren[ren.year == 2014].groupby("sba_id").apply(lambda h: wmean(h.status.eq("stabilized"), h.fw))
n_stab14 = ren[(ren.year == 2014) & ren.status.eq("stabilized")].groupby("sba_id").size()
inc14 = d[(d.year == 2014) & d.income_real.notna()].groupby("sba_id").apply(lambda h: wq(h.income_real, h.fw))

u = d[d.status.eq("unregulated") & d.cash_rent].copy()
u["y"] = 100 * np.log(np.minimum(u.rent_real, CAP))
u["w"] = u.fw / u.groupby("year").fw.transform("mean")      # weights average 1 in each wave
u["S"] = u.sba_id.map(S14) * 10                             # units of 10 percentage points
u["post"] = (u.year == 2017).astype(float)
u["pre1947"] = u.built >= 7                                  # year-built codes 07-10
med_unreg14 = u[u.year == 2014].groupby("sba_id").apply(lambda h: wq(h.rent_real, h.fw))
u2 = u[u.year.isin([2014, 2017])].copy()


def build_Z(df, fe="boro_year", controls=True, base_year=2014, extra=None):
    parts = [dummies(df.sba_id, "sba", drop_first=False)]
    for t in sorted(df.year.unique()):
        if t == base_year:
            continue
        yt = (df.year == t).astype(float)
        if fe == "boro_year":
            for b in range(1, 6):
                parts.append(pd.DataFrame({f"by_{b}_{t}": yt * (df.boro == b)}, index=df.index))
        else:
            parts.append(pd.DataFrame({f"yr_{t}": yt}, index=df.index))
    if controls:
        for v in ["bedrooms", "bldg_size", "built_cat"]:
            parts.append(dummies(df[v], v, drop_first=True))
    if extra is not None:
        parts.append(extra)
    return pd.concat(parts, axis=1).astype(float)


def did(df, fe="boro_year", controls=True, extra_fn=None):
    D = (df.S * df.post).values
    Z = build_Z(df, fe=fe, controls=controls, extra=extra_fn(df) if extra_fn else None)
    m = WLSFE(df.y.values, D, Z.values, df.w.values, df.sba_id.values)
    out = dict(beta=float(m.beta[0]), se=float(m.se[0]), p=float(m.pvalue(0)), n=int(m.n),
               clusters=int(m.G), r2=float(m.r2))
    return out


def nbhd(df):
    x = pd.DataFrame(index=df.index)
    x["inc14_post"] = np.log(df.sba_id.map(inc14)) * df.post
    x["rent14_post"] = np.log(df.sba_id.map(med_unreg14)) * df.post
    return x


# ---------------------------------------------------------------------------
# Table 2: main regressions
# ---------------------------------------------------------------------------
SPECS = [
    ("c1", dict(df=u2, fe="year", controls=False), "All", "Year", False, False),
    ("c2", dict(df=u2, fe="year", controls=True), "All", "Year", True, False),
    ("c3", dict(df=u2), "All", "Borough x year", True, False),
    ("c4", dict(df=u2, extra_fn=nbhd), "All", "Borough x year", True, True),
    ("c5", dict(df=u2[u2.small_bldg]), "1-5 unit buildings", "Borough x year", True, False),
    ("c6", dict(df=u2[u2.recent]), "Recent movers", "Borough x year", True, False),
]
R["reg"] = {}
for k, kw, *_ in SPECS:
    R["reg"][k] = did(**kw)
    print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in R["reg"][k].items()})

thin = n_stab14[n_stab14 < 30].index
R["drop_thin"] = did(u2[~u2.sba_id.isin(thin)])
R["n_thin"] = int(len(thin))

# ---------------------------------------------------------------------------
# Event study (all four waves, 2014 = reference)
# ---------------------------------------------------------------------------
def event(df):
    """Each wave t in (2008, 2011, 2017) is compared with 2014 in its own two-wave
    regression with exactly the column 3 specification, so the 2017 point equals
    Table 2 column 3 (or column 5 for small buildings). The joint test that the
    2008 and 2011 points are both zero stacks the two pre-period regressions
    (fixed effects and controls specific to each stack, SEs clustered by
    sub-borough, which accounts for the 2014 households appearing in both)."""
    b, se = {}, {}
    for t in (2008, 2011, 2017):
        s = df[df.year.isin([2014, t])].copy()
        s["post"] = (s.year == t).astype(float)
        r = did(s)
        b[str(t)], se[str(t)] = r["beta"], r["se"]
    stacks = []
    for k, t in enumerate((2008, 2011)):
        s = df[df.year.isin([2014, t])].copy()
        s["stk"] = k
        stacks.append(s)
    st = pd.concat(stacks, ignore_index=True)
    D = np.column_stack([((st.year == t) * st.S).values for t in (2008, 2011)])
    Z = []
    for k in (0, 1):
        Zk = build_Z(st[st["stk"] == k]).reindex(st.index).fillna(0.0)
        Zk.columns = [f"{c}_s{k}" for c in Zk.columns]
        Z.append(Zk)
    m = WLSFE(st.y.values, D, pd.concat(Z, axis=1).values, st.w.values, st.sba_id.values)
    F, pF = m.wald([0, 1])
    return dict(b=b, se=se, pre_p=float(pF), n=int(len(df)))


R["event"] = {"all": event(u), "small": event(u[u.small_bldg])}

# ---------------------------------------------------------------------------
# Table 1: summary statistics
# ---------------------------------------------------------------------------
def wsd(x, w):
    m = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - m) ** 2, weights=w)))


hh_rows = [
    ("Monthly contract rent (2017 \\$)", np.minimum(u2.rent_real, CAP), "dollars"),
    ("Log monthly rent, $\\ln R_{ijt}$", np.log(np.minimum(u2.rent_real, CAP)), "2"),
    ("Post (= 1 if 2017 wave)", u2.post, "2"),
    ("Bedrooms (0 to 4 or more)", u2.bedrooms, "2"),
    ("Building has 1--5 units (= 1)", u2.small_bldg.astype(float), "2"),
    ("Building built before 1947 (= 1)", u2.pre1947.astype(float), "2"),
    ("Moved in within last 3 years (= 1)", u2.recent.astype(float), "2"),
    ("Rent imputed by Census (= 1)", u2.rent_alloc.astype(float), "2"),
]
sba = pd.DataFrame({"S": 100 * S14, "inc": inc14,
                    "n14": u2[u2.year == 2014].groupby("sba_id").size(),
                    "n17": u2[u2.year == 2017].groupby("sba_id").size()})
sba_rows = [
    ("Stabilized share of renters, 2014 (\\%)", sba.S, "1"),
    ("Median household income, 2014 (2017 \\$)", sba.inc, "dollars"),
    ("Unregulated households sampled, 2014", sba.n14, "0"),
    ("Unregulated households sampled, 2017", sba.n17, "0"),
]


def fmt(v, kind):
    if kind == "dollars":
        return f"{v:,.0f}"
    if kind == "0":
        return f"{v:,.0f}"
    if kind == "1":
        return f"{v:.1f}"
    return f"{v:.2f}".replace("-", "$-$")


summary = {"household": [], "sba": []}
for lab, x, kind in hh_rows:
    x = pd.Series(x).astype(float)
    summary["household"].append(dict(label=lab, kind=kind, n=int(x.notna().sum()),
                                      mean=wmean(x, u2.w), sd=wsd(x, u2.w),
                                      min=float(x.min()), max=float(x.max())))
for lab, x, kind in sba_rows:
    x = pd.Series(x).astype(float)
    summary["sba"].append(dict(label=lab, kind=kind, n=int(x.notna().sum()), mean=float(x.mean()),
                               sd=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max())))
R["summary"] = summary
R["S_quartiles"] = {q: float(100 * S14.quantile(q)) for q in (0.25, 0.5, 0.75)}
R["n_by_year"] = {str(k): int(v) for k, v in u2.groupby("year").size().items()}
R["n_unreg_all_waves"] = {str(k): int(v) for k, v in u.groupby("year").size().items()}
R["med_rent17"] = float(wq(u2[u2.year == 2017].rent_real, u2[u2.year == 2017].fw))

lines = []
lines.append(r"\multicolumn{6}{l}{\textit{Panel A. Unregulated renter households, 2014 and 2017 (HVS weights)}} \\")
for r in summary["household"]:
    lines.append(rf"\quad {r['label']} & {r['n']:,} & {fmt(r['mean'], r['kind'])} & {fmt(r['sd'], r['kind'])} & "
                 rf"{fmt(r['min'], r['kind'])} & {fmt(r['max'], r['kind'])} \\")
lines.append(r"\addlinespace")
lines.append(r"\multicolumn{6}{l}{\textit{Panel B. Sub-borough areas (unweighted)}} \\")
for r in summary["sba"]:
    lines.append(rf"\quad {r['label']} & {r['n']:,} & {fmt(r['mean'], r['kind'])} & {fmt(r['sd'], r['kind'])} & "
                 rf"{fmt(r['min'], r['kind'])} & {fmt(r['max'], r['kind'])} \\")
open(f"{OUT}/table1_summary.tex", "w").write("\n".join(lines) + "\n")
pd.DataFrame([dict(panel="household", **r) for r in summary["household"]] +
             [dict(panel="sub-borough", **r) for r in summary["sba"]]).to_csv(f"{OUT}/table1_summary.csv", index=False)

# ---------------------------------------------------------------------------
# Table 2 LaTeX
# ---------------------------------------------------------------------------
def stars(p):
    return "$^{***}$" if p < .01 else "$^{**}$" if p < .05 else "$^{*}$" if p < .10 else ""


def n2(x):
    return f"{x:.2f}".replace("-", "$-$")


reg = R["reg"]
ks = [s[0] for s in SPECS]
L = []
L.append(r"Stabilized share (10 pp) $\times$ Post & " + " & ".join(n2(reg[k]["beta"]) + stars(reg[k]["p"]) for k in ks) + r" \\")
L.append(" & " + " & ".join(f"({reg[k]['se']:.2f})" for k in ks) + r" \\")
L.append(r"\addlinespace")
L.append(r"Sub-borough fixed effects & " + " & ".join("Yes" for _ in ks) + r" \\")
L.append(r"Year fixed effects & " + " & ".join("Yes" if s[3] == "Year" else "" for s in SPECS) + r" \\")
L.append(r"Borough $\times$ year fixed effects & " + " & ".join("Yes" if s[3] != "Year" else "" for s in SPECS) + r" \\")
L.append(r"Unit controls & " + " & ".join("Yes" if s[4] else "No" for s in SPECS) + r" \\")
L.append(r"Neighborhood controls $\times$ Post & " + " & ".join("Yes" if s[5] else "No" for s in SPECS) + r" \\")
L.append(r"\addlinespace")
L.append(r"Observations (households) & " + " & ".join(f"{reg[k]['n']:,}" for k in ks) + r" \\")
L.append(r"Clusters (sub-borough areas) & " + " & ".join(str(reg[k]["clusters"]) for k in ks) + r" \\")
L.append(r"$R^2$ & " + " & ".join(f"{reg[k]['r2']:.2f}" for k in ks) + r" \\")
open(f"{OUT}/table2_regressions.tex", "w").write("\n".join(L) + "\n")
pd.DataFrame([dict(spec=s[0], sample=s[2], time_fe=s[3], unit_controls=s[4], nbhd_controls=s[5], **reg[s[0]])
              for s in SPECS]).to_csv(f"{OUT}/table2_regressions.csv", index=False)

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
import matplotlib as mpl  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

family = "DejaVu Sans"
if FONTS:
    for p in glob.glob(os.path.join(FONTS, "*.ttf")):
        fm.fontManager.addfont(p)
    if any("InterTT" in f.name for f in fm.fontManager.ttflist):
        family = "InterTT"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, SHADE = "#2a78d6", "#eb6834", "#f1f0ed"
mpl.rcParams.update({
    "font.family": family, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": GRID,
    "axes.linewidth": 0.8, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

# Figure 1: histogram of ln(rent), 2014 and 2017
edges = np.round(np.arange(5.4, 8.81, 0.2), 1)
hist = {}
fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.1), sharex=True, sharey=True)
for ax, yr, col in zip(axes, (2014, 2017), (BLUE, ORANGE)):
    g = u2[u2.year == yr]
    lr = np.log(np.minimum(g.rent_real, CAP)).clip(edges[0] + 1e-6, edges[-1] - 1e-6)
    h, _ = np.histogram(lr, bins=edges, weights=g.fw)
    pct = 100 * h / h.sum()
    hist[str(yr)] = pct.tolist()
    ax.bar(edges[:-1], pct, width=0.2, align="edge", color=col, edgecolor="white", linewidth=1.0)
    m = wmean(np.log(np.minimum(g.rent_real, CAP)), g.fw)
    ax.axvline(m, color=INK, lw=1.0)
    ax.text(m + 0.03, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] > 1 else 20,
            f"{yr} mean {m:.2f}  (n = {len(g):,})", fontsize=7.5, color=INK, va="top")
    ax.set_ylabel("Households (%)")
    ax.grid(axis="x", visible=False)
for ax in axes:
    ax.set_ylim(0, max(max(hist["2014"]), max(hist["2017"])) * 1.18)
    for t in ax.texts:
        t.set_y(ax.get_ylim()[1] * 0.95)
ticks = [np.log(v) for v in (300, 500, 1000, 2000, 3000, 5000)]
top = axes[1]
top.set_xticks(np.arange(5.6, 8.81, 0.4))
top.set_xlabel("Log monthly contract rent, 2017 dollars  (5.7 = \\$300;  6.9 = \\$1,000;  7.6 = \\$2,000;  8.5 = \\$5,000)")
top.set_xlim(edges[0], edges[-1])
fig.subplots_adjust(hspace=0.15)
fig.savefig(f"{OUT}/fig1_histogram.pdf")
fig.savefig(f"{OUT}/fig1_histogram.png", dpi=220)
plt.close(fig)
R["hist"] = {"edges": edges.tolist(), **hist}

# Figure 2: event study
years = [2008, 2011, 2014, 2017]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35), sharey=True)
for ax, key, ttl in [(axes[0], "all", "A. All unregulated apartments"),
                     (axes[1], "small", "B. Unregulated, 1–5 unit buildings")]:
    e = R["event"][key]
    b = np.array([e["b"]["2008"], e["b"]["2011"], 0.0, e["b"]["2017"]])
    s = np.array([e["se"]["2008"], e["se"]["2011"], 0.0, e["se"]["2017"]])
    ax.axvspan(2015.75, 2017.3, color=SHADE, lw=0, zorder=0)
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.errorbar(years, b, yerr=1.96 * s, fmt="none", ecolor=BLUE, elinewidth=1.2, capsize=0, zorder=2)
    ax.plot(years, b, lw=0, marker="o", ms=5.5, color=BLUE, mec="white", mew=1.0, zorder=3)
    ax.text(2017, b[-1] + 1.96 * s[-1] + 0.15, f"{b[-1]:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.text(2007.6, 3.15, f"Pre-period joint test p = {e['pre_p']:.2f}", fontsize=7.5, color=INK2)
    ax.set_xticks(years)
    ax.set_xlim(2007.2, 2018.0)
    ax.grid(axis="x", visible=False)
    ax.set_title(ttl, loc="left", color=INK, fontweight="bold", pad=6)
axes[0].set_ylabel("Coefficient: % per 10 pp of\nstabilized share, vs. 2014")
axes[0].set_ylim(-2.5, 3.5)
fig.savefig(f"{OUT}/fig2_event_study.pdf")
fig.savefig(f"{OUT}/fig2_event_study.png", dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Numbers for the text
# ---------------------------------------------------------------------------
c3 = reg["c3"]
N = {
    "wBase": n2(c3["beta"]), "wBaseSe": f"{c3['se']:.2f}", "wBaseP": f"{c3['p']:.3f}",
    "wBaseRtwo": f"{c3['r2']:.2f}",
    "wOne": n2(reg["c1"]["beta"]), "wTwo": n2(reg["c2"]["beta"]), "wNbhd": n2(reg["c4"]["beta"]),
    "wNbhdP": f"{reg['c4']['p']:.2f}", "wSmall": n2(reg["c5"]["beta"]), "wSmallP": f"{reg['c5']['p']:.3f}",
    "wRecent": n2(reg["c6"]["beta"]), "wRecentP": f"{reg['c6']['p']:.3f}",
    "wThin": n2(R["drop_thin"]["beta"]), "wThinSe": f"{R['drop_thin']['se']:.2f}",
    "wIQR": f"{R['S_quartiles'][0.75] - R['S_quartiles'][0.25]:.1f}",
    "wPtf": f"{R['S_quartiles'][0.25]:.1f}", "wPsf": f"{R['S_quartiles'][0.75]:.1f}",
    "wIqrEff": f"{100 * (np.exp(c3['beta'] / 100 * (R['S_quartiles'][0.75] - R['S_quartiles'][0.25]) / 10) - 1):.1f}",
    "wDollars": f"{(np.exp(c3['beta'] / 100 * (R['S_quartiles'][0.75] - R['S_quartiles'][0.25]) / 10) - 1) * R['med_rent17']:.0f}",
    "wMedSeventeen": f"{R['med_rent17']:,.0f}",
    "wEvEight": n2(R["event"]["all"]["b"]["2008"]), "wEvEleven": n2(R["event"]["all"]["b"]["2011"]),
    "wEvSeventeen": n2(R["event"]["all"]["b"]["2017"]), "wEvPre": f"{R['event']['all']['pre_p']:.2f}",
    "wEvPreSmall": f"{R['event']['small']['pre_p']:.2f}", "wEvN": f"{R['event']['all']['n']:,}",
    "wNFourteen": f"{R['n_by_year']['2014']:,}", "wNSeventeen": f"{R['n_by_year']['2017']:,}",
    "wN": f"{c3['n']:,}", "wCap": f"{CAP:,.0f}",
    "wNEight": f"{R['n_unreg_all_waves']['2008']:,}", "wNEleven": f"{R['n_unreg_all_waves']['2011']:,}",
    "wSMean": f"{summary['sba'][0]['mean']:.1f}", "wSSd": f"{summary['sba'][0]['sd']:.1f}",
    "wSMin": f"{summary['sba'][0]['min']:.1f}", "wSMax": f"{summary['sba'][0]['max']:.1f}",
    "wRentMean": f"{summary['household'][0]['mean']:,.0f}", "wRentSd": f"{summary['household'][0]['sd']:,.0f}",
    "wLnSd": f"{summary['household'][1]['sd']:.2f}", "wNThin": str(R["n_thin"]),
}
open(f"{OUT}/numbers_week10.tex", "w").write(
    "% generated by week10_exhibits.py\n" + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in N.items()))
R["numbers"] = N


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(clean(R), open(f"{OUT}/results_week10.json", "w"), indent=1)
print("event", json.dumps(clean(R["event"])))
print("drop thin", R["drop_thin"])
print(json.dumps(N, indent=0))
