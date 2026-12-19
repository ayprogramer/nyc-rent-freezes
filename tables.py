"""LaTeX tables built from the extended analysis output.

Usage: python tables.py <output_dir> <tex_dir>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estimators import weighted_quantile as wq

OUT, TEX = sys.argv[1], sys.argv[2]
os.makedirs(TEX, exist_ok=True)
R = json.load(open(f"{OUT}/results.json"))
sba = pd.read_csv(f"{OUT}/sba_panel.csv", index_col="sba_id")
d = pd.read_csv(f"{OUT}/hvs_households.csv", low_memory=False)
d = d[d.fw > 0]
for c in ["owner", "recent", "small_bldg", "cash_rent"]:
    d[c] = d[c].astype(bool)
d = d.join(sba[["tercile"]], on="sba_id")
MINUS = "$-$"


def num(x, k=3, sign=False):
    s = f"{x:+.{k}f}" if sign else f"{x:.{k}f}"
    return s.replace("-", MINUS)


def se(x, k=3):
    return f"({x:.{k}f})"


def pct(x, k=1):
    return num(100 * x, k)


def comma(x):
    return f"{x:,.0f}"


def stars(p):
    return "" if p is None else ("$^{***}$" if p < .01 else "$^{**}$" if p < .05 else "$^{*}$" if p < .10 else "")


def write(name, body):
    open(f"{TEX}/{name}.tex", "w").write(body)


# ---------------------------------------------------------------------------
# Table 1: summary statistics by tercile of the 2014 stabilized share
# ---------------------------------------------------------------------------
groups = [("Low", ["Low"]), ("Middle", ["Middle"]), ("High", ["High"]), ("All", ["Low", "Middle", "High"])]


def tstats(gs):
    s = sba[sba.tercile.isin(gs)]
    out = {"nsba": len(s), "Smean": s.S14.mean(), "Smin": s.S14.min(), "Smax": s.S14.max()}
    hh = d[d.sba_id.isin(s.index)]
    for y in (2014, 2017):
        a = hh[(hh.year == y) & hh.income_real.notna()]
        out[f"inc{y}"] = wq(a.income_real, a.fw)
        u = hh[(hh.year == y) & hh.status.eq("unregulated") & hh.cash_rent]
        out[f"hh{y}"] = u.fw.sum()
        out[f"n{y}"] = len(u)
        out[f"med{y}"] = wq(u.rent_real, u.fw)
        out[f"recent{y}"] = np.average(u.recent, weights=u.fw)
        out[f"small{y}"] = np.average(u.small_bldg, weights=u.fw)
        out[f"bed{y}"] = np.average(u.bedrooms, weights=u.fw)
    return out


T = {g: tstats(gs) for g, gs in groups}
rows = []


def row(label, f):
    rows.append(label + " & " + " & ".join(f(T[g]) for g, _ in groups) + r" \\")


rows.append(r"\multicolumn{5}{l}{\textit{Panel A. Sub-borough areas}} \\")
row(r"\quad Number of sub-borough areas", lambda t: str(t["nsba"]))
row(r"\quad Stabilized share of renters, mean (\%)", lambda t: pct(t["Smean"]))
row(r"\quad Stabilized share of renters, range (\%)",
    lambda t: f"{100 * t['Smin']:.1f}--{100 * t['Smax']:.1f}")
row(r"\quad Median household income, 2014 (\$)", lambda t: comma(t["inc2014"]))
for y, lab in [(2014, "B"), (2017, "C")]:
    rows.append(r"\addlinespace")
    rows.append(rf"\multicolumn{{5}}{{l}}{{\textit{{Panel {lab}. Unregulated renter households, {y}}}}} \\")
    row(r"\quad Households paying cash rent (thousands)", lambda t, y=y: f"{t[f'hh{y}'] / 1000:.1f}")
    row(r"\quad Sampled households", lambda t, y=y: comma(t[f"n{y}"]))
    row(r"\quad Median monthly contract rent (\$)", lambda t, y=y: comma(t[f"med{y}"]))
    row(r"\quad Moved in within the last three years (\%)", lambda t, y=y: pct(t[f"recent{y}"]))
    row(r"\quad In buildings with 1--5 units (\%)", lambda t, y=y: pct(t[f"small{y}"]))
rows.append(r"\addlinespace")
row(r"Change in median rent, 2014--2017 (\%)", lambda t: num(100 * (t["med2017"] / t["med2014"] - 1), 1))
body = "\n".join(rows)
write("tab1_summary", body)

# ---------------------------------------------------------------------------
# Table 2: first stage
# ---------------------------------------------------------------------------
ye = R["year_effects"]
fs = R["first_stage"]["all"]


def change_cells(key):
    e = ye[key]
    c1114 = -e["2011"][0]
    c1417 = e["2017"][0]
    return [(c1114, e["2011"][1]), (c1417, e["2017"][1]), (e["slowdown"][0], e["slowdown"][1])]


fsp = R["first_stage"]["pre1990"]


def diff_cells(f):
    return [(-f["theta"]["2011"], f["se"]["2011"]), (f["theta"]["2017"], f["se"]["2017"]), (f["brk"], f["brk_se"])]


cols = [change_cells("unregulated"), change_cells("stabilized"), change_cells("stabilized_pre1990"),
        diff_cells(fs), diff_cells(fsp)]


# Guideline-implied cumulative increase for a one-year-lease tenant renewing
# three times between spring surveys (survey taken mid-April), by renewal month.
def order_rate(year, month):
    lease_year = year if month >= 10 else year - 1      # orders run Oct 1 - Sep 30
    return {2010: 2.25, 2011: 3.75, 2012: 2.0, 2013: 4.0, 2014: 1.0, 2015: 0.0, 2016: 0.0}[lease_year]


def cumulative(start):
    vals = []
    for m in range(1, 13):
        g = 1.0
        # renewals strictly after mid-April of `start` and up to mid-April of start+3
        for y in range(start, start + 4):
            dt = y + (m - 0.5) / 12
            if start + 3.5 / 12 < dt <= start + 3 + 3.5 / 12:
                g *= 1 + order_rate(y, m) / 100
        vals.append(100 * (g - 1))
    return min(vals), max(vals), float(np.mean(vals))


g1114, g1417 = cumulative(2011), cumulative(2014)
rows = []
labels = ["Change, 2011 to 2014", "Change, 2014 to 2017", "Slowdown (second minus first)"]
for i, lab in enumerate(labels):
    rows.append(lab + " & " + " & ".join(num(100 * c[i][0], 1) + (stars(2 * __import__("scipy").stats.t.sf(abs(c[i][0] / c[i][1]), 54)) if i == 2 else "") for c in cols) + r" \\")
    rows.append(" & " + " & ".join(se(100 * c[i][1], 1) for c in cols) + r" \\")
    if i == 1:
        rows.append(r"\addlinespace")
rows.append(r"\addlinespace")
rows.append(r"\multicolumn{6}{l}{\textit{Memo: cumulative one-year renewal guideline between surveys (nominal \%)}} \\")
rows.append(rf"\quad 2011 to 2014 & & \multicolumn{{2}}{{c}}{{{g1114[2]:.1f} \enspace [range {g1114[0]:.1f} to {g1114[1]:.1f}]}} & & \\")
rows.append(rf"\quad 2014 to 2017 & & \multicolumn{{2}}{{c}}{{{g1417[2]:.1f} \enspace [range {g1417[0]:.1f} to {g1417[1]:.1f}]}} & & \\")
write("tab2_first_stage", "\n".join(rows))
json.dump({"g1114": g1114, "g1417": g1417}, open(f"{OUT}/guideline_cumulative.json", "w"))

# ---------------------------------------------------------------------------
# Table 3: main results
# ---------------------------------------------------------------------------
M = R["main"]
spec = [("c1_yearFE_nocontrols", "No", "Year", "No", "All"),
        ("c1b_yearFE_controls", "Yes", "Year", "No", "All"),
        ("c3_baseline", "Yes", "Borough $\\times$ year", "No", "All"),
        ("c4_nbhd", "Yes", "Borough $\\times$ year", "Yes", "All"),
        ("c6_small", "Yes", "Borough $\\times$ year", "No", "1--5 unit bldgs."),
        ("c8_recent", "Yes", "Borough $\\times$ year", "No", "Recent movers")]
iqr = R["S14_iqr"]
r_ = []
r_.append(r"Stabilized share $\times$ Post & " + " & ".join(
    num(M[k]["beta"]) + stars(M[k]["p"]) for k, *_ in spec) + r" \\")
r_.append(" & " + " & ".join(se(M[k]["se"]) for k, *_ in spec) + r" \\")
r_.append(r"\addlinespace")
r_.append(r"$p$-value: clustered $t$ & " + " & ".join(f"{M[k]['p']:.3f}" for k, *_ in spec) + r" \\")
r_.append(r"$p$-value: randomization inference & " + " & ".join(f"{M[k]['p_ri']:.3f}" for k, *_ in spec) + r" \\")
r_.append(r"\addlinespace")
r_.append(r"Effect of +10 pp stabilized share (\%) & " + " & ".join(
    num(100 * (np.exp(0.1 * M[k]["beta"]) - 1), 2) for k, *_ in spec) + r" \\")
r_.append(r"Effect across the IQR (\%) & " + " & ".join(
    num(100 * (np.exp(iqr * M[k]["beta"]) - 1), 2) for k, *_ in spec) + r" \\")
r_.append(r"\addlinespace")
r_.append(r"Sub-borough fixed effects & " + " & ".join("Yes" for _ in spec) + r" \\")
r_.append(r"Year effects & " + " & ".join("Yes" if s[2] == "Year" else "" for s in spec) + r" \\")
r_.append(r"Borough $\times$ year effects & " + " & ".join("" if s[2] == "Year" else "Yes" for s in spec) + r" \\")
r_.append(r"Unit controls & " + " & ".join(s[1] for s in spec) + r" \\")
r_.append(r"Neighborhood controls $\times$ Post & " + " & ".join(s[3] for s in spec) + r" \\")
r_.append(r"Households & " + " & ".join(comma(M[k]["n"]) for k, *_ in spec) + r" \\")
r_.append(r"Sub-borough areas (clusters) & " + " & ".join(str(M[k]["clusters"]) for k, *_ in spec) + r" \\")
write("tab3_main", "\n".join(r_))

# ---------------------------------------------------------------------------
# Table 4: event study / pre-trends
# ---------------------------------------------------------------------------
E = R["event"]
cols4 = [("all", "All unregulated"), ("small", "1--5 unit buildings"), ("recent", "Recent movers")]
r_ = []
for t, lab in [("2008", r"Stabilized share $\times$ 2008"), ("2011", r"Stabilized share $\times$ 2011")]:
    r_.append(lab + " & " + " & ".join(num(E[k]["b"][t]) for k, _ in cols4) + r" \\")
    r_.append(" & " + " & ".join(se(E[k]["se"][t]) for k, _ in cols4) + r" \\")
r_.append(r"Stabilized share $\times$ 2014 & \multicolumn{3}{c}{(reference wave)} \\")
r_.append(r"Stabilized share $\times$ 2017 & " + " & ".join(
    num(E[k]["b"]["2017"]) + stars(2 * (1 - __import__("scipy").stats.t.cdf(abs(E[k]["b"]["2017"] / E[k]["se"]["2017"]), 54)))
    for k, _ in cols4) + r" \\")
r_.append(" & " + " & ".join(se(E[k]["se"]["2017"]) for k, _ in cols4) + r" \\")
r_.append(r"\addlinespace")
r_.append(r"Joint test, 2008 = 2011 = 0 ($p$-value) & " + " & ".join(f"{E[k]['pre_p']:.2f}" for k, _ in cols4) + r" \\")
r_.append(r"Households & " + " & ".join(comma(E[k]["n"]) for k, _ in cols4) + r" \\")
write("tab4_event", "\n".join(r_))
head4 = " & " + " & ".join(f"({i + 1}) {l}" for i, (_, l) in enumerate(cols4))

# ---------------------------------------------------------------------------
# Table 5: robustness
# ---------------------------------------------------------------------------
RB, X = R["robust"], R["extra"]
base = M["c3_baseline"]
items = [
    ("A. Baseline", None),
    ("Baseline (Table 3, column 3)", base),
    ("B. Sample and measurement", None),
    ("Drop 8 sub-boroughs with fewer than 30 sampled stabilized units", RB["drop_thin"]),
    ("Drop rents imputed by the Census Bureau", RB["no_alloc"]),
    ("Drop top-coded rents", RB["drop_topcoded"]),
    ("Cap rents at the 2014 top-code (\\$5,675) instead of 2011 (\\$5,203)", RB["cap_2014"]),
    ("One- and two-bedroom apartments only", RB["one_two_bed"]),
    ("Unweighted", RB["unweighted"]),
    ("C. Measuring exposure", None),
    ("Stabilized share of private-market renters", RB["S_private"]),
    ("Stabilized share measured in 2011", RB["S_2011"]),
    ("Average of 2011 and 2014 shares", RB["S_avg"]),
    ("D. Specification", None),
    ("Hedonic prices allowed to differ by wave", RB["yearly_hedonics"]),
    ("Neighborhood controls plus 2014--2017 income growth, $\\times$ Post", M["c5_nbhd_growth"]),
    ("Control for own 2011--2014 rent change $\\times$ Post", RB["pretrend_control"]),
    ("Public-housing share $\\times$ Post added as control", X["horse_race"]),
    ("Median (quantile) regression, block bootstrap SE", dict(X["median_reg"], p=None, n=base["n"], clusters=55)),
    ("E. Leaving out one borough", None),
    ("Without the Bronx", RB["no_bronx"]),
    ("Without Brooklyn", RB["no_brooklyn"]),
    ("Without Manhattan", RB["no_manhattan"]),
    ("Without Queens", RB["no_queens"]),
    ("Without Staten Island", X["no_staten_island"]),
    ("F. Collapsed to 55 sub-borough changes", None),
    ("Adjusted mean, weighted by sample size", RB["sba_level_mean"]),
    ("Adjusted mean, unweighted", RB["sba_level_mean_unw"]),
    ("Median rent, weighted by sample size", RB["sba_level_median"]),
]
r_ = []
for lab, v in items:
    if v is None:
        r_.append(r"\addlinespace" if lab[0] != "A" else "")
        r_.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{lab}}}}} \\")
        continue
    from scipy import stats
    p = v.get("p")
    if p is None:
        p = 2 * stats.norm.sf(abs(v["beta"] / v["se"]))
    r_.append(rf"\quad {lab} & {num(v['beta'])}{stars(p)} & {se(v['se'])} & {p:.3f} & "
              rf"{comma(v.get('n', 0)) if v.get('n', 0) > 100 else v.get('n')} \\")
write("tab5_robust", "\n".join(x for x in r_ if x))

# ---------------------------------------------------------------------------
# Table 6: mechanisms (sub-borough level)
# ---------------------------------------------------------------------------
MC = R["mech"]
panels = [
    ("Panel A. Turnover of stabilized apartments", [
        ("Stabilized households that moved in recently, per 100 renter households", "stab_recent_per100", 2),
        ("\\quad same, counting only rents under \\$2,000", "stab_recent2k_per100", 2),
        ("Unregulated households that moved in recently, per 100 renter households", "unreg_recent_per100", 2)]),
    ("Panel B. Size and makeup of the unregulated stock", [
        ("Unregulated share of renter households", "unreg_share", 3),
        ("Log number of unregulated households", "unreg_stock_growth", 3),
        ("Share of unregulated units in pre-1974 buildings with 6+ units", "dereg_type_share", 3)]),
    ("Panel C. Neighborhood income", [
        ("Log median household income", "income_growth", 3)]),
]
r_ = []
for ptitle, its in panels:
    if r_:
        r_.append(r"\addlinespace")
    r_.append(rf"\multicolumn{{3}}{{l}}{{\textit{{{ptitle}}}}} \\")
    for lab, k, kk in its:
        a, b = MC[k], MC[k + "_pre"]
        lab2 = lab if lab.startswith("\\quad") else lab
        r_.append(rf"{lab2} & {num(a['beta'], kk)}{stars(a['p'])} & {num(b['beta'], kk)}{stars(b['p'])} \\")
        r_.append(rf" & {se(a['se'], kk)} & {se(b['se'], kk)} \\")
write("tab6_mech", "\n".join(r_))

# ---------------------------------------------------------------------------
# Appendix Table A1: sub-borough areas
# ---------------------------------------------------------------------------
s = sba.copy()
s["d1417"] = 100 * (s.adj2017 - s.adj2014)
s = s.sort_values(["boro", "S14"], ascending=[True, False])
r_ = []
cur = None
for j, x in s.iterrows():
    if x.borough != cur:
        if cur is not None:
            r_.append(r"\addlinespace")
        r_.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{x.borough}}}}} \\")
        cur = x.borough
    nm = x.sb_name.replace("&", r"\&").replace("/", "/\\allowbreak ")
    r_.append(rf"\quad {nm} & {int(x.puma)} & {100 * x.S14:.1f} & {int(x.n_stab14)} & "
              rf"{int(x.n_unreg14)} / {int(x.n_unreg17)} & {num(x.d1417, 1)} \\")
write("tabA1_sba", "\n".join(r_))
print("tables written; guideline cumulative:", g1114, g1417)
print("Table 1 All column:", {k: round(v, 3) if isinstance(v, float) else v for k, v in T["All"].items()})

# ---------------------------------------------------------------------------
# numbers.tex: every number quoted in the text, as macros
# ---------------------------------------------------------------------------
from scipy import stats as _st

D = R["desc"]
N = {}


def put(name, val):
    N[name] = val


def f3(x):
    return num(x, 3)


def ex10(b):
    return f"{100 * (np.exp(0.1 * b) - 1):.1f}"


def exiqr(b):
    return f"{100 * (np.exp(iqr * b) - 1):.1f}"


base = M["c3_baseline"]
put("nRentersFourteen", comma(D["2014"]["renters"]))
put("nStabFourteen", comma(D["2014"]["stabilized"]))
put("nUnregFourteen", comma(D["2014"]["unregulated"]))
put("nStabSeventeen", comma(D["2017"]["stabilized"]))
put("nUnregSeventeen", comma(D["2017"]["unregulated"]))
put("shStabFourteen", f"{100 * D['2014']['stabilized'] / D['2014']['renters']:.1f}")
put("shUnregFourteen", f"{100 * D['2014']['unregulated'] / D['2014']['renters']:.1f}")
put("medUnregFourteen", comma(D["2014"]["med_unregulated_real"]))
put("medUnregSeventeen", comma(D["2017"]["med_unregulated_real"]))
put("medStabFourteen", comma(D["2014"]["med_stabilized_real"]))
put("medStabSeventeen", comma(D["2017"]["med_stabilized_real"]))
put("medUnregNomFourteen", comma(D["2014"]["med_unregulated"]))
put("nSampUnregFourteen", comma(D["2014"]["n_unreg"]))
put("nSampUnregSeventeen", comma(D["2017"]["n_unreg"]))
put("nMain", comma(base["n"]))
S = R["S14_summary"]
put("SMin", f"{100 * S['min']:.1f}")
put("SMax", f"{100 * S['max']:.1f}")
put("SPtf", f"{100 * S['25%']:.1f}")
put("SPsf", f"{100 * S['75%']:.1f}")
put("SMed", f"{100 * S['50%']:.1f}")
put("SMean", f"{100 * S['mean']:.1f}")
put("SIQR", f"{100 * iqr:.1f}")
put("nThin", str(R["n_thin_sba"]))
for b, v in R["borough_S14"].items():
    put("S" + b.replace(" ", ""), f"{100 * v:.1f}")
put("capReal", comma(R["cap_real_2017usd"]))
put("corrSElevenFourteen", f"{R['corr_S']['S14']['S11']:.2f}")
put("corrSFourteenSeventeen", f"{R['corr_S']['S17']['S14']:.2f}")
for key, nm in [("c1_yearFE_nocontrols", "One"), ("c1b_yearFE_controls", "Two"), ("c2_boroyear_nocontrols", "BYnc"),
                ("c3_baseline", "Base"), ("c4_nbhd", "Nbhd"), ("c6_small", "Small"), ("c7_large", "Large"),
                ("c8_recent", "Recent"), ("c9_nonrecent", "Nonrecent")]:
    v = M[key]
    put("b" + nm, f3(v["beta"]))
    put("se" + nm, f3(v["se"]))
    put("p" + nm, f"{v['p']:.3f}")
    put("pri" + nm, f"{v['p_ri']:.3f}")
    put("ten" + nm, ex10(v["beta"]))
    put("iqr" + nm, exiqr(v["beta"]))
put("dollarsBase", f"{iqr * base['beta'] * D['2017']['med_unregulated']:.0f}")
put("dollarsSmall", f"{iqr * M['c6_small']['beta'] * D['2017']['med_unregulated']:.0f}")
put("gapTerc", f"{100 * R['magnitudes']['high_low_gap']:.1f}")
put("effTerc", f"{100 * (np.exp(R['magnitudes']['high_low_gap'] * base['beta']) - 1):.1f}")
put("bTercHigh", f3(R["tercile_did"]["high"]))
put("seTercHigh", f3(R["tercile_did"]["high_se"]))
put("bTercMid", f3(R["tercile_did"]["mid"]))
for k, nm in [("all", "All"), ("small", "Small"), ("recent", "Recent")]:
    e = E[k]
    put("evEight" + nm, f3(e["b"]["2008"]))
    put("evEightSe" + nm, f3(e["se"]["2008"]))
    put("evEleven" + nm, f3(e["b"]["2011"]))
    put("evElevenSe" + nm, f3(e["se"]["2011"]))
    put("evSeventeen" + nm, f3(e["b"]["2017"]))
    put("evSeventeenSe" + nm, f3(e["se"]["2017"]))
    put("evPre" + nm, f"{e['pre_p']:.2f}")
PL = R["placebo"]
put("plcEleven", f3(PL["2011_2014"]["beta"]))
put("plcElevenSe", f3(PL["2011_2014"]["se"]))
put("plcEight", f3(PL["2008_2011"]["beta"]))
put("plcEightSe", f3(PL["2008_2011"]["se"]))
put("plcSmallEleven", f3(PL["small_2011_2014"]["beta"]))
# first stage
YE = R["year_effects"]
for k, nm in [("unregulated", "Unreg"), ("stabilized", "Stab"), ("stabilized_pre1990", "Old")]:
    put("fsA" + nm, num(-100 * YE[k]["2011"][0], 1))
    put("fsB" + nm, num(100 * YE[k]["2017"][0], 1))
    put("fsD" + nm, num(100 * YE[k]["slowdown"][0], 1))
    put("fsDse" + nm, f"{100 * YE[k]['slowdown'][1]:.1f}")
for k, nm in [("all", "All"), ("pre1990", "Old")]:
    f = R["first_stage"][k]
    put("brk" + nm, num(100 * f["brk"], 1))
    put("brkSe" + nm, f"{100 * f['brk_se']:.1f}")
    put("brkP" + nm, f"{f['brk_p']:.3f}")
put("nOldFourteen", comma(R["n_pre1990"]["2014"]))
put("nOldSeventeen", comma(R["n_pre1990"]["2017"]))
put("guideA", f"{g1114[2]:.1f}")
put("guideALo", f"{g1114[0]:.1f}")
put("guideAHi", f"{g1114[1]:.1f}")
put("guideB", f"{g1417[2]:.1f}")
put("guideBLo", f"{g1417[0]:.1f}")
put("guideBHi", f"{g1417[1]:.1f}")
# robustness
for k, nm in [("drop_thin", "Thin"), ("no_alloc", "NoAlloc"), ("S_private", "Priv"), ("S_2011", "SEleven"),
              ("yearly_hedonics", "Yearly"), ("pretrend_control", "PreCtl"), ("unweighted", "Unw"),
              ("no_manhattan", "NoMan"), ("no_brooklyn", "NoBk"), ("no_bronx", "NoBx"), ("no_queens", "NoQn"),
              ("sba_level_mean", "SbaMean"), ("sba_level_mean_unw", "SbaUnw"), ("sba_level_median", "SbaMed"),
              ("drop_topcoded", "NoTop")]:
    v = RB[k]
    put("r" + nm, f3(v["beta"]))
    put("rse" + nm, f3(v["se"]))
    put("rp" + nm, f"{v['p']:.3f}")
put("rHorse", f3(X["horse_race"]["beta"]))
put("rPub", f3(X["public_placebo"]["beta"]))
put("rPubSe", f3(X["public_placebo"]["se"]))
put("rMedReg", f3(X["median_reg"]["beta"]))
put("rMedRegSe", f3(X["median_reg"]["se"]))
jkv = np.array(list(X["jackknife"].values()))
put("jkMin", f3(jkv.min()))
put("jkMax", f3(jkv.max()))
# mechanisms
for k, nm in [("stab_recent_per100", "StabRecent"), ("stab_recent2k_per100", "StabRecentTwoK"),
              ("unreg_recent_per100", "UnregRecent"), ("unreg_share", "UnregShare"),
              ("unreg_stock_growth", "UnregStock"), ("dereg_type_share", "Dereg"), ("income_growth", "Inc")]:
    kk = 2 if "recent" in k else 3
    put("m" + nm, num(MC[k]["beta"], kk))
    put("mse" + nm, f"{MC[k]['se']:.{kk}f}")
    put("mp" + nm, f"{MC[k]['p']:.3f}")
    put("mpre" + nm, num(MC[k + "_pre"]["beta"], kk))
rs = MC["recent_stab_under2k"]
ru = MC["recent_unregulated"]
put("recStabA", f"{100 * rs['2011']:.1f}")
put("recStabB", f"{100 * rs['2014']:.1f}")
put("recStabC", f"{100 * rs['2017']:.1f}")
put("recUnA", f"{100 * ru['2011']:.1f}")
put("recUnB", f"{100 * ru['2014']:.1f}")
put("recUnC", f"{100 * ru['2017']:.1f}")
# medians by tercile (Table 1)
put("medLowA", comma(T["Low"]["med2014"]))
put("medLowB", comma(T["Low"]["med2017"]))
put("medHighA", comma(T["High"]["med2014"]))
put("medHighB", comma(T["High"]["med2017"]))
put("medMidA", comma(T["Middle"]["med2014"]))
put("medMidB", comma(T["Middle"]["med2017"]))
put("chgLow", f"{100 * (T['Low']['med2017'] / T['Low']['med2014'] - 1):.1f}")
put("chgHigh", f"{100 * (T['High']['med2017'] / T['High']['med2014'] - 1):.1f}")
put("chgMid", f"{100 * (T['Middle']['med2017'] / T['Middle']['med2014'] - 1):.1f}")
put("tSLow", f"{100 * T['Low']['Smean']:.0f}")
put("tSMid", f"{100 * T['Middle']['Smean']:.0f}")
put("tSHigh", f"{100 * T['High']['Smean']:.0f}")
TP = R["tercile_paths"]
put("tpHigh", num(100 * TP["High"]["2017"][0], 1))
put("tpLow", num(100 * TP["Low"]["2017"][0], 1))
put("tpMid", num(100 * TP["Middle"]["2017"][0], 1))
put("dollarsBaseYear", f"{12 * iqr * base['beta'] * D['2017']['med_unregulated']:.0f}")
put("guideGap", f"{g1114[2] - g1417[2]:.1f}")
put("guideGapDollars", f"{(g1114[2] - g1417[2]) / 100 * D['2017']['med_stabilized']:.0f}")
put("fsDOldAbs", f"{abs(100 * YE['stabilized_pre1990']['slowdown'][0]):.1f}")
put("fsBOldAbs", f"{abs(100 * YE['stabilized_pre1990']['2017'][0]):.1f}")
put("brkOldAbs", f"{abs(100 * R['first_stage']['pre1990']['brk']):.1f}")
put("brkAllAbs", f"{abs(100 * R['first_stage']['all']['brk']):.1f}")
put("rSAvg", f3(RB["S_avg"]["beta"]))
put("rNbhdGrowth", f3(M["c5_nbhd_growth"]["beta"]))
put("rseNbhdGrowth", f3(M["c5_nbhd_growth"]["se"]))
put("tercHighPts", f"{100 * R['tercile_did']['high']:.1f}")
put("tercHighSePts", f"{100 * R['tercile_did']['high_se']:.1f}")
put("tercMidPts", f"{100 * R['tercile_did']['mid']:.1f}")
put("perSbaFourteen", f"{D['2014']['n_unreg'] / 55:.0f}")
put("perSbaSeventeen", f"{D['2017']['n_unreg'] / 55:.0f}")


def partial_slope(a, b_):
    """Within-borough slope of the SBA change in adjusted log rent on S14,
    weighted by 2014 + 2017 sample size (same calculation as Figure 6)."""
    x = pd.DataFrame({"S": sba.S14, "dy": sba[b_] - sba[a], "w": sba.n_unreg14 + sba.n_unreg17,
                      "boro": sba.boro}).dropna()
    for c in ("S", "dy"):
        mu = x.groupby("boro").apply(lambda g: np.average(g[c], weights=g.w))
        x[c + "_d"] = x[c] - x.boro.map(mu)
    return float(np.sum(x.w * x.S_d * x.dy_d) / np.sum(x.w * x.S_d ** 2))


put("figSlopeA", f3(partial_slope("adj2014", "adj2017")))
put("figSlopeB", f3(partial_slope("adj2011", "adj2014")))
dd = sba.copy()
dd["d1417"] = 100 * (dd.adj2017 - dd.adj2014)
dd["d1114"] = 100 * (dd.adj2014 - dd.adj2011)
put("ehDrop", f"{abs(dd.loc[309, 'd1114']):.0f}")
put("ehRise", f"{dd.loc[309, 'd1417']:.0f}")
_u = d[d.status.eq("unregulated") & d.cash_rent]
_cs = _u.groupby("year").apply(lambda g: np.average(g.rent_real >= R["cap_real_2017usd"] - 0.01, weights=g.fw))
put("capShareMin", f"{100 * _cs.min():.1f}")
put("capShareMax", f"{100 * _cs.max():.1f}")
CPIv = {2011: 247.718, 2014: 260.230, 2017: 268.520}
put("guideRealA", num(100 * (np.log(1 + g1114[2] / 100) - np.log(CPIv[2014] / CPIv[2011])), 1))
put("guideRealB", num(100 * (np.log(1 + g1417[2] / 100) - np.log(CPIv[2017] / CPIv[2014])), 1))
put("recUnregFourteen", f"{100 * D['2014']['recent_share_unregulated']:.0f}")
put("recStabFourteen", f"{100 * D['2014']['recent_share_stabilized']:.0f}")
lines = ["% generated by tables.py; do not edit"]
for k, v in N.items():
    assert k.isalpha(), k
    lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
open(f"{TEX}/numbers.tex", "w").write("\n".join(lines) + "\n")
print(len(N), "number macros")
