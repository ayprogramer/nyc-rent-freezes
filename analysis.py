"""Main analysis.

Question: were NYC's 2015 and 2016 rent freezes (RGB Orders #47 and #48, 0% on
one-year renewals for leases starting Oct 2015 - Sep 2017) associated with
different changes in UNREGULATED rents in sub-borough areas (SBAs) with higher
versus lower pre-freeze shares of rent-stabilized housing?

Design: continuous-intensity difference-in-differences on HVS household data.
    ln R_ijt = a_j + d_{b(j)t} + beta * (S_j x Post_t) + X_it' g_t + e_ijt
S_j  = share of renter households in SBA j living in stabilized units, 2014 HVS
Post = 1 in the 2017 wave (after both freezes), 0 in 2014.
Event-study version adds the 2008 and 2011 waves (2014 = reference).

Usage: python analysis.py <hvs_households.csv> <sb_to_puma.xlsx> <out_dir>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # our own code folder only
from estimators import WLSFE, dummies, residualizer, weighted_quantile as wq

IN, NAMES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CPI = {2008: 235.782, 2011: 247.718, 2014: 260.230, 2017: 268.520}
# Common real cap: the lowest real top-code across waves is 2011's $4,800.
CAP = 4800 * CPI[2017] / CPI[2011]
PERMS = 5000
RES = {"cap_real_2017usd": CAP}
# The SBA block-bootstrap median regression is slow (about 7 minutes); with
# SKIP_SLOW=1 the previous run's result is reused.
PREV_MEDIAN = None
if os.environ.get("SKIP_SLOW") and os.path.exists(f"{OUT}/results.json"):
    PREV_MEDIAN = json.load(open(f"{OUT}/results.json")).get("extra", {}).get("median_reg")

d = pd.read_csv(IN, low_memory=False)
d = d[d.fw > 0].copy()
d["renter"] = ~d.owner.astype(bool)
# moved in before 1990 (2014 public file: recode 08-11 = 1989 or earlier)
d["pre1990"] = np.where(d.year == 2014, d.moved >= 8, d.moved <= 1989)
for c in ["recent", "longterm", "small_bldg", "cash_rent", "topcoded", "rent_alloc"]:
    d[c] = d[c].astype(bool)

# ---------------------------------------------------------------------------
# SBA attributes
# ---------------------------------------------------------------------------
names = pd.read_excel(NAMES)
names["sba_id"] = names.boro * 100 + names.cd
names = names.set_index("sba_id")[["sb_name", "puma"]]
BORO = {1: "Bronx", 2: "Brooklyn", 3: "Manhattan", 4: "Queens", 5: "Staten Island"}


def wmean(x, w):
    return float(np.average(x, weights=w))


ren = d[d.renter]
sba = pd.DataFrame(index=sorted(d.sba_id.unique()))
sba.index.name = "sba_id"
sba["boro"] = sba.index // 100
sba["borough"] = sba.boro.map(BORO)
sba = sba.join(names)
for y in (2008, 2011, 2014, 2017):
    g = ren[ren.year == y]
    sba[f"S{str(y)[2:]}"] = g.groupby("sba_id").apply(lambda h: wmean(h.status.eq("stabilized"), h.fw))
priv = ren[(ren.year == 2014) & ren.status.isin(["stabilized", "unregulated", "controlled"])]
sba["S14_priv"] = priv.groupby("sba_id").apply(lambda h: wmean(h.status.eq("stabilized"), h.fw))
sba["n_stab14"] = ren[(ren.year == 2014) & ren.status.eq("stabilized")].groupby("sba_id").size()
sba["renters14"] = ren[ren.year == 2014].groupby("sba_id").fw.sum()
allhh = d[d.income_real.notna()]
for y in (2011, 2014, 2017):
    g = allhh[allhh.year == y]
    sba[f"inc{str(y)[2:]}"] = g.groupby("sba_id").apply(lambda h: wq(h.income_real, h.fw))
sba["dlninc"] = np.log(sba.inc17.clip(lower=1)) - np.log(sba.inc14.clip(lower=1))
sba["S_avg1114"] = (sba.S11 + sba.S14) / 2

# ---------------------------------------------------------------------------
# Outcome sample: unregulated renter households paying cash rent
# ---------------------------------------------------------------------------
u = d[d.status.eq("unregulated") & d.cash_rent].copy()
u["y"] = np.log(np.minimum(u.rent_real, CAP))
u["w"] = u.fw / u.groupby("year").fw.transform("mean")
u = u.join(sba[["S14", "S11", "S14_priv", "S_avg1114", "boro"]].rename(columns={"boro": "boro_s"}),
           on="sba_id")
assert (u.boro == u.boro_s).all()
u["post"] = (u.year == 2017).astype(float)

# terciles of S14 across the 55 SBAs (18 / 18 / 19)
sba["tercile"] = pd.qcut(sba.S14.rank(method="first"), 3, labels=["Low", "Middle", "High"])
u = u.join(sba[["tercile"]], on="sba_id")


HED = "fixed"   # baseline: hedonic prices constant over time; "yearly" in robustness


def build_Z(df, fe="boro_year", controls=HED, base_year=2014, extra=None):
    """Fixed effects and controls. SBA dummies (all), borough x year (or year)
    dummies excluding the base year, and hedonic dummies interacted with year."""
    parts = [dummies(df.sba_id, "sba", drop_first=False)]
    years = sorted(df.year.unique())
    for t in years:
        if t == base_year:
            continue
        yt = (df.year == t).astype(float)
        if fe == "boro_year":
            for b in range(1, 6):
                parts.append(pd.DataFrame({f"by_{b}_{t}": yt * (df.boro == b)}, index=df.index))
        else:
            parts.append(pd.DataFrame({f"yr_{t}": yt}, index=df.index))
    if controls == "fixed":          # hedonic prices constant over time
        for v in ["bedrooms", "bldg_size", "built_cat"]:
            parts.append(dummies(df[v], v, drop_first=True))
    elif controls == "yearly":       # hedonic prices allowed to differ by wave
        for t in years:
            yt = (df.year == t).astype(float).values[:, None]
            for v in ["bedrooms", "bldg_size", "built_cat"]:
                dm = dummies(df[v], f"{v}_{t}", drop_first=True)
                parts.append(dm * yt)
    if extra is not None:
        parts.append(extra)
    return pd.concat(parts, axis=1).astype(float)


def did(df, expo="S14", fe="boro_year", controls=HED, extra_fn=None, perms=0,
        weight="w", label=None):
    """Two-wave (2014 vs 2017) continuous DiD. Returns a dict of estimates."""
    df = df[df.year.isin([2014, 2017])]
    D = (df[expo] * df.post).values
    extra = extra_fn(df) if extra_fn else None
    Z = build_Z(df, fe=fe, controls=controls, extra=extra)
    w = df[weight].values if weight else np.ones(len(df))
    m = WLSFE(df.y.values, D, Z.values, w, df.sba_id.values)
    out = dict(beta=float(m.beta[0]), se=float(m.se[0]), p=float(m.pvalue(0)), n=int(m.n),
               clusters=int(m.G))
    if perms:
        out["p_ri"], out["ri_draws"] = randomization(df, Z, w, expo, perms, m.beta[0])
    if label:
        RES.setdefault("specs", {})[label] = {k: v for k, v in out.items() if k != "ri_draws"}
    return out


def randomization(df, Z, w, expo, perms, b0, seed=7):
    """Permute exposure across SBAs within borough; re-estimate beta via FWL."""
    rng = np.random.default_rng(seed)
    r = residualizer(Z.values, w)
    y = df.y.values
    post = df.post.values
    sv = sba[[expo, "boro"]].dropna()
    draws = np.empty(perms)
    for k in range(perms):
        perm = sv[expo].copy()
        for b in range(1, 6):
            idx = sv.index[sv.boro == b]
            perm.loc[idx] = rng.permutation(sv.loc[idx, expo].values)
        D = df.sba_id.map(perm).values * post
        Dr = r(D)
        draws[k] = np.sum(w * Dr * y) / np.sum(w * Dr * Dr)
    p = float(np.mean(np.abs(draws) >= abs(b0)))
    return p, draws


# ---------------------------------------------------------------------------
# 1. Descriptives
# ---------------------------------------------------------------------------
desc = {}
for y in (2008, 2011, 2014, 2017):
    g = d[d.year == y]
    r = g[g.renter]
    desc[y] = dict(
        households=float(g.fw.sum()), renters=float(r.fw.sum()),
        stabilized=float(r[r.status == "stabilized"].fw.sum()),
        unregulated=float(r[r.status == "unregulated"].fw.sum()),
        n_unreg=int(((g.status == "unregulated") & g.cash_rent).sum()),
        n_stab=int(((g.status == "stabilized") & g.cash_rent).sum()),
    )
    for st in ("unregulated", "stabilized"):
        z = g[(g.status == st) & g.cash_rent]
        desc[y][f"med_{st}"] = float(wq(z.rent, z.fw))
        desc[y][f"med_{st}_real"] = float(wq(z.rent_real, z.fw))
        desc[y][f"recent_share_{st}"] = wmean(z.recent, z.fw)
    z = g[(g.status == "stabilized") & g.cash_rent & ~g.recent]
    desc[y]["med_stab_stayers"] = float(wq(z.rent, z.fw))
    desc[y]["topcoded_share_unreg_w"] = wmean(g[(g.status == "unregulated") & g.cash_rent].topcoded,
                                              g[(g.status == "unregulated") & g.cash_rent].fw)
RES["desc"] = desc
RES["S14_summary"] = sba.S14.describe().to_dict()
RES["S14_iqr"] = float(sba.S14.quantile(.75) - sba.S14.quantile(.25))
RES["n_thin_sba"] = int((sba.n_stab14 < 30).sum())
RES["corr_S"] = sba[["S08", "S11", "S14", "S17"]].corr().round(3).to_dict()

# tercile descriptives (2014 and 2017)
terc = []
for tname, tg in sba.groupby("tercile", observed=True):
    row = dict(tercile=tname, n_sba=len(tg), S_mean=float(tg.S14.mean()),
               S_min=float(tg.S14.min()), S_max=float(tg.S14.max()))
    for y in (2014, 2017):
        z = u[(u.year == y) & u.sba_id.isin(tg.index)]
        row[f"n_{y}"] = len(z)
        row[f"hh_{y}"] = float(z.fw.sum())
        row[f"med_{y}"] = float(wq(z.rent_real, z.fw))
        row[f"recent_{y}"] = wmean(z.recent, z.fw)
        row[f"small_{y}"] = wmean(z.small_bldg, z.fw)
        a = allhh[(allhh.year == y) & allhh.sba_id.isin(tg.index)]
        row[f"inc_{y}"] = float(wq(a.income_real, a.fw))
        rr = ren[(ren.year == y) & ren.sba_id.isin(tg.index)]
        row[f"stabshare_{y}"] = wmean(rr.status.eq("stabilized"), rr.fw)
        zz = u[(u.year == y) & u.sba_id.isin(tg.index)]
        row[f"meanlog_{y}"] = wmean(zz.y, zz.fw)
    terc.append(row)
RES["terciles"] = terc
RES["borough_S14"] = {BORO[b]: wmean(ren[(ren.year == 2014) & (ren.boro == b)].status.eq("stabilized"),
                                     ren[(ren.year == 2014) & (ren.boro == b)].fw) for b in range(1, 6)}

# ---------------------------------------------------------------------------
# 2. First stage: did the freezes slow stabilized rent growth?
#    Pooled stabilized + unregulated, status-specific SBA FE, year effects and
#    hedonic controls by year. theta_t = (stab - unreg) log-rent gap in t
#    relative to 2014.
# ---------------------------------------------------------------------------
def hedonic_block(p, by=None):
    """Hedonic dummies (bedrooms, building size, year built), reference level
    = modal level. If `by` is given, a separate block is built within each
    group (e.g., status), so the reference level is never empty."""
    if by is None:
        return pd.concat([dummies(p[v], v) for v in ["bedrooms", "bldg_size", "built_cat"]], axis=1)
    blocks = []
    for gname, idx in p.groupby(by).groups.items():
        sub = p.loc[idx]
        bl = pd.concat([dummies(sub[v], f"{v}_{gname}") for v in ["bedrooms", "bldg_size", "built_cat"]],
                       axis=1)
        blocks.append(bl.reindex(p.index).fillna(0.0))
    return pd.concat(blocks, axis=1)


def first_stage(sample="all"):
    """Pooled stabilized + unregulated cash renters, all four waves.
    ln R = a_{j,s} + lambda_{t,s} + X'g_s + e (status-specific SBA effects,
    year effects and hedonic prices). D = stabilized x year (2008, 2011,
    2017): the stabilized-minus-unregulated log-rent gap relative to 2014."""
    from scipy import stats
    p = d[d.status.isin(["stabilized", "unregulated"]) & d.cash_rent].copy()
    if sample == "stayers":
        p = p[(p.status == "unregulated") | ~p.recent]
    if sample == "longterm":
        p = p[(p.status == "unregulated") | p.longterm]
    if sample == "pre1990":
        p = p[(p.status == "unregulated") | p.pre1990]
    p["y"] = np.log(np.minimum(p.rent_real, CAP))
    p["w"] = p.fw / p.groupby(["year", "status"]).fw.transform("mean")
    st = (p.status == "stabilized").astype(float).values
    D = np.column_stack([((p.year == t).astype(float) * st).values for t in (2008, 2011, 2017)])
    Z = pd.concat([dummies(p.sba_id.astype(str) + "_" + p.status, "ss", drop_first=False),
                   pd.DataFrame({f"yr{t}": (p.year == t).astype(float) for t in (2008, 2011, 2017)},
                                index=p.index),
                   hedonic_block(p, by="status")], axis=1)
    m = WLSFE(p.y.values, D, Z.values, p.w.values, p.sba_id.values)
    L = np.array([0, 1, 1])          # (2014->17 gap change) - (2011->14 gap change)
    brk = float(L @ m.beta)
    brk_se = float(np.sqrt(L @ m.V[:3, :3] @ L))
    return dict(theta={str(t): float(b) for t, b in zip((2008, 2011, 2017), m.beta)},
                se={str(t): float(s) for t, s in zip((2008, 2011, 2017), m.se)},
                brk=brk, brk_se=brk_se, brk_p=float(2 * stats.t.sf(abs(brk / brk_se), m.G - 1)),
                n=int(m.n))


RES["first_stage"] = {k: first_stage(k) for k in ("all", "stayers", "longterm", "pre1990")}


def year_effects(mask):
    """Composition-adjusted (SBA effects + hedonic prices) real log-rent year
    effects relative to 2014 for one group of renters."""
    p = d[mask & d.cash_rent].copy()
    p["y"] = np.log(np.minimum(p.rent_real, CAP))
    p["w"] = p.fw / p.groupby("year").fw.transform("mean")
    D = np.column_stack([(p.year == t).astype(float).values for t in (2008, 2011, 2017)])
    Z = pd.concat([dummies(p.sba_id, "sba", drop_first=False), hedonic_block(p)], axis=1)
    m = WLSFE(p.y.values, D, Z.values, p.w.values, p.sba_id.values)
    out = {str(t): (float(b), float(s)) for t, b, s in zip((2008, 2011, 2017), m.beta, m.se)}
    L = np.array([0, 1, 1])        # (lambda17 - 0) - (0 - lambda11)
    out["slowdown"] = (float(L @ m.beta), float(np.sqrt(L @ m.V[:3, :3] @ L)))
    return out


def raw_means(mask):
    p = d[mask & d.cash_rent]
    yy = np.log(np.minimum(p.rent_real, CAP))
    return {str(t): float(np.average(yy[p.year == t], weights=p.fw[p.year == t])) for t in (2008, 2011, 2014, 2017)}


RES["year_effects"] = {
    "unregulated": year_effects(d.status.eq("unregulated")),
    "unregulated_small": year_effects(d.status.eq("unregulated") & d.small_bldg),
    "stabilized": year_effects(d.status.eq("stabilized")),
    "stabilized_stayers": year_effects(d.status.eq("stabilized") & ~d.recent),
    "stabilized_pre1990": year_effects(d.status.eq("stabilized") & d.pre1990),
}
RES["n_pre1990"] = d[d.status.eq("stabilized") & d.pre1990 & d.cash_rent].groupby("year").size().to_dict()
RES["raw_means"] = {
    "unregulated": raw_means(d.status.eq("unregulated")),
    "stabilized": raw_means(d.status.eq("stabilized")),
}

# ---------------------------------------------------------------------------
# 3. Main difference-in-differences (2014 vs 2017)
# ---------------------------------------------------------------------------
main = {}
main["c1_yearFE_nocontrols"] = did(u, fe="year", controls=False, perms=2000, label="c1")
main["c1b_yearFE_controls"] = did(u, fe="year", perms=2000, label="c1b")
main["c2_boroyear_nocontrols"] = did(u, fe="boro_year", controls=False, perms=2000, label="c2")
main["c3_baseline"] = did(u, perms=PERMS, label="baseline")
ri_draws = main["c3_baseline"].pop("ri_draws")
np.save(f"{OUT}/ri_draws.npy", ri_draws)


def nbhd_controls(df):
    """SBA pre-period characteristics interacted with Post: log 2014 median
    household income, log 2014 median unregulated rent, and income growth."""
    base = u[u.year == 2014].groupby("sba_id").apply(lambda h: wq(h.rent_real, h.fw))
    x = pd.DataFrame(index=df.index)
    x["inc14_post"] = np.log(df.sba_id.map(sba.inc14)) * df.post
    x["rent14_post"] = np.log(df.sba_id.map(base)) * df.post
    return x


def nbhd_controls_growth(df):
    x = nbhd_controls(df)
    x["dlninc_post"] = df.sba_id.map(sba.dlninc) * df.post
    return x


main["c4_nbhd"] = did(u, extra_fn=nbhd_controls, perms=2000, label="nbhd")
main["c5_nbhd_growth"] = did(u, extra_fn=nbhd_controls_growth, perms=2000, label="nbhd_growth")
main["c6_small"] = did(u[u.small_bldg], perms=2000, label="small")
main["c7_large"] = did(u[~u.small_bldg], perms=2000, label="large")
main["c8_recent"] = did(u[u.recent], perms=2000, label="recent")
main["c9_nonrecent"] = did(u[~u.recent], perms=2000, label="nonrecent")
for _k, _v in main.items():
    _v.pop("ri_draws", None)
RES["main"] = main

# tercile version: High and Middle vs Low
def tercile_did(df):
    df = df[df.year.isin([2014, 2017])]
    D = np.column_stack([(df.tercile == "Middle").astype(float) * df.post,
                         (df.tercile == "High").astype(float) * df.post])
    Z = build_Z(df)
    m = WLSFE(df.y.values, D, Z.values, df.w.values, df.sba_id.values)
    return dict(mid=float(m.beta[0]), mid_se=float(m.se[0]), high=float(m.beta[1]),
                high_se=float(m.se[1]), p_high=float(m.pvalue(1)))


RES["tercile_did"] = tercile_did(u)


def tercile_paths(df):
    """Year effects relative to 2014 for each tercile of S14, with SBA fixed
    effects and hedonic controls (no common year effect)."""
    cols, names_ = [], []
    for g in ("Low", "Middle", "High"):
        for t in (2008, 2011, 2017):
            cols.append(((df.tercile == g) & (df.year == t)).astype(float).values)
            names_.append((g, t))
    D = np.column_stack(cols)
    Z = pd.concat([dummies(df.sba_id, "sba", drop_first=False), hedonic_block(df)], axis=1)
    m = WLSFE(df.y.values, D, Z.values, df.w.values, df.sba_id.values)
    out = {}
    for (g, t), b, se in zip(names_, m.beta, m.se):
        out.setdefault(g, {})[str(t)] = (float(b), float(se))
    return out


RES["tercile_paths"] = tercile_paths(u)
RES["tercile_paths_small"] = tercile_paths(u[u.small_bldg])
RES["tercile_S"] = sba.groupby("tercile", observed=True).S14.agg(["mean", "min", "max", "count"]).to_dict()

# ---------------------------------------------------------------------------
# 4. Event study over four waves (2014 = reference)
# ---------------------------------------------------------------------------
def event_study(df, expo="S14", controls=HED):
    D = np.column_stack([(df.year == t).astype(float) * df[expo] for t in (2008, 2011, 2017)])
    Z = build_Z(df, controls=controls)
    m = WLSFE(df.y.values, D, Z.values, df.w.values, df.sba_id.values)
    F, pF = m.wald([0, 1])
    return dict(b={str(t): float(b) for t, b in zip((2008, 2011, 2017), m.beta)},
                se={str(t): float(s) for t, s in zip((2008, 2011, 2017), m.se)},
                pre_F=float(F), pre_p=float(pF), n=int(m.n))


RES["event"] = {
    "all": event_study(u),
    "small": event_study(u[u.small_bldg]),
    "recent": event_study(u[u.recent]),
    "nocontrols": event_study(u, controls=False),
}

# Placebo DiD on earlier wave pairs, using the same 2014 exposure
def placebo(df, t0, t1, label):
    p = df[df.year.isin([t0, t1])].copy()
    p["post"] = (p.year == t1).astype(float)
    D = (p.S14 * p.post).values
    Z = build_Z(p, base_year=t0)
    m = WLSFE(p.y.values, D, Z.values, p.w.values, p.sba_id.values)
    RES.setdefault("placebo", {})[label] = dict(beta=float(m.beta[0]), se=float(m.se[0]),
                                                p=float(m.pvalue(0)), n=int(m.n))


placebo(u, 2011, 2014, "2011_2014")
placebo(u, 2008, 2011, "2008_2011")
placebo(u[u.small_bldg], 2011, 2014, "small_2011_2014")

# ---------------------------------------------------------------------------
# 5. Robustness (2014 vs 2017)
# ---------------------------------------------------------------------------
rob = {}
rob["unweighted"] = did(u, weight=None)
rob["drop_thin"] = did(u[u.sba_id.map(sba.n_stab14) >= 30])
rob["no_alloc"] = did(u[~u.rent_alloc])
rob["drop_topcoded"] = did(u[~u.topcoded])
u2 = u.copy()
cap2 = 5500 * CPI[2017] / CPI[2014]
u2["y"] = np.log(np.minimum(u2.rent_real, cap2))
rob["cap_2014"] = did(u2)
rob["S_private"] = did(u, expo="S14_priv")
rob["S_2011"] = did(u, expo="S11")
rob["S_avg"] = did(u, expo="S_avg1114")
rob["no_manhattan"] = did(u[u.boro != 3])
rob["no_bronx"] = did(u[u.boro != 1])
rob["no_brooklyn"] = did(u[u.boro != 2])
rob["no_queens"] = did(u[u.boro != 4])
rob["one_two_bed"] = did(u[u.bedrooms.between(1, 2)])
rob["yearly_hedonics"] = did(u, controls="yearly")
rob["no_alloc_small"] = did(u[~u.rent_alloc & u.small_bldg])


def pretrend_control(df):
    """SBA's own adjusted 2011->2014 change in unregulated log rent x Post."""
    x = pd.DataFrame(index=df.index)
    x["pre_post"] = df.sba_id.map(sba_panel_change("2011", "2014")) * df.post
    return x


# SBA-year composition-adjusted means -------------------------------------
def sba_year_means(df):
    """Composition-adjusted mean log rent for each SBA-year: SBA x year cell
    dummies plus time-invariant hedonic dummies, evaluated at the pooled mean
    composition (so differences across years are composition-free)."""
    cell = df.sba_id.astype(str) + "_" + df.year.astype(str)
    Dm = dummies(cell, "cell", drop_first=False)
    Xc = pd.concat([dummies(df[v], v) for v in ["bedrooms", "bldg_size", "built_cat"]], axis=1)
    X = pd.concat([Dm, Xc], axis=1)
    w = df.w.values
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X.values * sw[:, None], df.y.values * sw, rcond=None)
    b = pd.Series(beta, index=X.columns)
    xbar = float(np.average(Xc.values, axis=0, weights=w) @ b[Xc.columns].values)
    out = {}
    for key, val in b[Dm.columns].items():
        j, t = key.replace("cell_", "").split("_")
        out[(int(j), int(t))] = val + xbar
    s = pd.Series(out)
    s.index = pd.MultiIndex.from_tuples(s.index, names=["sba_id", "year"])
    return s.unstack("year")


panel = sba_year_means(u)
panel.columns = [str(c) for c in panel.columns]
small_panel = sba_year_means(u[u.small_bldg])
small_panel.columns = [str(c) for c in small_panel.columns]


def sba_panel_change(a, b):
    return panel[b] - panel[a]


rob["pretrend_control"] = did(u, extra_fn=pretrend_control)
rob["year_fe"] = did(u, fe="year")

# SBA-level collapsed regression (55 obs): change in adjusted mean on S, borough FE
def sba_level(changes, weights, expo="S14"):
    x = pd.DataFrame({"dy": changes, "S": sba[expo], "w": weights, "boro": sba.boro}).dropna()
    D = x.S.values
    Z = dummies(x.boro, "b", drop_first=False).values
    m = WLSFE(x.dy.values, D, Z, x.w.values, x.index.values)
    # with one obs per cluster CR1 = HC1
    return dict(beta=float(m.beta[0]), se=float(m.se[0]), p=float(m.pvalue(0)), n=int(m.n))


wts = u[u.year.isin([2014, 2017])].groupby("sba_id").size()
rob["sba_level_mean"] = sba_level(panel["2017"] - panel["2014"], wts)
rob["sba_level_mean_unw"] = sba_level(panel["2017"] - panel["2014"], wts * 0 + 1)
# SBA-level change in weighted median (raw) log rent
med = u.groupby(["sba_id", "year"]).apply(lambda h: np.log(wq(np.minimum(h.rent_real, CAP), h.fw))).unstack()
rob["sba_level_median"] = sba_level(med[2017] - med[2014], wts)
RES["robust"] = rob

# Placebo at SBA level
RES["sba_level_placebo"] = {
    "2011_2014": sba_level(panel["2014"] - panel["2011"],
                           u[u.year.isin([2011, 2014])].groupby("sba_id").size()),
    "2008_2011": sba_level(panel["2011"] - panel["2008"],
                           u[u.year.isin([2008, 2011])].groupby("sba_id").size()),
}

# ---------------------------------------------------------------------------
# 6. Mechanisms
# ---------------------------------------------------------------------------
mech = {}
# (a) Turnover of stabilized units: recent-mover share among stabilized vs
#     unregulated households, citywide by wave
for st in ("stabilized", "unregulated"):
    z = d[d.status.eq(st)]
    mech[f"recent_{st}"] = {str(y): wmean(g.recent, g.fw) for y, g in z.groupby("year")}
# DiD on recent-mover indicator: stabilized vs unregulated, 2011->14 vs 2014->17
def turnover_did():
    p = d[d.status.isin(["stabilized", "unregulated"]) & d.year.isin([2011, 2014, 2017])].copy()
    p["y"] = p.recent.astype(float)
    p["w"] = p.fw / p.groupby(["year", "status"]).fw.transform("mean")
    st = (p.status == "stabilized").astype(float).values
    D = np.column_stack([((p.year == t).astype(float) * st).values for t in (2011, 2017)])
    Z = pd.concat([dummies(p.sba_id.astype(str) + p.status, "ss", drop_first=False),
                   pd.DataFrame({"y11": (p.year == 2011).astype(float),
                                 "y17": (p.year == 2017).astype(float)}, index=p.index)], axis=1)
    m = WLSFE(p.y.values, D, Z.values, p.w.values, p.sba_id.values)
    L = np.array([1, 1])   # (17 vs 14) - (14 vs 11) = th17 + th11
    from scipy import stats
    brk = float(L @ m.beta)
    se = float(np.sqrt(L @ m.V[:2, :2] @ L))
    return dict(th11=float(m.beta[0]), th17=float(m.beta[1]), se11=float(m.se[0]),
                se17=float(m.se[1]), brk=brk, brk_se=se,
                brk_p=float(2 * stats.t.sf(abs(brk / se), m.G - 1)))


mech["turnover_did"] = turnover_did()

# (b) SBA-level: newly available stabilized units per 100 renter households
#     (stabilized recent movers / renters), change 2014->17 vs S14
for y in (2011, 2014, 2017):
    g = ren[ren.year == y]
    sba[f"stabrecent{str(y)[2:]}"] = g.groupby("sba_id").apply(
        lambda h: 100 * h.fw[(h.status == "stabilized") & h.recent].sum() / h.fw.sum())
    sba[f"unregrecent{str(y)[2:]}"] = g.groupby("sba_id").apply(
        lambda h: 100 * h.fw[(h.status == "unregulated") & h.recent].sum() / h.fw.sum())
    sba[f"unregshare{str(y)[2:]}"] = g.groupby("sba_id").apply(
        lambda h: wmean(h.status.eq("unregulated"), h.fw))
    sba[f"unreg_hh{str(y)[2:]}"] = g.groupby("sba_id").apply(
        lambda h: h.fw[h.status == "unregulated"].sum())
    sba[f"stabrecent2k{str(y)[2:]}"] = g.groupby("sba_id").apply(
        lambda h: 100 * h.fw[(h.status == "stabilized") & h.recent & (h.rent < 2000)].sum() / h.fw.sum())
    uu = d[(d.year == y) & d.status.eq("unregulated")]
    sba[f"dereg_type{str(y)[2:]}"] = uu.groupby("sba_id").apply(
        lambda h: wmean((h.units >= 8) & (h.built >= 5), h.fw))
one = pd.Series(1.0, index=sba.index)
mech["stab_recent_per100"] = sba_level(sba.stabrecent17 - sba.stabrecent14, one)
mech["stab_recent_per100_pre"] = sba_level(sba.stabrecent14 - sba.stabrecent11, one)
mech["unreg_recent_per100"] = sba_level(sba.unregrecent17 - sba.unregrecent14, one)
mech["unreg_share"] = sba_level(sba.unregshare17 - sba.unregshare14, one)
mech["unreg_stock_growth"] = sba_level(np.log(sba.unreg_hh17) - np.log(sba.unreg_hh14), one)
mech["dereg_type_share"] = sba_level(sba.dereg_type17 - sba.dereg_type14, one)
mech["income_growth"] = sba_level(sba.dlninc, one)
mech["unreg_recent_per100_pre"] = sba_level(sba.unregrecent14 - sba.unregrecent11, one)
mech["unreg_share_pre"] = sba_level(sba.unregshare14 - sba.unregshare11, one)
mech["unreg_stock_growth_pre"] = sba_level(np.log(sba.unreg_hh14) - np.log(sba.unreg_hh11), one)
mech["dereg_type_share_pre"] = sba_level(sba.dereg_type14 - sba.dereg_type11, one)
mech["income_growth_pre"] = sba_level(np.log(sba.inc14) - np.log(sba.inc11), one)
mech["stab_recent2k_per100"] = sba_level(sba.stabrecent2k17 - sba.stabrecent2k14, one)
mech["stab_recent2k_per100_pre"] = sba_level(sba.stabrecent2k14 - sba.stabrecent2k11, one)
for y in (2011, 2014, 2017):
    z = d[(d.year == y) & d.status.eq("stabilized") & d.cash_rent & (d.rent < 2000)]
    mech.setdefault("recent_stab_under2k", {})[str(y)] = wmean(z.recent, z.fw)
RES["mech"] = mech

# ---------------------------------------------------------------------------
# 7. Magnitudes
# ---------------------------------------------------------------------------
b = RES["main"]["c3_baseline"]["beta"]
med17 = desc[2017]["med_unregulated"]
RES["magnitudes"] = dict(
    per10pp=b * 0.10, iqr=RES["S14_iqr"], per_iqr=b * RES["S14_iqr"],
    dollars_iqr_2017=b * RES["S14_iqr"] * med17, med17=med17,
    high_low_gap=float(sba[sba.tercile == "High"].S14.mean() - sba[sba.tercile == "Low"].S14.mean()),
)
RES["magnitudes"]["per_tercile_gap"] = b * RES["magnitudes"]["high_low_gap"]

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
sba = sba.join(panel.add_prefix("adj")).join(small_panel.add_prefix("adjsmall"))
sba["n_unreg14"] = u[u.year == 2014].groupby("sba_id").size()
sba["n_unreg17"] = u[u.year == 2017].groupby("sba_id").size()
sba.to_csv(f"{OUT}/sba_panel.csv")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(clean(RES), open(f"{OUT}/results.json", "w"), indent=1)
print(json.dumps(clean({k: RES[k] for k in ["main", "event", "placebo", "first_stage", "tercile_did",
                                             "magnitudes"]}), indent=1))

# ---------------------------------------------------------------------------
# 8. Extra checks: jackknife by SBA, placebo exposure, median regression
# ---------------------------------------------------------------------------
extra = {}
jk = {}
for j in sba.index:
    jk[int(j)] = did(u[u.sba_id != j])["beta"]
extra["jackknife"] = jk
extra["no_staten_island"] = did(u[u.boro != 5])

# placebo exposure: public-housing share of renters (2014) x Post, alone and
# in a horse race with the stabilized share
pub = ren[ren.year == 2014].groupby("sba_id").apply(lambda h: wmean(h.status.eq("public"), h.fw))
sba["P14"] = pub
u["P14"] = u.sba_id.map(pub)
extra["public_placebo"] = did(u, expo="P14")


def horse(df):
    x = pd.DataFrame(index=df.index)
    x["pub_post"] = df.P14 * df.post
    return x


extra["horse_race"] = did(u, extra_fn=horse)

# median regression with the baseline fixed effects and controls, SBA block bootstrap
if PREV_MEDIAN:
    extra["median_reg"] = PREV_MEDIAN
else:
  try:
    import statsmodels.api as sm
    from statsmodels.regression.quantile_regression import QuantReg

    def qreg_beta(df, q=0.5):
        df = df[df.year.isin([2014, 2017])]
        Z = build_Z(df)
        X = np.column_stack([(df.S14 * df.post).values, Z.values])
        keep = WLSFE._independent_columns(X, 1)
        res = QuantReg(df.y.values, X[:, keep]).fit(q=q, max_iter=5000)
        return float(res.params[0])

    qb = qreg_beta(u)
    rng = np.random.default_rng(11)
    ids = sba.index.values
    bs = []
    for r in range(199):
        draw = rng.choice(ids, size=len(ids), replace=True)
        parts = []
        for k, j in enumerate(draw):
            g = u[u.sba_id == j].copy()
            g["sba_id"] = 10000 + k          # treat each draw as a distinct SBA
            parts.append(g)
        bsamp = pd.concat(parts)
        try:
            bs.append(qreg_beta(bsamp))
        except Exception:
            pass
    extra["median_reg"] = dict(beta=qb, se=float(np.std(bs, ddof=1)), reps=len(bs))
  except Exception as e:  # pragma: no cover
    extra["median_reg"] = dict(error=str(e))

RES["extra"] = extra
sba.to_csv(f"{OUT}/sba_panel.csv")
json.dump(clean(RES), open(f"{OUT}/results.json", "w"), indent=1)
print(json.dumps(clean({k: v for k, v in extra.items() if k != "jackknife"}), indent=1))
jv = np.array(list(jk.values()))
print("jackknife range", jv.min(), jv.max(), "most influential:",
      sorted(jk.items(), key=lambda kv: kv[1])[:4], sorted(jk.items(), key=lambda kv: -kv[1])[:4])
