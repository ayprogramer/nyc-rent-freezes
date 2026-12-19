"""Build a harmonized household file from four waves of the New York City
Housing and Vacancy Survey (HVS) occupied-unit public-use files.

Usage: python clean.py <data_dir> <out_csv>

<data_dir> holds public mirrors of the Census Bureau files:
  nychvs/raw/dat/lng08_occ08_web.dat     2008 occupied units (github.com/talos/nychvs)
  nychvs/raw/dat/lng11_occ11_web.dat     2011 occupied units (same repo)
  nychvs/raw/dat/uf_14_occ_web_b.txt     2014 occupied units (same repo)
  mobility-nychvs-17/data_raw/hvs_17_occ.dta  2017 occupied units
      (github.com/ligonish/mobility-nychvs-17; identical to uf_17_occ_web_b.txt)

Character positions are 1-indexed and inclusive, taken from each year's
official record layout (occ_08_long.pdf, occ_11_long.pdf, occ_14_long.pdf).
"""
import sys

import numpy as np
import pandas as pd
import pyreadstat

DATA, OUT = sys.argv[1], sys.argv[2]

LAYOUT = {
    2008: dict(file="nychvs/raw/dat/lng08_occ08_web.dat",
               boro=(2, 2), moved=(65, 68), units=(140, 141), beds=(151, 152),
               lease=(185, 185), rent=(186, 190), csr=(412, 413), built=(419, 420),
               income=(458, 464), sba=(525, 526), fw=(538, 546), rflag=(588, 588)),
    2011: dict(file="nychvs/raw/dat/lng11_occ11_web.dat",
               boro=(2, 2), moved=(65, 68), units=(140, 141), beds=(151, 152),
               rent=(191, 195), lease=(196, 196), csr=(412, 413), built=(419, 420),
               income=(459, 465), sba=(526, 527), fw=(538, 546), rflag=(588, 588)),
    2014: dict(file="nychvs/raw/dat/uf_14_occ_web_b.txt",
               boro=(2, 2), moved=(65, 66), units=(140, 141), beds=(151, 152),
               rent=(191, 195), lease=(196, 196), csr=(412, 413), built=(419, 420),
               income=(459, 465), sba=(526, 527), fw=(538, 546), rflag=(588, 588)),
}
# Published top-code for monthly contract rent (values above it are replaced
# by the mean above the top-code): 2008 $5,700; 2011 $4,800; 2014 $5,500;
# 2017 $5,995 (mean-above values 7640, 6866, 7999, 7688).
TOPCODE = {2008: 5700, 2011: 4800, 2014: 5500, 2017: 5995}
# Annual-average CPI-U, New York-Newark-Jersey City (BLS series CUURA101SA0)
CPI = {2008: 235.782, 2011: 247.718, 2014: 260.230, 2017: 268.520}


def read_fixed(year):
    lay = LAYOUT[year]
    lines = open(f"{DATA}/{lay['file']}", encoding="latin-1").read().splitlines()
    cols = {}
    for k, v in lay.items():
        if k == "file":
            continue
        a, b = v
        cols[k] = [ln[a - 1:b].strip() for ln in lines]
    df = pd.DataFrame(cols).replace("", np.nan).apply(pd.to_numeric, errors="coerce")
    df["year"] = year
    return df


def read_2017():
    use = ["boro", "uf66", "uf47", "uf78", "sc181", "uf17", "uf_csr", "uf23",
           "uf42", "cd", "fw", "hflag4"]
    df, _ = pyreadstat.read_dta(f"{DATA}/mobility-nychvs-17/data_raw/hvs_17_occ.dta", usecols=use)
    df = df.rename(columns={"uf66": "moved", "uf47": "units", "uf78": "beds", "sc181": "lease",
                            "uf17": "rent", "uf_csr": "csr", "uf23": "built", "uf42": "income",
                            "cd": "sba", "hflag4": "rflag"})
    df["year"] = 2017
    return df


df = pd.concat([read_fixed(y) for y in (2008, 2011, 2014)] + [read_2017()], ignore_index=True)
df["fw"] = df["fw"] / 1e5                      # 5 implied decimals in every wave

# Geography: 55 sub-borough areas (SBAs) = borough x CD code -------------------
df["sba_id"] = (df["boro"] * 100 + df["sba"]).astype(int)

# Regulatory status from the "new control status recode" (identical codes
# 2008-2017). Owner codes: 1, 2, 12 (conventional, co-op, condo), 86, 87
# (Mitchell-Lama co-ops). Everything else is renter occupied.
OWNER = [1, 2, 12, 86, 87]
df["owner"] = df["csr"].isin(OWNER)
df["status"] = np.select(
    [df.csr.isin(OWNER), df.csr.isin([30, 31]), df.csr.eq(80), df.csr.eq(90), df.csr.eq(5),
     df.csr.eq(85), df.csr.isin([20, 21, 22, 23, 95])],
    ["owner", "stabilized", "unregulated", "controlled", "public", "mitchell_lama", "other_reg"],
    default="unknown")

# Rent ---------------------------------------------------------------------
df["rent"] = df["rent"].where(df["rent"] < 99999)          # 99999 = no cash rent / owner
df["cash_rent"] = df["rent"].notna() & df["rent"].gt(0)
df["topcoded"] = df["rent"].gt(df["year"].map(TOPCODE))
df["rent_alloc"] = df["rflag"].fillna(0).gt(0)               # rent imputed by the Census Bureau
df["cpi"] = df["year"].map(CPI)
df["rent_real"] = df["rent"] * CPI[2017] / df["cpi"]         # 2017 dollars

# Household income (negative = loss; 9999999 = no income) ---------------------
inc = df["income"].where(df["income"] != 9999999, 0)
df["income"] = inc.where(inc < 9999990)
df["income_real"] = df["income"] * CPI[2017] / df["cpi"]

# Tenure: year householder moved in. 2014 public file has only a recode
# (01 = 2012 or later, 02 = 2009-11, 03 = 2006-08, 04 = 2003-05, ...).
# recent = moved in during the survey year or the two prior years.
moved = df["moved"]
df["recent"] = np.where(df.year.eq(2014), moved.eq(1), moved >= df.year - 2)
# long-term = moved in at least 9 years before the survey year
df["longterm"] = np.where(df.year.eq(2014), moved >= 4, moved <= df.year - 9)

# Unit and building characteristics ------------------------------------------
# Bedrooms: 2008-2014 code 01 = no bedroom ... 09 = 8+; 2017 code 1 = no
# bedroom ... 7 = 6+ (see validation in output/clean_log.txt).
df["bedrooms"] = (df["beds"] - 1).clip(lower=0, upper=4)        # 0,1,2,3,4+
# Units in building (codes 01-13 identical in all waves):
# 1-4 = 1-2 units, 5-7 = 3-5 units, 8-10 = 6-19, 11 = 20-49, 12 = 50-99, 13 = 100+
df["bldg_size"] = pd.cut(df["units"], [0, 4, 7, 10, 11, 12, 13],
                         labels=["1-2", "3-5", "6-19", "20-49", "50-99", "100+"]).astype(str)
df["small_bldg"] = df["units"].between(1, 7)                    # 1-5 units: never stabilized
# Year built recode. 2008 splits 1960-69/1970-79; later waves 1960-73/1974-79,
# so codes 04-05 are merged into one 1960-79 group.
df["built_cat"] = df["built"].replace({5: 4}).astype("Int64").astype(str)
# Built before 1974 (the rent-stabilization cutoff). Exact from 2011 on (code
# 05 = 1960-73); 2008 cannot separate 1970-73, so it is left missing there.
df["pre1974"] = (df["built"] >= 5).where(df.year.ge(2011))
df["lease_type"] = df["lease"].map({2: "1yr", 4: "2yr"}).fillna("other")

keep = ["year", "boro", "sba", "sba_id", "csr", "status", "owner", "rent", "rent_real",
        "cash_rent", "topcoded", "rent_alloc", "income", "income_real", "moved", "recent",
        "longterm", "beds", "bedrooms", "units", "bldg_size", "small_bldg", "built",
        "built_cat", "pre1974", "lease", "lease_type", "fw"]
df[keep].to_csv(OUT, index=False)

# ---- log ----
pd.set_option("display.width", 200)
print("records by year\n", df.groupby("year").size())
print("SBAs by year\n", df.groupby("year").sba_id.nunique())
print("weighted households (millions)\n", (df.groupby("year").fw.sum() / 1e6).round(3))
tab = df[~df.owner].pivot_table(index="status", columns="year", values="fw", aggfunc="sum").round(0)
print("weighted renter households by status\n", tab)
print("top-coded share of unregulated cash renters\n",
      df[df.status.eq("unregulated") & df.cash_rent].groupby("year").topcoded.mean().round(4))
print("bedroom code shares\n", pd.crosstab(df.year, df.beds, normalize="index").round(3))
print("year-built code shares\n", pd.crosstab(df.year, df.built, normalize="index").round(3))
print("units code shares\n", pd.crosstab(df.year, df.units, normalize="index").round(3))
print("recent mover share (renters)\n", df[~df.owner].groupby("year").recent.mean().round(3))
