"""Build every table and figure in the final paper, plus a list of the numbers quoted in its text.

Usage (run from the package folder):
    python code/paper_exhibits.py

Steps:
  1. week10_exhibits.py  -> exhibits/   (summary table, main regressions, event study)
  2. figures.py          -> figures/    (freeze timeline, map, trends by third, neighborhood scatter)
  3. tables.py           -> tables/     (numbers.tex: every statistic from results.json)
  4. Copies the exhibits used in the paper into paper_exhibits/ under the paper's numbering,
     writes Table 2 with the five columns reported in the paper, and writes
     paper_exhibits/paper_numbers.csv, which lists each number quoted in the text with its source.

Steps 1 to 3 read data/processed/, which clean.py and analysis.py produce (see README).
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper_exhibits")


def run(*args):
    print("running:", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


for d in ("exhibits", "figures", "tables"):
    os.makedirs(os.path.join(ROOT, d), exist_ok=True)

run("code/week10_exhibits.py","data/processed/hvs_households.csv", "exhibits", "ext/fonts")
run("code/figures.py", "data/processed", "ext", "figures")
run("code/tables.py", "data/processed", "tables")

os.makedirs(OUT, exist_ok=True)
p = lambda *a: os.path.join(ROOT, *a)

# ---------------------------------------------------------------- figures and Table 1
copies = [
    ("figures/fig1_rgb", "figure1_rent_guidelines"),
    ("figures/fig2_map", "figure2_stabilized_share_map"),
    ("figures/fig3_trends", "figure3_rents_by_third"),
    ("figures/fig6_scatter", "figure4_neighborhood_scatter"),
    ("exhibits/fig2_event_study", "figure5_event_study"),
]
for src, dst in copies:
    for ext in (".pdf", ".png"):
        if os.path.exists(p(src + ext)):
            shutil.copy(p(src + ext), os.path.join(OUT, dst + ext))
for ext in (".tex", ".csv"):
    shutil.copy(p("exhibits/table1_summary" + ext), os.path.join(OUT, "table1_summary" + ext))

# ---------------------------------------------------------------- Table 2 (five columns)
# The paper reports columns c1, c2, c3, c5 and c6 of week10_exhibits.py's regression table
# (the neighborhood-controls specification, c4, is not reported).
DROP = 4  # position of c4 among the cells of each row (label cell is position 0)
rows = []
for line in open(p("exhibits/table2_regressions.tex")).read().splitlines():
    if line.startswith("Neighborhood controls"):
        continue
    if "&" in line:
        body, end = line.rsplit("\\\\", 1)
        cells = body.split("&")
        del cells[DROP]
        line = "&".join(cells) + "\\\\" + end
    rows.append(line)
open(os.path.join(OUT, "table2_main_regressions.tex"), "w").write(
    "% Table 2 of the paper: columns (1)-(5) = specifications c1, c2, c3, c5, c6\n" + "\n".join(rows) + "\n")
with open(p("exhibits/table2_regressions.csv")) as f:
    reg = [r for r in csv.DictReader(f) if r["spec"] != "c4"]
with open(os.path.join(OUT, "table2_main_regressions.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["paper_column"] + list(reg[0].keys()))
    w.writeheader()
    for i, r in enumerate(reg, 1):
        w.writerow({"paper_column": i, **r})

# ---------------------------------------------------------------- numbers quoted in the text
W = json.load(open(p("exhibits/results_week10.json")))["numbers"]
M = {}
for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(p("tables/numbers.tex")).read()):
    M[m.group(1)] = m.group(2).replace("$-$", "-")


def num(key):
    return float(M[key].replace(",", ""))


def ten(key, d=2):
    """Coefficients in tables/numbers.tex are per unit of share (0 to 1); the paper reports per 10 points."""
    return f"{num(key) * 10:.{d}f}"


rob = ["rNoAlloc", "rNoTop", "rUnw", "rSEleven", "rNoBk", "rNoBx", "rNoQn", "rNoMan", "jkMin", "jkMax"]
rob_vals = [num(k) * 10 for k in rob]
items = [
    ("1 Introduction", "Renter households, 2014", M["nRentersFourteen"], "tables/numbers.tex", "nRentersFourteen"),
    ("1 Introduction", "Stabilized households, 2014", M["nStabFourteen"], "tables/numbers.tex", "nStabFourteen"),
    ("1 Introduction", "Stabilized share of renter households, 2014 (%)", M["shStabFourteen"], "tables/numbers.tex", "shStabFourteen"),
    ("1 Introduction", "Unregulated households, 2014", M["nUnregFourteen"], "tables/numbers.tex", "nUnregFourteen"),
    ("1 Introduction", "Moved in within 3 years, unregulated / stabilized (%)", f'{M["recUnregFourteen"]} / {M["recStabFourteen"]}', "tables/numbers.tex", "recUnregFourteen, recStabFourteen"),
    ("1 Introduction", "Stabilized share, min / max (%)", f'{W["wSMin"]} / {W["wSMax"]}', "exhibits/results_week10.json", "wSMin, wSMax"),
    ("5 Data", "Rent cap, 2017 dollars", W["wCap"], "exhibits/results_week10.json", "wCap"),
    ("5 Data", "Unregulated households, 2014 / 2017", f'{W["wNFourteen"]} / {W["wNSeventeen"]}', "exhibits/results_week10.json", "wNFourteen, wNSeventeen"),
    ("5 Data", "Mean unregulated rent", W["wRentMean"], "exhibits/results_week10.json", "wRentMean"),
    ("5 Data", "Mean stabilized share across sub-boroughs (%)", W["wSMean"], "exhibits/results_week10.json", "wSMean"),
    ("5 Data", "Borough mean share, Staten Island / Bronx (%)", f'{M["SStatenIsland"]} / {M["SBronx"]}', "tables/numbers.tex", "SStatenIsland, SBronx"),
    ("5 Data", "Mean share in least / most stabilized third (%)", f'{M["tSLow"]} / {M["tSHigh"]}', "tables/numbers.tex", "tSLow, tSHigh"),
    ("5 Data", "2014 median unregulated rent, most and least stabilized thirds", M["medHighA"], "tables/numbers.tex", "medHighA, medLowA"),
    ("5 Data", "Change in median unregulated rent 2014-17, most / middle / least third (%)", f'{M["chgHigh"]} / {M["chgMid"]} / {M["chgLow"]}', "tables/numbers.tex", "chgHigh, chgMid, chgLow"),
    ("5 Data", "Adjusted rent growth 2014-17 by third, most / middle / least (%, Figure 3)", f'{M["tpHigh"]} / {M["tpMid"]} / {M["tpLow"]}', "tables/numbers.tex", "tpHigh, tpMid, tpLow"),
    ("7.1 Main results", "Columns 1 / 2", f'{W["wOne"]} / {W["wTwo"]}', "exhibits/results_week10.json", "wOne, wTwo"),
    ("7.1 Main results", "Column 3: beta / SE / p", f'{W["wBase"]} / {W["wBaseSe"]} / {W["wBaseP"]}', "exhibits/results_week10.json", "wBase, wBaseSe, wBaseP"),
    ("7.1 Main results", "25th / 75th percentile of stabilized share (%)", f'{W["wPtf"]} / {W["wPsf"]}', "exhibits/results_week10.json", "wPtf, wPsf"),
    ("7.1 Main results", "Effect across the interquartile range (%) / dollars a month", f'{W["wIqrEff"]} / {W["wDollars"]}', "exhibits/results_week10.json", "wIqrEff, wDollars"),
    ("7.1 Main results", "2017 median unregulated rent", W["wMedSeventeen"], "exhibits/results_week10.json", "wMedSeventeen"),
    ("7.1 Main results", "Column 4 (1-5 unit buildings): beta / p", f'{W["wSmall"]} / {W["wSmallP"]}', "exhibits/results_week10.json", "wSmall, wSmallP"),
    ("7.1 Main results", "Column 5 (recent movers): beta / p", f'{W["wRecent"]} / {W["wRecentP"]}', "exhibits/results_week10.json", "wRecent, wRecentP"),
    ("7.1 Main results", "Figure 4 slope, freeze / pre-freeze period (per 10 points)", f'{ten("figSlopeA")} / {ten("figSlopeB")}', "tables/numbers.tex", "figSlopeA, figSlopeB (x10)"),
    ("7.2 Pre-trends", "Event study, 2008 / 2011", f'{W["wEvEight"].replace("$-$", "-")} / {W["wEvEleven"].replace("$-$", "-")}', "exhibits/results_week10.json", "wEvEight, wEvEleven"),
    ("7.2 Pre-trends", "Joint test p-value, all / small buildings", f'{W["wEvPre"]} / {W["wEvPreSmall"]}', "exhibits/results_week10.json", "wEvPre, wEvPreSmall"),
    ("7.2 Pre-trends", "Event study, 2017", W["wEvSeventeen"], "exhibits/results_week10.json", "wEvSeventeen"),
    ("8 How solid", "Range of robustness estimates (imputed, top-coded, unweighted, 2011 share, drop one borough, drop one sub-borough)", f"{min(rob_vals):.2f} to {max(rob_vals):.2f}", "tables/numbers.tex", ", ".join(rob) + " (x10)"),
    ("8 How solid", "Drop 8 thinly sampled sub-boroughs: beta / SE", f'{W["wThin"]} / {W["wThinSe"]}', "exhibits/results_week10.json", "wThin, wThinSe"),
    ("8 How solid", "Sub-borough level, equal weights", ten("rSbaUnw"), "tables/numbers.tex", "rSbaUnw (x10)"),
    ("8 How solid", "Recent stabilized movers per 100 renters, per 10 points", f'{num("mStabRecent") / 10:.2f}', "tables/numbers.tex", "mStabRecent (/10)"),
    ("9 Limitations", "Unregulated households sampled per sub-borough, 2017 / 2014", f'{M["perSbaSeventeen"]} / {M["perSbaFourteen"]}', "tables/numbers.tex", "perSbaSeventeen, perSbaFourteen"),
]
with open(os.path.join(OUT, "paper_numbers.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["paper_section", "quantity", "value", "source_file", "source_key"])
    w.writerows(items)

print(f"done: {len(os.listdir(OUT))} files in paper_exhibits/")
