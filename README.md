# Who Pays for a Rent Freeze?

[Read the final paper](Morgan_ECON4460_Rent_Freezes.pdf) · [Download the complete replication package](MORGAN_Code.zip)

Extract `MORGAN_Code.zip` and open the folder containing `code/` and `data/` before running the commands below. The archive includes all seven Python scripts, raw and processed data, figures, tables, and supporting files. The Python files in this repository are also available individually for browsing.

Ayden Morgan, Applied Senior Project (ECON 4460).
Paper: *Who Pays for a Rent Freeze? Unregulated Rents in New York City Neighborhoods after the 2015 and 2016 Rent Freezes.*

Question: between 2014 and 2017, were New York City's 2015 and 2016 rent freezes associated with different
changes in unregulated apartment rents in neighborhoods with higher versus lower shares of rent-stabilized apartments?

Requires Python 3.10+ and
`pip install numpy pandas scipy pyreadstat openpyxl matplotlib shapely statsmodels`.
Run every command from this folder.

## Reproduce the paper's tables and figures (about 10 seconds)

```
python code/paper_exhibits.py
```

This writes `paper_exhibits/`, which holds every table and figure in the paper under the paper's numbering:

| In the paper | File in `paper_exhibits/` | Made by |
|---|---|---|
| Figure 1. Rent Guidelines Board renewal increases | `figure1_rent_guidelines.pdf` | `figures.py` |
| Table 1. Summary statistics | `table1_summary.tex` / `.csv` | `week10_exhibits.py` |
| Figure 2. Map of stabilized share | `figure2_stabilized_share_map.pdf` | `figures.py` |
| Figure 3. Unregulated rents by third of stabilized share | `figure3_rents_by_third.pdf` | `figures.py` |
| Table 2. Main regressions (5 columns) | `table2_main_regressions.tex` / `.csv` | `week10_exhibits.py` |
| Figure 4. Neighborhood scatter | `figure4_neighborhood_scatter.pdf` | `figures.py` |
| Figure 5. Pre-trend check (event study) | `figure5_event_study.pdf` | `week10_exhibits.py` |
| Numbers quoted in the text | `paper_numbers.csv` | all of the above |

`paper_numbers.csv` lists each number quoted in the paper's text, by section, with the file and key it
comes from. Coefficients in `tables/numbers.tex` are per unit of stabilized share (0 to 1); the paper reports
them per 10 percentage points, so they are multiplied by 10 there (marked "x10").

The script runs three steps and then collects their output:

1. `code/week10_exhibits.py` writes `exhibits/` (summary statistics, main regressions, event study).
   Its regression table has six columns; the paper reports five of them (it leaves out the
   neighborhood-controls specification, `c4`), and `paper_exhibits.py` writes that five-column version.
2. `code/figures.py` writes `figures/`.
3. `code/tables.py` writes `tables/`, including `numbers.tex` with every statistic from `results.json`.

`exhibits/`, `figures/`, and `tables/` also contain a few outputs from earlier drafts that the final paper
does not use (for example a rent histogram, a first-stage figure, and extra robustness tables).

## Rebuild everything from the raw survey files (optional)

```
python code/clean.py data/raw data/processed/hvs_households.csv                                  # about 1 minute
python code/analysis.py data/processed/hvs_households.csv ext/sb_to_puma.xlsx data/processed   # about 8 minutes
python code/paper_exhibits.py
```

`clean.py` reads the four HVS occupied-unit files using the character positions in each year's official
record layout (`data/raw/layouts/`) and writes one harmonized household file. `analysis.py` runs the full set
of models (main estimates, event study, placebo tests, robustness checks, mechanisms) and writes
`data/processed/results.json`, `sba_panel.csv`, and `ri_draws.npy`. Its slowest step is a block-bootstrap
median regression; setting `SKIP_SLOW=1` reuses that result from an existing `results.json`. The outputs of
both steps are already included, so `paper_exhibits.py` runs on its own.

## Data

| File | What it is |
|---|---|
| `data/raw/nychvs/raw/dat/lng08_occ08_web.dat` | 2008 HVS occupied-unit public use file (fixed width) |
| `data/raw/nychvs/raw/dat/lng11_occ11_web.dat` | 2011 HVS occupied-unit public use file |
| `data/raw/nychvs/raw/dat/uf_14_occ_web_b.txt` | 2014 HVS occupied-unit public use file |
| `data/raw/mobility-nychvs-17/data_raw/hvs_17_occ.dta` | 2017 HVS occupied-unit file (Stata; same records as `uf_17_occ_web_b.txt`) |
| `data/raw/layouts/occ_{08,11,14}_long.pdf` | Census Bureau record layouts |
| `data/processed/hvs_households.csv` | Cleaned household file (output of `clean.py`) |
| `data/processed/results.json`, `sba_panel.csv`, `ri_draws.npy`, `guideline_cumulative.json` | Analysis results (output of `analysis.py` and `tables.py`) |
| `ext/PUMA_or_Subborough.geo.json`, `ext/borough.geo.json` | Sub-borough and borough boundaries (NYC Dept. of City Planning, via github.com/nycehs/NYC_geography) |
| `ext/sb_to_puma.xlsx` | Sub-borough names and PUMA crosswalk |
| `ext/fonts/` | Inter font (SIL Open Font License) used in the figures; without it the default font is used |

The HVS is public data from the U.S. Census Bureau for NYC HPD. The 2008 to 2014 files come from a
public mirror (github.com/talos/nychvs) and the 2017 file from github.com/ligonish/mobility-nychvs-17.
The CPI-U values (BLS series CUURA101SA0, annual averages: 2008 235.782, 2011 247.718, 2014 260.230,
2017 268.520) are typed into the scripts.

## Code

- `code/clean.py`: reads and harmonizes the four waves (regulation status, rent, top-codes, weights, units).
- `code/estimators.py`: weighted least squares with fixed effects and cluster-robust standard errors
  (p-values from a t distribution with G - 1 degrees of freedom), written out by hand.
- `code/analysis.py`: the full set of models; writes `results.json`.
- `code/week10_exhibits.py`: the paper's estimation sample, main regressions (stabilized share in units of
  10 percentage points), summary statistics, and event study.
- `code/figures.py`, `code/tables.py`: figures and LaTeX tables from `results.json`.
- `code/paper_exhibits.py`: runs the above and collects the paper's exhibits into `paper_exhibits/`.
