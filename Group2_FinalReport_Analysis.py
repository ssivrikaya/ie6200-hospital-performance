# IE6200 Fall 2026 - Group 2 - Final Report
# Evaluating U.S. Hospital Performance: Readmissions, Medicare Spending,
# and Operational Characteristics
#
# This single script rebuilds the target-population frame, the three
# research-question samples, every table, every figure, every number quoted in
# the Final Report, and the Excel cross-check workbook, from the three raw CMS files.
#
# Files submitted on Canvas (all in one folder)
#   Group2_Final_Report.pdf                     the report (results shown in its tables and figures)
#   Group2_FinalReport_Analysis.py              this script
#   Group2_FinalReport_Workbook.xlsx            data, exclusion log, selection checks and the
#                                               descriptive and inferential results redone with
#                                               Excel formulas (cross-check of this script)
#   Hospital_General_Information.csv            raw CMS files, unchanged (CMS Provider Data
#   FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv    Catalog, downloaded
#   Medicare_Hospital_Spending_Per_Patient-Hospital.csv             1 Oct 2026; refs [10]-[12])
#
# How to run (Python 3.9+, pandas, numpy, scipy >= 1.11, matplotlib >= 3.5, openpyxl)
#   Put the three CSV files next to this script (or in a data/ subfolder), then run
#   python Group2_FinalReport_Analysis.py
# Outputs are written to output/ (recreated on every run; not submitted, because the
# report presents every result):
#   population_frame.csv     target-population frame (n = 2,967) with RQ1/RQ2/RQ3 flags
#   exclusion_log.csv        every Hospital General Information row outside the frame,
#                            every frame hospital outside an RQ sample, with the rule
#   tables/*.csv             one CSV per report table (file name starts with the report table number)
#   figures/*.png            one PNG per report figure (file name = figure number)
#   results.json             every number quoted in the report text
#   strat.json               MSPB by ED status within ownership (Table D2 values)
#   Group2_FinalReport_Workbook.xlsx   the workbook (section 14). openpyxl stores formulas
#                            without values; open it in Excel or LibreOffice to recalculate.
#
# Changes from the Progress Report version (see report Appendix A):
#   * The target population is defined by the research questions (all U.S.
#     short-term acute care hospitals under government, non-profit or proprietary
#     ownership, 50 states + DC), and each RQ uses every population hospital that
#     has the variables that RQ needs (RQ1 n = 2,286; RQ2 n = 2,804; RQ3 n = 2,234).
#     The data are therefore treated as a non-random sample, not a census.
#   * Coefficient of variation added to the descriptive tables.
#   * Inferential analyses: one-way ANOVA + Tukey-Kramer (RQ1), F test + Welch
#     two-sample t (RQ2), Pearson correlation t test + Fisher-z CI (RQ3), each with
#     assumption checks run BEFORE the test and with sensitivity analyses.

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ----------------------------------------------------------------------
# 0. Paths and constants
# ----------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
DATA = BASE / "data" if (BASE / "data").is_dir() else BASE
OUT = BASE / "output"
if OUT.exists():
    shutil.rmtree(OUT)
TAB = OUT / "tables"
FIG = OUT / "figures"
for p in (OUT, TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)

HGI_FILE = DATA / "Hospital_General_Information.csv"
HRRP_FILE = DATA / "FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv"
MSPB_FILE = DATA / "Medicare_Hospital_Spending_Per_Patient-Hospital.csv"

ALPHA = 0.05
MEASURE_CODES = {
    "READM-30-AMI-HRRP": "AMI", "READM-30-HF-HRRP": "HF",
    "READM-30-PN-HRRP": "PN", "READM-30-COPD-HRRP": "COPD",
    "READM-30-CABG-HRRP": "CABG", "READM-30-HIP-KNEE-HRRP": "HIP_KNEE",
}
CONDITIONS = ["AMI", "HF", "PN", "COPD", "CABG", "HIP_KNEE"]
CORE = ["HF", "PN", "COPD"]
OWNERSHIP_MAP = {
    "Government - Hospital District or Authority": "Government",
    "Government - Local": "Government",
    "Government - State": "Government",
    "Government - Federal": "Government",
    "Voluntary non-profit - Private": "Non-Profit",
    "Voluntary non-profit - Other": "Non-Profit",
    "Voluntary non-profit - Church": "Non-Profit",
    "Proprietary": "Proprietary",
}
OWN_ORDER = ["Government", "Non-Profit", "Proprietary"]
ED_ORDER = ["Yes", "No"]
TERRITORIES = ["PR", "VI", "GU", "MP", "AS"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"Government": "#4C72B0", "Non-Profit": "#55A868",
          "Proprietary": "#C44E52", "Yes": "#4C72B0", "No": "#DD8452"}

R = {}  # every number quoted in the report


def put(key, value):
    """Store a result for results.json (numpy types converted)."""
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    R[key] = value
    return value


def save_table(df, name, decimals=4):
    df.round(decimals).to_csv(TAB / f"{name}.csv", index=False)
    print(f"\n=== {name} ===")
    print(df.round(decimals).to_string(index=False))


# ----------------------------------------------------------------------
# 1. Descriptive helpers (Class 3 definitions)
# ----------------------------------------------------------------------
def fourths(x):
    """Lower fourth, median, upper fourth (Class 3): the lower (upper) fourth
    is the median of the smallest (largest) half; the median is included in
    both halves when n is odd."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    half = (n + 1) // 2
    return np.median(x[:half]), np.median(x), np.median(x[n - half:])


def fences(x):
    lf, _, uf = fourths(x)
    fs = uf - lf
    # rounded so that a value exactly on a fence (MSPB is on a 0.01 grid)
    # is not moved by floating-point error
    return (round(lf - 1.5 * fs, 10), round(uf + 1.5 * fs, 10),
            round(lf - 3 * fs, 10), round(uf + 3 * fs, 10))


def describe(x):
    x = np.asarray(x, dtype=float)
    lf, med, uf = fourths(x)
    mlo, mhi, elo, ehi = fences(x)
    mean, sd = x.mean(), x.std(ddof=1)
    return {"n": len(x), "mean": mean, "sd": sd, "cv_pct": 100 * sd / mean,
            "min": x.min(), "lower_fourth": lf, "median": med,
            "upper_fourth": uf, "fourth_spread": uf - lf, "max": x.max(),
            "outliers_total": int(((x < mlo) | (x > mhi)).sum()),
            "outliers_extreme": int(((x < elo) | (x > ehi)).sum()),
            "skewness": stats.skew(x, bias=False),
            "excess_kurtosis": stats.kurtosis(x, bias=False),
            "pct_above_1": 100 * (x > 1.0).mean()}


def summary_table(df, value, group, order):
    rows = [{"group": g, **describe(df.loc[df[group] == g, value])} for g in order]
    rows.append({"group": "All", **describe(df[value])})
    return pd.DataFrame(rows)


def t_ci(x, conf=0.95):
    """One-sample t confidence interval for a mean (Class 21)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    tc = stats.t.ppf(1 - (1 - conf) / 2, n - 1)
    return x.mean() - tc * se, x.mean() + tc * se


# ----------------------------------------------------------------------
# 2. Load raw files as text and run integrity checks
# ----------------------------------------------------------------------
hgi = pd.read_csv(HGI_FILE, dtype=str)
hrrp = pd.read_csv(HRRP_FILE, dtype=str)
mspb = pd.read_csv(MSPB_FILE, dtype=str)
put("raw_rows", {"HGI": len(hgi), "HRRP": len(hrrp), "MSPB": len(mspb)})

assert hgi["Facility ID"].is_unique
assert mspb["Facility ID"].is_unique
assert (hrrp.groupby("Facility ID").size() == 6).all()
assert set(hrrp["Measure Name"]) == set(MEASURE_CODES)
assert (mspb["Measure ID"] == "MSPB-1").all()
for d in (hgi, hrrp, mspb):
    assert d["Facility ID"].str.len().eq(6).all()
put("n_hrrp_hospitals", hrrp["Facility ID"].nunique())

# ----------------------------------------------------------------------
# 3. Code missing values explicitly
# ----------------------------------------------------------------------
hrrp["ERR"] = pd.to_numeric(hrrp["Excess Readmission Ratio"], errors="coerce")
hrrp["Discharges"] = pd.to_numeric(hrrp["Number of Discharges"], errors="coerce")
hrrp["Condition"] = hrrp["Measure Name"].map(MEASURE_CODES)
hrrp["Pred_rate"] = pd.to_numeric(hrrp["Predicted Readmission Rate"], errors="coerce")
hrrp["Exp_rate"] = pd.to_numeric(hrrp["Expected Readmission Rate"], errors="coerce")
put("err_rows_missing", int(hrrp["ERR"].isna().sum()))
put("err_rows_valid", int(hrrp["ERR"].notna().sum()))
put("err_valid_discharges_suppressed",
    int((hrrp["ERR"].notna() & hrrp["Discharges"].isna()).sum()))

fn = (hrrp.assign(Footnote=hrrp["Footnote"].fillna("none"),
                  status=np.where(hrrp["ERR"].notna(), "valid", "missing"))
      .groupby(["Footnote", "status"]).size().unstack(fill_value=0).reset_index())
save_table(fn, "TableB1a_HRRP_footnotes")

mspb["MSPB"] = pd.to_numeric(mspb["Score"], errors="coerce")
assert mspb.loc[mspb["MSPB"].isna(), "Score"].unique().tolist() == ["Not Available"]
put("mspb_rows_missing", int(mspb["MSPB"].isna().sum()))
mfn = (mspb.assign(Footnote=mspb["Footnote"].fillna("none"),
                   status=np.where(mspb["MSPB"].notna(), "valid", "missing"))
       .groupby(["Footnote", "status"]).size().unstack(fill_value=0).reset_index())
save_table(mfn, "TableB1b_MSPB_footnotes")

# ----------------------------------------------------------------------
# 4. Reshape HRRP (long -> wide) and derive Core_ERR
# ----------------------------------------------------------------------
wide = hrrp.pivot(index="Facility ID", columns="Condition", values="ERR")
wide = wide[CONDITIONS].add_prefix("ERR_")
wide["N_ERR_reported"] = wide.notna().sum(axis=1)
core_cols = [f"ERR_{c}" for c in CORE]
wide["Core_ERR"] = np.where(wide[core_cols].notna().all(axis=1),
                            wide[core_cols].mean(axis=1), np.nan)
wide = wide.reset_index()

# Footnote-1 ("too few cases") flags on the three core conditions
core_fn = hrrp[hrrp["Condition"].isin(CORE)].copy()
core_fn["fn1"] = core_fn["ERR"].isna() & core_fn["Footnote"].fillna("").str.contains(r"\b1\b")
fn1_hosp = core_fn.groupby("Facility ID")["fn1"].any().rename("Core_too_few_cases")

# Readmission gap in percentage points (predicted - expected), mean over core conditions
core_pp = (core_fn.assign(excess_pp=core_fn["Pred_rate"] - core_fn["Exp_rate"])
           .groupby("Facility ID")
           .agg(Excess_pp=("excess_pp", "mean"), Expected_pct=("Exp_rate", "mean")))

# ----------------------------------------------------------------------
# 5. Target-population frame (defined by the research questions)
#    P1 CMS hospital type = Acute Care Hospitals
#    P2 ownership = government, non-profit or proprietary (scope of RQ1/RQ2)
#    P3 located in the 50 states or DC: HRRP applies only to "subsection (d)" hospitals,
#       which Social Security Act sec. 1886(d)(1)(B) defines as hospitals in the 50 states
#       and DC (report refs [2], [9]); no territory hospital has an ERR or MSPB value
# ----------------------------------------------------------------------
log = []
steps = [{"step": "P0", "rule": "All hospitals in Hospital General Information",
          "excluded": 0, "remaining": len(hgi)}]


def keep(df, mask, step, rule, reason, stage="Population"):
    log.append(df.loc[~mask, ["Facility ID"]].assign(stage=stage, step=step, reason=reason))
    steps.append({"step": step, "rule": rule, "excluded": int((~mask).sum()),
                  "remaining": int(mask.sum())})
    return df.loc[mask].copy()


hgi_cols = ["Facility ID", "Facility Name", "State", "Hospital Type",
            "Hospital Ownership", "Emergency Services",
            "Hospital overall rating", "Count of Facility READM Measures"]
pop = hgi[hgi_cols].copy()
pop["Ownership_Category"] = pop["Hospital Ownership"].map(OWNERSHIP_MAP)
pop = keep(pop, pop["Hospital Type"] == "Acute Care Hospitals", "P1",
           "CMS hospital type is Acute Care Hospitals",
           "Not a short-term acute care hospital (critical access, psychiatric, "
           "children's, VA, DoD, rural emergency or long-term)")
acute_all = pop.copy()  # used for Table B2 (physician-owned profile)
pop = keep(pop, pop["Ownership_Category"].notna(), "P2",
           "Ownership is Government, Non-Profit or Proprietary",
           "Physician-owned or tribal ownership (outside the three-group scope)")
pop = keep(pop, ~pop["State"].isin(TERRITORIES), "P3",
           "Located in the 50 states or DC",
           "U.S. territory (outside HRRP: not a subsection (d) hospital)")
pop = (pop.merge(wide, on="Facility ID", how="left")
          .merge(mspb[["Facility ID", "MSPB"]], on="Facility ID", how="left")
          .merge(fn1_hosp, on="Facility ID", how="left")
          .merge(core_pp, on="Facility ID", how="left"))
pop["Emergency_Services"] = pop["Emergency Services"]
pop["In_HRRP_file"] = pop["Facility ID"].isin(hrrp["Facility ID"])
pop["In_MSPB_file"] = pop["Facility ID"].isin(mspb["Facility ID"])
pop["In_RQ1"] = pop["Core_ERR"].notna()
pop["In_RQ2"] = pop["MSPB"].notna()
pop["In_RQ3"] = pop["In_RQ1"] & pop["In_RQ2"]
assert pop["Emergency_Services"].isin(ED_ORDER).all()
N_POP = put("n_pop", len(pop))
put("n_pop_by_own", pop["Ownership_Category"].value_counts().to_dict())
put("n_pop_by_ed", pop["Emergency_Services"].value_counts().to_dict())

# Per-RQ sample rules (applied to the frame, not to one another)
rq_steps = []
for rq, mask, rule, reason in [
        ("RQ1", pop["In_RQ1"], "ERR_HF, ERR_PN and ERR_COPD all numeric",
         "At least one core ERR not reported (or hospital absent from HRRP file)"),
        ("RQ2", pop["In_RQ2"], "Numeric MSPB score",
         "MSPB 'Not Available' or hospital absent from MSPB file"),
        ("RQ3", pop["In_RQ3"], "Both rules above", "Fails the RQ1 or the RQ2 rule")]:
    log.append(pop.loc[~mask, ["Facility ID"]].assign(stage=rq, step=rq, reason=reason))
    rq_steps.append({"step": rq, "rule": rule, "excluded": int((~mask).sum()),
                     "remaining": int(mask.sum()),
                     "coverage_pct": 100 * mask.mean()})
pop_steps = pd.DataFrame(steps)
save_table(pop_steps, "Table3a_population_frame")
save_table(pd.DataFrame(rq_steps), "Table3b_RQ_samples", 1)
R["pop_steps"] = pop_steps.to_dict("records")
R["rq_steps"] = [{k: (float(v) if isinstance(v, (np.floating,)) else v)
                  for k, v in d.items()} for d in rq_steps]

# breakdown of RQ exclusions
put("rq1_excl_not_in_hrrp", int((~pop["In_HRRP_file"]).sum()))
put("rq1_excl_missing_core", int((pop["In_HRRP_file"] & ~pop["In_RQ1"]).sum()))
put("rq2_excl_not_in_mspb", int((~pop["In_MSPB_file"]).sum()))
put("rq2_excl_not_available", int((pop["In_MSPB_file"] & ~pop["In_RQ2"]).sum()))
put("rq2_excl_MD", int((~pop["In_RQ2"] & (pop["State"] == "MD")).sum()))
put("rq1_includes_no_mspb", int((pop["In_RQ1"] & ~pop["In_RQ2"]).sum()))
put("rq1_includes_MD", int((pop["In_RQ1"] & (pop["State"] == "MD")).sum()))
miss_core = pop[pop["In_HRRP_file"] & ~pop["In_RQ1"]]
put("missing_core_with_fn1_pct", 100 * miss_core["Core_too_few_cases"].fillna(False).mean())
hrrp_not_hgi = sorted(set(hrrp["Facility ID"]) - set(hgi["Facility ID"]))
put("hrrp_ids_not_in_hgi", len(hrrp_not_hgi))
log.append(pd.DataFrame({"Facility ID": hrrp_not_hgi, "stage": "Population",
                         "step": "P1", "reason": "In HRRP file but not in Hospital "
                         "General Information (type and ownership unknown)"}))

exclusion_log = pd.concat(log, ignore_index=True)
exclusion_log.to_csv(OUT / "exclusion_log.csv", index=False)

rq1 = pop[pop["In_RQ1"]].copy()
rq2 = pop[pop["In_RQ2"]].copy()
rq3 = pop[pop["In_RQ3"]].copy()
for k, d in [("n_rq1", rq1), ("n_rq2", rq2), ("n_rq3", rq3)]:
    put(k, len(d))
put("n_rq1_by_own", rq1["Ownership_Category"].value_counts().to_dict())
put("n_rq2_by_ed", rq2["Emergency_Services"].value_counts().to_dict())
put("n_rq3_by_ed", rq3["Emergency_Services"].value_counts().to_dict())

keep_vars = (["Facility ID", "Facility Name", "State", "Hospital Ownership",
              "Ownership_Category", "Emergency_Services"]
             + [f"ERR_{c}" for c in CONDITIONS]
             + ["N_ERR_reported", "Core_ERR", "Excess_pp", "MSPB",
                "In_RQ1", "In_RQ2", "In_RQ3"])
pop[keep_vars].to_csv(OUT / "population_frame.csv", index=False)

# ----------------------------------------------------------------------
# 6. Why Core_ERR: condition mix differs by group (hospitals with >= 1 ERR)
# ----------------------------------------------------------------------
mix_base = pop[pop["N_ERR_reported"] > 0]
put("n_mix_base", len(mix_base))
mix = []
for col, levels in [("Emergency_Services", ED_ORDER), ("Ownership_Category", OWN_ORDER)]:
    for g in levels:
        s = mix_base[mix_base[col] == g]
        row = {"group": f"{'ED' if col == 'Emergency_Services' else ''}{': ' if col == 'Emergency_Services' else ''}{g}",
               "n": len(s), "mean_reported": s["N_ERR_reported"].mean()}
        for c in CONDITIONS:
            row[c] = 100 * s[f"ERR_{c}"].notna().mean()
        row["all_three_core"] = 100 * s["Core_ERR"].notna().mean()
        mix.append(row)
mix = pd.DataFrame(mix)
# Table B2 is printed with one decimal; round half up from the exact values
# (rounding a 2-decimal copy again would move values such as 3.1548 to 3.1)
mix_print = mix.copy()
for c in mix_print.columns[2:]:
    mix_print[c] = np.floor(mix_print[c] * 10 + 0.5 + 1e-9) / 10
save_table(mix_print, "TableB2_condition_mix", 1)
R["mix"] = mix.round(6).to_dict("records")

# Physician-owned profile (justification of rule P2)
phys = acute_all[acute_all["Hospital Ownership"] == "Physician"].merge(
    wide, on="Facility ID", how="left").merge(mspb[["Facility ID", "MSPB"]],
                                              on="Facility ID", how="left")
phys = phys[~phys["State"].isin(TERRITORIES)]
R["phys"] = {"n": len(phys),
             "pct_no_ED": 100 * (phys["Emergency Services"] == "No").mean(),
             "mean_conditions": phys["N_ERR_reported"].fillna(0).mean(),
             "pct_hip_knee": 100 * phys["ERR_HIP_KNEE"].notna().mean(),
             "n_core": int(phys["Core_ERR"].notna().sum()),
             "mean_MSPB": phys["MSPB"].mean(), "n_MSPB": int(phys["MSPB"].notna().sum())}
R["n_tribal"] = int(((acute_all["Hospital Ownership"] == "Tribal")
                     & ~acute_all["State"].isin(TERRITORIES)).sum())
R["n_territory"] = int((acute_all["State"].isin(TERRITORIES)
                        & acute_all["Hospital Ownership"].map(OWNERSHIP_MAP).notna()).sum())
print("\nPhysician-owned profile:", R["phys"], "tribal:", R["n_tribal"])

# ----------------------------------------------------------------------
# 7. Representativeness of each RQ sample (sample vs. population)
# ----------------------------------------------------------------------
pop["has_star"] = pop["Hospital overall rating"] != "Not Available"
pop["READM_count"] = pd.to_numeric(pop["Count of Facility READM Measures"], errors="coerce")
rep = []
for name, s in [("Target population", pop), ("RQ1 sample", pop[pop.In_RQ1]),
                ("RQ2 sample", pop[pop.In_RQ2]), ("RQ3 sample", pop[pop.In_RQ3]),
                ("Not in RQ3 sample", pop[~pop.In_RQ3])]:
    rep.append({"group": name, "n": len(s),
                "pct_Gov": 100 * (s.Ownership_Category == "Government").mean(),
                "pct_NP": 100 * (s.Ownership_Category == "Non-Profit").mean(),
                "pct_Prop": 100 * (s.Ownership_Category == "Proprietary").mean(),
                "pct_ED": 100 * (s.Emergency_Services == "Yes").mean(),
                "pct_star": 100 * s.has_star.mean(),
                "median_READM": s.READM_count.median(),
                "mean_MSPB": s.MSPB.mean(), "n_MSPB": int(s.MSPB.notna().sum())})
rep = pd.DataFrame(rep)
save_table(rep, "Table4_representativeness", 3)
R["rep"] = rep.round(4).to_dict("records")

# Outcome-based check: MSPB of hospitals with vs. without a Core_ERR
a = rq2.loc[rq2.In_RQ1, "MSPB"]
b = rq2.loc[~rq2.In_RQ1, "MSPB"]
tt = stats.ttest_ind(a, b, equal_var=False)
R["rep_mspb"] = {"n_with": len(a), "mean_with": a.mean(), "n_without": len(b),
                 "mean_without": b.mean(), "diff": a.mean() - b.mean(),
                 "t": tt.statistic, "p": tt.pvalue, "df": tt.df}
own_rep = []
for g in OWN_ORDER:
    x = rq2[rq2.Ownership_Category == g]
    own_rep.append({"ownership": g, "mean_with_core": x.loc[x.In_RQ1, "MSPB"].mean(),
                    "mean_without_core": x.loc[~x.In_RQ1, "MSPB"].mean(),
                    "n_without": int((~x.In_RQ1).sum())})
save_table(pd.DataFrame(own_rep), "TableB4_MSPB_with_without_CoreERR", 6)
R["rep_mspb_own"] = pd.DataFrame(own_rep).round(6).to_dict("records")
# ED status of RQ1-excluded hospitals
R["pct_noED_among_missing_core"] = 100 * (pop.loc[~pop.In_RQ1, "Emergency_Services"] == "No").mean()
R["pct_noED_retained_rq1"] = (100 * 
    pop.loc[pop.Emergency_Services == "No", "In_RQ1"].mean())
R["pct_ED_retained_rq1"] = 100 * pop.loc[pop.Emergency_Services == "Yes", "In_RQ1"].mean()

# ----------------------------------------------------------------------
# 8. Descriptive statistics (Table 6) on each RQ's sample
# ----------------------------------------------------------------------
d_core = summary_table(rq1, "Core_ERR", "Ownership_Category", OWN_ORDER)
d_mspb = summary_table(rq2, "MSPB", "Emergency_Services", ED_ORDER)
d_core.insert(0, "variable", "Core_ERR (RQ1)")
d_mspb.insert(0, "variable", "MSPB (RQ2)")
d3 = pd.DataFrame([{"variable": "Core_ERR (RQ3)", "group": "All", **describe(rq3.Core_ERR)},
                   {"variable": "MSPB (RQ3)", "group": "All", **describe(rq3.MSPB)}])
table5 = pd.concat([d_core, d_mspb, d3], ignore_index=True)
save_table(table5, "Table6_descriptive")
R["desc"] = {f"{r['variable']}|{r['group']}": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                                for k, v in r.items()} for r in table5.to_dict("records")}

# MSPB by ED within ownership (RQ2 confounding check)
strat = []
for g in OWN_ORDER:
    for e in ED_ORDER:
        x = rq2.loc[(rq2.Ownership_Category == g) & (rq2.Emergency_Services == e), "MSPB"]
        strat.append({"ownership": g, "ED": e, "n": len(x), "mean": x.mean(),
                      "median": x.median(), "sd": x.std(ddof=1)})
strat = pd.DataFrame(strat)
ct = pd.crosstab(rq2.Emergency_Services, rq2.Ownership_Category, normalize="index") * 100
R["pct_gov_noED"] = ct.loc["No", "Government"]
R["pct_gov_ED"] = ct.loc["Yes", "Government"]
R["pct_prop_noED"] = ct.loc["No", "Proprietary"]
R["pct_prop_ED"] = ct.loc["Yes", "Proprietary"]

# Within-group vs between-group variability (RQ1)
grp = rq1.groupby("Ownership_Category")["Core_ERR"]
gm = grp.mean().loc[OWN_ORDER]
gs = grp.std(ddof=1).loc[OWN_ORDER]
gn = grp.count().loc[OWN_ORDER]
R["rq1_range_of_means"] = gm.max() - gm.min()
R["rq1_sd_ratio"] = gs.max() / gs.min()
R["rq1_gap_PNP"] = gm["Proprietary"] - gm["Non-Profit"]
R["rq1_gap_PG"] = gm["Proprietary"] - gm["Government"]

# ----------------------------------------------------------------------
# 9. RQ1 - one-way ANOVA, assumption checks first, then Tukey-Kramer
# ----------------------------------------------------------------------
groups = [rq1.loc[rq1.Ownership_Category == g, "Core_ERR"].values for g in OWN_ORDER]
k, N = len(groups), len(rq1)
# --- assumption checks (before the test)
lev = stats.levene(*groups, center="median")  # Brown-Forsythe version of Levene
bart = stats.bartlett(*groups)
R["rq1_levene_W"], R["rq1_levene_p"] = lev.statistic, lev.pvalue
R["rq1_bartlett"], R["rq1_bartlett_p"] = bart.statistic, bart.pvalue
R["rq1_skew"] = {g: stats.skew(x, bias=False) for g, x in zip(OWN_ORDER, groups)}
R["rq1_kurt"] = {g: stats.kurtosis(x, bias=False) for g, x in zip(OWN_ORDER, groups)}
R["rq1_n"] = {g: len(x) for g, x in zip(OWN_ORDER, groups)}
# --- ANOVA table
grand = rq1.Core_ERR.mean()
sstr = sum(len(x) * (x.mean() - grand) ** 2 for x in groups)
sse = sum(((x - x.mean()) ** 2).sum() for x in groups)
sst = sstr + sse
mstr, mse = sstr / (k - 1), sse / (N - k)
F = mstr / mse
pF = stats.f.sf(F, k - 1, N - k)
assert abs(F - stats.f_oneway(*groups).statistic) < 1e-8
anova = pd.DataFrame([
    {"source": "Ownership (treatments)", "df": k - 1, "SS": sstr, "MS": mstr, "F": F, "p": pF},
    {"source": "Error", "df": N - k, "SS": sse, "MS": mse, "F": np.nan, "p": np.nan},
    {"source": "Total", "df": N - 1, "SS": sst, "MS": np.nan, "F": np.nan, "p": np.nan}])
save_table(anova, "Table7_RQ1_ANOVA", 6)
R["rq1_anova"] = {"SSTr": sstr, "SSE": sse, "SST": sst, "MSTr": mstr, "MSE": mse,
                  "F": F, "df1": k - 1, "df2": N - k, "p": pF,
                  "Fcrit": stats.f.ppf(1 - ALPHA, k - 1, N - k),
                  "eta2": sstr / sst, "pooled_sd": np.sqrt(mse)}
# 95% CIs for the group means (one-sample t, Class 21)
means = []
for g, x in zip(OWN_ORDER, groups):
    lo, hi = t_ci(x)
    means.append({"ownership": g, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1),
                  "ci_low": lo, "ci_high": hi})
means = pd.DataFrame(means)
save_table(means, "Table8a_RQ1_group_means")
R["rq1_means"] = means.round(6).to_dict("records")
# --- Tukey-Kramer (unequal n)
qcrit = stats.studentized_range.ppf(1 - ALPHA, k, N - k)
tk = stats.tukey_hsd(*groups)
tk_ci = tk.confidence_interval(confidence_level=1 - ALPHA)
pairs = []
for i, j in [(2, 1), (2, 0), (0, 1)]:
    diff = groups[i].mean() - groups[j].mean()
    hw = qcrit / np.sqrt(2) * np.sqrt(mse * (1 / len(groups[i]) + 1 / len(groups[j])))
    assert abs((diff - hw) - tk_ci.low[i, j]) < 1e-6
    pairs.append({"pair": f"{OWN_ORDER[i]} - {OWN_ORDER[j]}", "diff": diff,
                  "ci_low": diff - hw, "ci_high": diff + hw, "p_adj": tk.pvalue[i, j],
                  "d_pooled": diff / np.sqrt(mse)})
pairs = pd.DataFrame(pairs)
save_table(pairs, "Table8b_RQ1_TukeyKramer", 6)
R["rq1_tukey"] = pairs.round(8).to_dict("records")
R["rq1_qcrit"] = qcrit


def welch_anova(gs_):
    n = np.array([len(x) for x in gs_]); m = np.array([x.mean() for x in gs_])
    v = np.array([x.var(ddof=1) for x in gs_]); w = n / v; W = w.sum()
    mw = (w * m).sum() / W; kk = len(gs_)
    A = (w * (m - mw) ** 2).sum() / (kk - 1)
    tmp = (((1 - w / W) ** 2) / (n - 1)).sum()
    B = 1 + 2 * (kk - 2) / (kk ** 2 - 1) * tmp
    Fw = A / B; df2 = (kk ** 2 - 1) / (3 * tmp)
    return Fw, kk - 1, df2, stats.f.sf(Fw, kk - 1, df2)


Fw, d1w, d2w, pw = welch_anova(groups)
R["rq1_welch"] = {"F": Fw, "df1": d1w, "df2": d2w, "p": pw}

# --- sensitivity: condition-specific ANOVAs, contribution of each condition,
#     extreme outlier removed, Maryland removed, RQ3 sample, percentage points
sens1 = []


def anova_row(label, df, col):
    gg = [df.loc[df.Ownership_Category == g, col].dropna().values for g in OWN_ORDER]
    f = stats.f_oneway(*gg)
    tot = np.concatenate(gg); ss_t = ((tot - tot.mean()) ** 2).sum()
    ss_tr = sum(len(x) * (x.mean() - tot.mean()) ** 2 for x in gg)
    t2 = stats.tukey_hsd(*gg)
    return {"analysis": label, "n": len(tot), "mean_Gov": gg[0].mean(),
            "mean_NP": gg[1].mean(), "mean_Prop": gg[2].mean(),
            "gap_Prop_minus_NP": gg[2].mean() - gg[1].mean(),
            "F": f.statistic, "p": f.pvalue, "eta2": ss_tr / ss_t,
            "tukey_p_Prop_NP": t2.pvalue[2, 1], "tukey_p_Prop_Gov": t2.pvalue[2, 0],
            "tukey_p_Gov_NP": t2.pvalue[0, 1]}


sens1.append(anova_row("Core_ERR (primary)", rq1, "Core_ERR"))
for c in CORE:
    sens1.append(anova_row(f"ERR_{c} only", rq1, f"ERR_{c}"))
_, _, elo, ehi = fences(rq1.Core_ERR)
sens1.append(anova_row("Core_ERR, extreme outliers removed",
                       rq1[(rq1.Core_ERR >= elo) & (rq1.Core_ERR <= ehi)], "Core_ERR"))
sens1.append(anova_row("Core_ERR, Maryland removed", rq1[rq1.State != "MD"], "Core_ERR"))
sens1.append(anova_row("Core_ERR, RQ3 sample (MSPB also required)", rq3, "Core_ERR"))
sens1.append(anova_row("Core_ERR in percentage points (predicted - expected rate)",
                       rq1, "Excess_pp"))
sens1 = pd.DataFrame(sens1)
save_table(sens1, "TableD1_RQ1_sensitivity", 6)
R["rq1_sens"] = sens1.round(8).to_dict("records")
gaps = {c: rq1.loc[rq1.Ownership_Category == "Proprietary", f"ERR_{c}"].mean()
        - rq1.loc[rq1.Ownership_Category == "Non-Profit", f"ERR_{c}"].mean() for c in CORE}
tot_gap = sum(gaps.values())
R["rq1_condition_gap"] = gaps
R["rq1_condition_share_pct"] = {c: 100 * gaps[c] / tot_gap for c in CORE}
pp = rq1.groupby("Ownership_Category")[["Excess_pp", "Expected_pct"]].mean().loc[OWN_ORDER]
R["rq1_pp"] = pp.round(6).to_dict("index")
R["rq1_pp_gap_PNP"] = pp.loc["Proprietary", "Excess_pp"] - pp.loc["Non-Profit", "Excess_pp"]

# ----------------------------------------------------------------------
# 10. RQ2 - normality and variance checks first, then Welch two-sample t
# ----------------------------------------------------------------------
yes = rq2.loc[rq2.Emergency_Services == "Yes", "MSPB"].values
no = rq2.loc[rq2.Emergency_Services == "No", "MSPB"].values
sw_no, sw_yes = stats.shapiro(no), stats.shapiro(yes)
sw_log_no = stats.shapiro(np.log(no))
R["rq2_shapiro_no"] = {"W": sw_no.statistic, "p": sw_no.pvalue}
R["rq2_shapiro_yes"] = {"W": sw_yes.statistic, "p": sw_yes.pvalue}
R["rq2_shapiro_log_no"] = {"W": sw_log_no.statistic, "p": sw_log_no.pvalue}
R["rq2_skew"] = {"Yes": stats.skew(yes, bias=False), "No": stats.skew(no, bias=False),
                 "No_log": stats.skew(np.log(no), bias=False)}
# F test for two variances (larger variance in numerator)
s2_no, s2_yes = no.var(ddof=1), yes.var(ddof=1)
Fv = s2_no / s2_yes
pFv = 2 * min(stats.f.sf(Fv, len(no) - 1, len(yes) - 1), stats.f.cdf(Fv, len(no) - 1, len(yes) - 1))
levE = stats.levene(yes, no, center="median")
R["rq2_F"] = {"F": Fv, "df1": len(no) - 1, "df2": len(yes) - 1, "p": pFv,
              "crit_low": stats.f.ppf(ALPHA / 2, len(no) - 1, len(yes) - 1),
              "crit_high": stats.f.ppf(1 - ALPHA / 2, len(no) - 1, len(yes) - 1),
              "sd_ratio": np.sqrt(Fv)}
R["rq2_levene"] = {"W": levE.statistic, "p": levE.pvalue}


def welch(a_, b_):
    a_, b_ = np.asarray(a_, float), np.asarray(b_, float)
    va, vb = a_.var(ddof=1) / len(a_), b_.var(ddof=1) / len(b_)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a_) - 1) + vb ** 2 / (len(b_) - 1))
    diff = a_.mean() - b_.mean()
    t = diff / se
    p = 2 * stats.t.sf(abs(t), df)
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = np.sqrt(((len(a_) - 1) * a_.var(ddof=1) + (len(b_) - 1) * b_.var(ddof=1))
                 / (len(a_) + len(b_) - 2))
    return {"n_yes": len(a_), "n_no": len(b_), "mean_yes": a_.mean(), "mean_no": b_.mean(),
            "diff": diff, "se": se, "df": df, "t": t, "p": p,
            "ci_low": diff - tc * se, "ci_high": diff + tc * se, "d": diff / sp}


w_main = welch(yes, no)
assert abs(w_main["p"] - stats.ttest_ind(yes, no, equal_var=False).pvalue) < 1e-10
R["rq2_welch"] = w_main
R["rq2_tcrit"] = stats.t.ppf(1 - ALPHA / 2, w_main["df"])
R["rq2_pooled_t_p"] = stats.ttest_ind(yes, no).pvalue
mw = stats.mannwhitneyu(yes, no, alternative="two-sided")
R["rq2_mwu_p"] = mw.pvalue
R["rq2_median_yes"], R["rq2_median_no"] = np.median(yes), np.median(no)

sens2 = [{"analysis": "Primary: RQ2 sample", **w_main}]
sens2.append({"analysis": "log(MSPB)", **welch(np.log(yes), np.log(no))})
_, _, elo2, ehi2 = fences(rq2.MSPB)
trim = rq2[(rq2.MSPB >= elo2) & (rq2.MSPB <= ehi2)]
R["rq2_n_extreme_removed"] = len(rq2) - len(trim)
sens2.append({"analysis": "Extreme outliers removed",
              **welch(trim.loc[trim.Emergency_Services == "Yes", "MSPB"],
                      trim.loc[trim.Emergency_Services == "No", "MSPB"])})
for g in OWN_ORDER:
    s = rq2[rq2.Ownership_Category == g]
    sens2.append({"analysis": f"Within {g}",
                  **welch(s.loc[s.Emergency_Services == "Yes", "MSPB"],
                          s.loc[s.Emergency_Services == "No", "MSPB"])})
sens2.append({"analysis": "RQ3 sample (Core_ERR also required)",
              **welch(rq3.loc[rq3.Emergency_Services == "Yes", "MSPB"],
                      rq3.loc[rq3.Emergency_Services == "No", "MSPB"])})
sens2 = pd.DataFrame(sens2)
save_table(sens2, "Table9_RQ2_Welch_and_sensitivity", 6)
R["rq2_sens"] = sens2.round(8).to_dict("records")
F3 = rq3.loc[rq3.Emergency_Services == "No", "MSPB"].var() / rq3.loc[rq3.Emergency_Services == "Yes", "MSPB"].var()
R["rq3sample_sd_ratio_ED"] = np.sqrt(F3)
save_table(strat, "TableD2_MSPB_by_ED_within_ownership")
strat.round(6).to_json(OUT / "strat.json", orient="records")

# ----------------------------------------------------------------------
# 11. RQ3 - Pearson correlation test, Fisher-z CI, sensitivity to extremes
# ----------------------------------------------------------------------
x3, y3 = rq3.Core_ERR.values, rq3.MSPB.values
n3 = len(rq3)


def corr_summary(x, y):
    n = len(x)
    r = np.corrcoef(x, y)[0, 1]
    t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
    p = 2 * stats.t.sf(abs(t), n - 2)
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3); zc = stats.norm.ppf(1 - ALPHA / 2)
    rs = stats.spearmanr(x, y)
    return {"n": n, "r": r, "r2": r ** 2, "t": t, "p": p,
            "ci_low": np.tanh(z - zc * se), "ci_high": np.tanh(z + zc * se),
            "spearman": rs.statistic, "spearman_p": rs.pvalue}


c_main = corr_summary(x3, y3)
assert abs(c_main["p"] - stats.pearsonr(x3, y3).pvalue) < 1e-10
slope, intercept = np.polyfit(x3, y3, 1)
lr = stats.linregress(x3, y3)
R["rq3"] = {**c_main, "slope": slope, "intercept": intercept,
            "slope_se": lr.stderr, "tcrit": stats.t.ppf(1 - ALPHA / 2, n3 - 2)}
# linearity check: mean MSPB within Core_ERR deciles
dec = pd.qcut(rq3.Core_ERR, 10, labels=False)
R["rq3_decile_means"] = rq3.groupby(dec).agg(core=("Core_ERR", "mean"),
                                              mspb=("MSPB", "mean")).round(4).to_dict("list")
resid = y3 - (intercept + slope * x3)
R["rq3_resid_skew"] = stats.skew(resid, bias=False)
R["rq3_marg_skew"] = {"Core_ERR": stats.skew(x3, bias=False), "MSPB": stats.skew(y3, bias=False)}
# leave-one-out influence
sx, sy, sxx, syy, sxy = x3.sum(), y3.sum(), (x3 ** 2).sum(), (y3 ** 2).sum(), (x3 * y3).sum()
m_ = n3 - 1
num = m_ * (sxy - x3 * y3) - (sx - x3) * (sy - y3)
den = np.sqrt((m_ * (sxx - x3 ** 2) - (sx - x3) ** 2) * (m_ * (syy - y3 ** 2) - (sy - y3) ** 2))
loo = num / den
imax = int(np.argmax(np.abs(loo - c_main["r"])))
R["rq3_loo"] = {"min": loo.min(), "max": loo.max(),
                "most_influential": rq3.iloc[imax]["Facility Name"],
                "most_influential_r_without": loo[imax]}
sens3 = [{"analysis": "Primary: all hospitals", **c_main}]
mlo_x, mhi_x, elo_x, ehi_x = fences(x3)
mlo_y, mhi_y, elo_y, ehi_y = fences(y3)
ext = (x3 < elo_x) | (x3 > ehi_x) | (y3 < elo_y) | (y3 > ehi_y)
mild = (x3 < mlo_x) | (x3 > mhi_x) | (y3 < mlo_y) | (y3 > mhi_y)
R["rq3_n_extreme"], R["rq3_n_any_outlier"] = int(ext.sum()), int(mild.sum())
sens3.append({"analysis": f"Extreme outliers removed ({int(ext.sum())} hospitals)",
              **corr_summary(x3[~ext], y3[~ext])})
sens3.append({"analysis": f"All outliers removed ({int(mild.sum())} hospitals)",
              **corr_summary(x3[~mild], y3[~mild])})
for g in OWN_ORDER:
    s = rq3[rq3.Ownership_Category == g]
    sens3.append({"analysis": f"Within {g}", **corr_summary(s.Core_ERR.values, s.MSPB.values)})
for c in CORE:
    sens3.append({"analysis": f"ERR_{c} vs MSPB", **corr_summary(rq3[f"ERR_{c}"].values, y3)})
sens3 = pd.DataFrame(sens3)
save_table(sens3, "Table10_RQ3_correlation_and_sensitivity", 6)
R["rq3_sens"] = sens3.round(8).to_dict("records")

# Extreme hospitals (anomaly table, Appendix B)
ext_cols = ["Facility Name", "State", "Ownership_Category", "Emergency_Services",
            "Core_ERR", "MSPB"]
extremes = pd.concat([
    rq1.nsmallest(1, "Core_ERR")[ext_cols].assign(flag="Lowest Core_ERR"),
    rq1.nlargest(1, "Core_ERR")[ext_cols].assign(flag="Highest Core_ERR"),
    rq2.nsmallest(1, "MSPB")[ext_cols].assign(flag="Lowest MSPB"),
    rq2.nlargest(3, "MSPB")[ext_cols].assign(flag="Highest MSPB")])
save_table(extremes, "TableB3_extreme_hospitals")
R["extremes"] = extremes.round(4).fillna("").to_dict("records")
oro = rq1[rq1["Facility Name"].str.contains("OROVILLE", na=False)].iloc[0]
R["oroville"] = {c: oro[f"ERR_{c}"] for c in CONDITIONS if pd.notna(oro[f"ERR_{c}"])}

# ----------------------------------------------------------------------
# 12. Figures
# ----------------------------------------------------------------------
def box_stats(x):
    lf, med, uf = fourths(x)
    lo, hi, _, _ = fences(x)
    inside = x[(x >= lo) & (x <= hi)]
    return {"med": med, "q1": lf, "q3": uf, "whislo": inside.min(),
            "whishi": inside.max(), "fliers": x[(x < lo) | (x > hi)]}


def boxplot_by(ax, df, value, group, order, title, ylabel, labels=None):
    data = [df.loc[df[group] == g, value].values for g in order]
    bp = ax.bxp([box_stats(x) for x in data], patch_artist=True, widths=0.55,
                medianprops=dict(color="black", lw=1.3),
                flierprops=dict(marker="o", markersize=2.2, alpha=0.5))
    for patch, g in zip(bp["boxes"], order):
        patch.set_facecolor(COLORS[g]); patch.set_alpha(0.55)
    for i, x in enumerate(data, start=1):
        ax.plot(i, x.mean(), marker="D", color="black", markersize=4)
    labels = labels or order
    ax.set_xticks(range(1, len(order) + 1),
                  [f"{lab}\n(n = {len(x):,})" for lab, x in zip(labels, data)])
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_title(title, fontsize=9); ax.set_ylabel(ylabel)


# Figure 1: distributions
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
for ax, df, col, lab, ttl in [
        (axes[0], rq1, "Core_ERR", "Core_ERR (ratio; 1.0 = expected)",
         f"(a) Core_ERR, RQ1 sample (n = {len(rq1):,})"),
        (axes[1], rq2, "MSPB", "MSPB (ratio; 1.0 = national median)",
         f"(b) MSPB, RQ2 sample (n = {len(rq2):,})")]:
    x = df[col]
    bins = np.arange(0.645, 1.505, 0.02) if col == "MSPB" else 45
    ax.hist(x, bins=bins, color="#4C72B0", alpha=0.75, edgecolor="white")
    ax.axvline(x.mean(), color="black", lw=1.1, label=f"mean = {x.mean():.3f}")
    ax.axvline(x.median(), color="#C44E52", ls="--", lw=1.1, label=f"median = {x.median():.3f}")
    ax.set_xlabel(lab); ax.set_ylabel("Hospitals"); ax.legend(fontsize=7, frameon=False)
    ax.set_title(ttl, fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "Figure1_histograms.png", dpi=300); plt.close(fig)

# Figure 2: group comparisons
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [3, 2]})
boxplot_by(axes[0], rq1, "Core_ERR", "Ownership_Category", OWN_ORDER,
           "(a) RQ1: Core_ERR by ownership", "Core_ERR")
boxplot_by(axes[1], rq2, "MSPB", "Emergency_Services", ED_ORDER,
           "(b) RQ2: MSPB by emergency department", "MSPB",
           labels=["ED: Yes", "ED: No"])
fig.tight_layout(); fig.savefig(FIG / "Figure2_boxplots.png", dpi=300); plt.close(fig)

# Figure 3: scatter
fig, ax = plt.subplots(figsize=(5.6, 3.0))
for g in OWN_ORDER:
    s = rq3[rq3.Ownership_Category == g]
    ax.scatter(s.Core_ERR, s.MSPB, s=5, alpha=0.45, color=COLORS[g], label=g)
xs = np.linspace(x3.min(), x3.max(), 50)
ax.plot(xs, intercept + slope * xs, color="black", lw=1.3, zorder=5,
        label=f"least-squares line (r = {c_main['r']:.3f})")
dm = pd.DataFrame(R["rq3_decile_means"])
ax.plot(dm.core, dm.mspb, "s-", color="#FFB000", mec="black", mew=0.5, ms=4.5, lw=1.2,
        zorder=6, label="mean MSPB within Core_ERR deciles")
ax.axhline(1, color="grey", ls=":", lw=0.7); ax.axvline(1, color="grey", ls=":", lw=0.7)
ax.set_xlabel("Core_ERR (1.0 = expected readmissions)")
ax.set_ylabel("MSPB (1.0 = national median)")
ax.legend(fontsize=6.5, markerscale=2, loc="upper right", framealpha=0.95)
fig.tight_layout(); fig.savefig(FIG / "Figure3_scatter.png", dpi=300); plt.close(fig)

# Figure 4: normal probability plots (assumption checks for RQ1 and RQ2)
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.2))
panels = ([(rq1.loc[rq1.Ownership_Category == g, "Core_ERR"], f"Core_ERR: {g}", COLORS[g])
           for g in OWN_ORDER]
          + [(rq2.loc[rq2.Emergency_Services == "Yes", "MSPB"], "MSPB: ED = Yes", COLORS["Yes"]),
             (rq2.loc[rq2.Emergency_Services == "No", "MSPB"], "MSPB: ED = No", COLORS["No"]),
             (np.log(rq2.loc[rq2.Emergency_Services == "No", "MSPB"]), "log(MSPB): ED = No",
              COLORS["No"])])
for ax, (x, ttl, col) in zip(axs.ravel(), panels):
    (osm, osr), (sl, ic, _) = stats.probplot(x, dist="norm")
    ax.scatter(osm, osr, s=3, alpha=0.5, color=col)
    ax.plot(osm, sl * np.array(osm) + ic, color="black", lw=0.9)
    ax.set_title(f"{ttl} (n = {len(x):,})", fontsize=8)
    ax.set_xlabel("Standard normal quantile", fontsize=7)
    ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "Figure4_normal_probability_plots.png", dpi=300)
plt.close(fig)

# Figure 5: RQ1 inference - group-mean CIs and Tukey-Kramer intervals
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
ax = axes[0]
for i, r_ in means.iterrows():
    ax.errorbar(r_["mean"], i, xerr=[[r_["mean"] - r_["ci_low"]], [r_["ci_high"] - r_["mean"]]],
                fmt="o", color=COLORS[r_["ownership"]], capsize=3)
ax.set_yticks(range(3), [f"{o}\n(n = {n:,})" for o, n in zip(means.ownership, means.n)])
ax.axvline(1.0, color="grey", ls="--", lw=0.8)
ax.set_xlabel("Mean Core_ERR with 95% t CI"); ax.set_title("(a) Group means", fontsize=9)
ax.invert_yaxis()
ax = axes[1]
for i, r_ in pairs.iterrows():
    ax.errorbar(r_["diff"], i, xerr=[[r_["diff"] - r_["ci_low"]], [r_["ci_high"] - r_["diff"]]],
                fmt="s", color="black", capsize=3)
ax.set_yticks(range(len(pairs)), [p.replace("Proprietary", "Prop.").replace("Non-Profit", "NP")
                                  .replace("Government", "Gov.") for p in pairs.pair])
ax.axvline(0, color="#C44E52", ls="--", lw=0.9)
ax.set_xlabel("Difference in mean Core_ERR"); ax.invert_yaxis()
ax.set_title("(b) Tukey-Kramer simultaneous 95% CIs", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "Figure5_RQ1_intervals.png", dpi=300); plt.close(fig)

# Figure C1: RQ3 diagnostics (residuals and marginal normal probability plots)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
axs[0].scatter(intercept + slope * x3, resid, s=3, alpha=0.4, color="#4C72B0")
axs[0].axhline(0, color="black", lw=0.8)
axs[0].set_xlabel("Fitted MSPB", fontsize=7); axs[0].set_ylabel("Residual", fontsize=7)
axs[0].set_title("(a) Residuals vs. fitted", fontsize=8)
for ax, x, ttl in [(axs[1], x3, "(b) Core_ERR, RQ3 sample"), (axs[2], y3, "(c) MSPB, RQ3 sample")]:
    (osm, osr), (sl, ic, _) = stats.probplot(x, dist="norm")
    ax.scatter(osm, osr, s=3, alpha=0.5, color="#55A868")
    ax.plot(osm, sl * np.array(osm) + ic, color="black", lw=0.9)
    ax.set_title(ttl, fontsize=8); ax.set_xlabel("Standard normal quantile", fontsize=7)
for ax in axs:
    ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "FigureC1_RQ3_diagnostics.png", dpi=300); plt.close(fig)

# Figure C2: condition-specific ERRs by ownership (which conditions drive the gap)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for ax, c in zip(axes, CORE):
    boxplot_by(ax, rq1, f"ERR_{c}", "Ownership_Category", OWN_ORDER, f"ERR_{c}", "ERR",
               labels=["Gov.", "NP", "Prop."])
    ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "FigureC2_condition_specific_ERR.png", dpi=300)
plt.close(fig)

# ----------------------------------------------------------------------
# 13. Save every reported number
# ----------------------------------------------------------------------
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


with open(OUT / "results.json", "w") as f:
    json.dump(clean(R), f, indent=1, default=str)
print("\nAll outputs written to", OUT)

# ----------------------------------------------------------------------
# 14. Excel workbook (formula cross-check of this script)
# ----------------------------------------------------------------------
def build_workbook():
    """Build Group2_FinalReport_Workbook.xlsx from the outputs written above.
    Every statistic that can be written as an Excel formula is recomputed from
    the Population_Frame sheet; column "Python" holds this script's value (blue)
    and column "Match" compares the two. (Formerly the separate build_workbook.py.)"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.formula import ArrayFormula
    R = json.load(open(OUT / "results.json"))  # read back so the workbook uses exactly the saved numbers
    frame = pd.read_csv(OUT / "population_frame.csv", dtype={"Facility ID": str})
    log = pd.read_csv(OUT / "exclusion_log.csv", dtype={"Facility ID": str})

    F = "Arial"
    HDR = Font(name=F, bold=True, color="FFFFFF")
    HFILL = PatternFill("solid", start_color="1F4E79")
    BODY = Font(name=F, size=10)
    BOLD = Font(name=F, size=10, bold=True)
    BLUE = Font(name=F, size=10, color="0000FF")
    NOTE = Font(name=F, size=9, italic=True, color="555555")
    thin = Side(style="thin", color="BFBFBF")
    BOX = Border(top=thin, bottom=thin, left=thin, right=thin)
    TOL = "1E-9"

    wb = Workbook()


    def header(ws, row, labels, col=1):
        for j, h in enumerate(labels):
            c = ws.cell(row=row, column=col + j, value=h)
            c.font, c.fill, c.border = HDR, HFILL, BOX
            c.alignment = Alignment(wrap_text=True, vertical="center")


    def cell(ws, ref, value, font=BODY, fmt=None):
        ws[ref] = value
        ws[ref].font = font
        ws[ref].border = BOX
        if fmt:
            ws[ref].number_format = fmt
        return ws[ref]


    def widths(ws, ws_widths):
        for j, w in enumerate(ws_widths, start=1):
            ws.column_dimensions[get_column_letter(j)].width = w


    # ---------------------------------------------------------------- README
    ws = wb.active
    ws.title = "README"
    lines = [
        ("IE6200 Fall 2026 - Group 2 - Final Report supporting workbook", True),
        ("Evaluating U.S. Hospital Performance: Readmissions, Medicare Spending, and Operational Characteristics", False),
        ("", False),
        ("Sheets", True),
        ("Population_Frame: the target-population frame (n = 2,967 U.S. acute care hospitals, government / non-profit / "
         "proprietary, 50 states + DC) with In_RQ1, In_RQ2, In_RQ3 flags (1 = in that research question's sample).", False),
        ("Exclusion_Log: every hospital outside the frame (rules P1-P3) and every frame hospital outside an RQ sample, with the reason.", False),
        ("Selection: Table 3 of the report; counts recomputed with COUNTIFS and checked against the Python output.", False),
        ("Descriptive: Table 6 (n, mean, s, CV, min, max, median) recomputed with formulas.", False),
        ("RQ1_ANOVA: one-way ANOVA table, eta-squared, 95% CIs for the group means and Tukey-Kramer intervals (Tables 7-8).", False),
        ("RQ2_Welch: F test for two variances, Welch two-sample t test, 95% CI and Cohen's d (Table 9).", False),
        ("RQ3_Correlation: Pearson r, t test of H0: rho = 0 and Fisher-z 95% CI (Table 10).", False),
        ("", False),
        ("Conventions", True),
        ("Black text = Excel formulas. Blue text = values copied from Group2_FinalReport_Analysis.py, used only for comparison "
         "(column 'Python') or where Excel has no function (Class 3 fourths; studentized-range critical value q for Tukey-Kramer).", False),
        ("Column 'Match' shows OK when the formula and the Python value agree within the tolerance written in its formula: "
         "counts exactly; descriptive means and SDs within 1E-9; RQ1 intervals and F within 1E-6; RQ2 and RQ3 values within "
         "1E-9 or 1E-6 relative, whichever is larger (1E-12 for the RQ3 p-value; 1E-5 for the Welch p-value and CI, see "
         "the RQ2_Welch note). The 44 Match cells hold 59 formula-versus-Python comparisons plus 3 arithmetic checks on "
         "the Selection sheet (rows P1-P3: remaining = prior remaining - excluded).", False),
        ("Facility IDs are stored as text to keep leading zeros. Missing ERR or MSPB values are empty cells.", False),
        ("Raw data: the three CMS Provider Data Catalog CSV files submitted with this workbook (unchanged; downloaded 1 October 2026; report references [10]-[12]).", False),
        ("Built by build_workbook() in Group2_FinalReport_Analysis.py; formula values were recalculated before submission.", False),
    ]
    for i, (t, b) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = Font(name=F, bold=b, size=12 if i == 1 else 10)
        c.alignment = Alignment(wrap_text=True)
    ws.column_dimensions["A"].width = 100

    # ---------------------------------------------------------------- data
    cols = ["Facility ID", "Facility Name", "State", "Hospital Ownership", "Ownership_Category",
            "Emergency_Services", "ERR_AMI", "ERR_HF", "ERR_PN", "ERR_COPD", "ERR_CABG",
            "ERR_HIP_KNEE", "N_ERR_reported", "Core_ERR", "Excess_pp", "MSPB",
            "In_RQ1", "In_RQ2", "In_RQ3"]
    wd = wb.create_sheet("Population_Frame")
    header(wd, 1, cols)
    data = frame[cols].copy()
    for c in ["In_RQ1", "In_RQ2", "In_RQ3"]:
        data[c] = data[c].astype(bool).astype(int)
    for i, row in enumerate(data.itertuples(index=False), start=2):
        for j, v in enumerate(row, start=1):
            if pd.isna(v):
                v = None
            c = wd.cell(row=i, column=j, value=v)
            c.font = BODY
            if j == 1:
                c.number_format = "@"
            elif 7 <= j <= 15 and j != 13:
                c.number_format = "0.0000"
            elif j == 16:
                c.number_format = "0.00"
    wd.freeze_panes = "A2"
    widths(wd, [11, 34, 6, 30, 14, 10] + [9] * 6 + [9, 10, 11, 8, 7, 7, 7])
    NR = len(data) + 1
    rg = lambda col: f"Population_Frame!${col}$2:${col}${NR}"
    OWN, ED, CORE, MSPB = rg("E"), rg("F"), rg("N"), rg("P")
    F1, F2, F3 = rg("Q"), rg("R"), rg("S")

    # ---------------------------------------------------------------- log
    wl = wb.create_sheet("Exclusion_Log")
    header(wl, 1, list(log.columns))
    for i, row in enumerate(log.itertuples(index=False), start=2):
        for j, v in enumerate(row, start=1):
            c = wl.cell(row=i, column=j, value=None if pd.isna(v) else v)
            c.font = BODY
            if j == 1:
                c.number_format = "@"
    widths(wl, [11, 12, 7, 95])
    wl.freeze_panes = "A2"

    # ---------------------------------------------------------------- selection
    s = wb.create_sheet("Selection")
    s["A1"] = "Table 3. Target-population frame and research-question samples"
    s["A1"].font = Font(name=F, bold=True, size=12)
    header(s, 3, ["Step", "Rule", "Excluded (Python)", "Remaining (Python)", "Check: prior - excluded"])
    for i, st in enumerate(R["pop_steps"], start=4):
        cell(s, f"A{i}", st["step"]); cell(s, f"B{i}", st["rule"])
        cell(s, f"C{i}", st["excluded"], BLUE); cell(s, f"D{i}", st["remaining"], BLUE)
        if i > 4:
            cell(s, f"E{i}", f'=IF(D{i-1}-C{i}=D{i},"OK","MISMATCH")')
    r0 = 4 + len(R["pop_steps"]) + 1
    header(s, r0, ["Sample", "Rule", "n (formula)", "n (Python)", "Match", "Coverage of frame"])
    for i, st in enumerate(R["rq_steps"], start=r0 + 1):
        flag = {"RQ1": F1, "RQ2": F2, "RQ3": F3}[st["step"]]
        cell(s, f"A{i}", st["step"]); cell(s, f"B{i}", st["rule"])
        cell(s, f"C{i}", f"=COUNTIFS({flag},1)")
        cell(s, f"D{i}", st["remaining"], BLUE)
        cell(s, f"E{i}", f'=IF(C{i}=D{i},"OK","MISMATCH")')
        cell(s, f"F{i}", f"=C{i}/COUNTA({rg('A')})", fmt="0.0%")
    i += 1
    cell(s, f"A{i}", "Frame"); cell(s, f"B{i}", "Rows in Population_Frame")
    cell(s, f"C{i}", f"=COUNTA({rg('A')})"); cell(s, f"D{i}", R["n_pop"], BLUE)
    cell(s, f"E{i}", f'=IF(C{i}=D{i},"OK","MISMATCH")')
    i += 1
    cell(s, f"A{i}", "RQ3"); cell(s, f"B{i}", "RQ3 flag = RQ1 flag AND RQ2 flag")
    cell(s, f"C{i}", f"=SUMPRODUCT({F1}*{F2})"); cell(s, f"D{i}", R["n_rq3"], BLUE)
    cell(s, f"E{i}", f'=IF(C{i}=D{i},"OK","MISMATCH")')
    widths(s, [9, 62, 16, 16, 22, 16])

    # ---------------------------------------------------------------- descriptive
    d = wb.create_sheet("Descriptive")
    d["A1"] = "Table 6. Descriptive statistics recomputed with Excel formulas"
    d["A1"].font = Font(name=F, bold=True, size=12)
    heads = ["Variable", "Group", "n", "Mean", "s", "CV (%)", "Min", "Max", "Median",
             "Lower fourth*", "Upper fourth*", "Mean (Python)", "s (Python)", "Match"]
    header(d, 3, heads)
    t5 = pd.read_csv(TAB / "Table6_descriptive.csv")
    desc = R["desc"]
    row = 4
    specs = ([("Core_ERR (RQ1)", g, CORE, OWN, F1) for g in ["Government", "Non-Profit", "Proprietary", "All"]]
             + [("MSPB (RQ2)", g, MSPB, ED, F2) for g in ["Yes", "No", "All"]]
             + [("Core_ERR (RQ3)", "All", CORE, None, F3), ("MSPB (RQ3)", "All", MSPB, None, F3)])
    for var, g, val, grp, flag in specs:
        key = f"{var}|{g}"
        cell(d, f"A{row}", var); cell(d, f"B{row}", g)
        if g == "All":
            cond = f"({flag}=1)"
            crit = f"{flag},1"
        else:
            cond = f"({flag}=1)*({grp}=B{row})"
            crit = f"{flag},1,{grp},B{row}"
        cell(d, f"C{row}", f"=COUNTIFS({crit})")
        cell(d, f"D{row}", f"=AVERAGEIFS({val},{crit})", fmt="0.0000")
        cell(d, f"E{row}", f"=SQRT(SUMPRODUCT({cond}*({val}-D{row})^2)/(C{row}-1))", fmt="0.0000")
        cell(d, f"F{row}", f"=100*E{row}/D{row}", fmt="0.00")
        cell(d, f"G{row}", f"=_xlfn.MINIFS({val},{crit})", fmt="0.0000")
        cell(d, f"H{row}", f"=_xlfn.MAXIFS({val},{crit})", fmt="0.0000")
        d[f"I{row}"] = ArrayFormula(f"I{row}", f"=MEDIAN(IF({cond.replace('*', '*')}=1,{val}))")
        d[f"I{row}"].font, d[f"I{row}"].border, d[f"I{row}"].number_format = BODY, BOX, "0.0000"
        cell(d, f"J{row}", desc[key]["lower_fourth"], BLUE, "0.0000")
        cell(d, f"K{row}", desc[key]["upper_fourth"], BLUE, "0.0000")
        cell(d, f"L{row}", desc[key]["mean"], BLUE, "0.000000")
        cell(d, f"M{row}", desc[key]["sd"], BLUE, "0.000000")
        cell(d, f"N{row}", f'=IF(AND(C{row}={desc[key]["n"]},ABS(D{row}-L{row})<{TOL},'
                           f'ABS(E{row}-M{row})<{TOL}),"OK","MISMATCH")')
        row += 1
    d.cell(row=row + 1, column=1, value=(
        "* Fourths follow the Class 3 definition (median of the smaller / larger half) and are copied from "
        "the Python output; Excel's QUARTILE functions interpolate differently. CV = 100 s / mean.")).font = NOTE
    widths(d, [16, 12, 7, 9, 9, 8, 9, 9, 9, 12, 12, 13, 12, 11])

    # ---------------------------------------------------------------- RQ1 ANOVA
    a = wb.create_sheet("RQ1_ANOVA")
    a["A1"] = "RQ1. One-way ANOVA of Core_ERR by ownership (RQ1 sample) - formulas"
    a["A1"].font = Font(name=F, bold=True, size=12)
    header(a, 3, ["Group", "n", "Mean", "s", "(n-1)s^2", "n(mean-grand)^2", "t crit (95%)",
                  "CI low", "CI high", "CI low (Python)", "Match"])
    groups = ["Government", "Non-Profit", "Proprietary"]
    for i, g in enumerate(groups, start=4):
        cr = f"{F1},1,{OWN},A{i}"
        cell(a, f"A{i}", g)
        cell(a, f"B{i}", f"=COUNTIFS({cr})")
        cell(a, f"C{i}", f"=AVERAGEIFS({CORE},{cr})", fmt="0.000000")
        cell(a, f"D{i}", f"=SQRT(SUMPRODUCT(({F1}=1)*({OWN}=A{i})*({CORE}-C{i})^2)/(B{i}-1))", fmt="0.000000")
        cell(a, f"E{i}", f"=(B{i}-1)*D{i}^2", fmt="0.000000")
        cell(a, f"F{i}", f"=B{i}*(C{i}-$C$8)^2", fmt="0.000000")
        cell(a, f"G{i}", f"=_xlfn.T.INV.2T(0.05,B{i}-1)", fmt="0.0000")
        cell(a, f"H{i}", f"=C{i}-G{i}*D{i}/SQRT(B{i})", fmt="0.000000")
        cell(a, f"I{i}", f"=C{i}+G{i}*D{i}/SQRT(B{i})", fmt="0.000000")
        cell(a, f"J{i}", R["rq1_means"][i - 4]["ci_low"], BLUE, "0.000000")
        cell(a, f"K{i}", f'=IF(ABS(H{i}-J{i})<1E-6,"OK","MISMATCH")')
    cell(a, "A7", "Total N", BOLD); cell(a, "B7", "=SUM(B4:B6)")
    cell(a, "A8", "Grand mean", BOLD); cell(a, "C8", f"=AVERAGEIFS({CORE},{F1},1)", fmt="0.000000")
    header(a, 10, ["Source", "df", "SS", "MS", "F", "p-value", "F crit (0.05)", "eta^2", "F (Python)", "Match"])
    cell(a, "A11", "Ownership"); cell(a, "B11", "=3-1"); cell(a, "C11", "=SUM(F4:F6)", fmt="0.000000")
    cell(a, "D11", "=C11/B11", fmt="0.0000000"); cell(a, "E11", "=D11/D12", fmt="0.0000")
    cell(a, "F11", "=_xlfn.F.DIST.RT(E11,B11,B12)", fmt="0.00E+00"); cell(a, "G11", "=_xlfn.F.INV.RT(0.05,B11,B12)", fmt="0.0000")
    cell(a, "H11", "=C11/C13", fmt="0.0000"); cell(a, "I11", R["rq1_anova"]["F"], BLUE, "0.000000")
    cell(a, "J11", '=IF(ABS(E11-I11)<1E-6,"OK","MISMATCH")')
    cell(a, "A12", "Error"); cell(a, "B12", "=B7-3"); cell(a, "C12", "=SUM(E4:E6)", fmt="0.000000")
    cell(a, "D12", "=C12/B12", fmt="0.0000000")
    cell(a, "A13", "Total"); cell(a, "B13", "=B7-1"); cell(a, "C13", "=C11+C12", fmt="0.000000")
    header(a, 15, ["Tukey-Kramer pair", "Difference", "q crit*", "Half-width", "CI low", "CI high",
                   "Significant?", "CI low (Python)", "Match"])
    pairs = [("Proprietary - Non-Profit", 6, 5), ("Proprietary - Government", 6, 4), ("Government - Non-Profit", 4, 5)]
    for i, (lab, gi, gj) in enumerate(pairs, start=16):
        cell(a, f"A{i}", lab); cell(a, f"B{i}", f"=C{gi}-C{gj}", fmt="0.000000")
        cell(a, f"C{i}", R["rq1_qcrit"], BLUE, "0.000000")
        cell(a, f"D{i}", f"=C{i}/SQRT(2)*SQRT($D$12*(1/B{gi}+1/B{gj}))", fmt="0.000000")
        cell(a, f"E{i}", f"=B{i}-D{i}", fmt="0.000000"); cell(a, f"F{i}", f"=B{i}+D{i}", fmt="0.000000")
        cell(a, f"G{i}", f'=IF(OR(E{i}>0,F{i}<0),"Yes","No")')
        cell(a, f"H{i}", R["rq1_tukey"][i - 16]["ci_low"], BLUE, "0.000000")
        cell(a, f"I{i}", f'=IF(ABS(E{i}-H{i})<1E-6,"OK","MISMATCH")')
    a.cell(row=20, column=1, value=(
        "* q = studentized-range critical value Q(0.05; 3, N-3) from scipy.stats.studentized_range (Excel has no "
        "such function). Tukey-Kramer half-width = (q / sqrt 2) * sqrt(MSE (1/ni + 1/nj)) [18], [20].")).font = NOTE
    widths(a, [26, 12, 12, 12, 13, 15, 13, 13, 14, 15, 10])

    # ---------------------------------------------------------------- RQ2 Welch
    t = wb.create_sheet("RQ2_Welch")
    t["A1"] = "RQ2. MSPB by emergency-services status (RQ2 sample) - formulas"
    t["A1"].font = Font(name=F, bold=True, size=12)
    header(t, 3, ["ED", "n", "Mean", "Variance s^2", "s^2/n"])
    for i, g in enumerate(["Yes", "No"], start=4):
        cr = f"{F2},1,{ED},A{i}"
        cell(t, f"A{i}", g); cell(t, f"B{i}", f"=COUNTIFS({cr})")
        cell(t, f"C{i}", f"=AVERAGEIFS({MSPB},{cr})", fmt="0.000000")
        cell(t, f"D{i}", f"=SUMPRODUCT(({F2}=1)*({ED}=A{i})*({MSPB}-C{i})^2)/(B{i}-1)", fmt="0.00000000")
        cell(t, f"E{i}", f"=D{i}/B{i}", fmt="0.00000000")
    rows = [
        ("F test: F = s^2(No) / s^2(Yes)", "=D5/D4", "0.0000", R["rq2_F"]["F"]),
        ("F test: two-sided p-value", "=2*MIN(_xlfn.F.DIST.RT(B7,B5-1,B4-1),1-_xlfn.F.DIST.RT(B7,B5-1,B4-1))", "0.00E+00", R["rq2_F"]["p"]),
        ("Welch: difference (Yes - No)", "=C4-C5", "0.000000", R["rq2_welch"]["diff"]),
        ("Welch: standard error", "=SQRT(E4+E5)", "0.000000", R["rq2_welch"]["se"]),
        ("Welch: df (Welch-Satterthwaite)", "=(E4+E5)^2/(E4^2/(B4-1)+E5^2/(B5-1))", "0.00", R["rq2_welch"]["df"]),
        ("Welch: t statistic", "=B9/B10", "0.0000", R["rq2_welch"]["t"]),
        ("Welch: two-sided p-value", "=_xlfn.T.DIST.2T(ABS(B12),B11)", "0.0000", R["rq2_welch"]["p"]),
        ("Welch: 95% CI low", "=B9-_xlfn.T.INV.2T(0.05,B11)*B10", "0.000000", R["rq2_welch"]["ci_low"]),
        ("Welch: 95% CI high", "=B9+_xlfn.T.INV.2T(0.05,B11)*B10", "0.000000", R["rq2_welch"]["ci_high"]),
        ("Cohen's d (pooled s)", "=B9/SQRT(((B4-1)*D4+(B5-1)*D5)/(B4+B5-2))", "0.0000", R["rq2_welch"]["d"]),
    ]
    header(t, 6, ["Quantity", "Formula value", "Python", "Match"])
    for i, (lab, fml, fmt, py) in enumerate(rows, start=7):
        cell(t, f"A{i}", lab); cell(t, f"B{i}", fml, fmt=fmt)
        cell(t, f"C{i}", py, BLUE, fmt)
        tol = "1E-5" if ("p-value" in lab or "CI" in lab) else TOL
        cell(t, f"D{i}", f'=IF(ABS(B{i}-C{i})<MAX({tol},1E-6*ABS(C{i})),"OK","MISMATCH")')
    t.cell(row=18, column=1, value=(
        "Excel and LibreOffice truncate the non-integer Welch df (209.97) to 209 inside T.DIST.2T and T.INV.2T, "
        "so the p-value and CI limits differ from Python (exact df) in the 6th decimal; those rows use a 1E-5 tolerance.")).font = NOTE
    widths(t, [36, 16, 16, 10, 14])

    # ---------------------------------------------------------------- RQ3 correlation
    c = wb.create_sheet("RQ3_Correlation")
    c["A1"] = "RQ3. Pearson correlation of Core_ERR and MSPB (RQ3 sample) - formulas"
    c["A1"].font = Font(name=F, bold=True, size=12)
    rows = [
        ("n", f"=COUNTIFS({F3},1)", "0", R["rq3"]["n"]),
        ("Mean Core_ERR", f"=AVERAGEIFS({CORE},{F3},1)", "0.000000", R["desc"]["Core_ERR (RQ3)|All"]["mean"]),
        ("Mean MSPB", f"=AVERAGEIFS({MSPB},{F3},1)", "0.000000", R["desc"]["MSPB (RQ3)|All"]["mean"]),
        ("Sxy", f"=SUMPRODUCT(({F3}=1)*({CORE}-B5)*({MSPB}-B6))", "0.000000", None),
        ("Sxx", f"=SUMPRODUCT(({F3}=1)*({CORE}-B5)^2)", "0.000000", None),
        ("Syy", f"=SUMPRODUCT(({F3}=1)*({MSPB}-B6)^2)", "0.000000", None),
        ("Pearson r", "=B7/SQRT(B8*B9)", "0.000000", R["rq3"]["r"]),
        ("t = r sqrt(n-2) / sqrt(1-r^2)", "=B10*SQRT(B4-2)/SQRT(1-B10^2)", "0.0000", R["rq3"]["t"]),
        ("two-sided p-value", "=_xlfn.T.DIST.2T(ABS(B11),B4-2)", "0.00E+00", R["rq3"]["p"]),
        ("Fisher z = atanh(r)", "=FISHER(B10)", "0.000000", None),
        ("95% CI low for rho", "=FISHERINV(B13-_xlfn.NORM.S.INV(0.975)/SQRT(B4-3))", "0.000000", R["rq3"]["ci_low"]),
        ("95% CI high for rho", "=FISHERINV(B13+_xlfn.NORM.S.INV(0.975)/SQRT(B4-3))", "0.000000", R["rq3"]["ci_high"]),
        ("r^2", "=B10^2", "0.0000", R["rq3"]["r2"]),
        ("Least-squares slope", "=B7/B8", "0.000000", R["rq3"]["slope"]),
    ]
    header(c, 3, ["Quantity", "Formula value", "Python", "Match"])
    for i, (lab, fml, fmt, py) in enumerate(rows, start=4):
        cell(c, f"A{i}", lab); cell(c, f"B{i}", fml, fmt=fmt)
        if py is not None:
            cell(c, f"C{i}", py, BLUE, fmt)
            tol = "1E-12" if "p-value" in lab else TOL
            cell(c, f"D{i}", f'=IF(ABS(B{i}-C{i})<MAX({tol},1E-6*ABS(C{i})),"OK","MISMATCH")')
    widths(c, [34, 16, 16, 10])

    # print layout: landscape, one page wide, so a PDF export does not cut columns
    for sh in wb.worksheets:
        sh.page_setup.orientation = "landscape"
        sh.page_setup.fitToWidth = 1
        sh.page_setup.fitToHeight = 0
        sh.sheet_properties.pageSetUpPr.fitToPage = True
        if sh.title in ("Population_Frame", "Exclusion_Log"):
            sh.print_title_rows = "1:1"
    out = OUT / "Group2_FinalReport_Workbook.xlsx"
    wb.save(out)
    print("saved", out)


build_workbook()
