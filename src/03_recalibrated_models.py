# ==================================================================
#  KALSHI CALIBRATION STUDY - STEP 3: fairer forecast models (recalibrated)
#
#  Step 2 showed the simple bell-curve model was far too confident.
#  Here we build better-calibrated models, using ONLY past data:
#    M1  normal model from Step 2 (for reference)
#    M2  "empirical" model: uses the actual distribution of this city's
#        forecast errors over the previous 90 days (no bell-curve assumption)
#    M1c, M2c  the same models after Platt recalibration, refitted every
#        month on contracts that had already settled (strictly earlier days)
#  Then: accuracy vs market, "does it add information?", out-of-sample
#  blend, and the fee-adjusted trading backtest - for every model.
#
#  Needs NO new downloads. Run AFTER 02_forecast_model.py.
#  Paste into Colab -> Shift+Enter -> Allow Drive. About 2-5 minutes.
#  Output: Drive -> kalshi_v4 -> results_recalibrated
# ==================================================================

import os, re, math, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

try:
    from google.colab import drive
    drive.mount("/content/drive")
    os.chdir("/content/drive/MyDrive/kalshi_v4")
    print("Working in Google Drive -> MyDrive/kalshi_v4\n")
except ImportError:
    pass

OUT = "results_recalibrated"; os.makedirs(OUT, exist_ok=True)
CITY = {"KXHIGHNY": "New York", "KXHIGHCHI": "Chicago", "KXHIGHMIA": "Miami",
        "KXHIGHLAX": "Los Angeles", "KXHIGHAUS": "Austin", "KXHIGHDEN": "Denver",
        "KXHIGHPHIL": "Philadelphia"}
EMP_WINDOW, EMP_MIN, KERNEL_BW = 90, 30, 1.0      # days, min errors, degrees F
PLATT_MIN_DAYS = 60
THRESHOLDS = [0, 2, 5, 10]
N_BOOT = 1000
RNG = np.random.default_rng(11)

def event_date(s):
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})", str(s))
    try:
        return datetime.strptime("".join(m.groups()), "%y%b%d").date() if m else None
    except ValueError:
        return None

# ---------------- data ----------------
ev = pd.read_csv("results_forecast/data_market_vs_model.csv")
ev["date"] = pd.to_datetime(ev["date"]).dt.date
print(f"contracts with market + model prices: {len(ev)}")

meta = pd.concat([pd.read_csv(f"meta/{s}.csv").assign(series=s) for s in CITY], ignore_index=True)
meta["date"] = meta["ticker"].map(event_date)
meta["settled_value"] = pd.to_numeric(meta["settled_value"], errors="coerce")
fc = pd.concat([pd.read_csv(f"forecasts/{s}.csv") for s in CITY], ignore_index=True)
fc["date"] = pd.to_datetime(fc["date"]).dt.date
days = (meta.dropna(subset=["settled_value", "date"])
        .groupby(["series", "date"])["settled_value"].first().reset_index()
        .merge(fc[["series", "date", "f1"]], on=["series", "date"], how="inner"))
days["err"] = days["settled_value"] - days["f1"]
days = days.dropna(subset=["err"])
print(f"city-days with a known forecast error: {len(days)}")

# ---------------- M2: empirical error model ----------------
def norm_cdf(x): return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2)))
err_by_city = {s: g.set_index("date")["err"].sort_index() for s, g in days.groupby("series")}

def emp_prob(series, date, f1, lo, hi):
    e = err_by_city.get(series)
    if e is None or pd.isna(f1): return np.nan
    start, end = date - timedelta(days=EMP_WINDOW + 1), date - timedelta(days=2)
    past = e[(e.index >= start) & (e.index <= end)].to_numpy()
    if len(past) < EMP_MIN: return np.nan
    t = f1 + past                                  # possible actual highs
    up = np.ones_like(t) if pd.isna(hi) else norm_cdf((hi + 0.5 - t) / KERNEL_BW)
    dn = np.zeros_like(t) if pd.isna(lo) else norm_cdf((lo - 0.5 - t) / KERNEL_BW)
    return float(np.clip(np.mean(up - dn), 0, 1))

ev["p_m1"] = ev["p_model"]
ev["p_m2"] = [emp_prob(s, d, f, l, h) for s, d, f, l, h in
              zip(ev["series"], ev["date"], ev["f1"], ev["lo"], ev["hi"])]

# ---------------- Platt recalibration, refitted monthly on past data ----------------
import statsmodels.api as sm
clip = lambda p: np.clip(p, 0.005, 0.995)
lg = lambda p: np.log(clip(p) / (1 - clip(p)))
ev["month"] = pd.to_datetime(ev["date"]).dt.to_period("M")
first_day = min(ev["date"])
for src in ("m1", "m2"):
    out = pd.Series(np.nan, index=ev.index)
    for mon in sorted(ev["month"].unique()):
        cutoff = mon.start_time.date() - timedelta(days=2)
        train = ev[(ev["date"] <= cutoff) & ev[f"p_{src}"].notna()]
        if (cutoff - first_day).days < PLATT_MIN_DAYS or train["came_true"].nunique() < 2:
            continue
        fit = sm.GLM(train["came_true"], sm.add_constant(lg(train[f"p_{src}"])),
                     family=sm.families.Binomial()).fit()
        idx = ev.index[(ev["month"] == mon) & ev[f"p_{src}"].notna()]
        out.loc[idx] = fit.predict(sm.add_constant(lg(ev.loc[idx, f"p_{src}"]), has_constant="add"))
    ev[f"p_{src}c"] = out

MODELS = {"p_m1": "M1 normal", "p_m2": "M2 empirical", "p_m1c": "M1 recalibrated",
          "p_m2c": "M2 recalibrated"}
# compare all models on the SAME contracts (where every model has a price)
cmp = ev.dropna(subset=list(MODELS)).copy()
cmp["half"] = np.where(pd.to_datetime(cmp["date"]) <= pd.to_datetime(cmp["date"]).quantile(.5),
                       "first", "second")
print(f"contracts where all 4 models have a price: {len(cmp)} on {cmp['cluster'].nunique()} days "
      f"({min(cmp['date'])} to {max(cmp['date'])})\n")
cmp.to_csv(f"{OUT}/data_all_models.csv", index=False)

# ---------------- 1. accuracy ----------------
def brier(p, y): return float(np.mean((np.asarray(p) - y) ** 2))
def logloss(p, y): p = clip(np.asarray(p)); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
rows = []
for name, d in [("ALL", cmp)] + [(f"half={h}", g) for h, g in cmp.groupby("half")]:
    y = d["came_true"].to_numpy()
    r = {"sample": name, "n": len(d), "market": brier(d["p_mkt"], y)}
    for c, lab in MODELS.items(): r[lab] = brier(d[c], y)
    rows.append(r)
acc = pd.DataFrame(rows).round(4)
print("1. BRIER SCORE (lower is better)"); print(acc.to_string(index=False))
rows = []
for name, d in [("ALL", cmp)] + [(f"half={h}", g) for h, g in cmp.groupby("half")]:
    y = d["came_true"].to_numpy()
    r = {"sample": name, "market": logloss(d["p_mkt"], y)}
    for c, lab in MODELS.items(): r[lab] = logloss(d[c], y)
    rows.append(r)
ll = pd.DataFrame(rows).round(4)
print("\n   LOG LOSS (lower is better)"); print(ll.to_string(index=False))
city_rows = []
for s, g in cmp.groupby("series"):
    y = g["came_true"].to_numpy()
    city_rows.append({"city": CITY[s], "n": len(g), "market": brier(g["p_mkt"], y),
                      "best model (M2 recal.)": brier(g["p_m2c"], y)})
cty = pd.DataFrame(city_rows).round(4)
cty["better"] = np.where(cty["market"] <= cty["best model (M2 recal.)"], "market", "model")
print("\n   by city:"); print(cty.to_string(index=False))
pd.concat([acc.assign(metric="brier"), ll.assign(metric="logloss")]).to_csv(f"{OUT}/01_accuracy.csv", index=False)
cty.to_csv(f"{OUT}/01b_accuracy_by_city.csv", index=False)

# ---------------- 2. information test + out-of-sample blend ----------------
print("\n2. DOES EACH MODEL ADD INFORMATION BEYOND THE MARKET? (clustered by day)")
info, tr, te = [], cmp[cmp["half"] == "first"], cmp[cmp["half"] == "second"]
yte = te["came_true"].to_numpy()
for c, lab in MODELS.items():
    X = sm.add_constant(pd.DataFrame({"mkt": lg(cmp["p_mkt"]), "mod": lg(cmp[c])}))
    r = sm.GLM(cmp["came_true"], X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(cmp["cluster"])[0]})
    Xtr = sm.add_constant(pd.DataFrame({"mkt": lg(tr["p_mkt"]), "mod": lg(tr[c])}))
    Xte = sm.add_constant(pd.DataFrame({"mkt": lg(te["p_mkt"]), "mod": lg(te[c])}))
    b = sm.GLM(tr["came_true"], Xtr, family=sm.families.Binomial()).fit()
    pb = b.predict(Xte)
    gain = brier(te["p_mkt"], yte) - brier(pb, yte)
    # bootstrap the gain by day, to see if it is more than noise
    cl, cls = pd.factorize(te["cluster"])
    dm = (te["p_mkt"].to_numpy() - yte) ** 2 - (pb.to_numpy() - yte) ** 2
    sums = np.bincount(cl, weights=dm); cnts = np.bincount(cl)
    W = RNG.multinomial(len(cls), np.full(len(cls), 1 / len(cls)), size=N_BOOT)
    boot = (W @ sums) / (W @ cnts)
    info.append({"model": lab, "coef_market": r.params["mkt"], "coef_model": r.params["mod"],
                 "z_model": r.tvalues["mod"], "oos_brier_market": brier(te["p_mkt"], yte),
                 "oos_brier_blend": brier(pb, yte), "gain_pct": 100 * gain / brier(te["p_mkt"], yte),
                 "gain_abs": gain,
                 "gain_95ci_low": np.quantile(boot, .025), "gain_95ci_high": np.quantile(boot, .975)})
info = pd.DataFrame(info)
print(info.round(4).to_string(index=False))
print("   z_model > ~2: model has extra information. gain CI above 0: blend beats market out-of-sample.")
info.round(5).to_csv(f"{OUT}/02_information_test.csv", index=False)

# ---------------- 3. trading backtest ----------------
print("\n3. TRADING BACKTEST (cents per contract after fees; trade when model edge > threshold)")
def fee_r(p): return math.ceil(round(7 * (p / 100) * (1 - p / 100), 6))
def fee_u(p): return 7 * (p / 100) * (1 - p / 100)
def t_by_day(pnl, cl):
    s = pd.Series(pnl, index=cl).groupby(level=0).sum()
    return np.nan if len(s) < 3 or s.std() == 0 else s.mean() / (s.std() / np.sqrt(len(s)))
bt, keep = [], {}
for c, lab in MODELS.items():
    for fname, fee in (("rounded", fee_r), ("unrounded", fee_u)):
        no_cost = 100 - cmp["bid"]
        e_yes = 100 * cmp[c] - cmp["ask"] - cmp["ask"].apply(fee)
        e_no = 100 * (1 - cmp[c]) - no_cost - no_cost.apply(fee)
        yes = e_yes >= e_no
        edge = np.where(yes, e_yes, e_no)
        pnl = np.where(yes, 100 * cmp["came_true"] - cmp["ask"] - cmp["ask"].apply(fee),
                       100 * (1 - cmp["came_true"]) - no_cost - no_cost.apply(fee))
        if fname == "rounded": keep[lab] = (edge, pnl)
        for th in THRESHOLDS:
            for half in ("ALL", "first", "second"):
                m = (edge > th) & ((cmp["half"] == half) | (half == "ALL")).to_numpy()
                if m.sum() == 0: continue
                bt.append({"model": lab, "fee": fname, "min_edge_c": th, "sample": half,
                           "trades": int(m.sum()), "avg_pnl_c": pnl[m].mean(),
                           "total_$": pnl[m].sum() / 100, "win_rate": (pnl[m] > 0).mean(),
                           "t_by_day": t_by_day(pnl[m], cmp["cluster"].to_numpy()[m])})
bt = pd.DataFrame(bt).round(3)
bt.to_csv(f"{OUT}/03_backtest_all_models.csv", index=False)
show = bt[(bt["fee"] == "rounded") & (bt["sample"] == "ALL")]
print(show.drop(columns=["fee", "sample"]).to_string(index=False))
best = bt[(bt["sample"] != "ALL")].groupby(["model", "fee", "min_edge_c"]).agg(
    halves_positive=("avg_pnl_c", lambda x: int((x > 0).sum())),
    min_t=("t_by_day", "min")).reset_index()
cand = best[(best["halves_positive"] == 2) & (best["min_t"] > 2)]
print("\n   settings that made money in BOTH halves with t > 2:",
      "NONE" if cand.empty else "\n" + cand.to_string(index=False))

# ---------------- 4. graphs ----------------
import matplotlib.pyplot as plt
BINS = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
def calib(d, col, min_n=20):
    d = d.assign(pc=100 * d[col]); d["bucket"] = pd.cut(d["pc"], BINS, include_lowest=True)
    t = d.groupby("bucket", observed=True).agg(n=("came_true", "size"), avg=("pc", "mean"),
                                               true=("came_true", lambda s: 100 * s.mean()))
    cl, cls = pd.factorize(d["cluster"]); bc = d["bucket"].cat.codes.to_numpy()
    nb = len(d["bucket"].cat.categories)
    Y = np.zeros((len(cls), nb)); C = np.zeros((len(cls), nb))
    np.add.at(Y, (cl, bc), d["came_true"].to_numpy()); np.add.at(C, (cl, bc), 1)
    W = RNG.multinomial(len(cls), np.full(len(cls), 1 / len(cls)), size=N_BOOT)
    with np.errstate(invalid="ignore", divide="ignore"): S = 100 * (W @ Y) / (W @ C)
    cats = d["bucket"].cat.categories
    t["lo"] = pd.Series(np.nanquantile(S, .025, 0), index=cats).reindex(t.index)
    t["hi"] = pd.Series(np.nanquantile(S, .975, 0), index=cats).reindex(t.index)
    return t[t["n"] >= min_n]

fig, ax = plt.subplots(figsize=(6.8, 6.8))
ax.plot([0, 100], [0, 100], "--", color="gray", label="perfect calibration")
for col, lab in (("p_mkt", "Kalshi market"), ("p_m1", "M1 normal (Step 2)"),
                 ("p_m2c", "M2 empirical, recalibrated")):
    t = calib(cmp, col)
    ax.errorbar(t["avg"], t["true"], yerr=[(t["true"] - t["lo"]).clip(lower=0), (t["hi"] - t["true"]).clip(lower=0)],
                fmt="o-", capsize=3, label=lab)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(alpha=.3); ax.legend()
ax.set_xlabel("Price / model probability (cents)"); ax.set_ylabel("Resolved YES (%)")
ax.set_title("Market vs forecast models, 24h ahead")
fig.savefig(f"{OUT}/fig8_market_vs_models.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(8, 4.5))
dates = pd.to_datetime(cmp["date"]).to_numpy()
for lab in ("M1 normal", "M2 recalibrated"):
    edge, pnl = keep[lab]
    for th in (5,):
        m = edge > th
        s = pd.Series(pnl[m], index=dates[m]).groupby(level=0).sum().sort_index().cumsum() / 100
        ax.plot(s.index, s.values, label=f"{lab}, edge > {th}c ({m.sum()} trades)")
ax.axhline(0, color="gray", lw=1); ax.grid(alpha=.3); ax.legend()
ax.set_ylabel("Cumulative P&L ($, 1 contract/trade)")
ax.set_title("Trading on the forecast model, after fees (rounded)")
fig.savefig(f"{OUT}/fig9_pnl_models.png", dpi=200, bbox_inches="tight")
plt.show()

print("\nDONE. Tables and graphs are in Drive -> kalshi_v4 -> results_recalibrated.")
