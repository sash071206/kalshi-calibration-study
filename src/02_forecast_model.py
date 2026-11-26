# ==================================================================
#  KALSHI CALIBRATION STUDY - STEP 2: "Can a weather-forecast model beat the market?"
#
#  Uses the weather data you ALREADY downloaded (Drive -> kalshi_v4/raw).
#  Adds:
#   A. Kalshi market details for the 7 weather series (fast listing only):
#      temperature range of each contract + the official high it settled on
#   B. Day-ahead weather forecasts from Open-Meteo's Previous Runs API
#      ("previous_day1" = forecast made ~24h earlier, so no hindsight)
#   C. A simple model: actual high ~ Normal(forecast + bias, sigma), with bias
#      and sigma estimated ONLY from earlier days (rolling 60 days, per city)
#   D. Market vs model: Brier score, calibration, "does the model add
#      information?" regression, and an out-of-sample trading backtest
#   E. Extra robustness for the market result: slope by city and by half-year
#   F. Fixed graphs (one-per-day with small buckets hidden; spread trap at 6h)
#
#  HOW TO RUN: new Colab notebook -> paste -> Shift+Enter -> Allow Drive.
#  About 10-30 minutes. Output: Drive -> kalshi_v4/results_forecast
# ==================================================================

import os, re, time, math, json, warnings
warnings.filterwarnings("ignore")
import requests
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

OUT = "results_forecast"
for d in (OUT, "meta", "forecasts"):
    os.makedirs(d, exist_ok=True)

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
# Settlement stations used by Kalshi's daily-high markets (NWS climate report).
# ASSUMPTION - verify on each market's rules page on kalshi.com.
CITIES = {
    "KXHIGHNY":   ("New York (Central Park)", 40.7790, -73.9692, "America/New_York"),
    "KXHIGHCHI":  ("Chicago (Midway)",        41.7861, -87.7524, "America/Chicago"),
    "KXHIGHMIA":  ("Miami (Intl Airport)",    25.7881, -80.3169, "America/New_York"),
    "KXHIGHLAX":  ("Los Angeles (LAX)",       33.9382, -118.3866, "America/Los_Angeles"),
    "KXHIGHAUS":  ("Austin (Bergstrom)",      30.1830, -97.6799, "America/Chicago"),
    "KXHIGHDEN":  ("Denver (Intl Airport)",   39.8466, -104.6562, "America/Denver"),
    "KXHIGHPHIL": ("Philadelphia (Intl)",     39.8733, -75.2268, "America/New_York"),
}
MAIN_H, MAX_SPREAD = 24, 10
WINDOW, MIN_HIST, SIGMA_FLOOR = 60, 20, 1.0
THRESHOLDS = [0, 2, 5, 10]          # cents of expected edge required to trade
N_BOOT = 1000
RNG = np.random.default_rng(7)


def get_json(url, params=None, tries=6):
    for a in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
        except requests.RequestException:
            time.sleep(2 + 2 * a); continue
        if r.status_code == 429:
            time.sleep(5 + 5 * a); continue
        if r.status_code in (400, 404):
            return {"_error": r.status_code, "_text": r.text[:300]}
        r.raise_for_status()
        return r.json()
    return {}

def fee_rounded(p):   return math.ceil(round(7 * (p / 100) * (1 - p / 100), 6))
def fee_unrounded(p): return 7 * (p / 100) * (1 - p / 100)


# ---------------- A. market details (range + settled value) ----------------
print("A. market details for weather series")
def parse_range(m):
    """Return (lo, hi) as inclusive whole degrees; None = open-ended."""
    txt = (m.get("yes_sub_title") or m.get("subtitle") or "").replace("º", "°")
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", txt)]
    t = txt.lower()
    if len(nums) >= 2 and ("to" in t or "-" in t or "between" in t):
        return math.ceil(nums[0]), math.floor(nums[1])
    if len(nums) == 1:
        x = nums[0]
        if "below" in t or "or less" in t or "≤" in t:  return None, math.floor(x)
        if "above" in t or "or more" in t or "≥" in t:  return math.ceil(x), None
        if "<" in t:  return None, math.ceil(x) - 1
        if ">" in t:  return math.floor(x) + 1, None
    # fallback: strike fields
    st, fl, cp = m.get("strike_type"), m.get("floor_strike"), m.get("cap_strike")
    try:
        if st == "between" and fl is not None and cp is not None:
            return math.ceil(float(fl)), math.floor(float(cp))
        if st in ("greater", "greater_or_equal") and fl is not None:
            return (math.floor(float(fl)) + 1 if st == "greater" else math.ceil(float(fl))), None
        if st in ("less", "less_or_equal") and cp is not None:
            return None, (math.ceil(float(cp)) - 1 if st == "less" else math.floor(float(cp)))
    except (TypeError, ValueError):
        pass
    return None, None

for series in CITIES:
    path = f"meta/{series}.csv"
    if os.path.exists(path) and os.path.getsize(path) > 50:
        print(f"  {series}: already saved"); continue
    rows = {}
    for ep, extra in (("markets", {"status": "settled"}), ("historical/markets", {})):
        cursor = None
        for _ in range(100):
            p = {"series_ticker": series, "limit": 1000, **extra}
            if cursor: p["cursor"] = cursor
            d = get_json(f"{KALSHI}/{ep}", p)
            batch = d.get("markets", [])
            mine = [m for m in batch if m.get("ticker", "").startswith(series + "-")]
            for m in mine:
                lo, hi = parse_range(m)
                rows[m["ticker"]] = {
                    "ticker": m["ticker"], "subtitle": m.get("yes_sub_title"),
                    "lo": lo, "hi": hi, "result": m.get("result"),
                    "settled_value": m.get("expiration_value"),
                    "strike_type": m.get("strike_type"),
                    "floor_strike": m.get("floor_strike"), "cap_strike": m.get("cap_strike")}
            if batch and not mine: break
            cursor = d.get("cursor")
            if not cursor or not batch: break
    pd.DataFrame(rows.values()).to_csv(path, index=False)
    print(f"  {series}: {len(rows)} markets")
meta = pd.concat([pd.read_csv(f"meta/{s}.csv") for s in CITIES], ignore_index=True)
meta["settled_value"] = pd.to_numeric(meta["settled_value"], errors="coerce")


# ---------------- B. day-ahead forecasts ----------------
print("\nB. day-ahead forecasts (Open-Meteo Previous Runs API)")
HOSTS = ["https://previous-runs-api.open-meteo.com/v1/forecast",
         "https://historical-forecast-api.open-meteo.com/v1/forecast"]
VARS = "temperature_2m_previous_day1,temperature_2m_previous_day2"

def event_date(ev):
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})", str(ev))
    if not m: return None
    try:
        return datetime.strptime(m.group(1) + m.group(2) + m.group(3), "%y%b%d").date()
    except ValueError:
        return None

raw_files = [f for f in os.listdir("raw") if f.endswith(".csv")]
raw = pd.concat([pd.read_csv(f"raw/{f}") for f in raw_files], ignore_index=True)
wx_raw = raw[raw["topic"] == "weather"].copy()
wx_raw["date"] = wx_raw["event"].map(event_date)

for series, (name, lat, lon, tz) in CITIES.items():
    path = f"forecasts/{series}.csv"
    if os.path.exists(path) and os.path.getsize(path) > 50:
        print(f"  {series}: already saved"); continue
    dates = wx_raw.loc[wx_raw["series"] == series, "date"].dropna()
    start, end = dates.min() - timedelta(days=2), dates.max()
    frames, host_used = [], None
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=89), end)
        params = {"latitude": lat, "longitude": lon, "hourly": VARS,
                  "temperature_unit": "fahrenheit", "timezone": tz,
                  "start_date": str(chunk_start), "end_date": str(chunk_end)}
        d = {}
        for host in ([host_used] if host_used else HOSTS):
            d = get_json(host, params)
            if "hourly" in d and d["hourly"].get("temperature_2m_previous_day1") is not None:
                host_used = host; break
        if "hourly" in d:
            frames.append(pd.DataFrame(d["hourly"]))
        else:
            print(f"    !! no forecast for {chunk_start}..{chunk_end}: {json.dumps(d)[:300]}")
        chunk_start = chunk_end + timedelta(days=1)
        time.sleep(0.5)
    if not frames:
        print(f"  {series}: FAILED - see the message above"); continue
    h = pd.concat(frames, ignore_index=True)
    h["date"] = pd.to_datetime(h["time"]).dt.date
    g = h.groupby("date")
    daily = pd.DataFrame({
        "f1": g["temperature_2m_previous_day1"].max(),
        "f1_hours": g["temperature_2m_previous_day1"].count(),
        "f2": g["temperature_2m_previous_day2"].max(),
        "f2_hours": g["temperature_2m_previous_day2"].count()}).reset_index()
    daily.loc[daily["f1_hours"] < 20, "f1"] = np.nan
    daily.loc[daily["f2_hours"] < 20, "f2"] = np.nan
    daily["series"] = series
    daily.to_csv(path, index=False)
    print(f"  {series}: {daily['f1'].notna().sum()} days with day-ahead forecast "
          f"({daily['date'].min()} to {daily['date'].max()}) via {host_used.split('//')[1].split('/')[0]}")
fc = pd.concat([pd.read_csv(f"forecasts/{s}.csv") for s in CITIES
                if os.path.exists(f"forecasts/{s}.csv")], ignore_index=True)
fc["date"] = pd.to_datetime(fc["date"]).dt.date


# ---------------- C. build dataset + model ----------------
print("\nC. data checks")
wx = wx_raw[(wx_raw["horizon_h"] == MAIN_H)].copy()
wx["mid"] = (wx["bid"] + wx["ask"]) / 2
wx["spread"] = wx["ask"] - wx["bid"]
wx = wx[(wx["spread"] <= MAX_SPREAD) & ~((wx["bid"] <= 0) & (wx["ask"] >= 100))]
wx = wx.merge(meta[["ticker", "lo", "hi", "settled_value", "subtitle"]], on="ticker", how="left")
wx = wx.merge(fc[["series", "date", "f1", "f2"]], on=["series", "date"], how="left")
wx["cluster"] = "weather|" + wx["date"].astype(str)

has_range = wx["lo"].notna() | wx["hi"].notna()
print(f"  contracts at {MAIN_H}h (tight quotes): {len(wx)} | with parsed range: {has_range.mean():.1%}")
lo = wx["lo"].fillna(-1e9); hi = wx["hi"].fillna(1e9)
sv = wx["settled_value"]
chk = sv.notna() & has_range
inside = (sv >= lo) & (sv <= hi)
print(f"  range check (settled value inside range <=> YES): "
      f"{(inside[chk].astype(int) == wx.loc[chk, 'came_true']).mean():.1%}  (should be ~100%)")
print("  examples:", wx.loc[has_range, "subtitle"].drop_duplicates().head(4).tolist())

# one row per city-day: forecast error = official high - forecast
days = wx.dropna(subset=["settled_value"]).groupby(["series", "date"]).agg(
    actual=("settled_value", "first"), f1=("f1", "first"), f2=("f2", "first")).reset_index()
days["err1"] = days["actual"] - days["f1"]
days["err2"] = days["actual"] - days["f2"]
acc = days.groupby("series").agg(days=("date", "count"),
                                 bias_f1=("err1", "mean"), mae_f1=("err1", lambda e: e.abs().mean()),
                                 mae_f2=("err2", lambda e: e.abs().mean())).round(2)
print("\n  forecast accuracy (degrees F; bias = actual - forecast):")
print(acc.to_string())
acc.to_csv(f"{OUT}/00_forecast_accuracy.csv")

# rolling bias/sigma from STRICTLY EARLIER days (dates <= D-2: D-1's official
# high is not published yet when the 24h-before price is observed)
parts = []
for s, g in days.sort_values("date").groupby("series"):
    g = g.set_index(pd.to_datetime(g["date"])).sort_index()
    e = g["err1"]
    mu = e.rolling(f"{WINDOW}D", min_periods=MIN_HIST).mean()
    sd = e.rolling(f"{WINDOW}D", min_periods=MIN_HIST).std()
    g["mu"] = mu.shift(freq="2D").reindex(g.index, method="ffill")
    g["sigma"] = sd.shift(freq="2D").reindex(g.index, method="ffill").clip(lower=SIGMA_FLOOR)
    parts.append(g.reset_index(drop=True)[["series", "date", "mu", "sigma"]])
wx = wx.merge(pd.concat(parts), on=["series", "date"], how="left")

def norm_cdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def model_prob(r):
    if pd.isna(r["f1"]) or pd.isna(r["mu"]) or (pd.isna(r["lo"]) and pd.isna(r["hi"])):
        return np.nan
    m, s = r["f1"] + r["mu"], r["sigma"]
    up = 1.0 if pd.isna(r["hi"]) else norm_cdf((r["hi"] + 0.5 - m) / s)
    dn = 0.0 if pd.isna(r["lo"]) else norm_cdf((r["lo"] - 0.5 - m) / s)
    return min(max(up - dn, 0.0), 1.0)
wx["p_model"] = wx.apply(model_prob, axis=1)
wx["p_mkt"] = wx["mid"] / 100
ev = wx.dropna(subset=["p_model"]).copy()
ev["half"] = np.where(pd.to_datetime(ev["date"]) <= pd.to_datetime(ev["date"]).quantile(.5), "first", "second")
print(f"\n  contracts with BOTH a market price and a model price: {len(ev)} on {ev['cluster'].nunique()} days")
ev.to_csv(f"{OUT}/data_market_vs_model.csv", index=False)


# ---------------- D. market vs model ----------------
print("\nD1. accuracy (lower is better)")
clip = lambda p: np.clip(p, 0.005, 0.995)
def brier(p, y): return float(np.mean((p - y) ** 2))
def logloss(p, y): p = clip(p); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
rows = []
for name, d in [("ALL", ev)] + [(f"half={h}", g) for h, g in ev.groupby("half")] + \
               [(CITIES[s][0], g) for s, g in ev.groupby("series")]:
    y = d["came_true"].to_numpy()
    rows.append({"sample": name, "n": len(d),
                 "brier_market": brier(d["p_mkt"], y), "brier_model": brier(d["p_model"], y),
                 "logloss_market": logloss(d["p_mkt"], y), "logloss_model": logloss(d["p_model"], y)})
acc_tab = pd.DataFrame(rows).round(4)
acc_tab["better"] = np.where(acc_tab["brier_market"] < acc_tab["brier_model"], "market", "model")
print(acc_tab.to_string(index=False)); acc_tab.to_csv(f"{OUT}/01_accuracy_market_vs_model.csv", index=False)

print("\nD2. does the model add information beyond the market price?")
import statsmodels.api as sm
lg = lambda p: np.log(clip(p) / (1 - clip(p)))
X = sm.add_constant(pd.DataFrame({"logit_market": lg(ev["p_mkt"]), "logit_model": lg(ev["p_model"])}))
reg = sm.GLM(ev["came_true"], X, family=sm.families.Binomial()).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(ev["cluster"])[0]})
enc = pd.DataFrame({"coef": reg.params, "se": reg.bse, "z": reg.tvalues}).round(3)
print(enc.to_string())
print("  logit_model z > ~2 -> the forecast model contains information the market price is missing")
# blend fitted on first half, tested on second half
tr, te = ev[ev["half"] == "first"], ev[ev["half"] == "second"]
Xtr = sm.add_constant(pd.DataFrame({"m": lg(tr["p_mkt"]), "f": lg(tr["p_model"])}))
Xte = sm.add_constant(pd.DataFrame({"m": lg(te["p_mkt"]), "f": lg(te["p_model"])}))
blend = sm.GLM(tr["came_true"], Xtr, family=sm.families.Binomial()).fit()
p_blend = blend.predict(Xte)
yte = te["came_true"].to_numpy()
oos = pd.DataFrame([{"test sample": "second half", "n": len(te),
                     "brier_market": brier(te["p_mkt"], yte), "brier_model": brier(te["p_model"], yte),
                     "brier_blend": brier(p_blend, yte)}]).round(4)
print("\n  out-of-sample blend (weights learned on first half only):")
print(oos.to_string(index=False))
open(f"{OUT}/02_information_test.txt", "w").write(
    "came_true ~ logit(market) + logit(model), clustered by day\n" + enc.to_string() +
    "\n\nOut-of-sample blend:\n" + oos.to_string(index=False) +
    f"\nblend weights (first half): {blend.params.round(3).to_dict()}\n")

print("\nD3. trading backtest: trade only when model edge after costs > threshold")
def t_stat(x, cl):
    s = pd.Series(x.to_numpy(), index=cl.to_numpy()).groupby(level=0).sum()
    return np.nan if len(s) < 3 or s.std() == 0 else s.mean() / (s.std() / np.sqrt(len(s)))
bt_rows, trades_keep = [], None
for feename, fee in (("rounded", fee_rounded), ("unrounded", fee_unrounded)):
    e_yes = 100 * ev["p_model"] - ev["ask"] - ev["ask"].apply(fee)
    no_cost = 100 - ev["bid"]
    e_no = 100 * (1 - ev["p_model"]) - no_cost - no_cost.apply(fee)
    side = np.where(e_yes >= e_no, "yes", "no")
    edge = np.maximum(e_yes, e_no)
    pnl = np.where(side == "yes",
                   100 * ev["came_true"] - ev["ask"] - ev["ask"].apply(fee),
                   100 * (1 - ev["came_true"]) - no_cost - no_cost.apply(fee))
    tr_all = ev.assign(side=side, edge=edge, pnl=pnl)
    for th in THRESHOLDS:
        for half in ("ALL", "first", "second"):
            t = tr_all[(tr_all["edge"] > th) & ((tr_all["half"] == half) | (half == "ALL"))]
            if not len(t): continue
            bt_rows.append({"fee": feename, "min_edge_c": th, "sample": half, "trades": len(t),
                            "days": t["cluster"].nunique(), "share_yes": (t["side"] == "yes").mean(),
                            "avg_pnl_c": t["pnl"].mean(), "total_pnl_$": t["pnl"].sum() / 100,
                            "win_rate": (t["pnl"] > 0).mean(), "t_by_day": t_stat(t["pnl"], t["cluster"])})
    if feename == "rounded":
        trades_keep = tr_all
bt = pd.DataFrame(bt_rows).round(3)
print(bt.to_string(index=False)); bt.to_csv(f"{OUT}/03_model_backtest.csv", index=False)
print("  A real edge: avg_pnl > 0 in BOTH halves, t_by_day above ~2, with both fee versions.")


# ---------------- E. robustness of the market result ----------------
print("\nE. market calibration slope b by city and by half-year (b>1 = longshots overpriced)")
def slope(d):
    p = clip(d["mid"] / 100); X = sm.add_constant(np.log(p / (1 - p)))
    r = sm.GLM(d["came_true"], X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["cluster"])[0]})
    return r.params.iloc[1], r.bse.iloc[1]
rob = []
for s, g in wx.groupby("series"):
    b, se = slope(g); rob.append({"group": CITIES[s][0], "n": len(g), "b": b, "se": se})
wx["period"] = pd.to_datetime(wx["date"]).dt.year.astype(str) + "-H" + \
               np.where(pd.to_datetime(wx["date"]).dt.month <= 6, "1", "2")
for per, g in wx.groupby("period"):
    if g["cluster"].nunique() >= 30:
        b, se = slope(g); rob.append({"group": per, "n": len(g), "b": b, "se": se})
rob = pd.DataFrame(rob); rob["z_vs_1"] = (rob["b"] - 1) / rob["se"]
rob = rob.round(3); print(rob.to_string(index=False)); rob.to_csv(f"{OUT}/04_slope_by_city_and_period.csv", index=False)


# ---------------- F. graphs ----------------
import matplotlib.pyplot as plt
BINS = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
def calib(d, pcol="mid", boot=True, min_n=10):
    d = d.copy(); d["pc"] = d[pcol] * (100 if d[pcol].max() <= 1 else 1)
    d["bucket"] = pd.cut(d["pc"], bins=BINS, include_lowest=True)
    t = d.groupby("bucket", observed=True).agg(n=("came_true", "size"), avg=("pc", "mean"),
                                               true=("came_true", lambda s: 100 * s.mean()))
    if boot:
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
def draw(ax, t, label, **kw):
    yerr = [(t["true"] - t["lo"]).clip(lower=0), (t["hi"] - t["true"]).clip(lower=0)] if "lo" in t else None
    ax.errorbar(t["avg"], t["true"], yerr=yerr, fmt="o-", capsize=3, label=label, **kw)
def setup(ax, title, xl="Price / probability (cents)"):
    ax.plot([0, 100], [0, 100], "--", color="gray", label="perfect calibration")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(alpha=.3)
    ax.set_xlabel(xl); ax.set_ylabel("Resolved YES (%)"); ax.set_title(title)

one = wx.groupby("cluster").sample(n=1, random_state=42)
fig, ax = plt.subplots(figsize=(6.5, 6.5)); setup(ax, "Robustness: one random contract per day", "Market price 24h before close (cents)")
draw(ax, calib(wx), "all contracts"); draw(ax, calib(one), "one per day (buckets with n>=10)")
ax.legend(); fig.savefig(f"{OUT}/fig3_one_per_day.png", dpi=200, bbox_inches="tight")

r6 = wx_raw[(wx_raw["horizon_h"] == 6)].copy()
r6["mid"] = (r6["bid"] + r6["ask"]) / 2; r6["spread"] = r6["ask"] - r6["bid"]
r6["cluster"] = "weather|" + r6["date"].astype(str)
r6 = r6[~((r6["bid"] <= 0) & (r6["ask"] >= 100))]
fig, ax = plt.subplots(figsize=(6.5, 6.5)); setup(ax, "Measurement trap: wide-quote midpoints (6h before close)", "Quote midpoint 6h before close (cents)")
draw(ax, calib(r6, boot=False), f"all quotes (n={len(r6)})")
draw(ax, calib(r6[r6["spread"] <= MAX_SPREAD]), f"spread <= {MAX_SPREAD}c (n={(r6['spread'] <= MAX_SPREAD).sum()})")
ax.legend(); fig.savefig(f"{OUT}/fig4_spread_trap_6h.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6.5, 6.5)); setup(ax, "Market vs forecast model (24h ahead)")
draw(ax, calib(ev, "mid"), "Kalshi market"); draw(ax, calib(ev, "p_model"), "forecast model")
ax.legend(); fig.savefig(f"{OUT}/fig5_market_vs_model.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(8, 4.5))
for th in (2, 5, 10):
    t = trades_keep[trades_keep["edge"] > th].sort_values("date")
    if len(t):
        cum = t.groupby("date")["pnl"].sum().cumsum() / 100
        ax.plot(pd.to_datetime(cum.index), cum.values, label=f"edge > {th}c ({len(t)} trades)")
ax.axhline(0, color="gray", lw=1); ax.set_ylabel("Cumulative P&L ($, 1 contract per trade)")
ax.set_title("Model-based trading after fees (out-of-sample, rounded fees)"); ax.legend(); ax.grid(alpha=.3)
fig.savefig(f"{OUT}/fig6_cumulative_pnl.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(7, 4.5))
rc = rob[~rob["group"].str.match(r"^\d{4}-H")]
ax.errorbar(rc["b"], range(len(rc)), xerr=1.96 * rc["se"], fmt="o", capsize=3)
ax.axvline(1, color="gray", ls="--", label="b = 1 (perfectly calibrated)")
ax.set_yticks(range(len(rc))); ax.set_yticklabels(rc["group"])
ax.set_xlabel("Calibration slope b (95% CI, clustered by day)"); ax.set_title("Longshot bias by city")
ax.legend(); ax.grid(alpha=.3); fig.savefig(f"{OUT}/fig7_slope_by_city.png", dpi=200, bbox_inches="tight")
plt.show()

print("\nDONE. Tables and graphs are in Drive -> kalshi_v4 -> results_forecast.")
