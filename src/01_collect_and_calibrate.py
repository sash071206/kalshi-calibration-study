# ==================================================================
#  KALSHI CALIBRATION STUDY  -  STEP 1: collect prices and measure calibration
#
#  Focus: daily temperature markets (7 US cities); other topics as a side note.
#
#  Design choices:
#   1. PRICE SCALE: Kalshi's archive endpoint sends "close" in DOLLARS
#      ("0.5600") without a "close_dollars" field. Converted at the source.
#   2. STRICT TIMING: uses the latest hourly quote AT OR BEFORE the target
#      time (never after), at most 2h old, and saves its timestamp.
#   3. TIGHT QUOTES ONLY: spread <= 10c, empty books (bid 0 / ask 100) removed.
#      Wide-spread midpoints are not real prices.
#   4. MAIN HORIZON = 24h before close (a genuine day-ahead forecast).
#   5. FEES: reported two ways - rounded up per contract, and unrounded.
#   6. ROBUSTNESS: one RANDOM question per (topic, day).
#   7. ERROR BARS / STATS grouped by topic + calendar day.
#
#  HOW TO RUN (Google Colab): paste into one cell -> Shift+Enter -> Allow Drive.
#  With WEATHER_ALL = True the download takes a few hours: run it overnight,
#  laptop plugged in, sleep set to Never. If it stops: F5, paste, Shift+Enter
#  (finished series are skipped).
#  Output: Google Drive -> MyDrive/kalshi_v4
# ==================================================================

import os, time, math, json, warnings
warnings.filterwarnings("ignore")
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

try:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs("/content/drive/MyDrive/kalshi_v4", exist_ok=True)
    os.chdir("/content/drive/MyDrive/kalshi_v4")
    print("Saving everything to Google Drive -> MyDrive/kalshi_v4\n")
except ImportError:
    pass

# ----------------------------- settings -----------------------------
BASE = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = {
    "KXHIGHNY": "weather", "KXHIGHCHI": "weather", "KXHIGHMIA": "weather",
    "KXHIGHLAX": "weather", "KXHIGHAUS": "weather", "KXHIGHDEN": "weather",
    "KXHIGHPHIL": "weather",
    "KXBTCD": "crypto", "KXETHD": "crypto",
    "KXINXU": "stocks", "KXNASDAQ100U": "stocks",
    "KXFED": "economics", "KXCPI": "economics", "KXCPIYOY": "economics",
    "KXPAYROLLS": "economics",
}
WEATHER_ALL = True            # True: every weather question in history (slow, best)
                              # False: 1,200 per city (same as v3, about 1 hour)
BUDGET = {"weather": 10**9 if WEATHER_ALL else 1200,
          "crypto": 2000, "stocks": 2000, "economics": 2000}
MAX_PER_DAY = 8               # non-weather: at most 8 questions per event
MAX_LIST_PAGES = 600          # listing cap (1000 per page)
HORIZONS = [1, 6, 24]
MAIN_H = 24
MAX_STALE_H = 2               # quote may be at most 2h older than the target
MAX_SPREAD = 10               # cents
N_BOOT = 1000
RNG = np.random.default_rng(42)
os.makedirs("raw", exist_ok=True); os.makedirs("results", exist_ok=True)


# ----------------------------- helpers ------------------------------
def get_json(url, params=None):
    for attempt in range(6):
        try:
            r = requests.get(url, params=params, timeout=30)
        except requests.RequestException:
            time.sleep(2 + attempt * 2); continue
        if r.status_code == 429:
            time.sleep(2 + attempt * 3); continue
        if r.status_code in (400, 404):
            return {}
        r.raise_for_status()
        return r.json()
    return {}

def candle_close(obj, archive):
    """Closing price in CENTS.
    live endpoint:    'close_dollars' ("0.56") or 'close' (56, cents)
    archive endpoint: 'close' is in DOLLARS ("0.5600")"""
    if not obj: return None
    try:
        if obj.get("close_dollars") not in (None, ""):
            return float(obj["close_dollars"]) * 100
        if obj.get("close") not in (None, ""):
            v = float(obj["close"])
            return v * 100 if archive else v
    except (TypeError, ValueError):
        pass
    return None

def num(m, *keys):
    for k in keys:
        try:
            if m.get(k) not in (None, ""): return float(m[k])
        except (TypeError, ValueError): pass
    return None

def event_of(m):
    return m.get("event_ticker") or m["ticker"].rsplit("-", 1)[0]

def list_all_settled(series):
    found, capped = {}, False
    for path, extra in (("markets", {"status": "settled"}), ("historical/markets", {})):
        cursor = None
        for page in range(MAX_LIST_PAGES):
            p = {"series_ticker": series, "limit": 1000, **extra}
            if cursor: p["cursor"] = cursor
            d = get_json(f"{BASE}/{path}", p)
            batch = d.get("markets", [])
            mine = [m for m in batch if m.get("ticker", "").startswith(series + "-")]
            for m in mine:
                if m.get("result") in ("yes", "no"):
                    found[m["ticker"]] = m
            if batch and not mine: break
            cursor = d.get("cursor")
            if not cursor or not batch: break
        else:
            capped = True
    return list(found.values()), capped

def sample_across_time(markets, topic):
    by_ev = {}
    for m in markets:
        by_ev.setdefault(event_of(m), []).append(m)
    if topic != "weather":
        for e in by_ev:
            if len(by_ev[e]) > MAX_PER_DAY:
                idx = RNG.choice(len(by_ev[e]), MAX_PER_DAY, replace=False)
                by_ev[e] = [by_ev[e][i] for i in sorted(idx)]
    evs = sorted(by_ev, key=lambda e: by_ev[e][0]["close_time"])
    total = sum(len(v) for v in by_ev.values())
    if total <= BUDGET[topic]:
        return [m for e in evs for m in by_ev[e]]
    k = max(1, min(len(evs), int(BUDGET[topic] / (total / len(evs)))))
    pick = sorted(set(np.linspace(0, len(evs) - 1, k).round().astype(int)))
    return [m for i in pick for m in by_ev[evs[i]]]

def quotes_before_close(series, m):
    """{horizon: (quote_ts, bid, ask)} using the latest candle AT OR BEFORE target."""
    close_ts = int(datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")).timestamp())
    q = {"start_ts": close_ts - (max(HORIZONS) + MAX_STALE_H + 1) * 3600,
         "end_ts": close_ts, "period_interval": 60}
    d = get_json(f"{BASE}/series/{series}/markets/{m['ticker']}/candlesticks", q)
    archive = False
    if not d.get("candlesticks"):
        d = get_json(f"{BASE}/historical/markets/{m['ticker']}/candlesticks", q)
        archive = True
    candles = []
    for c in d.get("candlesticks", []):
        bid = candle_close(c.get("yes_bid"), archive)
        ask = candle_close(c.get("yes_ask"), archive)
        if bid is None or ask is None or ask < bid:
            continue
        candles.append((int(c["end_period_ts"]), bid, ask))
    out = {}
    for h in HORIZONS:
        target = close_ts - h * 3600
        ok = [c for c in candles if target - MAX_STALE_H * 3600 <= c[0] <= target]
        if ok:
            out[h] = max(ok, key=lambda c: c[0])
    return out, archive


# ----------------------- PART 1: collect data -----------------------
print("PART 1: collecting data")
for series, topic in SERIES.items():
    path = f"raw/{series}.csv"
    if os.path.exists(path) and os.path.getsize(path) > 50:
        print(f"  {series}: already downloaded, skipping"); continue
    allm, capped = list_all_settled(series)
    markets = sample_across_time(allm, topic)
    if not markets:
        print(f"  {series}: nothing found"); continue
    first = min(m["close_time"] for m in markets)[:10]
    last = max(m["close_time"] for m in markets)[:10]
    print(f"  {series} ({topic}): {len(allm)} in history{' (LISTING CAPPED)' if capped else ''}"
          f" -> using {len(markets)} from {first} to {last}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=10) as pool:
        res = list(pool.map(lambda m: quotes_before_close(series, m), markets))
    rows = []
    for m, (qs, archive) in zip(markets, res):
        for h, (ts, bid, ask) in qs.items():
            rows.append({
                "series": series, "topic": topic, "ticker": m["ticker"],
                "event": event_of(m), "close_time": m["close_time"],
                "quote_time": datetime.utcfromtimestamp(ts).isoformat() + "Z",
                "source": "archive" if archive else "live",
                "volume": num(m, "volume_fp", "volume"),
                "horizon_h": h, "bid": round(bid, 4), "ask": round(ask, 4),
                "came_true": 1 if m["result"] == "yes" else 0,
                "question": f"{m.get('title','')} | {m.get('yes_sub_title','')}",
            })
    got = len({r["ticker"] for r in rows})
    print(f"      saved {series}: {got}/{len(markets)} have quotes "
          f"({time.time()-t0:.0f}s)", flush=True)
    if got == 0:
        print("      !! no quotes - raw API sample for debugging:",
              json.dumps(get_json(f"{BASE}/historical/markets/{markets[0]['ticker']}/candlesticks",
                                  {"start_ts": int(time.time()) - 86400 * 800,
                                   "end_ts": int(time.time()), "period_interval": 1440}))[:1500])
        continue
    pd.DataFrame(rows).to_csv(path, index=False)


# ----------------------- PART 2: clean & check -----------------------
frames = [pd.read_csv(f"raw/{f}") for f in sorted(os.listdir("raw"))
          if f.endswith(".csv") and os.path.getsize(f"raw/{f}") > 50]
if not frames:
    raise SystemExit("No data was downloaded - check the messages above.")
raw = pd.concat(frames, ignore_index=True)
raw["close_time"] = pd.to_datetime(raw["close_time"], utc=True, format="ISO8601")
raw["quote_time"] = pd.to_datetime(raw["quote_time"], utc=True, format="ISO8601")
raw["mid"] = (raw["bid"] + raw["ask"]) / 2
raw["spread"] = raw["ask"] - raw["bid"]
# group = topic + US-Eastern calendar day of the close (same-day questions move together)
raw["day"] = (raw["close_time"].dt.tz_convert("America/New_York").dt.date).astype(str)
raw["cluster"] = raw["topic"] + "|" + raw["day"]

print("\nPART 2: data checks")
print("  price scale check (should be ~0% of rows with ask <= 1 AND decimals):",
      f"{((raw['ask'] <= 1) & (raw['ask'] % 1 != 0)).mean():.1%}")
lag = (raw["close_time"] - raw["quote_time"]).dt.total_seconds() / 3600 - raw["horizon_h"]
print(f"  quote age beyond target: median {lag.median():.2f}h, max {lag.max():.2f}h "
      f"(must be >= 0 and <= {MAX_STALE_H})")
empty = (raw["bid"] <= 0) & (raw["ask"] >= 100)
wide = raw["spread"] > MAX_SPREAD
print(f"  rows: {len(raw)} | empty books: {empty.sum()} | spread > {MAX_SPREAD}c: {wide.sum()}")
spread_tab = raw.assign(b=pd.cut(raw["mid"], [0, 5, 20, 40, 60, 80, 95, 100], include_lowest=True)) \
    .groupby(["horizon_h", "b"], observed=True)["spread"].median().unstack().round(1)
print("\n  median spread (cents) by horizon x price  [trap 2: wide quotes]")
print(spread_tab.to_string())
spread_tab.to_csv("results/00_spread_by_horizon.csv")

df = raw[~empty & ~wide].copy()
df.to_csv("results/data_clean.csv", index=False)
summ = df[df["horizon_h"] == MAIN_H].groupby(["topic", "series"]).agg(
    questions=("ticker", "nunique"), days=("day", "nunique"),
    first=("close_time", "min"), last=("close_time", "max"),
    yes_rate=("came_true", "mean"), med_spread=("spread", "median"))
summ["first"] = summ["first"].dt.date; summ["last"] = summ["last"].dt.date
summ = summ.round(3)
open("results/00_data_summary.txt", "w").write(summ.to_string())
print(f"\n  CLEAN DATA at {MAIN_H}h:")
print(summ.to_string())


# ----------------------- PART 3: calibration ------------------------
BINS = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]

def calib_table(d, boot=True):
    d = d.copy()
    d["bucket"] = pd.cut(d["mid"], bins=BINS, include_lowest=True)
    t = d.groupby("bucket", observed=True).agg(
        n=("came_true", "size"), days=("cluster", "nunique"),
        avg_price=("mid", "mean"), true_pct=("came_true", lambda s: 100 * s.mean()))
    t["difference"] = t["true_pct"] - t["avg_price"]
    if boot and len(d):
        cl, cls = pd.factorize(d["cluster"])
        bc = d["bucket"].cat.codes.to_numpy(); nb = len(d["bucket"].cat.categories)
        yes = np.zeros((len(cls), nb)); cnt = np.zeros((len(cls), nb))
        np.add.at(yes, (cl, bc), d["came_true"].to_numpy()); np.add.at(cnt, (cl, bc), 1)
        W = RNG.multinomial(len(cls), np.full(len(cls), 1 / len(cls)), size=N_BOOT)
        with np.errstate(invalid="ignore", divide="ignore"):
            sims = 100 * (W @ yes) / (W @ cnt)
        cats = d["bucket"].cat.categories
        t["low95"] = pd.Series(np.nanquantile(sims, .025, axis=0), index=cats).reindex(t.index)
        t["high95"] = pd.Series(np.nanquantile(sims, .975, axis=0), index=cats).reindex(t.index)
        t["significant"] = (t["avg_price"] < t["low95"]) | (t["avg_price"] > t["high95"])
    return t.round(2)

def one_random_per_day(d):
    return d.groupby("cluster").sample(n=1, random_state=42)

main = df[df["horizon_h"] == MAIN_H]
wx = main[main["topic"] == "weather"]
print(f"\nPART 3: calibration, {MAIN_H}h before close, tight quotes")
t_wx = calib_table(wx); t_wx.to_csv("results/01_weather_calibration.csv")
print(f"\n  WEATHER (n={len(wx)}, days={wx['day'].nunique()}):"); print(t_wx.to_string())

rows = []
for topic, g in main.groupby("topic"):
    t = calib_table(g); t["topic"] = topic; rows.append(t.reset_index())
pd.concat(rows).to_csv("results/02_by_topic.csv", index=False)
for topic, g in main.groupby("topic"):
    if topic != "weather":
        print(f"  {topic}: n={len(g)}, days={g['day'].nunique()}  (side note)")

t_one = calib_table(one_random_per_day(wx)); t_one.to_csv("results/05_weather_one_per_day.csv")
print("\n  ROBUSTNESS - weather, one RANDOM question per day:"); print(t_one.to_string())

wx_all = raw[(raw["horizon_h"] == MAIN_H) & (raw["topic"] == "weather") & ~empty]
t_wide = calib_table(wx_all, boot=False); t_wide.to_csv("results/06_weather_incl_wide_quotes.csv")

for h in HORIZONS:
    g = df[(df["horizon_h"] == h) & (df["topic"] == "weather")]
    calib_table(g).to_csv(f"results/07_weather_calibration_{h}h.csv")

brier = ((wx["mid"] / 100 - wx["came_true"]) ** 2).mean()
print(f"\n  Brier (weather, {MAIN_H}h) = {brier:.4f}")


# ------------------ PART 4: regression, clustered -------------------
print("\nPART 4: outcome ~ a + b*logit(price), clustered by topic+day")
import statsmodels.api as sm

def fit(d):
    p = (d["mid"] / 100).clip(0.005, 0.995)
    X = sm.add_constant(np.log(p / (1 - p)))
    return sm.GLM(d["came_true"], X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["cluster"])[0]})

lines = []
for h in HORIZONS:
    dh = df[df["horizon_h"] == h]
    for name, d in [("ALL", dh)] + list(dh.groupby("topic")):
        if len(d) < 50 or d["came_true"].nunique() < 2 or d["cluster"].nunique() < 20:
            lines.append(f"{h:>2}h {name:10s} n={len(d):6d}  too little data"); continue
        try:
            r = fit(d)
        except Exception as e:
            lines.append(f"{h:>2}h {name:10s} could not fit ({e})"); continue
        b, se = r.params.iloc[1], r.bse.iloc[1]; z = (b - 1) / se
        verdict = "HONEST" if abs(z) < 1.96 else \
                  ("b>1: longshots overpriced / underconfident" if b > 1 else "b<1: overconfident")
        lines.append(f"{h:>2}h {name:10s} n={len(d):6d} days={d['cluster'].nunique():5d}  "
                     f"a={r.params.iloc[0]:+.3f} b={b:.3f} (se {se:.3f}) z={z:+.2f} -> {verdict}")
txt = "\n".join(lines); print(txt)
open("results/03_regression.txt", "w").write(
    "outcome ~ a + b*logit(mid); clustered by topic + calendar day; tight quotes only\n\n"
    + txt + f"\n\nBrier (weather, {MAIN_H}h): {brier:.4f}\n")


# --------------------- PART 5: backtest, 2 fees ---------------------
print(f"\nPART 5: backtest, weather, {MAIN_H}h, cents per contract after fees")
print("  (stock-index markets use a different fee table, so they are not backtested)")

def fee_rounded(p_c):   return math.ceil(round(7 * (p_c / 100) * (1 - p_c / 100), 6))
def fee_unrounded(p_c): return 7 * (p_c / 100) * (1 - p_c / 100)

bt = wx.copy()
cost_no = 100 - bt["bid"]
for tag, f in (("rounded", fee_rounded), ("unrounded", fee_unrounded)):
    bt[f"yes_{tag}"] = 100 * bt["came_true"] - bt["ask"] - bt["ask"].apply(f)
    bt[f"no_{tag}"] = 100 * (1 - bt["came_true"]) - cost_no - cost_no.apply(f)
bt["bucket"] = pd.cut(bt["mid"], bins=BINS, include_lowest=True)
bt["half"] = np.where(bt["close_time"] <= bt["close_time"].quantile(.5), "first", "second")

def t_stat(d, col):
    x = d.groupby("cluster")[col].mean()
    return np.nan if len(x) < 3 or x.std() == 0 else x.mean() / (x.std() / np.sqrt(len(x)))

out = []
for (b, half), d in bt.groupby(["bucket", "half"], observed=True):
    r = {"bucket": str(b), "half": half, "n": len(d), "days": d["cluster"].nunique()}
    for c in ("yes_rounded", "no_rounded", "yes_unrounded", "no_unrounded"):
        r[c] = d[c].mean(); r["t_" + c] = t_stat(d, c)
    out.append(r)
res = pd.DataFrame(out).round(2)
res.to_csv("results/04_weather_backtest.csv", index=False)
print(res[["bucket", "half", "n", "days", "no_rounded", "t_no_rounded",
           "no_unrounded", "t_no_unrounded", "yes_rounded", "t_yes_rounded"]].to_string(index=False))
print("  A real edge: positive in BOTH halves with t above ~2.")


# ----------------------------- graphs ------------------------------
import matplotlib.pyplot as plt

def draw(ax, t, label, **kw):
    yerr = None
    if "low95" in t:
        yerr = [(t["true_pct"] - t["low95"]).clip(lower=0), (t["high95"] - t["true_pct"]).clip(lower=0)]
    ax.errorbar(t["avg_price"], t["true_pct"], yerr=yerr, fmt="o-", capsize=3, label=label, **kw)

def setup(ax, title, lim=100):
    ax.plot([0, lim], [0, lim], "--", color="gray", label="perfect calibration")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Market price 24h before close (cents)"); ax.set_ylabel("Resolved YES (%)")
    ax.set_title(title); ax.grid(alpha=.3)

fig, ax = plt.subplots(figsize=(6.5, 6.5)); setup(ax, "Kalshi daily temperature markets")
draw(ax, t_wx, f"weather (n={len(wx)})"); ax.legend()
fig.savefig("results/fig1_weather_calibration.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6.5, 6.5)); setup(ax, "Zoom: low-priced contracts", lim=30)
draw(ax, t_wx, "weather"); ax.legend()
fig.savefig("results/fig2_weather_zoom.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6.5, 6.5)); setup(ax, "Robustness: one random question per day")
draw(ax, t_wx, "all questions"); draw(ax, t_one, "one per day"); ax.legend()
fig.savefig("results/fig3_one_per_day.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6.5, 6.5)); setup(ax, "Measurement trap: wide-quote midpoints")
draw(ax, t_wide, "all quotes incl. wide spreads"); draw(ax, t_wx, f"spread <= {MAX_SPREAD}c only"); ax.legend()
fig.savefig("results/fig4_spread_trap.png", dpi=200, bbox_inches="tight")
plt.show()

print("\nDONE. Tables and graphs are in Drive -> kalshi_v4 -> results.")
