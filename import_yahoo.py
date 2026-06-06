"""
Download Yahoo Finance OHLCV data and save in FreqTrade feather format.
Creates user_data/data/yahoo/futures/ for use with --datadir user_data/data/yahoo
"""
import os
import pandas as pd
import yfinance as yf

OUTDIR = "user_data/data/yahoo/futures"
os.makedirs(OUTDIR, exist_ok=True)

# Yahoo ticker → FreqTrade pair name
PAIRS = {
    "GC=F":   "XAU_USDT_USDT",   # Gold futures
    "SI=F":   "XAG_USDT_USDT",   # Silver futures
    "NVDA":   "NVDA_USDT_USDT",
    "TSLA":   "TSLA_USDT_USDT",
    "AAPL":   "AAPL_USDT_USDT",
    "META":   "META_USDT_USDT",
    "MSFT":   "MSFT_USDT_USDT",
    "GOOGL":  "GOOGL_USDT_USDT",
    "COIN":   "COIN_USDT_USDT",
    "PLTR":   "PLTR_USDT_USDT",
}

def to_feather(df: pd.DataFrame, path: str):
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["open", "high", "low", "close", "volume"]
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()
    df = df.reset_index().rename(columns={"index": "date", "Datetime": "date", "Date": "date"})
    df["date"] = df["date"].dt.tz_convert("UTC").astype("datetime64[ms, UTC]")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype("float64")
    df.to_feather(path)
    print(f"  saved {len(df)} rows → {path}")

for ticker, pair in PAIRS.items():
    print(f"\n{ticker} ({pair})")

    # 1h — yfinance max ~730 days from today
    try:
        raw1h = yf.download(ticker, period="730d", interval="1h",
                            auto_adjust=True, progress=False)
        if len(raw1h) > 0:
            to_feather(raw1h, f"{OUTDIR}/{pair}-1h-futures.feather")
        else:
            print("  no 1h data")
    except Exception as e:
        print(f"  1h error: {e}")

    # 1d — unlimited history, go back to 2020
    try:
        raw1d = yf.download(ticker, start="2020-01-01", interval="1d",
                            auto_adjust=True, progress=False)
        if len(raw1d) > 0:
            to_feather(raw1d, f"{OUTDIR}/{pair}-1d-futures.feather")
        else:
            print("  no 1d data")
    except Exception as e:
        print(f"  1d error: {e}")

print("\nDone.")
