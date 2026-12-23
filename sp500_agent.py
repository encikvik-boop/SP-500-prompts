import math
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
import yfinance as yf
from google import genai

TICKERS = ["^GSPC", "SPY"]
MA_WINDOW = 50


def fetch_close_series(ticker: str):
    df = yf.download(
        ticker,
        period="6mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise ValueError(f"{ticker}: downloaded DataFrame is empty")

    close = df["Close"]
    if hasattr(close, "columns"):
        close = close.iloc[:, 0]

    close = close.dropna()
    if len(close) < MA_WINDOW:
        raise ValueError(
            f"{ticker}: only {len(close)} valid close rows (need at least {MA_WINDOW})"
        )

    latest_close = float(close.iloc[-1])
    ma_50 = float(close.rolling(MA_WINDOW).mean().iloc[-1])

    if not (math.isfinite(latest_close) and math.isfinite(ma_50)):
        raise ValueError(f"{ticker}: non-finite close ({latest_close}) or MA50 ({ma_50})")

    return latest_close, ma_50


def get_market_data():
    errors = []
    for ticker in TICKERS:
        try:
            latest_close, ma_50 = fetch_close_series(ticker)
            return ticker, latest_close, ma_50
        except Exception as exc:
            errors.append(f"{ticker}: {exc}")

    raise RuntimeError("Failed to fetch valid market data; " + " | ".join(errors))


def generate_summary(ticker: str, latest_close: float, ma_50: float, pct_diff: float) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

    client = genai.Client(api_key=api_key)
    prompt = (
        f"{ticker} closed at {latest_close:.2f}, which is {pct_diff:.2f}% below its "
        f"50-day moving average ({ma_50:.2f}). Write a concise 2-3 sentence market alert "
        f"for retail investors covering risk context and what to watch next."
    )
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return (response.text or "").strip()


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": message},
        timeout=20,
    )
    resp.raise_for_status()


def main() -> None:
    ticker, latest_close, ma_50 = get_market_data()
    pct_diff = ((latest_close - ma_50) / ma_50) * 100.0
    timestamp_sgt = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%d %b %Y, %H:%M SGT")

    print(f"[{timestamp_sgt}] {ticker} Close: {latest_close:.2f} | 50-Day MA: {ma_50:.2f} ({pct_diff:+.2f}%)")

    if latest_close < ma_50:
        ai_note = generate_summary(ticker, latest_close, ma_50, pct_diff)
        alert_text = (
            f"S&P 500 Alert ({ticker} < 50-Day MA)\n"
            f"Time: {timestamp_sgt}\n"
            f"Close: {latest_close:.2f}\n"
            f"50-Day MA: {ma_50:.2f} ({pct_diff:+.2f}%)\n\n"
            f"{ai_note}"
        )
        send_telegram(alert_text)
        print("Telegram alert sent.")
    else:
        print("Market is at or above 50-day MA. No alert sent.")
        send_telegram(alert_text)
        print("Telegram alert sent.")
    else:
        print("Market is at or above 50-day MA. No alert sent.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
