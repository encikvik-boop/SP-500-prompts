import os
import requests
import yfinance as yf
from google import genai

# 1. Fetch S&P 500 data (use "SPY" or "VOO" if you prefer an ETF)
TICKER = "^GSPC"
data = yf.Ticker(TICKER).history(period="3mo")

if len(data) < 50:
    raise ValueError("Not enough historical data to compute 50-day MA.")

latest_close = data["Close"].iloc[-1]
sma_50 = data["Close"].rolling(window=50).mean().iloc[-1]
pct_diff = ((latest_close - sma_50) / sma_50) * 100

print(f"{TICKER} Close: {latest_close:.2f} | 50-Day MA: {sma_50:.2f} ({pct_diff:.2f}%)")

# 2. Check trigger condition
if latest_close < sma_50:
    # 3. Generate AI prompt
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (
        f"The S&P 500 just closed at {latest_close:.2f}, which is {abs(pct_diff):.2f}% "
        f"below its 50-day moving average ({sma_50:.2f}). "
        "Write a short, disciplined 2-3 sentence notification prompting me to review "
        "my investment plan and consider buying the dip. No fluff."
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    message = f"📉 **S&P 500 Below 50-Day MA**\n\n{response.text}\n\n• Close: {latest_close:.2f}\n• 50-MA: {sma_50:.2f} ({pct_diff:.2f}%)"

    # 4. Send to Telegram
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    requests.post(
        f"https://api.telegram.org/bot{bot_token}/sendMessage",
        json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
        timeout=10,
    )
    print("Alert sent.")
else:
    print("Market is above 50-day MA. No alert sent.")
