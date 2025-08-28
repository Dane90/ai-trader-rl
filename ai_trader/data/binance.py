import ccxt, os
from dotenv import load_dotenv

load_dotenv()

def make_exchange(use_futures: bool):
    api_key = os.getenv("BINANCE_API_KEY")
    secret  = os.getenv("BINANCE_SECRET")
    account = os.getenv("BINANCE_ACCOUNT_TYPE", "spot")
    if use_futures:
        ex = ccxt.binanceusdm({
            "apiKey": api_key, "secret": secret,
            "options": {"defaultType": "future"}
        })
    else:
        ex = ccxt.binance({
            "apiKey": api_key, "secret": secret,
            "options": {"defaultType": account}
        })
    ex.load_markets()
    return ex
