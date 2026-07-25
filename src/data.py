"""
1: Učitavanje i priprema finansijskih podataka preko yfinance

Pipeline:
  download -> feature inženjering -> vremenska train/test podela -> normalizacija
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_START = "2010-01-01"
TRAIN_END = "2021-12-31"
VOLUME_WINDOW = 60 # broj dana za koje se racuna srednja vrednost zapisa volumen
STOCK_TICKERS = ["SPY", "TSLA"]

CACHE_DIR = Path(__file__).resolve().parent.parent / "data"
DOWNLOAD_RETRIES = 4 # broj pokusaja da skinemo podatke ako se desi greska
RETRY_BACKOFF_S = 5.0

FEATURE_COLUMNS = [
    "feature_close",
    "feature_open",
    "feature_high",
    "feature_low",
    "feature_volume",
]


@dataclass
class MarketData:

    ticker: str # oznaka akcije na berzi - SPY ili TSLA
    train: pd.DataFrame
    test: pd.DataFrame
    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    feature_mean: np.ndarray | None = None # srednja vrednost za normalizaciju
    feature_std: np.ndarray | None = None # standardna devijacija za normalizaciju

#### KOMENTAR: Srednja vrednost i std featura se racunaju i koriste za norm nad celim trening skupom! 

def _napravi_sesiju(verify: bool):
    """
    Yahoo Finance nije zvaničan API — podaci se skidaju „iza scene" kao da si korisnik na sajtu
    curl_cffi sa impersonate="chrome" šalje zahtev sa TLS otiskom i headerima sličnim Chrome-u, 
    pa prolazi pouzdanije.
    """
    try:
        import certifi
        from curl_cffi import requests as creq
    except ImportError:
        return None

    verify_arg = certifi.where() if verify else False
    return creq.Session(impersonate="chrome", verify=verify_arg)


def _sirovo_skidanje(ticker: str, start: str, end: str | None, session) -> pd.DataFrame:
    
    import yfinance as yf

    kwargs = dict(
        start=start,
        end=end,
        interval="1d", # skidamo dnevne podatke, 1 linija po danu
        auto_adjust=True,
        progress=False,
    )
    if session is not None:
        kwargs["session"] = session # dodajemo sesiju ako je postavljena
    df = yf.download(ticker, **kwargs) # skidamo podatke preko yfinance
    return df if df is not None else pd.DataFrame()


# Izmenila sam da se sad podaci cuvaju u formatu koji prikazuje i ticker i pocetak i kraj vrem perioda
# sad mogu da imam vise .csv fajlova istog tickera dok god nisu potpuno identicni
def _putanja_do_podataka(ticker: str, start: str, end: str | None) -> Path:
    """Putanja keš fajla: ticker + početni i krajnji datum zahteva."""
    start_s = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_s = pd.Timestamp(end).strftime("%Y-%m-%d") if end is not None else "do_danas"
    return CACHE_DIR / f"{ticker.upper()}_{start_s}_{end_s}_1d.csv"


def preuzmi_cene(
    ticker: str,
    start: str = DEFAULT_START,
    end: str | None = None,
    use_cache: bool = True, # da li da koristimo cache-ovanje podataka
) -> pd.DataFrame:
    # Rezultat kešira u `data/` da bi s izbeglo ponovno skidanje

    # Da li vec postoji identicna putanja do podataka? AKO DA - samo procitaj
    cache = _putanja_do_podataka(ticker, start, end)
    if use_cache and cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        if not df.empty:
            return df # ako nisu prazni, vrati ih


    # Ako ne postoje, skini podatke
    raw = pd.DataFrame()
    # Prvo brza proba sa verifikacijom (1 pokušaj); ako mašina ima SSL inspekciju,
    # padni na bez verifikacije sa punim brojem ponavljanja (za rate-limit).
    for verify in (True, False):
        session = _napravi_sesiju(verify)
        retries = 1 if verify else DOWNLOAD_RETRIES
        for attempt in range(retries):
            raw = _sirovo_skidanje(ticker, start, end, session)
            if not raw.empty:
                break
            if attempt < retries - 1:
                time.sleep(RETRY_BACKOFF_S * (attempt + 1))
        if not raw.empty:
            break

    if raw.empty:
        raise ValueError(
            f"Nisu skinuti podaci za ticker '{ticker}'. "
            "Mogući uzrok: rate-limit ili mrežni/SSL problem."
        )

    # yfinance ume da vrati MultiIndex kolone kad je jedan ticker -> poravnaj !!
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    
    # Predobrada podataka!!
    
    raw = raw.rename(columns=str.lower)
    raw = raw[["open", "high", "low", "close", "volume"]]
    raw.index = pd.to_datetime(raw.index)
    raw = raw.sort_index()
    raw = raw[~raw.index.duplicated(keep="first")] # izbaci duplikate
    
    pre_drop = len(raw)
    # raw_copy = raw.copy()
    raw_dropped = raw.dropna()  # izbaci prazne vrednosti
    dropped = pre_drop - len(raw_dropped)
    if dropped:
        print(
            f"[preuzmi_cene] {ticker}: izbačeno {dropped} redova sa praznim vrednostima "
            f"({pre_drop} -> {len(raw_dropped)})."
        )
        # for line in raw_copy:
        #     if line not in raw_dropped:
        #         print(line.to_string(), "\n")
    else:
        print(f"[preuzmi_cene] {ticker}: nema redova za izbacivanje (dropna).")

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        raw_dropped.to_csv(cache)
    return raw_dropped


def dodaj_obelezja(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["feature_close"] = out["close"].pct_change() # promena cene u odnosu na prethodni dan
    out["feature_open"] = out["open"] / out["close"] # odnos cene na pocetku i kraju dana 
    out["feature_high"] = out["high"] / out["close"] # odnos najvise cene i cene na kraju dana
    out["feature_low"] = out["low"] / out["close"] # odnos najnize cene i cene na kraju dana
    rolling_max = out["volume"].rolling(VOLUME_WINDOW).max() # srednja vrednost promene broja vlasika u poslednjih VOLUME_WINDOW dana
    out["feature_volume"] = out["volume"] / rolling_max # odnos promene broja vlasika u danu i srednje vrednosti u poslednjih  ...
    
    pre_drop = len(out)
    # out_copy = out.copy()
    out_dropped = out.dropna()  # izbaci prazne vrednosti
    dropped = pre_drop - len(out_dropped)
    if dropped:
        print(
            f"[dodaj_obelezja]: izbačeno {dropped} redova sa praznim vrednostima "
            f"({pre_drop} -> {len(out_dropped)})."
        )
        # for line in out_copy:
        #     if line not in out_dropped:
        #         print(line.to_string(), "\n")
    else:
        print(f"[dodaj_obelezja]: nema redova za izbacivanje (dropna).")

    return out_dropped


def _podela_train_test(df: pd.DataFrame, train_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df.loc[df.index <= pd.Timestamp(train_end)].copy()
    test = df.loc[df.index > pd.Timestamp(train_end)].copy()
    if train.empty or test.empty:
        raise ValueError(
            f"Vremenska podela na '{train_end}' daje prazan skup "
            f"(train={len(train)}, test={len(test)})."
        )
    return train, test


"""
Normalizacija podataka:
    - Srednja vrednost i standardna devijacija se racunaju na trening skupu
    - Ove vrednosti se koriste za normalizaciju test skupa
    - Test skup ostaje neviđen do kraja simulacije, za njegovu normalizaciju se koriste vrednosti iz trening skupa
"""
def _normalizuj(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    mean = train[feature_columns].mean().to_numpy() # srednja vrednost za normalizaciju za svako obelezje
    std = train[feature_columns].std().to_numpy()
    std = np.where(std < 1e-8, 1.0, std) #  ako je std ~ 0, stavi na 1, nista ne menja u jednacini!!

    for frame in (train, test):
        frame[feature_columns] = (frame[feature_columns].to_numpy() - mean) / std
    return train, test, mean, std


def ucitaj_trzisne_podatke(
    ticker: str,
    start: str = DEFAULT_START,
    end: str | None = None,
    train_end: str = TRAIN_END,
    normalize: bool = True,
) -> MarketData:

    # Preuzmi podatke, napravi obelezja od og podataka, podeli na trening i test skup
    prices = preuzmi_cene(ticker, start=start, end=end)
    features = dodaj_obelezja(prices)
    train, test = _podela_train_test(features, train_end)

    mean = std = None
    if normalize:
        train, test, mean, std = _normalizuj(train, test, FEATURE_COLUMNS)

    return MarketData(
        ticker=ticker,
        train=train,
        test=test,
        feature_columns=list(FEATURE_COLUMNS),
        feature_mean=mean,
        feature_std=std,
    )


if __name__ == "__main__":
    data = ucitaj_trzisne_podatke("SPY", start="2010-01-01", end="2026-06-28", train_end="2021-12-31,", normalize=True)
    print(f"Ticker: {data.ticker}")
    print(f"Trening: {len(data.train)} dana ({data.train.index.min().date()} -> {data.train.index.max().date()})")
    print(f"Test:    {len(data.test)} dana ({data.test.index.min().date()} -> {data.test.index.max().date()})")
    print(f"Feature kolone: {data.feature_columns}")
    print(data.train[data.feature_columns].describe().round(3))
