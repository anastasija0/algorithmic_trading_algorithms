from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_START = "2010-01-01"
DEFAULT_TRAIN_END = "2021-12-31"
DEFAULT_TEST_END = "2026-06-30"
DEFAULT_VOLUME_WINDOW = 60 # broj dana za koje se racuna srednja vrednost zapisa volumen
STOCK_TICKERS = ["SPY", "TSLA", "NVDA", "AMD", "AAPL"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# U sucaju greske!!
DOWNLOAD_RETRIES = 4 # broj pokusaja da skinemo podatke ako se desi greska
RETRY_BACKOFF_S = 5.0

FEATURE_COLUMNS = [
    "feature_close",
    "feature_open",
    "feature_high",
    "feature_low",
    "feature_volume",
]

INDICATOR_COLUMNS = [
    "feature_rsi",
    "feature_sma_rel_10",
    "feature_sma_rel_20",
    "feature_sma_rel_50",
    "feature_bb_pctb",
]

FEATURE_SETS = {
    "close_only": ["feature_close"],
    "no_volume": ["feature_close", "feature_open", "feature_high", "feature_low"],
    "all5": list(FEATURE_COLUMNS),
    "all5_ti": list(FEATURE_COLUMNS) + list(INDICATOR_COLUMNS),
}

@dataclass
class MarketData:

    ticker: str
    train: pd.DataFrame
    test: pd.DataFrame
    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None
    pca_mean: np.ndarray | None = None
    pca_components: np.ndarray | None = None
    normalize_mode: str = "zscore"

#### KOMENTAR: Srednja vrednost i std featura se racunaju i koriste za norm nad celim trening skupom! 

def _napravi_sesiju(verify: bool):
    """"
    Pravljenje sesije za skidanje podataka preko yfinance, sa SSL inspekcijom ili bez nje, u zavisnosti od parametra verify
    """
    try:
        import certifi
        from curl_cffi import requests as creq
    except ImportError:
        return None

    verify_arg = certifi.where() if verify else False
    return creq.Session(impersonate="chrome", verify=verify_arg)


def _sirovo_skidanje(ticker: str, start: str, show_progress_bar: bool = False, end: str | None = None, session = None) -> pd.DataFrame:
    
    import yfinance as yf

    kwargs = dict(
        start=start,
        end=end,
        interval="1d", # skidamo dnevne podatke, 1 linija po danu
        auto_adjust=True, 
        progress=show_progress_bar, # da li da se prikazuje progress bar pri skidanju podataka
    )

    if session is not None: 
        kwargs["session"] = session # dodajemo sesiju ako je postavljena
    df = yf.download(ticker, **kwargs) # skidamo podatke preko yfinance
    return df if df is not None else pd.DataFrame()


def _putanja_do_podataka(ticker: str, start: str = DEFAULT_START, end: str | None = DEFAULT_TEST_END, volume_window: int = DEFAULT_VOLUME_WINDOW) -> Path:
    """Putanja keš fajla: ticker + početni i krajnji datum zahteva."""
    start_s = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_s = pd.Timestamp(end).strftime("%Y-%m-%d")  
    volume_window_s = str(volume_window)
    return DATA_DIR / f"{ticker.upper()}_{start_s}_{end_s}_1d_OHLCV_volume_{volume_window_s}.csv"


def preuzmi_cene(
    ticker: str,
    start: str = DEFAULT_START,
    end: str | None = DEFAULT_TEST_END,
    volume_window: int = DEFAULT_VOLUME_WINDOW,
    use_cache: bool = True, 
) -> pd.DataFrame:
    """Rezultat čuva u `data/` da bi se izbeglo ponovno skidanje podataka"""

    putanja = _putanja_do_podataka(ticker, start, end, volume_window=volume_window)
    if use_cache and putanja.exists():
        df = pd.read_csv(putanja, index_col=0, parse_dates=True) 
        if not df.empty:
            return df

    # Ako ne postoje, skini podatke
    raw = pd.DataFrame()

    # Prvo brza proba sa verifikacijom (1 pokušaj); ako mašina ima SSL inspekciju,
    # padni na bez verifikacije sa punim brojem ponavljanja (za rate-limit).
    for verify in (True, False):
        session = _napravi_sesiju(verify)
        retries = 1 if verify else DOWNLOAD_RETRIES
        for attempt in range(retries):
            raw = _sirovo_skidanje(ticker, start, end=end, session=session)
            if not raw.empty:
                print(f"Skidanje podataka za ticker '{ticker}' uspešno.")
                break
            if attempt < retries - 1:
                print(f"Pokušaj {attempt + 1} od {retries} neuspešan. Čekam {RETRY_BACKOFF_S * (attempt + 1)} sekundi...")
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
    

    # Predobrada podataka
    
    raw = raw.rename(columns=str.lower)
    # Date je indeks DataFrejma, a ostalo su kolone, zato se ne brise ovim!
    raw = raw[["open", "high", "low", "close", "volume"]]
    # Sad se Date tretira kao pravi datum!!
    raw.index = pd.to_datetime(raw.index)
    raw = raw.sort_index() # sortiraj po datumu
    raw = raw[~raw.index.duplicated(keep="first")] # izbaci duplikate, ostanu samo prva pojavljivanja
    

    # Izbaci prazne vrednosti

    pre_drop_count = len(raw)
    # raw_copy = raw.copy()
    raw_dropped = raw.dropna()  # izbaci prazne vrednosti
    dropped_count = pre_drop_count - len(raw_dropped)
    if dropped_count > 0:
        print(
            f"[preuzmi_cene] {ticker}: izbačeno {dropped_count} redova sa praznim vrednostima "
            f"({pre_drop_count} -> {len(raw_dropped)})."
        )

    # Sačuvaj podatke u CSV fajl
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_dropped.to_csv(putanja)

    return raw_dropped


def izdvoj_obelezja(
    df: pd.DataFrame,
    volume_window: int = DEFAULT_VOLUME_WINDOW,
    extra_indicators: bool = False,
) -> pd.DataFrame:
    """Feature engineering: stacionarne transformacije OHLCV (+ opciono tehnički indikatori)."""

    out = df.copy()
    out["feature_close"] = out["close"].pct_change() # promena cene u odnosu na prethodni dan
    out["feature_open"] = out["open"] / out["close"] # odnos cene na pocetku i kraju dana 
    out["feature_high"] = out["high"] / out["close"] # odnos najvise cene i cene na kraju dana
    out["feature_low"] = out["low"] / out["close"] # odnos najnize cene i cene na kraju dana
    rolling_max = out["volume"].rolling(volume_window).max()
    # Odnos dnevnog volumena i kliznog MAKSIMUMA (ne proseka) u poslednjih volume_window dana.
    out["feature_volume"] = out["volume"] / rolling_max

    if extra_indicators:
        close = out["close"]
        delta = close.diff()
        gain = delta.clip(lower=0.0).rolling(14).mean()
        loss = (-delta.clip(upper=0.0)).rolling(14).mean()
        rs = gain / loss.replace(0.0, np.nan)
        out["feature_rsi"] = (100.0 - 100.0 / (1.0 + rs)) / 100.0
        for span in (10, 20, 50):
            sma = close.rolling(span).mean()
            out[f"feature_sma_rel_{span}"] = close / sma - 1.0
        mid = close.rolling(20).mean()
        std = close.rolling(20).std()
        out["feature_bb_pctb"] = (close - (mid - 2.0 * std)) / (4.0 * std)
    
    pre_drop_count = len(out)
    # out_copy = out.copy()
    out_dropped = out.dropna()  # izbaci prazne vrednosti
    dropped_count = pre_drop_count - len(out_dropped)
    if dropped_count > 0:
        print(
            f"[izdvoj_obelezja]: izbačeno {dropped_count} redova sa praznim vrednostima "
            f"({pre_drop_count} -> {len(out_dropped)})."
        )
        # for line in out_copy:
        #     if line not in out_dropped:
        #         print(line.to_string(), "\n")
    else:
        print(f"[izdvoj_obelezja]: nema redova za izbacivanje (dropna).")

    return out_dropped


def _podela_train_test(df: pd.DataFrame, train_end: str = DEFAULT_TRAIN_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = df.loc[df.index <= pd.Timestamp(train_end)].copy()
    test_df = df.loc[df.index > pd.Timestamp(train_end)].copy()
    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Vremenska podela na '{train_end}' daje prazan skup "
            f"(train={len(train_df)}, test={len(test_df)})."
        )
    return train_df, test_df


def kolone_za_skup(feature_set: str) -> list[str]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Nepoznat feature_set={feature_set}. Dozvoljeno: {list(FEATURE_SETS)}")
    return list(FEATURE_SETS[feature_set])


def _fit_pca(x: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """PCA preko SVD. Vraća (mean, components) gde components ima oblik (k, d)."""
    mean = x.mean(axis=0)
    xc = x - mean
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(n_components, vt.shape[0], x.shape[1])
    return mean.astype(np.float64), vt[:k].astype(np.float64)


def primeni_pca(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (x - mean) @ components.T


def _normalizuj(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: list[str],
    mode: str = "zscore",
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None, np.ndarray | None]:
    if mode in (None, "none", False):
        return train_df, test_df, None, None
    if mode == "zscore":
        loc = train_df[feature_columns].mean().to_numpy()
        scale = train_df[feature_columns].std().to_numpy()
        scale = np.where(scale < 1e-8, 1.0, scale)
    elif mode == "minmax":
        loc = train_df[feature_columns].min().to_numpy()
        hi = train_df[feature_columns].max().to_numpy()
        scale = hi - loc
        scale = np.where(scale < 1e-8, 1.0, scale)
    else:
        raise ValueError(f"Nepoznat normalize mode: {mode}")

    for frame in (train_df, test_df):
        frame[feature_columns] = (frame[feature_columns].to_numpy() - loc) / scale
    return train_df, test_df, loc, scale


def ucitaj_trzisne_podatke(
    ticker: str,
    start: str = DEFAULT_START,
    end: str | None = DEFAULT_TEST_END,
    train_end: str = DEFAULT_TRAIN_END,
    volume_window: int = DEFAULT_VOLUME_WINDOW,
    normalize: bool = True,
    normalize_mode: str | None = None,
    extra_indicators: bool = False,
    feature_set: str = "all5",
    pca_daily: int | None = None,
) -> MarketData:
    """Učitaj OHLCV, napravi obeležja, podeli train/test, normalizuj (samo train statistika).

    `normalize=True` uz `normalize_mode=None` ostaje Z-score (stari API).
    `pca_daily` radi PCA na dnevnom feature vektoru posle normalizacije, fit na treningu.
    """
    if normalize_mode is None:
        normalize_mode = "zscore" if normalize else "none"
    if feature_set in ("all5_ti",) or extra_indicators:
        extra_indicators = True
    feature_columns = kolone_za_skup(feature_set)

    prices = preuzmi_cene(ticker, start=start, end=end)
    features = izdvoj_obelezja(
        prices, volume_window=volume_window, extra_indicators=extra_indicators
    )
    missing = [c for c in feature_columns if c not in features.columns]
    if missing:
        raise ValueError(f"Nedostaju kolone {missing} za feature_set={feature_set}.")
    features = features[["open", "high", "low", "close", "volume"] + feature_columns]
    train_df, test_df = _podela_train_test(features, train_end)

    mean = std = None
    train_df, test_df, mean, std = _normalizuj(
        train_df, test_df, feature_columns, mode=normalize_mode
    )

    pca_mean = pca_components = None
    if pca_daily is not None and pca_daily > 0:
        pca_mean, pca_components = _fit_pca(
            train_df[feature_columns].to_numpy(dtype=np.float64), int(pca_daily)
        )
        k = pca_components.shape[0]
        pca_cols = [f"pca_{i}" for i in range(k)]
        for frame in (train_df, test_df):
            transformed = primeni_pca(
                frame[feature_columns].to_numpy(dtype=np.float64), pca_mean, pca_components
            )
            for i, col in enumerate(pca_cols):
                frame[col] = transformed[:, i]
        feature_columns = pca_cols

    return MarketData(
        ticker=ticker,
        train=train_df,
        test=test_df,
        feature_columns=list(feature_columns),
        feature_mean=mean,
        feature_std=std,
        pca_mean=pca_mean,
        pca_components=pca_components,
        normalize_mode=str(normalize_mode),
    )


if __name__ == "__main__":
    data = ucitaj_trzisne_podatke(
        "SPY",
        start="2010-01-01",
        end="2026-06-30",
        train_end="2021-12-31",
        volume_window=60,
        normalize=True,
    )
    print(f"Ticker: {data.ticker}")
    print(f"Trening: {len(data.train)} dana ({data.train.index.min().date()} -> {data.train.index.max().date()})")
    print(f"Test:    {len(data.test)} dana ({data.test.index.min().date()} -> {data.test.index.max().date()})")
    print(f"Feature kolone: {data.feature_columns}")
    print(data.train[data.feature_columns].describe().round(3))
