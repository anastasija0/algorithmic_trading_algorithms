from __future__ import annotations

import numpy as np
import pandas as pd

from .env import POSITION_LONG, POSITION_NEUTRAL, POSITION_SHORT, TradingEnv, vrati_akciju_za_ciljnu_poziciju


def odigraj_ciljne_pozicije(env: TradingEnv, positions: np.ndarray) -> dict[str, np.ndarray]:
    """
    Input: niz pozicija koje treba da zadrzimo tokom nekog vremenskog intervala
    Returns: istorija nakon odigranih akcija koje odgovaraju ostvarenom niza pozicija
    """
    env.reset() #?? kako smemo ovo ovde
    for ciljna_pozicija in positions: # za Buy&Hold ce da budu 1,1,...1

        action = vrati_akciju_za_ciljnu_poziciju(float(ciljna_pozicija)) # za Buy&Hold dobijamo BUY, BUY,..., BUY

        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return env.vrati_istoriju()



def niz_ciljnih_pozicija_kupi_i_drzi(df: pd.DataFrame, window: int) -> np.ndarray:
    """Niz ciljnih pozicija F=+1 za Buy & Hold (kupovina jednom, zatim drži)."""
    return np.full(len(df) - window, POSITION_LONG, dtype=float)


def niz_ciljnih_pozicija_sma_crossover(
    df: pd.DataFrame,
    window: int,
    short_window: int = 20,
    long_window: int = 50,
) -> np.ndarray:
    """SMA crossover: long kad kratkoročni SMA pređe iznad dugoročnog, short kad padne ispod."""
    if short_window >= long_window:
        raise ValueError("short_window mora biti manji od long_window")

    close = df["close"].reset_index(drop=True)
    sma_short = close.rolling(short_window).mean() # moving averages nad kratkim prozorom 
    sma_long = close.rolling(long_window).mean() # moving averages nad dugim prozorom
    n = len(close)
    positions = []
    for t in range(window - 1, n - 1):
        fast = sma_short.iloc[t] 
        slow = sma_long.iloc[t]
        if np.isnan(fast) or np.isnan(slow):
            positions.append(POSITION_NEUTRAL)
        elif fast > slow: # trend je poceo da RASTE
            positions.append(POSITION_LONG)
        elif fast < slow: # trend je poceo da OPADA
            positions.append(POSITION_SHORT)
        else:
            positions.append(POSITION_NEUTRAL)
    return np.asarray(positions, dtype=float)


BASELINES = {
    "Buy&Hold": niz_ciljnih_pozicija_kupi_i_drzi,
    "TrendFollowing": niz_ciljnih_pozicija_sma_crossover,
}


def odigraj_baseline(name: str, env: TradingEnv, df: pd.DataFrame, window: int) -> dict[str, np.ndarray]:
    """Izračuna pozicije date baseline strategije i odigra ih kroz okruženje."""
    if name not in BASELINES:
        raise ValueError(f"Nepoznata baseline strategija: {name}")
    positions = BASELINES[name](df, window)
    
    return odigraj_ciljne_pozicije(env, positions)
