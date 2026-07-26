from __future__ import annotations

import numpy as np

TRADING_DAYS = 252 # vikendima + praznicima NE TRGUJEMO
# Sharpe kolicnik cemo da normalizujemo nad 1 godinom 


def kriva_kapitala(returns: np.ndarray, initial_wealth: float = 1.0) -> np.ndarray:
    """
    Multiplikativna kriva kapitala - Wt = Wo * cumprod(1+ri)
    """ 
    returns = np.asarray(returns, dtype=float)
    return initial_wealth * np.cumprod(1.0 + returns)


def ukupan_prinos(returns: np.ndarray) -> float:
    """
    Ukupan (kumulativni) prinos preko celog perioda (npr. 1 godina)
    """
    returns = np.asarray(returns, dtype=float)
    if returns.size == 0:
        return 0.0
    return float(np.prod(1.0 + returns) - 1.0)


def godisnji_prinos(returns: np.ndarray, periods_per_year: int = TRADING_DAYS) -> float:
    returns = np.asarray(returns, dtype=float)
    if returns.size == 0:
        return 0.0
    growth = np.prod(1.0 + returns)
    if growth <= 0:
        return -1.0
    years = returns.size / periods_per_year
    # koja konstantna godišnja stopa bi, da se compounding primenjuje svake godine, dala isti krajnji rezultat ?
    return float(growth ** (1.0 / years) - 1.0)


def sharpe_koeficijent(
    returns: np.ndarray,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
    yearly: bool = True,
) -> float:
    """Sharpe ratio: mean(excess) / std(excess).

    Ako je `yearly=True`, rezultat se anualizuje množenjem sa sqrt(periods_per_year)
    (standardna pretpostavka nezavisnih prinosa iz perioda u period).
    """
    returns = np.asarray(returns, dtype=float)
    if returns.size < 2:
        return 0.0
    # Risk-free ne koristim nigde, tj. po defaultu mi je 0, ali sam zadrzala zbog originalne definicije
    excess = returns - risk_free / periods_per_year
    std = excess.std(ddof=1)
    if std < 1e-12:
        return 0.0
    ratio = excess.mean() / std
    if yearly:
        ratio *= np.sqrt(periods_per_year)
    return float(ratio)


def klizni_sharpe(
    returns: np.ndarray,
    window: int = 30,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
    yearly: bool = False,
) -> np.ndarray:
    """Klizni Sharpe — za svaki korak t računa Sharpe (videti `sharpe_koeficijent`)
    nad poslednjih `window` prinosa."""
    returns = np.asarray(returns, dtype=float)
    n = returns.size
    if n == 0:
        return np.array([], dtype=float)
    out = np.full(n, np.nan, dtype=float)
    for i in range(window - 1, n):
        out[i] = sharpe_koeficijent(
            returns[i - window + 1 : i + 1],
            risk_free=risk_free,
            periods_per_year=periods_per_year,
            yearly=yearly,
        )
    return out


# ??? da li sam ovo ok uradila
def maksimalni_pad(returns: np.ndarray) -> float:
    """
    MDD = najveći pad od bilo kog vrha do narednog dna, pre nego što se postigne novi, viši vrh
    """
    returns = np.asarray(returns, dtype=float)
    if returns.size == 0:
        return 0.0
    curve = kriva_kapitala(returns)
    running_max = np.maximum.accumulate(curve)
    drawdowns = curve / running_max - 1.0
    return float(drawdowns.min())


def broj_transakcija(positions: np.ndarray) -> int:
    """Broj promena pozicije (svaka promena = jedan trejd)."""
    positions = np.asarray(positions, dtype=float)
    if positions.size < 2:
        return 0
    return int(np.count_nonzero(np.diff(positions) != 0))


def niz_uzetih_pozicija(position_taken: np.ndarray, start: float = 0.0) -> np.ndarray:
    """Puna putanja F_0, F_1, ..., F_T za brojanje transakcija.

    `position_taken` su F_t odluke; početna F_0=0 se dodaje da bi se
    uračunao i prvi ulazak u poziciju, i poslednja promena.
    """
    taken = np.asarray(position_taken, dtype=float)
    return np.concatenate([[start], taken])


def saberi_metrike(returns: np.ndarray, positions: np.ndarray | None = None) -> dict[str, float]:
    """Sve metrike na jednom mestu, za tabelu poređenja."""
    result = {
        "total_return": ukupan_prinos(returns),
        "annualized_return": godisnji_prinos(returns),
        "yearly_annualized_sharpe": sharpe_koeficijent(returns, yearly=True),
        "max_drawdown": maksimalni_pad(returns),
    }
    if positions is not None:
        result["num_trades"] = broj_transakcija(positions)
    return result
