"""Evaluacija i poređenje svih strategija na test periodu.

Pokretanje (posle treninga):
    python -m src.evaluate --ticker SPY

Učitava naučene modele, pokreće svih 5 strategija (DQN, REINFORCE, RRL, Buy&Hold,
Trend Following) na test periodu kroz isto okruženje, računa metrike i pravi
grafike (krive kapitala, krive učenja) i tabelu metrika.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .agents.dqn import DQNAgent
from .agents.reinforce import REINFORCEAgent
from .agents.rrl import RRLAgent
from .baselines import odigraj_baseline, odigraj_ciljne_pozicije
from .data import ucitaj_trzisne_podatke
from .env import TradingEnv, rrl_vremenska_serija
from .metrics import kriva_kapitala, klizni_sharpe, niz_uzetih_pozicija, saberi_metrike

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODELS_DIR = RESULTS_DIR / "models"

DEFAULT_CFG = {
    "window": 30,
    "trading_fees": 0.0005,
    "reward_type": "diff_sharpe",
    "rrl_stochastic": True,
    "rrl_noise_std": 0.05,
    "seed": 42,
}

AGENT_CHOICES = ["DQN", "REINFORCE", "RRL", "Buy&Hold", "TrendFollowing"]


def ucitaj_konfiguraciju(ticker: str) -> dict:
    path = RESULTS_DIR / f"{ticker}_training.json"
    if not path.exists():
        print(f"Upozorenje: nema {path}, koristim podrazumevane parametre.")
        return dict(DEFAULT_CFG)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["config"]


def ucitaj_krive_ucenja(ticker: str) -> dict | None:
    path = RESULTS_DIR / f"{ticker}_training.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["learning_curves"]


def odigraj_politiku(env: TradingEnv, agent) -> dict[str, np.ndarray]:
    """Pokreće diskretnog agenta (DQN/REINFORCE) greedy kroz okruženje."""
    state, _ = env.reset()
    done = False
    while not done:
        action = agent.izaberi_akciju(state, greedy=True)
        state, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return env.vrati_istoriju()


def napravi_okruzenje(df, feature_columns, cfg) -> TradingEnv:
    return TradingEnv(
        df,
        feature_columns,
        window=cfg["window"],
        trading_fees=cfg["trading_fees"],
        reward_type=cfg["reward_type"],
        # continuous=continuous,
        # position_bounds=position_bounds,
    )


def evaluiraj_sve(ticker: str, selected_agents: set[str]) -> dict[str, dict[str, np.ndarray]]:
    cfg = ucitaj_konfiguraciju(ticker)
    data = ucitaj_trzisne_podatke(ticker)
    test = data.test
    fcols = data.feature_columns
    window = cfg["window"]
    results: dict[str, dict[str, np.ndarray]] = {}

    # --- RL agenti ---
    need_discrete_policy = bool({"DQN", "REINFORCE"} & selected_agents)
    state_dim = None
    if need_discrete_policy:
        state_dim = napravi_okruzenje(test, fcols, cfg).observation_space.shape[0]

    if "DQN" in selected_agents:
        dqn = DQNAgent(state_dim, n_actions=3)
        dqn.ucitaj(str(MODELS_DIR / f"{ticker}_dqn.pt"))
        results["DQN"] = odigraj_politiku(napravi_okruzenje(test, fcols, cfg), dqn)

    if "REINFORCE" in selected_agents:
        rf = REINFORCEAgent(state_dim, n_actions=3)
        rf.ucitaj(str(MODELS_DIR / f"{ticker}_reinforce.pt"))
        results["REINFORCE"] = odigraj_politiku(napravi_okruzenje(test, fcols, cfg), rf)

    if "RRL" in selected_agents:
        rrl = RRLAgent(
            len(fcols),
            trading_fees=cfg["trading_fees"],
            noise_std=cfg.get("rrl_noise_std", 0.05),
        )
        rrl.ucitaj(str(MODELS_DIR / f"{ticker}_rrl.pt"))
        feats, _ = rrl_vremenska_serija(test, fcols, window)
        rrl_positions = rrl.predvidi_pozicije(feats)
        rrl_env = napravi_okruzenje(test, fcols, cfg)
        results["RRL"] = odigraj_ciljne_pozicije(rrl_env, rrl_positions)

    # --- Baseline strategije ---
    if "Buy&Hold" in selected_agents:
        results["Buy&Hold"] = odigraj_baseline("Buy&Hold", napravi_okruzenje(test, fcols, cfg), test, window)
    if "TrendFollowing" in selected_agents:
        results["TrendFollowing"] = odigraj_baseline(
            "TrendFollowing", napravi_okruzenje(test, fcols, cfg), test, window
        )

    return results, test, window


def napravi_tabelu_metrika(results: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, float]]:
    table = {}
    for name, hist in results.items():
        table[name] = saberi_metrike(
            hist["step_return"],
            niz_uzetih_pozicija(hist["position_taken"]),
        )
    return table


def ispisi_tabelu(table: dict[str, dict[str, float]]) -> None:
    cols = ["total_return", "annualized_return", "sharpe", "max_drawdown", "num_trades"]
    header = f"{'Strategija':<16}" + "".join(f"{c:>20}" for c in cols)
    print("\n" + header)
    print("-" * len(header))
    for name, m in table.items():
        row = f"{name:<16}"
        for c in cols:
            v = m.get(c, float('nan'))
            row += f"{v:>20.4f}" if c != "num_trades" else f"{int(v):>20d}"
        print(row)


def sacuvaj_tabelu_csv(table: dict[str, dict[str, float]], path: Path) -> None:
    cols = ["total_return", "annualized_return", "sharpe", "max_drawdown", "num_trades"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["strategy"] + cols)
        for name, m in table.items():
            writer.writerow([name] + [m.get(c, "") for c in cols])


def nacrtaj_krivu_kapitala(results, test, window, ticker: str, path: Path) -> None:
    dates = test.index[window:]
    plt.figure(figsize=(12, 6))
    for name, hist in results.items():
        curve = kriva_kapitala(hist["step_return"])
        n = min(len(dates), len(curve))
        plt.plot(dates[:n], curve[:n], label=name, linewidth=1.6)
    plt.title(f"Poređenje strategija na test periodu — {ticker}\nKriva kapitala (equity curve, start = 1.0)")
    plt.xlabel("Datum")
    plt.ylabel("Vrednost portfolija")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def nacrtaj_krive_ucenja(curves: dict, ticker: str, path: Path, selected_agents: set[str]) -> None:
    if curves is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    plotted_discrete = []
    if "DQN" in selected_agents and curves.get("dqn"):
        ax.plot(range(1, len(curves["dqn"]) + 1), curves["dqn"], label="DQN", marker="o", ms=3)
        plotted_discrete.append("DQN")
    if "REINFORCE" in selected_agents and curves.get("reinforce"):
        ax.plot(range(1, len(curves["reinforce"]) + 1), curves["reinforce"], label="REINFORCE", marker="s", ms=3)
        plotted_discrete.append("REINFORCE")
    ax.set_title(
        f"Trening: {' i '.join(plotted_discrete)}" if plotted_discrete else "Trening: DQN / REINFORCE (nema podataka)"
    )
    ax.set_xlabel("Epizoda")
    ax.set_ylabel("Vrednost portfolija na kraju epizode (trening)")
    if ax.lines:
        ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    if "RRL" in selected_agents and curves.get("rrl_sharpe"):
        ax2.plot(range(1, len(curves["rrl_sharpe"]) + 1), curves["rrl_sharpe"], color="green")
    ax2.set_title("Trening: RRL")
    ax2.set_xlabel("Epoha")
    ax2.set_ylabel("Sharpe ratio na trening skupu")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(f"Krive učenja po agentu — {ticker}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def poravnata_serija_cene(test_df, window: int, n_steps: int) -> np.ndarray:
    """Close cena usklađena sa koracima okruženja (indeksi window-1 .. window-1+n_steps-1)."""
    close = test_df["close"].to_numpy(dtype=float)
    lo = window - 1
    return close[lo : lo + n_steps]


def nacrtaj_ucenje_i_sharpe_jednog_agenta(
    agent_name: str,
    step_returns: Sequence[float],
    path: Path,
    *,
    price_series: Sequence[float] | None = None,
    signal_series: Sequence[float] | None = None,
    sharpe_window: int = 30,
    learning_curve: Sequence[float] | None = None,
    learning_ylabel: str = "Trening metrika",
    ticker: str | None = None,
) -> None:
    """4x1 graf na test skupu: cena, signal, profit (%), klizni običan Sharpe."""
    del learning_curve, learning_ylabel

    returns = np.asarray(step_returns, dtype=float)
    if returns.size == 0:
        return

    prices = np.asarray(price_series, dtype=float) if price_series is not None else None
    signal = (
        np.asarray(signal_series, dtype=float)
        if signal_series is not None
        else np.zeros(returns.size, dtype=float)
    )

    n = returns.size
    if prices is not None:
        n = min(n, prices.size, signal.size)
    else:
        n = min(n, signal.size)

    returns = returns[:n]
    signal = signal[:n]
    x = np.arange(n)

    profit_pct = (kriva_kapitala(returns) - 1.0) * 100.0
    sharpe_time = klizni_sharpe(returns, window=sharpe_window, yearly=False)

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    ax_price, ax_signal, ax_profit, ax_sharpe = axes

    if prices is not None:
        ax_price.plot(x, prices[:n], color="black", linewidth=1.0)
    ax_price.set_title("Cena akcije na test skupu")
    ax_price.set_ylabel("Cena")
    ax_price.grid(True, alpha=0.3)

    ax_signal.step(x, signal, where="post", color="black", linewidth=1.0)
    ax_signal.axhline(0, color="black", linestyle=":", linewidth=0.8)
    ax_signal.set_yticks([-1, 0, 1])
    ax_signal.set_yticklabels(["SHORT (-1)", "HOLD (0)", "LONG (+1)"])
    ax_signal.set_title("Pozicija koju agent drži (F_t)")
    ax_signal.set_ylabel("Pozicija")
    ax_signal.grid(True, alpha=0.3)

    ax_profit.plot(x, profit_pct, color="black", linewidth=1.0)
    ax_profit.set_title("Kumulativni profit")
    ax_profit.set_ylabel("Profit (%)")
    ax_profit.grid(True, alpha=0.3)

    ax_sharpe.plot(x, sharpe_time, color="black", linewidth=1.0)
    ax_sharpe.set_title(f"Klizni Sharpe koeficijent (prozor = {sharpe_window} dana)")
    ax_sharpe.set_ylabel("Sharpe")
    ax_sharpe.set_xlabel("Vremenski korak (dan)")
    ax_sharpe.grid(True, alpha=0.3)

    naslov = f"{agent_name} — rezultati na test periodu" + (f" ({ticker})" if ticker else "")
    fig.suptitle(naslov, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluacija i poređenje strategija.")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument(
        "--agents",
        nargs="+",
        choices=AGENT_CHOICES,
        default=list(AGENT_CHOICES),
        help="Koje strategije da evaluiram.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    selected_agents = set(args.agents)
    print(f"Evaluiram strategije: {', '.join(args.agents)}")
    results, test, window = evaluiraj_sve(args.ticker, selected_agents)

    table = napravi_tabelu_metrika(results)
    ispisi_tabelu(table)

    csv_path = RESULTS_DIR / f"{args.ticker}_metrics.csv"
    sacuvaj_tabelu_csv(table, csv_path)
    nacrtaj_krivu_kapitala(results, test, window, args.ticker, RESULTS_DIR / f"{args.ticker}_equity.png")
    nacrtaj_krive_ucenja(
        ucitaj_krive_ucenja(args.ticker),
        args.ticker,
        RESULTS_DIR / f"{args.ticker}_learning.png",
        selected_agents,
    )

    print(f"\nTabela metrika: {csv_path}")
    print(f"Grafici: {RESULTS_DIR / (args.ticker + '_equity.png')}, {RESULTS_DIR / (args.ticker + '_learning.png')}")


if __name__ == "__main__":
    main()
