"""DQN eksperimenti po fazama — jedan faktor u odnosu na kontrolni baseline.

Pokretanje iz pipeline.ipynb:
    from src.dqn_experiment import preseti, faza, pokreni_dqn_eksperiment
    cfg = preseti()["control"]          # ili faza(1) za listu imena
    pokreni_dqn_eksperiment(cfg, RESULTS_ROOT)
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .agents.dqn import DQNAgent
from .data import _fit_pca, primeni_pca, ucitaj_trzisne_podatke
from .env import TradingEnv
from .evaluate import nacrtaj_ucenje_i_sharpe_jednog_agenta, poravnata_serija_cene
from .metrics import kriva_kapitala, niz_uzetih_pozicija, saberi_metrike, sharpe_koeficijent


@dataclass
class DQNConfig:
    name: str = "control"
    ticker: str = "SPY"
    start: str = "2010-01-01"
    end: str = "2026-06-30"
    train_end: str = "2022-12-31"
    volume_window: int = 60
    normalize_mode: str = "zscore"
    extra_indicators: bool = False
    feature_set: str = "all5"
    pca_daily: int | None = None
    pca_window: int | None = None
    window: int = 30
    val_fraction: float = 0.15
    trading_fees: float = 0.0005
    reward_type: str = "log_return"
    include_dsr_state: bool = False
    switch_penalty: float = 0.0
    n_actions: int = 3
    dsr_eta: float = 0.04
    hidden: tuple[int, ...] = (64, 64)
    dropout: float = 0.0
    weight_decay: float = 1e-4
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    warmup: int = 1000
    target_sync: int = 500
    tau: float = 0.0
    double_dqn: bool = True
    epsilon_constant: float | None = None
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int | None = None
    sticky_kappa: float = 0.0
    episodes: int = 40
    patience: int = 15
    seed: int = 42
    sharpe_rolling_window: int = 30
    napomena: str = ""

    def to_json(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


def control(**overrides) -> DQNConfig:
    cfg = DQNConfig()
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def _p(name: str, **overrides) -> DQNConfig:
    return control(name=name, **overrides)


def preseti() -> dict[str, DQNConfig]:
    """Svi imenovani eksperimenti. Svaki menja jedan (ili jasno označen) faktor."""
    out: dict[str, DQNConfig] = {}

    out["control"] = control(napomena="Preporučeni DQN baseline: log-prinos, Double DQN, ε-decay.")

    # --- Faza 1: nagrada / MDP ---
    out["R1_dsr"] = _p("R1_dsr", reward_type="diff_sharpe", napomena="DSR nagrada kao RRL, bez A,B u stanju.")
    out["R1_log_return"] = _p("R1_log_return", reward_type="log_return", napomena="Isto što i control.")
    out["R1_step_return"] = _p("R1_step_return", reward_type="step_return")
    out["R2_dsr_in_state"] = _p(
        "R2_dsr_in_state",
        reward_type="diff_sharpe",
        include_dsr_state=True,
        gamma=1.0,
        napomena="Markov DSR: A,B u stanju i gamma=1.",
    )
    out["R3_gamma_09"] = _p("R3_gamma_09", gamma=0.9)
    out["R3_gamma_0999"] = _p("R3_gamma_0999", gamma=0.999)
    out["R3_gamma_10"] = _p("R3_gamma_10", gamma=1.0)
    out["R4_penalty_1e-4"] = _p("R4_penalty_1e-4", switch_penalty=1e-4)
    out["R4_penalty_5e-4"] = _p("R4_penalty_5e-4", switch_penalty=5e-4)
    out["R4_penalty_1e-3"] = _p("R4_penalty_1e-3", switch_penalty=1e-3)

    # --- Faza 2: kapacitet mreže ---
    out["N1_32"] = _p("N1_32", hidden=(32,))
    out["N1_128_128"] = _p("N1_128_128", hidden=(128, 128))
    out["N1_64_64_64"] = _p("N1_64_64_64", hidden=(64, 64, 64))
    out["N2_wd_0"] = _p("N2_wd_0", weight_decay=0.0)
    out["N2_wd_1e-3"] = _p("N2_wd_1e-3", weight_decay=1e-3)
    out["N3_dropout_01"] = _p("N3_dropout_01", dropout=0.1)
    out["N3_dropout_02"] = _p("N3_dropout_02", dropout=0.2)
    out["N4_no_double"] = _p("N4_no_double", double_dqn=False)
    out["N5_sync_20"] = _p("N5_sync_20", target_sync=20, tau=0.0)
    out["N5_sync_200"] = _p("N5_sync_200", target_sync=200, tau=0.0)
    out["N5_soft"] = _p("N5_soft", tau=0.005, target_sync=0)

    # --- Faza 3: replay / istraživanje ---
    out["B1_1k"] = _p("B1_1k", buffer_size=1000, warmup=1000)
    out["B1_10k"] = _p("B1_10k", buffer_size=10_000)
    out["B2_32"] = _p("B2_32", batch_size=32)
    out["B2_128"] = _p("B2_128", batch_size=128)
    out["B3_eps_const"] = _p("B3_eps_const", epsilon_constant=0.1)
    out["B3_eps_to_001"] = _p("B3_eps_to_001", epsilon_end=0.01)

    # --- Faza 4: reprezentacija ---
    for w in (1, 5, 10, 20, 30):
        out[f"W{w}"] = _p(f"W{w}", window=w)
    out["V20"] = _p("V20", volume_window=20)
    out["V60"] = _p("V60", volume_window=60)
    out["V120"] = _p("V120", volume_window=120)
    out["feat_close_only"] = _p("feat_close_only", feature_set="close_only")
    out["feat_no_volume"] = _p("feat_no_volume", feature_set="no_volume")
    out["feat_all5"] = _p("feat_all5", feature_set="all5")
    out["feat_all5_ti"] = _p("feat_all5_ti", feature_set="all5_ti", extra_indicators=True)
    out["feat_ti_pca5"] = _p(
        "feat_ti_pca5", feature_set="all5_ti", extra_indicators=True, pca_daily=5
    )
    out["norm_minmax"] = _p("norm_minmax", normalize_mode="minmax")
    out["norm_none"] = _p("norm_none", normalize_mode="none")
    out["pca_window_10"] = _p("pca_window_10", pca_window=10)
    out["pca_window_20"] = _p("pca_window_20", pca_window=20)
    out["pca_window_40"] = _p("pca_window_40", pca_window=40)

    # --- Faza 5: prostor akcija ---
    out["A2_long_flat"] = _p("A2_long_flat", n_actions=2)
    out["A3_sticky_01"] = _p("A3_sticky_01", sticky_kappa=0.1)
    out["A3_sticky_05"] = _p("A3_sticky_05", sticky_kappa=0.5)

    return out


FAZE: dict[str, list[str]] = {
    "0": ["control"],
    "1": [
        "R1_dsr",
        "R1_log_return",
        "R1_step_return",
        "R2_dsr_in_state",
        "R3_gamma_09",
        "R3_gamma_0999",
        "R3_gamma_10",
        "R4_penalty_1e-4",
        "R4_penalty_5e-4",
        "R4_penalty_1e-3",
    ],
    "2": [
        "N1_32",
        "N1_128_128",
        "N1_64_64_64",
        "N2_wd_0",
        "N2_wd_1e-3",
        "N3_dropout_01",
        "N3_dropout_02",
        "N4_no_double",
        "N5_sync_20",
        "N5_sync_200",
        "N5_soft",
    ],
    "3": ["B1_1k", "B1_10k", "B2_32", "B2_128", "B3_eps_const", "B3_eps_to_001"],
    "4": [
        "W1",
        "W5",
        "W10",
        "W20",
        "W30",
        "V20",
        "V60",
        "V120",
        "feat_close_only",
        "feat_no_volume",
        "feat_all5",
        "feat_all5_ti",
        "feat_ti_pca5",
        "norm_minmax",
        "norm_none",
        "pca_window_10",
        "pca_window_20",
        "pca_window_40",
    ],
    "5": ["A2_long_flat", "A3_sticky_01", "A3_sticky_05"],
}


def faza(broj: int | str) -> list[str]:
    key = str(broj)
    if key not in FAZE:
        raise ValueError(f"Nepoznata faza {broj}. Dozvoljeno: {list(FAZE)}")
    return list(FAZE[key])


def stampaj_presete() -> None:
    catalog = preseti()
    print("DQN eksperimenti (jedan faktor u odnosu na control):\n")
    for phase, names in FAZE.items():
        print(f"  Faza {phase}:")
        for name in names:
            cfg = catalog[name]
            extra = f"  — {cfg.napomena}" if cfg.napomena else ""
            print(f"    {name}{extra}")
        print()


class _WindowPca:
    def __init__(self, mean: np.ndarray, components: np.ndarray, feature_dim: int):
        self.mean = mean
        self.components = components
        self.feature_dim = feature_dim

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        extra = np.asarray(obs[self.feature_dim :], dtype=np.float32)
        z = primeni_pca(
            np.asarray(obs[: self.feature_dim], dtype=np.float64).reshape(1, -1),
            self.mean,
            self.components,
        )[0]
        return np.concatenate([z.astype(np.float32), extra])


def _napravi_okruzenje(df, feature_columns: list[str], cfg: DQNConfig) -> TradingEnv:
    return TradingEnv(
        df,
        feature_columns,
        window=cfg.window,
        trading_fees=cfg.trading_fees,
        reward_type=cfg.reward_type,
        dsr_eta=cfg.dsr_eta,
        n_actions=cfg.n_actions,
        switch_penalty=cfg.switch_penalty,
        include_dsr_state=cfg.include_dsr_state,
    )


def _fit_window_pca(df, feature_columns, window: int, n_components: int) -> _WindowPca:
    feats = df[feature_columns].to_numpy(dtype=np.float64)
    rows = [feats[t - window + 1 : t + 1].flatten() for t in range(window - 1, len(df))]
    mean, components = _fit_pca(np.stack(rows), n_components)
    return _WindowPca(mean, components, window * len(feature_columns))


def _metrike_istorije(hist: dict[str, np.ndarray]) -> dict[str, float]:
    pos = niz_uzetih_pozicija(hist["position_taken"])
    m = saberi_metrike(hist["step_return"], pos)
    taken = np.asarray(hist["position_taken"], dtype=float)
    m["frac_long"] = float(np.mean(taken > 0.5))
    m["frac_short"] = float(np.mean(taken < -0.5))
    m["frac_flat"] = float(np.mean(np.abs(taken) <= 0.5))
    return m


def odigraj_dqn(
    env: TradingEnv,
    agent: DQNAgent,
    transform_obs=None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    state, _ = env.reset()
    if transform_obs is not None:
        state = transform_obs(state)
    done = False
    q_gaps: list[float] = []
    while not done:
        action, q = agent.izaberi_akciju(
            state, greedy=True, current_position=env._position, vrati_q=True
        )
        if q is not None and q.size >= 2:
            q_sorted = np.sort(q)
            q_gaps.append(float(q_sorted[-1] - q_sorted[-2]))
        next_state, _, terminated, truncated, _ = env.step(action)
        state = transform_obs(next_state) if transform_obs is not None else next_state
        done = terminated or truncated
    hist = env.vrati_istoriju()
    extra = {
        "mean_q_gap": float(np.mean(q_gaps)) if q_gaps else 0.0,
        "median_q_gap": float(np.median(q_gaps)) if q_gaps else 0.0,
    }
    return hist, extra


def _napravi_agenta(state_dim: int, cfg: DQNConfig) -> DQNAgent:
    eps_kw: dict = {}
    if cfg.epsilon_constant is not None:
        eps_kw["epsilon"] = cfg.epsilon_constant
    else:
        eps_kw["epsilon"] = None
        eps_kw["epsilon_start"] = cfg.epsilon_start
        eps_kw["epsilon_end"] = cfg.epsilon_end
        eps_kw["epsilon_decay_episodes"] = cfg.epsilon_decay_episodes
    return DQNAgent(
        state_dim=state_dim,
        n_actions=cfg.n_actions,
        hidden=cfg.hidden,
        dropout=cfg.dropout,
        gamma=cfg.gamma,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        buffer_size=cfg.buffer_size,
        warmup=min(cfg.warmup, cfg.buffer_size),
        target_sync=cfg.target_sync,
        tau=cfg.tau,
        double_dqn=cfg.double_dqn,
        sticky_kappa=cfg.sticky_kappa,
        seed=cfg.seed,
        **eps_kw,
    )


def _sacuvaj_metrics_csv(path: Path, metrics: dict[str, float]) -> None:
    cols = ["total_return", "annualized_return", "sharpe", "max_drawdown", "num_trades"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["strategy"] + cols)
        row = ["agent"]
        for c in cols:
            if c == "sharpe":
                row.append(metrics.get("yearly_annualized_sharpe", metrics.get("sharpe", "")))
            else:
                row.append(metrics.get(c, ""))
        writer.writerow(row)


def _nacrtaj_krivulje(train: list[float], val: list[float], path: Path, title: str) -> None:
    plt.figure(figsize=(10, 4.5))
    plt.plot(range(1, len(train) + 1), train, label="train greedy Sharpe", marker="o", ms=3)
    plt.plot(range(1, len(val) + 1), val, label="val greedy Sharpe", marker="s", ms=3)
    plt.xlabel("Epizoda")
    plt.ylabel("Anualizovani Sharpe")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def _dopuni_summary(summary_path: Path, row: dict) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "name",
        "seed",
        "best_episode",
        "train_sharpe",
        "val_sharpe",
        "test_sharpe",
        "test_return",
        "test_num_trades",
        "mean_q_gap",
        "frac_long",
        "frac_short",
        "frac_flat",
        "stopped_early",
    ]
    write_header = not summary_path.exists()
    with open(summary_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in cols})


def pokreni_dqn_eksperiment(
    cfg: DQNConfig,
    results_root: Path,
    verbose: bool = True,
) -> dict:
    """Trenira DQN, evaluira greedy na train/val/test, čuva artefakte i dijagnostiku."""
    results_root = Path(results_root)
    run_dir = results_root / "DQN" / "experiments" / f"{cfg.name}_seed{cfg.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    data = ucitaj_trzisne_podatke(
        cfg.ticker,
        start=cfg.start,
        end=cfg.end,
        train_end=cfg.train_end,
        volume_window=cfg.volume_window,
        normalize_mode=cfg.normalize_mode,
        extra_indicators=cfg.extra_indicators,
        feature_set=cfg.feature_set,
        pca_daily=cfg.pca_daily,
    )
    fcols = data.feature_columns
    n_train_total = len(data.train)
    val_len = int(n_train_total * cfg.val_fraction)
    inner_train = data.train.iloc[: n_train_total - val_len]
    inner_val = data.train.iloc[n_train_total - val_len - cfg.window :]

    train_env = _napravi_okruzenje(inner_train.reset_index(drop=True), fcols, cfg)
    val_env = _napravi_okruzenje(inner_val.reset_index(drop=True), fcols, cfg)
    test_env = _napravi_okruzenje(data.test, fcols, cfg)
    # Greedy train eval na istom inner-train nizu (bez ε).
    train_eval_env = _napravi_okruzenje(inner_train.reset_index(drop=True), fcols, cfg)

    transform = None
    state_dim = int(train_env.observation_space.shape[0])
    if cfg.pca_window is not None and cfg.pca_window > 0:
        transform = _fit_window_pca(
            inner_train.reset_index(drop=True), fcols, cfg.window, cfg.pca_window
        )
        extra = 1 + (2 if cfg.include_dsr_state else 0)
        state_dim = int(transform.components.shape[0] + extra)

    agent = _napravi_agenta(state_dim, cfg)
    if verbose:
        print(
            f"\n=== DQN [{cfg.name}] seed={cfg.seed} ===\n"
            f"  nagrada={cfg.reward_type}  window={cfg.window}  "
            f"state_dim={state_dim}  n_actions={cfg.n_actions}\n"
            f"  inner_train={len(inner_train)} dana, val={val_len} dana, "
            f"test={len(data.test)} dana"
        )

    train_curve: list[float] = []
    val_curve: list[float] = []
    best_val = -np.inf
    best_state = None
    best_episode = -1
    no_improve = 0
    stopped_early = False

    for ep in range(cfg.episodes):
        eps = agent.postavi_epsilon_za_epizodu(ep, cfg.episodes)
        state, _ = train_env.reset()
        if transform is not None:
            state = transform(state)
        done = False
        while not done:
            action = agent.izaberi_akciju(state, greedy=False, current_position=train_env._position)
            next_state, reward, terminated, truncated, _ = train_env.step(action)
            done = terminated or truncated
            ns = transform(next_state) if transform is not None else next_state
            agent.zapamti(state, action, reward, ns, done)
            agent.azuriraj()
            state = ns

        train_hist, _ = odigraj_dqn(train_eval_env, agent, transform)
        val_hist, _ = odigraj_dqn(val_env, agent, transform)
        train_s = float(sharpe_koeficijent(train_hist["step_return"], yearly=True))
        val_s = float(sharpe_koeficijent(val_hist["step_return"], yearly=True))
        train_curve.append(train_s)
        val_curve.append(val_s)
        if val_s > best_val:
            best_val = val_s
            best_episode = ep + 1
            no_improve = 0
            best_state = {k: v.detach().clone() for k, v in agent.q.state_dict().items()}
        else:
            no_improve += 1
        if verbose:
            print(
                f"  [{cfg.name}] ep {ep + 1}/{cfg.episodes}  ε={eps:.3f}  "
                f"train_greedy={train_s:.4f}  val_greedy={val_s:.4f}"
            )
        if no_improve >= cfg.patience:
            stopped_early = True
            if verbose:
                print(f"  [{cfg.name}] early stopping posle epizode {ep + 1}")
            break

    if best_state is None:
        best_state = {k: v.detach().clone() for k, v in agent.q.state_dict().items()}
        best_episode = cfg.episodes
    agent.q.load_state_dict(best_state)
    agent.target.load_state_dict(best_state)
    agent.sacuvaj(str(run_dir / "model.pt"))

    train_hist, train_diag = odigraj_dqn(train_eval_env, agent, transform)
    val_hist, val_diag = odigraj_dqn(val_env, agent, transform)
    test_hist, test_diag = odigraj_dqn(test_env, agent, transform)
    train_m = _metrike_istorije(train_hist)
    val_m = _metrike_istorije(val_hist)
    test_m = _metrike_istorije(test_hist)

    diagnostics = {
        "best_episode": best_episode,
        "stopped_early": stopped_early,
        "train": {**train_m, **train_diag},
        "val": {**val_m, **val_diag},
        "test": {**test_m, **test_diag},
        "learning_curves": {"train_greedy_sharpe": train_curve, "val_greedy_sharpe": val_curve},
    }

    _sacuvaj_metrics_csv(run_dir / "metrics.csv", test_m)
    np.savez_compressed(run_dir / "test_history.npz", **test_hist)
    np.save(run_dir / "equity.npy", kriva_kapitala(test_hist["step_return"]))
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg.to_json(), fh, indent=2)
    with open(run_dir / "diagnostics.json", "w", encoding="utf-8") as fh:
        json.dump(diagnostics, fh, indent=2)

    n_steps = len(test_hist["step_return"])
    nacrtaj_ucenje_i_sharpe_jednog_agenta(
        agent_name=f"DQN:{cfg.name}",
        step_returns=test_hist["step_return"],
        path=run_dir / "test_signal.png",
        price_series=poravnata_serija_cene(data.test, cfg.window, n_steps),
        signal_series=test_hist["position_taken"],
        sharpe_window=cfg.sharpe_rolling_window,
        ticker=cfg.ticker,
    )
    _nacrtaj_krivulje(
        train_curve,
        val_curve,
        run_dir / "train_val_sharpe.png",
        f"DQN {cfg.name} — greedy Sharpe (train vs val)",
    )

    summary_row = {
        "name": cfg.name,
        "seed": cfg.seed,
        "best_episode": best_episode,
        "train_sharpe": train_m["yearly_annualized_sharpe"],
        "val_sharpe": val_m["yearly_annualized_sharpe"],
        "test_sharpe": test_m["yearly_annualized_sharpe"],
        "test_return": test_m["total_return"],
        "test_num_trades": test_m["num_trades"],
        "mean_q_gap": test_diag["mean_q_gap"],
        "frac_long": test_m["frac_long"],
        "frac_short": test_m["frac_short"],
        "frac_flat": test_m["frac_flat"],
        "stopped_early": stopped_early,
    }
    _dopuni_summary(results_root / "DQN" / "ablation_summary.csv", summary_row)

    if cfg.name == "control":
        legacy = results_root / "DQN"
        legacy.mkdir(parents=True, exist_ok=True)
        _sacuvaj_metrics_csv(legacy / "metrics.csv", test_m)
        with open(legacy / "run_config.json", "w", encoding="utf-8") as fh:
            json.dump(cfg.to_json(), fh, indent=2)
        agent.sacuvaj(str(legacy / "model.pt"))

    if verbose:
        print(
            f"  Sačuvano: {run_dir}\n"
            f"  TEST  return={test_m['total_return']:.4f}  "
            f"sharpe={test_m['yearly_annualized_sharpe']:.4f}  "
            f"trades={int(test_m['num_trades'])}  q_gap={test_diag['mean_q_gap']:.4f}\n"
            f"  TRAIN greedy sharpe={train_m['yearly_annualized_sharpe']:.4f}  "
            f"VAL greedy sharpe={val_m['yearly_annualized_sharpe']:.4f}  "
            f"best_ep={best_episode}"
        )
    return {"dir": run_dir, "diagnostics": diagnostics, "test_metrics": test_m, "cfg": cfg}


def pokreni_listu(
    names: list[str],
    results_root: Path,
    seeds: list[int] | None = None,
    overrides: dict | None = None,
    catalog: dict[str, DQNConfig] | None = None,
) -> list[dict]:
    catalog = catalog or preseti()
    seeds = seeds or [42]
    overrides = overrides or {}
    results = []
    for name in names:
        if name not in catalog:
            raise ValueError(f"Nepoznat eksperiment '{name}'. Pozovi stampaj_presete().")
        for seed in seeds:
            cfg = replace(catalog[name], seed=seed, **overrides)
            results.append(pokreni_dqn_eksperiment(cfg, results_root))
    return results
