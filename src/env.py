from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

# Indeksi akcija za diskretne agente (DQN)
ACTION_HOLD = 0   # neutralna pozicija F = 0
ACTION_BUY = 1    # long  F = +1
ACTION_SELL = 2   # short F = -1

# Moody notacija pozicije
POSITION_SHORT = -1.0
POSITION_NEUTRAL = 0.0
POSITION_LONG = 1.0

DISCRETE_POSITIONS = {
    ACTION_HOLD: POSITION_NEUTRAL,
    ACTION_BUY: POSITION_LONG,
    ACTION_SELL: POSITION_SHORT,
}

# Dve akcije: samo flat / long (bez shorta). Koristi se u DQN ablaciji A2.
DISCRETE_POSITIONS_LONG_FLAT = {
    ACTION_HOLD: POSITION_NEUTRAL,
    ACTION_BUY: POSITION_LONG,
}

from .data import FEATURE_COLUMNS

DEFAULT_FEATURE_TIME_WINDOW = 30
DEFAULT_TRADING_FEES = 0.0005
DEFAULT_REWARD_TYPE = "diff_sharpe"
DEFAULT_DSR_ETA = 0.04
REWARD_TYPES = ("diff_sharpe", "log_return", "step_return")


def vrati_apsolutnu_poziciju(action: int, n_actions: int = 3) -> float:
    """Zadata akcija postavlja apsolutnu Moody poziciju (ne delta)."""
    mapping = DISCRETE_POSITIONS if n_actions >= 3 else DISCRETE_POSITIONS_LONG_FLAT
    if action not in mapping:
        raise ValueError(f"Nepoznata akcija {action} za n_actions={n_actions}")
    return mapping[action]


def vrati_akciju_za_ciljnu_poziciju(target_position: float) -> int:
    """Preduzima akciju koja postavlja okruženje na željenu ciljnu poziciju F_t."""
    if target_position > 0.5:
        return ACTION_BUY
    if target_position < -0.5:
        return ACTION_SELL
    return ACTION_HOLD


def multiplikativni_prinos_koraka(
    prev_position: float, # F_t-1
    market_return: float, # z_t
    new_position: float, # F_t
    trading_fees: float, # delta
) -> float:
    """Moody (2001) jedn. (8): (1+R_t) = (1+F_{t-1}*z_t)(1-δ*|F_t-F_{t-1}|)."""
    trading_cost = trading_fees * abs(new_position - prev_position)
    return (1.0 + prev_position * market_return) * (1.0 - trading_cost) - 1.0


class TradingEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        feature_columns: list[str] = FEATURE_COLUMNS,
        window: int = DEFAULT_FEATURE_TIME_WINDOW,
        trading_fees: float = DEFAULT_TRADING_FEES,
        reward_type: str = DEFAULT_REWARD_TYPE,
        dsr_eta: float = DEFAULT_DSR_ETA,
        n_actions: int = 3,
        switch_penalty: float = 0.0,
        include_dsr_state: bool = False,
    ):
        super().__init__()
        if reward_type not in REWARD_TYPES:
            raise ValueError(f"Nepoznat reward_type: {reward_type}")
        if n_actions not in (2, 3):
            raise ValueError("n_actions mora biti 2 (flat/long) ili 3 (flat/long/short).")
        if "close" not in df.columns:
            raise ValueError("DataFrame mora imati kolonu 'close'.")

        self.df = df.reset_index(drop=True)
        self.feature_columns = list(feature_columns)
        self.window = int(window)
        self.trading_fees = float(trading_fees)
        self.reward_type = reward_type
        self.dsr_eta = float(dsr_eta)
        self.n_actions = int(n_actions)
        self.switch_penalty = float(switch_penalty)
        self.include_dsr_state = bool(include_dsr_state)

        self._features = self.df[self.feature_columns].to_numpy(dtype=np.float32)
        self._close = self.df["close"].to_numpy(dtype=np.float64) # cene na kraju svakog dana
    
        self.n_steps = len(self.df) # ukupna duzina - svi featuri!!
        if self.n_steps <= self.window + 1:
            raise ValueError("Premalo podataka za zadati prozor (window).")

        self.n_features = len(self.feature_columns)

        # rt = pt/pt-1 - 1
        self._market_return = np.empty(len(self._close), dtype=np.float64) # prazni niz za market returne
        self._market_return[0] = 0.0
        self._market_return[1:] = self._close[1:] / self._close[:-1] - 1.0 # prvih n-1 elemenata su market returni, poslednji je 0

        # Vektor observacija: feature-i iz prozora + pozicija (+ opciono A, B za DSR).
        self.feature_dim = self.window * self.n_features
        obs_dim = self.feature_dim + 1
        if self.include_dsr_state:
            obs_dim += 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_actions)

        self._resetuj_stanje()

    def _resetuj_stanje(self) -> None:
        self._t = self.window - 1  # INDEKS PRVOG DANA!! sa punim prozorom - npr indeks = 29ti za window=30
        self._position = POSITION_NEUTRAL
        self._portfolio_value = 1.0  # multiplikativno bogatstvo W_t 
        # Eksponencijalni proseci za differential Sharpe ratio.
        self._dsr_a = 0.0
        self._dsr_b = 0.0
        self.history: dict[str, list] = {
            "step_return": [],       # R_t
            "position_held": [],     # F_{t-1}: pozicija držana tokom intervala
            "position_taken": [],    # F_t: nova pozicija na kraju intervala
            "portfolio_value": [],   # W_t
        }

    def _opservacije(self) -> np.ndarray:
        win = self._features[self._t - self.window + 1 : self._t + 1].flatten()
        parts = [win, np.array([self._position], dtype=np.float32)]
        if self.include_dsr_state:
            parts.append(np.array([self._dsr_a, self._dsr_b], dtype=np.float32))
        return np.concatenate(parts).astype(np.float32)

    def _diferencijalni_sharpe(self, r: float) -> float:
        """D_t = (B*dA - 0.5*A*dB) / (B - A^2)^{3/2}, uz EMA ažuriranje A,B."""
        a_prev, b_prev = self._dsr_a, self._dsr_b
        delta_a = r - a_prev
        delta_b = r * r - b_prev
        denom = (b_prev - a_prev * a_prev) ** 1.5

        if denom < 1e-12:
            d_t = 0.0  # nedefinisano na samom početku (nedovoljno statistike)
        else:
            d_t = (b_prev * delta_a - 0.5 * a_prev * delta_b) / denom

        self._dsr_a = a_prev + self.dsr_eta * delta_a
        self._dsr_b = b_prev + self.dsr_eta * delta_b
        return float(d_t)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed) # resetovanje nasledjenih polja
        self._resetuj_stanje() # resetovanje sopstvenih polja
        return self._opservacije(), {} # vracanje prve opservacije i praznog info dict-a

    def step(self, action):
        """Vraca:
            observation_vector, reward, terminated, truncated, info
        """
        prev_position = self._position  # F_{t-1}
        new_position = vrati_apsolutnu_poziciju(int(action), n_actions=self.n_actions)

        market_r = self._market_return[self._t]
        # Moody (2001), jedn. (8): (1+R_t) = (1+F_{t-1}z_t)(1-δ|F_t-F_{t-1}|)
        step_return = multiplikativni_prinos_koraka( # u okviru ovoga se racuna da li treba ista da se radi??
            prev_position, market_r, new_position, self.trading_fees
        )

        # Multiplikativni wealth update: W_t = W_{t-1} * (1 + R_t)
        self._portfolio_value *= (1.0 + step_return)
        self._position = new_position

        if self.reward_type == "diff_sharpe":
            reward = self._diferencijalni_sharpe(step_return)
        elif self.reward_type == "step_return":
            reward = float(step_return)
        else:
            reward = float(np.log(max(1.0 + step_return, 1e-8)))

        # Regularizacija učenja: kažnjava promenu pozicije, NE ulazi u W_t.
        if self.switch_penalty > 0.0:
            reward -= self.switch_penalty * abs(new_position - prev_position) 

        # BITNO - smestanje informacija u history dict-u!!!

        self.history["step_return"].append(step_return)
        self.history["position_held"].append(prev_position)
        self.history["position_taken"].append(new_position)
        self.history["portfolio_value"].append(self._portfolio_value)

        # provera kraja pre nego sto izvrsim sledeci korak
        self._t += 1 
        terminated = self._t >= self.n_steps - 1
        truncated = False
        observation_vector = self._opservacije()
        info = {
            "step_return": step_return,
            "position_held": prev_position,
            "position_taken": new_position,
            "portfolio_value": self._portfolio_value,
        }
        return observation_vector, reward, terminated, truncated, info

    def vrati_istoriju(self) -> dict[str, np.ndarray]:
        f"""
            Pretvara self.history["key"] = [......] u recnik dict["key"] = [...]
            Kad se odigra bilo koja akcija, info se smesta u self.history dict-u.
            Da bismo iscrtali i radili sa tim informacijama, pretvaramo nizove u numpy nizove,
            u samo jednom recniku.
        """
        return {key: np.asarray(values, dtype=float) for key, values in self.history.items()}


def rrl_vremenska_serija(
    df: pd.DataFrame,
    feature_columns: list[str],
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Dnevni feature-i i tržišni prinosi za RRL batch trening/evaluaciju.

    Vraća (features, market_returns) za dane t = window-1 .. n-2 — iste korake
    kao TradingEnv, ali bez naslaganog prozora observacija (RRL koristi samo x_t + F_{t-1}).
    """
    close = df["close"].to_numpy(dtype=np.float64)
    market_return = np.empty(len(close), dtype=np.float64)
    market_return[:-1] = close[1:] / close[:-1] - 1.0
    market_return[-1] = 0.0
    feats = df[feature_columns].to_numpy(dtype=np.float32)
    lo, hi = window - 1, len(df) - 1
    
    return feats[lo:hi], market_return[lo:hi]
