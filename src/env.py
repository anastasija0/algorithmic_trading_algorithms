"""
Gymnasium okruženje za trgovanje jednim sredstvom.

Dizajn (dnevni nivo, bez look-ahead), usklađeno sa Moody & Saffell (2001):
  - U koraku t agent bira novu poziciju F_t iz {-1, 0, +1}.
  - Trading return koristi multiplikativni Moody profit (jedn. 8, bez risk-free stope):
        (1 + R_t) = (1 + F_{t-1} * z_t) * (1 - δ * |F_t - F_{t-1}|)
    gde je z_t tržišni prinos za tekući interval, a δ provizija.
  - Bogatstvo se ažurira multiplikativno:
        W_t = W_{t-1} * (1 + R_t)
  - Diskretne akcije: 0=HOLD (F=0), 1=BUY/long (F=+1), 2=SELL/short (F=-1).

Nagrada je konfigurabilna (`reward_type`):
  - "diff_sharpe": differential Sharpe ratio (Moody & Saffell, 2001)
  - "log_return": logaritamska transformacija R_t
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

# Indeksi akcija za diskretne agente (DQN, REINFORCE)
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


def vrati_apsolutnu_poziciju(action: int) -> float:
    """Akcija postavlja apsolutnu Moody poziciju F_t ∈ {-1, 0, +1} (ne delta)."""
    if action not in DISCRETE_POSITIONS:
        raise ValueError(f"Nepoznata akcija: {action}")
    return DISCRETE_POSITIONS[action]


def akcija_za_ciljnu_poziciju(target_position: float) -> int:
    """Koja akcija postavlja okruženje na željenu ciljnu poziciju F_t."""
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
    """Moody (2001) jedn. (8): (1+R_t) = (1+F_{t-1}z_t)(1-δ|F_t-F_{t-1}|)."""
    trading_cost = trading_fees * abs(new_position - prev_position)
    return (1.0 + prev_position * market_return) * (1.0 - trading_cost) - 1.0


class TradingEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        window: int = 30, # prozor posmatranja
        trading_fees: float = 0.0005, # MOZDA MOGU DA MENJAM????
        reward_type: str = "diff_sharpe", # ili "log_return"
        dsr_eta: float = 0.04, # differential sharpe ratio - eta coefficient
    ):
        super().__init__() # nasledjeni konstruktor
        if reward_type not in ("diff_sharpe", "log_return"):
            raise ValueError(f"Nepoznat reward_type: {reward_type}")
        if "close" not in df.columns:
            raise ValueError("DataFrame mora imati kolonu 'close'.")

        self.df = df.reset_index(drop=True) # resetuje indeks DataFrame-a na obične brojeve 0, 1, 2, 3, ... i baca stari indeks (datume).
        self.feature_columns = list(feature_columns)
        self.window = int(window)
        self.trading_fees = float(trading_fees)
        self.reward_type = reward_type
        self.dsr_eta = float(dsr_eta)

        self._features = self.df[self.feature_columns].to_numpy(dtype=np.float32)
        self._close = self.df["close"].to_numpy(dtype=np.float64) # cene na kraju svakog dana
    
        # rt = pt/pt-1 - 1
        self._market_return = np.empty(len(self._close), dtype=np.float64) # prazni niz za market returne
        self._market_return[0] = 0.0
        self._market_return[1:] = self._close[1:] / self._close[:-1] - 1.0 # prvih n-1 elemenata su market returni, poslednji je 0
        # self._market_return[-1] = 0.0

        self.n_steps = len(self.df) # ukupna duzina - svi featuri!!
        if self.n_steps <= self.window + 1:
            raise ValueError("Premalo podataka za zadati prozor (window).")

        n_features = len(self.feature_columns)

        # Vektor observacija: svi feature-i iz prozora + trenutna pozicija.
        obs_dim = self.window * n_features + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self._resetuj_stanje()

    def _resetuj_stanje(self) -> None:
        self._t = self.window - 1  # PRVI DAN!! sa punim prozorom - npr 29ti za window=30
        self._position = POSITION_NEUTRAL
        self._portfolio_value = 1.0  # multiplikativni wealth W_t
        # Eksponencijalni proseci za differential Sharpe ratio.
        self._dsr_a = 0.0
        self._dsr_b = 0.0
        self.history: dict[str, list] = {
            "step_return": [],
            # "position" je zadržan zbog kompatibilnosti sa postojećim metrikama.
            # Po Moody notaciji to je pozicija držana tokom intervala (F_{t-1}) = position_held!!
            "position": [],
            "position_held": [],
            "position_taken": [],
            "portfolio_value": [],
        }

    def _opservacije(self) -> np.ndarray:
        # u startu ce da bude [0:30] sto je bas 0,1,...,29!!
        win = self._features[self._t - self.window + 1 : self._t + 1].flatten()
        return np.append(win, np.float32(self._position)).astype(np.float32)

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
        # pretvara BUY, HOLD, SELL u diskretne pozicije
        new_position = vrati_apsolutnu_poziciju(int(action))  # F_t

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
        else:
            reward = float(np.log(max(1.0 + step_return, 1e-8))) # ??? 

        self.history["step_return"].append(step_return)
        self.history["position"].append(prev_position)
        self.history["position_held"].append(prev_position)
        self.history["position_taken"].append(new_position)
        self.history["portfolio_value"].append(self._portfolio_value)

        self._t += 1 
        terminated = self._t >= self.n_steps - 1
        truncated = False
        observation_vector = self._opservacije()
        info = {
            "step_return": step_return,
            "position": prev_position,
            "position_held": prev_position,
            "position_taken": new_position,
            "portfolio_value": self._portfolio_value,
        }
        return observation_vector, reward, terminated, truncated, info

    def vrati_istoriju(self) -> dict[str, np.ndarray]:
        f"""
            Pretvara self.history["key"] = [......] u recnik dict["key"] = [...]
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
