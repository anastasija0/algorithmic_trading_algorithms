"""
RRL agent - Recurrent Reinforcement Learning (Moody & Saffell, 2001).

Implementira dve varijante politike:
  - determinističku: F_t = tanh(w . x_t + u * F_{t-1} + b)
  - stohastičnu:    F_t = tanh(w . x_t + u * F_{t-1} + b + sigma * eps_t),
                    eps_t ~ N(0, 1)

Prinos koraka (Moody jedn. 8, multiplikativni profit):
    (1 + R_t) = (1 + F_{t-1} * r_t) * (1 - delta * |F_t - F_{t-1}|)

Cilj je maksimizacija Sharpe odnosa niza {R_t}.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class RRLAgent:
    def __init__(
        self,
        n_features: int,
        trading_fees: float = 0.0005,
        lr: float = 0.01,
        noise_std: float = 0.05,
        seed: int | None = None,
        device: str | None = None,
    ):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.device = torch.device(device or "cpu")
        self.n_features = n_features
        self.delta = float(trading_fees)
        self.noise_std = float(max(0.0, noise_std))

        # Parametri politike: w (tezine feature-a), u (rekurencija), b (bias).
        self.w = nn.Parameter(torch.zeros(n_features, device=self.device))
        # tensori oblika (1,) -> mora b[0], u[0] ako hocemo da ih koristimo kao skalare!!
        self.u = nn.Parameter(torch.zeros(1, device=self.device))
        self.b = nn.Parameter(torch.zeros(1, device=self.device))
        self.optimizer = torch.optim.Adam([self.w, self.u, self.b], lr=lr)


    """
        Rekurentno racunamo niz pozicija F_t za sve korake (zadrzavamo grad).
    """
    def _racunaj_pozicije(self, features: torch.Tensor, stochastic: bool = False) -> torch.Tensor:
        """
            Vraca: F_t u (-1, 1) za evaluaciju (bez gradijenta).
        """
        linear = features @ self.w + self.b[0]  # (T,)
        u = self.u[0]
        F_prev = torch.zeros((), device=self.device)
        # positions taken ili held?? Meni ima smisla taken jer prev stavljamo na 0??
        positions_taken = []
        for t in range(linear.shape[0]):
            noise = torch.randn((), device=self.device) * self.noise_std if stochastic else 0.0
            F_t = torch.tanh(linear[t] + u * F_prev + noise)
            positions_taken.append(F_t)
            F_prev = F_t
        return torch.stack(positions_taken)

    """
        Rekurentno racunamo niz prinosa R_t za sve korake (zadrzavamo grad).
    """
    def _racunaj_prinose(self, positions: torch.Tensor, market_returns: torch.Tensor) -> torch.Tensor:
        prev = torch.cat([torch.zeros(1, device=self.device), positions[:-1]])
        cost = self.delta * torch.abs(positions - prev)
        return (1.0 + prev * market_returns) * (1.0 - cost) - 1.0

    @staticmethod
    def _sharpe_odnos(returns: torch.Tensor) -> torch.Tensor:
        mean = returns.mean()
        std = returns.std(unbiased=True)
        return mean / (std + 1e-8) # sharpe odnos mean/std 

    def treniraj(
        self,
        features: np.ndarray,
        market_returns: np.ndarray,
        epochs: int = 300,
        stochastic: bool = True,
        verbose: bool = False,
    ) -> list[float]:
        """Batch RRL: gradijentni uspon po Sharpe ratiju nad trening skupom."""
        feat_array = torch.as_tensor(features, dtype=torch.float32, device=self.device) 
        returns_array = torch.as_tensor(market_returns, dtype=torch.float32, device=self.device)
        history = []
        for epoch in range(epochs):
            positions = self._racunaj_pozicije(feat_array, stochastic=stochastic)
            returns = self._racunaj_prinose(positions, returns_array)
            sharpe = self._sharpe_odnos(returns)
            loss = -sharpe
            # nagradu racunamo kao -sharpe jer optimizujemo u smeru BOLJEG Sharpe-a!!

            # gradijentni uspon po Sharpe ratiju nad trening skupom.
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([self.w, self.u, self.b], 5.0)
            self.optimizer.step()

            # sacuvamo Sharpe ratio za trenutnu epohu
            history.append(float(sharpe.item()))
            if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
                mode = "stochastic" if stochastic else "deterministic"
                print(f"  RRL ({mode}) epoch {epoch:4d}  Sharpe={sharpe.item():.4f}")
        return history

    """
        Predvidamo pozicije F_t za sve korake (GASIM optimizaciju gradijenta!!).
    """
    @torch.no_grad() 
    def predvidi_pozicije(self, features: np.ndarray, stochastic: bool = False) -> np.ndarray:
        """Pozicije F_t u (-1, 1) za evaluaciju (bez gradijenta)."""
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)

        return self._racunaj_pozicije(x, stochastic=stochastic).cpu().numpy()

    def sacuvaj(self, path: str) -> None:
        torch.save(
            {"w": self.w.detach(), "u": self.u.detach(), "b": self.b.detach(), "noise_std": self.noise_std},
            path,
        )
        # detach() = "uzmi brojčane vrednosti parametra, bez train/grad konteksta".

    def ucitaj(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        with torch.no_grad():
            self.w.copy_(state["w"])
            self.u.copy_(state["u"])
            self.b.copy_(state["b"])
        self.noise_std = float(state.get("noise_std", self.noise_std))
