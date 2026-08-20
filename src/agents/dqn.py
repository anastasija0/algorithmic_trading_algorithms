from __future__ import annotations

import random
from collections import deque
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn


def _normalizuj_skriveno(hidden: int | Sequence[int]) -> tuple[int, ...]:
    """Stari API: `hidden=64` znači dva sloja po 64; novi: npr. (32,) ili (128, 128)."""
    if isinstance(hidden, int):
        return (hidden, hidden)
    if len(hidden) == 0:
        raise ValueError("hidden mora imati bar jedan sloj.")
    return tuple(int(h) for h in hidden)


class QNetwork(nn.Module):
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden: int | Sequence[int] = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        widths = _normalizuj_skriveno(hidden)
        layers: list[nn.Module] = []
        prev = state_dim
        for h in widths:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Bafer prelaza (s, a, r, s', done) — NIJE bafer uzastopnih sekvenci.

    `batch_size=64` znači 64 slučajno izvučena *pojedinačna* prelaza, ne 64
    uzastopna dana. To razbija vremensku korelaciju uzoraka (ključna pretpostavka
    DQN-a) i omogućava višestruko učenje iz iste tranzicije.
    """

    def __init__(self, capacity: int = 10000):
        self.buffer: deque = deque(maxlen=capacity)

    def dodaj(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def uzorkuj_batch(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """DQN sa opcionim Double DQN, mekim targetom, ε-decay, L2 i sticky akcijom."""

    def __init__(
        self,
        state_dim: int,
        n_actions: int = 3,
        hidden: int | Sequence[int] = 64,
        dropout: float = 0.0,
        gamma: float = 0.99,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        batch_size: int = 64,
        buffer_size: int = 10000,
        warmup: int = 64,
        target_sync: int = 50,
        tau: float = 0.0,
        double_dqn: bool = False,
        epsilon: float | None = 0.1,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_episodes: int | None = None,
        sticky_kappa: float = 0.0,
        seed: int | None = None,
        device: str | None = None,
    ):
        if seed is not None:
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.warmup = max(int(warmup), batch_size)
        self.target_sync = int(target_sync)
        self.tau = float(tau)
        self.double_dqn = bool(double_dqn)
        self.sticky_kappa = float(sticky_kappa)
        self.hidden = _normalizuj_skriveno(hidden)
        self.dropout = float(dropout)

        if epsilon is not None:
            self.epsilon_start = float(epsilon)
            self.epsilon_end = float(epsilon)
            self.epsilon_decay_episodes = 0
            self.epsilon = float(epsilon)
        else:
            self.epsilon_start = float(epsilon_start)
            self.epsilon_end = float(epsilon_end)
            self.epsilon_decay_episodes = epsilon_decay_episodes
            self.epsilon = self.epsilon_start

        self.q = QNetwork(state_dim, n_actions, hidden=self.hidden, dropout=self.dropout).to(self.device)
        self.target = QNetwork(state_dim, n_actions, hidden=self.hidden, dropout=self.dropout).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr, weight_decay=float(weight_decay))
        self.buffer = ReplayBuffer(buffer_size)
        self._steps = 0

    def postavi_epsilon_za_epizodu(self, epizoda_idx: int, ukupno_epizoda: int) -> float:
        """Linearno opadanje ε kroz epizode. `epizoda_idx` je 0-based."""
        decay_over = self.epsilon_decay_episodes
        if decay_over is None:
            decay_over = max(ukupno_epizoda, 1)
        if decay_over <= 0 or self.epsilon_start == self.epsilon_end:
            self.epsilon = self.epsilon_start
            return self.epsilon
        frac = min(1.0, epizoda_idx / float(decay_over))
        self.epsilon = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)
        return self.epsilon

    def pozicija_u_akciju(self, position: float) -> int:
        if self.n_actions == 2:
            return 1 if position > 0.5 else 0
        if position > 0.5:
            return 1
        if position < -0.5:
            return 2
        return 0

    def izaberi_akciju(
        self,
        state: np.ndarray,
        greedy: bool = False,
        current_position: float | None = None,
        vrati_q: bool = False,
    ):
        """ε-greedy (trening) ili greedy / sticky-greedy (evaluacija).

        Ako `sticky_kappa > 0` i poznata je trenutna pozicija, nova akcija se
        uzima samo kada Q-prednost prelazi prag — sprečava čatovanje argmax-a.
        """
        if (not greedy) and random.random() < self.epsilon:
            action = random.randrange(self.n_actions)
            if vrati_q:
                return action, None
            return action

        self.q.eval()
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.q(s).squeeze(0)
            q_np = q.detach().cpu().numpy()
            best = int(q.argmax().item())
            if greedy and self.sticky_kappa > 0.0 and current_position is not None:
                current_a = self.pozicija_u_akciju(float(current_position))
                if current_a < q.shape[0] and float(q[best] - q[current_a]) < self.sticky_kappa:
                    best = current_a
        if vrati_q:
            return best, q_np
        return best

    def zapamti(self, state, action, reward, next_state, done) -> None:
        self.buffer.dodaj(state, action, reward, next_state, done)

    def _azuriraj_target(self) -> None:
        if self.tau > 0.0:
            with torch.no_grad():
                for t_param, q_param in zip(self.target.parameters(), self.q.parameters()):
                    t_param.data.mul_(1.0 - self.tau).add_(self.tau * q_param.data)
            return
        if self.target_sync > 0 and self._steps % self.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())

    def azuriraj(self) -> float | None:
        self._steps += 1
        if len(self.buffer) < self.warmup:
            return None

        self.q.train()
        states, actions, rewards, next_states, dones = self.buffer.uzorkuj_batch(self.batch_size)
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device).unsqueeze(1)

        q_values = self.q(states).gather(1, actions)
        with torch.no_grad():
            # Double DQN bira akciju online mrežom; dropout mora biti isključen.
            self.q.eval()
            if self.double_dqn:
                next_actions = self.q(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target(next_states).gather(1, next_actions)
            else:
                next_q = self.target(next_states).max(dim=1, keepdim=True)[0]
            target = rewards + self.gamma * next_q * (1.0 - dones)
            self.q.train()

        loss = nn.functional.smooth_l1_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()
        self._azuriraj_target()
        return float(loss.item())

    def sacuvaj(self, path: str) -> None:
        torch.save(self.q.state_dict(), path)

    def ucitaj(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.q.load_state_dict(state)
        self.target.load_state_dict(state)
        self.q.eval()
        self.target.eval()
