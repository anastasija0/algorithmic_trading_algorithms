"""REINFORCE agent - policy-gradient (stohastička politika).

Mreža direktno daje verovatnoće akcija (softmax). Agent uzorkuje akciju, odigra
ceo epizod, pa pojača akcije koje su vodile većem povratku G_t:
    loss = - sum_t log pi(a_t | s_t) * (G_t - baseline_t) - beta * H(pi(.|s_t))

Napomene bitne za ovu primenu (nagrada = diferencijalni Sharpe D_t, Moody &
Saffell 2001):
  - gamma je podrazumevano 1.0 (nediskontovano). D_t je već konstruisan kao
    marginalni doprinos ukupnom (nediskontovanom) Sharpe-u nad celom epizodom
    (sum_t D_t ~= S_T); diskontovanje sa gamma < 1 bi agenta učinilo
    kratkovidim na zadatku sa epizodama dugim stotinama/hiljadama dana.

  - Baseline po koraku (time-indexed baseline). Za razliku od jednog
    globalnog skalara (EMA od G_0), ovde se za SVAKI indeks unutar epizode
    t=0..L-1 drži poseban eksponencijalni pomični prosek/std od G_t kroz
    epizode. Razlog: G_t je nediskontovana suma preostalih nagrada od t do
    kraja epizode, pa njena magnituda prirodno opada sa t (manje sabiraka pri
    kraju) - ako se svi G_t normalizuju istim (globalnim) prosekom/std-om
    kalibrisanim na G_0, advantage pri kraju epizode ispada sistematski
    pristrasan (izgleda "loš" iako akcija nije bila ništa gora), što guši
    gradijent signal za veliki deo trajektorije. Poređenje G_t sa prosečnim
    G_t NA ISTOM INDEKSU (iz prethodnih epizoda) je korektno kalibrisano -
    ovo je jednostavna, ne-parametarska verzija value-funkcije V(t).

  - Entropy bonus. Bez podsticaja na entropiju, čim verovatnoća neke akcije
    padne dovoljno nisko ona se skoro nikad više ne uzorkuje => nema gradijenta
    koji bi je vratio nazad (samopojačavajući kolaps - u praksi smo ovo i
    izmerili: P(BUY) je kolabirala na ~0 i agent nikad više nije ulazio u long
    poziciju). `entropy_coef` dodaje "pritisak" da se verovatnoća ne zalepi za
    0/1 pre nego što je politika zaista sigurna, i eksponencijalno se smanjuje
    (entropy_coef_decay) da pred kraj treninga dozvoli konvergenciju.

  - Gradient accumulation (batch_episodes). Jedna (kratka) epizoda je i dalje
    samo jedan Monte Carlo uzorak politike-gradijenta sa visokom varijansom.
    `batch_episodes > 1` akumulira (usrednjene) gradijente kroz više
    nezavisnih epizoda pre nego što pozove optimizer.step(), analogno
    mini-batch SGD-u - smanjuje varijansu ažuriranja parametara.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)


class REINFORCEAgent:
    def __init__(
        self,
        state_dim: int,
        n_actions: int = 3,
        gamma: float = 1.0,
        lr: float = 1e-3,
        baseline_decay: float = 0.9,
        entropy_coef: float = 0.02,
        entropy_coef_min: float = 0.0,
        entropy_coef_decay: float = 1.0,
        batch_episodes: int = 1,
        seed: int | None = None,
        device: str | None = None,
    ):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.n_actions = n_actions
        self.gamma = gamma
        self.policy = PolicyNetwork(state_dim, n_actions).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self._log_probs: list[torch.Tensor] = []
        self._entropies: list[torch.Tensor] = []
        self._rewards: list[float] = []

        # Entropy bonus (podsticaj istraživanja, sprečava kolaps verovatnoće
        # neke akcije na ~0 - videti napomenu u docstring-u modula).
        self.entropy_coef = float(entropy_coef)
        self.entropy_coef_min = float(entropy_coef_min)
        self.entropy_coef_decay = float(entropy_coef_decay)

        # Baseline PO KORAKU unutar epizode (lista koja raste do dužine
        # najduže viđene epizode; kod treninga sa epizodama fiksne dužine L
        # ostaje na dužini L nakon prve epizode).
        self.baseline_decay = float(baseline_decay)
        self._baseline_mean: list[float] = []
        self._baseline_var: list[float] = []
        self._baseline_init: list[bool] = []

        # Gradient accumulation preko batch_episodes nezavisnih epizoda.
        self.batch_episodes = max(1, int(batch_episodes))
        self._episodes_in_batch = 0
        self.optimizer.zero_grad()

    def izaberi_akciju(self, state: np.ndarray, greedy: bool = False) -> int:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.policy(s).squeeze(0)

        if greedy: # Uvek odaberi najbolju akciju
            return int(torch.argmax(probs).item())

        # Inace, uzorkuj iz raspodele verovatnoca akcija
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        self._log_probs.append(dist.log_prob(action))
        self._entropies.append(dist.entropy())
        return int(action.item())

    def zapamti_nagradu(self, reward: float) -> None:
        self._rewards.append(float(reward))

    def _advantages_po_koraku(self, returns: list[float]) -> torch.Tensor:
        """Ažurira EMA baseline za svaki indeks t unutar epizode i vraća
        standardizovane advantage-e (G_t - baseline_t) / std_t.

        Baseline_t prati "tipičan" return-to-go NA POZICIJI t unutar epizode
        (kroz prethodne epizode), za razliku od jednog globalnog skalara koji
        bi bio kalibrisan samo na G_0 (videti docstring modula)."""
        T = len(returns)
        while len(self._baseline_mean) < T:
            self._baseline_mean.append(0.0)
            self._baseline_var.append(1.0)
            self._baseline_init.append(False)

        advantages = torch.empty(T, dtype=torch.float32, device=self.device)
        for t, g in enumerate(returns):
            if not self._baseline_init[t]:
                self._baseline_mean[t] = g
                self._baseline_var[t] = 1.0
                self._baseline_init[t] = True
            else:
                delta = g - self._baseline_mean[t]
                self._baseline_mean[t] += (1.0 - self.baseline_decay) * delta
                self._baseline_var[t] = (
                    self.baseline_decay * self._baseline_var[t]
                    + (1.0 - self.baseline_decay) * delta ** 2
                )
            std_t = max(self._baseline_var[t] ** 0.5, 1e-6)
            advantages[t] = (g - self._baseline_mean[t]) / std_t
        return advantages

    def zavrsi_epizodu(self) -> float:
        returns = []
        g = 0.0
        for r in reversed(self._rewards): # Obrnuti redosled nagradi da bismo lakse izracunali
            g = r + self.gamma * g
            returns.insert(0, g)

        advantages = self._advantages_po_koraku(returns)

        log_probs = torch.stack(self._log_probs)
        entropies = torch.stack(self._entropies)

        policy_loss = -(log_probs * advantages).sum()
        entropy_bonus = entropies.sum()
        loss = policy_loss - self.entropy_coef * entropy_bonus

        # Akumuliraj gradijent (usrednjen preko batch_episodes epizoda) -
        # optimizer.step() se poziva tek kad se skupi ceo batch.
        (loss / self.batch_episodes).backward()
        self._episodes_in_batch += 1
        if self._episodes_in_batch >= self.batch_episodes:
            nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self._episodes_in_batch = 0

        self.entropy_coef = max(self.entropy_coef_min, self.entropy_coef * self.entropy_coef_decay)

        self._log_probs.clear()
        self._entropies.clear()
        self._rewards.clear()
        return float(loss.item())

    def sacuvaj(self, path: str) -> None:
        torch.save(self.policy.state_dict(), path)

    def ucitaj(self, path: str) -> None:
        self.policy.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
