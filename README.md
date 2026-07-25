# RL Trading - Diplomski rad

Obučavanje i poređenje agenata zasnovanih na učenju uz potkrepljenje (Reinforcement
Learning) za trgovanje berzanskim akcijama, sa baseline strategijama. Idejni temelj je
rad Moody & Saffell, *"Learning to Trade via Direct Reinforcement"* (IEEE TNN, 2001).

## Šta projekat radi

Poredi pet strategija na dnevnim podacima:

| Strategija | Tip | Opis |
|------------|-----|------|
| DQN | RL, value-based | Uči Q(s,a), diskretne akcije |
| REINFORCE | RL, policy-gradient (stohastički) | Softmax politika, Monte Carlo gradijent |
| RRL | RL, policy-gradient (direktni) | tanh politika rekurentna po poziciji, differential Sharpe |
| Buy & Hold | baseline | Kupi na početku, drži do kraja |
| Trend Following | baseline | Long iznad pokretnog proseka, izlaz ispod |

Sve strategije se obučavaju/evaluiraju na istom skupu podataka (npr. SPY i TSLA), uz
strogo razdvajanje trening/test perioda i bez "gledanja u budućnost" (look-ahead).

U diplomskom radu su startegije evaluirane na fiksnom periodu 01/01/2010 - 30/06/2026.

## Struktura

```
src/
  data.py        # yfinance download, feature inženjering, train/test podela
  env.py         # sopstveno Gymnasium okruženje (TradingEnv)
  metrics.py     # kumulativni prinos, Sharpe, max drawdown
  baselines.py   # Buy&Hold, Trend Following
  agents/
    dqn.py
    reinforce.py
    rrl.py
  train.py       # obuka sva tri agenta
  evaluate.py    # evaluacija + poređenje + grafici
results/         # sačuvani modeli, grafici, tabele
```

## Pokretanje

```bash
pip install -r requirements.txt

# 1) Obuka agenata na jednoj akciji (npr. SPY)
python -m src.train --ticker SPY

# 2) Evaluacija i poređenje svih strategija na test periodu
python -m src.evaluate --ticker SPY
```

## Napomene

- Bez transakcionih troškova agent "overtraduje"; provizije su uračunate (`trading_fees`).
- Cilj rada je korektna metodologija i poređenje pristupa, ne nužno pobeđivanje tržišta.
