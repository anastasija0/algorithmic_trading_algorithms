# RL Trading - Diplomski rad

Obučavanje i poređenje agenata zasnovanih na učenju uz potkrepljenje (Reinforcement
Learning) za trgovanje berzanskim akcijama, sa baseline strategijama. Idejni temelj je
rad Moody & Saffell, *"Learning to Trade via Direct Reinforcement"* (IEEE TNN, 2001).

## Šta projekat radi

Poredi četiri strategije na dnevnim podacima:

| Strategija | Tip | Opis |
|------------|-----|------|
| DQN | RL, value-based | Uči Q(s,a), diskretne akcije |
| RRL | RL, direktna optimizacija politike | tanh politika rekurentna po poziciji, differential Sharpe |
| Buy & Hold | baseline | Kupi na početku, drži do kraja |
| Trend Following | baseline | Long iznad pokretnog proseka, izlaz ispod |

Sve strategije se obučavaju/evaluiraju na istom skupu podataka (npr. SPY i TSLA), uz
strogo razdvajanje trening/test perioda i bez "gledanja u budućnost" (look-ahead).

U diplomskom radu su startegije evaluirane na fiksnom periodu 01/01/2010 - 30/06/2026.

## Struktura

```
src/
  data.py           # yfinance download, feature inženjering, train/test podela
  env.py            # sopstveno Gymnasium okruženje (TradingEnv)
  metrics.py        # kumulativni prinos, Sharpe, max drawdown
  baselines.py      # Buy&Hold, Trend Following
  dqn_experiment.py # preseti i pokretanje ablacija DQN-a
  agents/
    dqn.py
    rrl.py
  evaluate.py       # evaluacija + poređenje + grafici
  pipeline.ipynb    # obuka agenata i generisanje rezultata
results/            # sačuvani modeli, grafici, tabele
rad/                # LaTeX izvor diplomskog rada
```

## Pokretanje

```bash
pip install -r requirements.txt

# 1) Obuka agenata i generisanje rezultata
jupyter notebook src/pipeline.ipynb

# 2) Ablacije DQN-a po fazama
python run_dqn_phases.py

# 3) Evaluacija i poređenje svih strategija na test periodu
python -m src.evaluate --ticker SPY
```

## Napomene

- Bez transakcionih troškova agent "overtraduje"; provizije su uračunate (`trading_fees`).
- Cilj rada je korektna metodologija i poređenje pristupa, ne nužno pobeđivanje tržišta.
