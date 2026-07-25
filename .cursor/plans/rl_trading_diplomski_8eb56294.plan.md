---
name: RL Trading Diplomski
overview: Implementacija i poredjenje RL agenata (DQN, REINFORCE i RRL) za trgovanje berzanskim akcijama (yfinance, dnevni podaci), u sopstvenom Gymnasium okruzenju, uz baseline strategije Buy&Hold i Trend Following. RRL reprodukuje direct-reinforcement pristup iz Moody & Saffell (2001).
todos:
  - id: setup
    content: "Inicijalizovati projekat: struktura foldera, requirements.txt (torch, gymnasium, yfinance, pandas, numpy, matplotlib), README"
    status: completed
  - id: data
    content: "src/data.py: yfinance download, racunanje feature-a, normalizacija, vremenska train/test podela"
    status: completed
  - id: env
    content: "src/env.py: sopstveno Gymnasium TradingEnv sa Discrete(3) akcijama, pozicijom u stanju, provizijama i nagradom; test slucajnim akcijama"
    status: completed
  - id: baselines
    content: "src/baselines.py + src/metrics.py: Buy&Hold, Trend Following, i metrike (prinos, Sharpe, drawdown)"
    status: completed
  - id: dqn
    content: "src/agents/dqn.py: Q-mreza, replay buffer, target net, epsilon-greedy trening"
    status: completed
  - id: reinforce
    content: "src/agents/reinforce.py: policy mreza sa softmax, Monte Carlo povratak, baseline"
    status: completed
  - id: rrl
    content: "src/agents/rrl.py: RRL agent (tanh politika rekurentna po F_{t-1}), differential Sharpe ratio nagrada, analiticki/autograd gradijent kroz trajektoriju"
    status: completed
  - id: train
    content: "src/train.py: trening petlja za sva tri agenta, cuvanje modela i krivih ucenja"
    status: in_progress
  - id: evaluate
    content: "src/evaluate.py: evaluacija na test skupu, poredjenje svih strategija, grafici i tabela metrika"
    status: pending
isProject: false
---

## RL Trading Diplomski - Plan implementacije

### Cilj
Obuciti i uporediti tri RL agenta (DQN, REINFORCE i RRL) koji trguju berzanskom akcijom na dnevnom nivou, pa ih uporediti medjusobno i sa baseline strategijama (Buy&Hold, Trend Following). Idejni temelj je rad Moody & Saffell, "Learning to Trade via Direct Reinforcement" (2001) - rad eksplicitno poredi direct reinforcement (RRL) sa Q-learningom, sto ovde reprodukujemo (RRL vs DQN) i prosirujemo modernim policy-gradient pristupom (REINFORCE).

### Tri agenta - tri pristupa
- DQN (value-based): uci Q(s,a); odgovara "Q-learning" grani iz rada.
- REINFORCE (policy-based, stohasticki): softmax politika, likelihood-ratio gradijent sa baseline-om; veca varijansa.
- RRL (policy-based, direktni gradijent): deterministicka tanh politika F_t rekurentna po F_{t-1} (zbog transakcionih troskova); diferencijabilna nagrada (differential Sharpe ratio) omogucava analiticki gradijent kroz celu trajektoriju; manja varijansa. NIJE isto sto i REINFORCE - koristi analiticki umesto statistickog (score-function) gradijenta.
- Nagrada (zajednicka za sva tri): differential Sharpe ratio kao primarna, log-prinos kao konfigurabilna alternativa. Nagrada i algoritam ucenja su ortogonalni - DQN/REINFORCE primaju D_t kao skalar, RRL koristi isti izraz diferencijabilno. Ista nagrada za sve = fer poredjenje (razlika je samo u algoritmu ucenja).

### Tehnologije
- Python 3.10+, PyTorch (neuralne mreze), Gymnasium (RL interfejs), yfinance (podaci), pandas/numpy, matplotlib (grafici).
- Sopstveno okruzenje kao primarni pristup; `gym-trading-env` kao backup.

### Struktura projekta
- `requirements.txt`, `README.md`
- `src/data.py` - download preko yfinance, racunanje feature-a, train/test podela
- `src/env.py` - sopstveno `TradingEnv(gymnasium.Env)`
- `src/agents/dqn.py` - DQN agent (Q-mreza, replay buffer, target net, epsilon-greedy)
- `src/agents/reinforce.py` - REINFORCE agent (policy mreza, softmax, baseline)
- `src/agents/rrl.py` - RRL agent (tanh politika rekurentna po F_{t-1}, differential Sharpe nagrada)
- `src/baselines.py` - Buy&Hold i Trend Following
- `src/metrics.py` - kumulativni prinos, Sharpe ratio, max drawdown
- `src/train.py` - petlja za trening sva tri agenta
- `src/evaluate.py` - evaluacija + poredjenje + grafici
- `results/` - sacuvani grafici i metrike

### 1. Podaci (`src/data.py`)
- Tickeri: primarni `SPY` (S&P 500 ETF, cist signal) + sekundarni `TSLA` (volatilna akcija, kontrast rezima). TSLA je lako zameniti sa `AAPL` (jedna konstanta).
- `yf.download(ticker, start="2010-01-01", end=danas, interval="1d", auto_adjust=True)` - `auto_adjust` koriguje za podele/dividende (bez laznih skokova cene).
- Feature-i (srednji nivo, samo proslost - bez look-ahead): `feature_close = close.pct_change()`, `feature_open = open/close`, `feature_high = high/close`, `feature_low = low/close`, `feature_volume` = volumen normalizovan kliznim maksimumom. Plus trenutna pozicija agenta (dodaje okruzenje).
- Klizni prozor poslednjih N dana kao deo stanja.
- Vremenska podela (jednostavna, bez zasebne validacije): trening do kraja 2021, test 2022-danas. `dropna`, `drop_duplicates`, normalizacija feature-a po statistici trening skupa (test koristi iste skalere).

### 2. Sopstveno okruzenje (`src/env.py`)
- Nasledi `gymnasium.Env`.
- `action_space = Discrete(3)` (0=hold, 1=buy/long, 2=sell/flat); interno mapirano na poziciju iz `{0,1}` (keS ili sve ulozeno). Opciono prosiriti na `[-1,0,1]`.
- `observation_space = Box` = [tržisni feature-i u prozoru] + [trenutna pozicija agenta] (pozicija je deo stanja zbog path-dependence).
- `step`: primeni promenu pozicije, naplati proviziju `trading_fees` samo pri promeni pozicije, izracunaj nagradu, pomeri indeks, vrati `(obs, reward, done, truncated, info)`.
- Konfigurabilna nagrada `reward_type`: primarno `"diff_sharpe"` (differential Sharpe ratio iz Moody rada), alternativa `"log_return"` (log-prinos portfolija). Ista nagrada se koristi za sva tri agenta radi fer poredjenja.
- `reset`: vrati na pocetak serije, portfolio=1.0, pozicija=0.

### 3. Agenti
- `dqn.py`: MLP Q-mreza (ulaz=stanje, izlaz=3 Q-vrednosti); experience replay, target network, epsilon-greedy opadajuci, MSE/Huber gubitak, Adam.
- `reinforce.py`: MLP policy mreza sa softmax izlazom (3 verovatnoce); Monte Carlo povratak `G_t`, gubitak `-log pi(a|s) * (G_t - baseline)`, opcioni baseline za smanjenje varijanse.
- `rrl.py`: RRL agent po Moody & Saffell.
  - Politika: `F_t = tanh(w . x_t + u * F_{t-1} + b)`, izlaz pozicija u (-1,1) (rekurentna zavisnost od proslog F).
  - Prinos po koraku: `R_t = F_{t-1} * r_t - delta * |F_t - F_{t-1}|` (delta = transakcioni trosak).
  - Nagrada/cilj: differential Sharpe ratio `D_t = (B_{t-1}*dA_t - 0.5*A_{t-1}*dB_t) / (B_{t-1} - A_{t-1}^2)^{3/2}`, gde su `A_t,B_t` EMA prvog i drugog momenta prinosa; omogucava online ucenje.
  - Optimizacija: gradijentni uspon `dU_T/d_theta` kroz celu trajektoriju; u praksi realizovati preko PyTorch autograd-a nad razmotanom (unrolled) rekurzijom umesto rucnog RTRL-a.
  - Napomena: RRL nema diskretne akcije i ne deli isti `Discrete(3)` interfejs; radi nad kontinualnom pozicijom, pa mu treba lagana adaptacija okruzenja (ili zaseban runner) - obraditi u env/eval sloju.
- Zajednicki interfejs `agent.act(state)` i `agent.update(...)` gde je primenljivo (DQN/REINFORCE); RRL ima svoj trening korak zbog rekurencije.

### 4. Baseline strategije (`src/baselines.py`)
- Buy & Hold: kupi prvog dana, drzi do kraja.
- Trend Following: long kad je cena iznad pokretnog proseka (npr. SMA-50), izadji kad padne ispod.

### 5. Trening i evaluacija
- `train.py`: obuci DQN, REINFORCE i RRL na trening skupu, sacuvaj modele i krive ucenja.
- `evaluate.py`: pokreni svih pet strategija (DQN, REINFORCE, RRL, B&H, Trend) na test skupu; izracunaj metrike i nacrtaj: krivu kapitala (equity curve), tabelu metrika, krive ucenja.
- Metrike (`metrics.py`): kumulativni prinos, godisnji Sharpe ratio, maksimalni drawdown, broj trejdova.

### Redosled rada (faze)
1. Setup projekta + `requirements.txt`.
2. Modul za podatke + provera (graf cene).
3. Sopstveno okruzenje + test slucajnim akcijama.
4. Baseline strategije + metrike.
5. DQN agent + trening.
6. REINFORCE agent + trening.
7. RRL agent (tanh politika + differential Sharpe) + trening.
8. Evaluacija, grafici, poredjenje, kratak izvestaj.

### Napomene / rizici
- Bez transakcionih troskova agent "overtraduje"; provizije su obavezne za realnost.
- Strogo razdvojiti train/test (bez look-ahead) da rezultati budu posteni.
- RL na finansijama je sumovit; cilj diplomskog je korektna metodologija i poredjenje, ne nuzno pobeda nad trzistem.