# BTC/USDT LSTM Crypto Paper-Trading Bot

An automated browser-based cryptocurrency **paper-trading bot** built on top of the [msuiit-ph/BZUI-LSTM-BTCUSDT](https://github.com/msuiit-ph/BZUI-LSTM-BTCUSDT) forecasting reference architecture. Every second, the application fetches public **BTC/USDT** candlestick data from Binance, incrementally trains a pure-JavaScript single-cell Long Short-Term Memory (`TinyLSTM`) network via Backpropagation Through Time (BPTT), projects a multi-candle price trajectory, and translates closed-candle forecasts into automated **BUY**, **SELL**, and **HOLD** orders inside an in-code virtual wallet.

> **IMPORTANT SAFETY NOTICE: IN-CODE DUMMY ACCOUNT ONLY**
>
> This project strictly uses an **in-memory JavaScript dummy account (virtual wallet)**. **Zero** real cryptocurrency exchange accounts, external testnet accounts, API keys, or real funds are created or used anywhere in this codebase. Market prices are read exclusively from the unauthenticated public `GET https://api.binance.com/api/v3/klines` endpoint.

---

## 1. Project Overview & Software Architecture

Rather than building a disconnected script, this project preserves and extends the reactive `bzUI` dashboard and `TinyLSTM` forecasting pipeline of `BZUI-LSTM-BTCUSDT` into a complete closed-loop paper-trading simulation:

```
Binance Public Klines (/api/v3/klines)
        │  (filters strictly for closed candles: closeTime < Date.now())
        V
Return Normalization (z-scores of candle-to-candle % returns)
        │
        V
TinyLSTM (30 BPTT epochs/new candle · 20-candle sliding window → 20-step recursive forecast)
        │
        V
PaperTradingBot Signal Engine (compares forecast[HORIZON - 1] vs. latestClose once per closed candle)
        ├── ΔP% ≥ +Threshold  & USDT ≥ $10   ──> Execute Simulated BUY  @ latestClose
        ├── ΔP% ≤ -Threshold  & BTC  > 0     ──> Execute Simulated SELL @ latestClose
        └── Otherwise                        ──> Issue HOLD (update mark-to-market equity & PnL)
```

### Codebase Structure

| File | Core Classes / Functions | Role in the Application |
| :--- | :--- | :--- |
| [`tiny-lstm.js`](./tiny-lstm.js) | `TinyLSTM`, `forward()`, `trainStep()` | Pure-JavaScript single-cell LSTM (14 learnable parameters) implementing forget ($f_t$), input ($i_t$), candidate ($\tilde{c}_t$), and output ($o_t$) gates, linear readout ($\hat{y}$), and BPTT weight updates. |
| [`trading-bot.js`](./trading-bot.js) | `PaperTradingBot`, `evaluateClosedCandle()`, `resetWallet()`, `getSummary()` | **New module.** Implements the local in-code virtual wallet (`USDT` & `BTC` balances, position state, mark-to-market equity, net PnL), closed-candle deduplication, threshold signal logic, order sizing, and trade execution log. |
| [`app.js`](./app.js) | `fetchCandles()`, `trainAndForecast()`, `tick()`, `updateBotUI()`, `renderTradeHistory()` | Fetches closed Binance klines, trains `TinyLSTM`, feeds closed-candle forecasts into `PaperTradingBot`, updates `BzChart`, renders the live SVG gate diagram and unrolled network, and synchronizes all wallet/trade UI readouts. |
| [`index.html`](./index.html) | `bzUI` dashboard cards, bot controls & trade log table | Extends the starter `bzUI` layout with the **Dummy Account & Portfolio Summary** card (`Start Bot`, `Stop Bot`, `Reset Account`, threshold & order-size selectors, 6 live metric tiles, signal bar) and the **Simulated Trade Execution Log** table. |
| [`unroll-graph.js`](./unroll-graph.js) | `createUnrollGraph()` | Interactive force-directed HTML5 canvas graph visualizing the 20 unrolled LSTM time steps ($h_t, c_t$) feeding the forecast node $\hat{y}$. |
| [`screenshots/`](./screenshots/) | `.png` test evidence | Live test screenshots capturing the virtual portfolio summary, executed automated BUY/SELL log, and LSTM chart/network visualizations. |

---

## 2. Dummy Account & Trading Strategy

### 2.1 In-Code Virtual Wallet Design (`trading-bot.js`)

The simulated account is encapsulated in the `PaperTradingBot` class and stored strictly in local browser memory:

* **Initial Capital:** `10,000.00 USDT` and `0.000000 BTC`.
* **Tracked State:**
  * `usdt`: Available virtual quote currency balance.
  * `btc`: Held virtual base asset quantity (`BTC_DUST = 1e-7` snapping prevents floating-point residue when closing positions).
  * `positionState`: Dynamically reports **`Holding BTC`** when `btc > 1e-7` and **`Holding Cash`** otherwise.
  * `totalEquity`: Live mark-to-market portfolio valuation in USDT:
    $$\text{Total Equity} = \text{USDT Balance} + (\text{BTC Balance} \times P_{\text{close}})$$
  * `pnlUsdt` & `pnlPct`: Net Profit/Loss relative to the `10,000.00 USDT` starting capital:
    $$\text{Net PnL} = \text{Total Equity} - 10{,}000.00 \text{ USDT}$$
* **Reset Mechanism:** Clicking **Reset Account** invokes `bot.stop()` and `bot.resetWallet()`, restoring `10,000.00 USDT` and `0.000000 BTC`, clearing the in-memory `tradeHistory` list, and resetting the evaluated candle counter for clean repeatable experiments.

### 2.2 LSTM Signal Generation (`BUY` / `SELL` / `HOLD`)

1. **Closed-Candle Filtering & Deduplication:** `fetchCandles()` filters out the currently forming candle (`r[6] < Date.now()`). Even though the UI refreshes every `1000 ms`, `PaperTradingBot.evaluateClosedCandle()` records `lastEvaluatedCandleTime` so each newly closed candle is evaluated **at most once**.
2. **Expected Return Calculation:** When a closed candle arrives with close price $P_t =$ `closes[closes.length - 1]`, `trainAndForecast()` runs `30` BPTT epochs over sliding windows of normalized returns and recursively rolls out `HORIZON = 20` steps to produce $\hat{P}_{t+20} =$ `forecast[HORIZON - 1]`. The expected percentage move is:
   $$\Delta \hat{P}_{\%} = \left(\frac{\hat{P}_{t+20} - P_t}{P_t}\right) \times 100$$
3. **Threshold Decision Rules (Default Threshold $\tau = 0.005\%$ on `1s` candles, configurable in UI from $\pm 0.002\%$ to $\pm 0.10\%$):**
   * **BUY Signal:** Triggered when $\Delta \hat{P}_{\%} \ge +\tau$ **and** available virtual cash satisfies `usdt >= 10.00 USDT`.
   * **SELL Signal:** Triggered when $\Delta \hat{P}_{\%} \le -\tau$ **and** virtual Bitcoin is held (`btc > 1e-7 BTC`).
   * **HOLD Signal:** Issued whenever $-\tau < \Delta \hat{P}_{\%} < +\tau$, or when a directional forecast cannot be executed because quote cash (`BUY`) or held BTC (`SELL`) is depleted.

### 2.3 Order Sizing Rule

Orders execute immediately at the latest closed candle price (`latestClose`) with zero real-world exchange connectivity:

* **Default Sizing (`0.01 BTC` Fixed):**
  * **On `BUY`:** Purchases `min(0.01 BTC, usdt / latestClose)`. If remaining USDT is smaller than a full `0.01 BTC` lot (but $\ge 10.00\text{ USDT}$), the bot executes a clean partial fill using the remaining cash.
  * **On `SELL`:** Sells `min(0.01 BTC, btc)` and credits `qty * latestClose` back to virtual USDT.
* **Interactive Alternatives:** The UI dropdown also supports `0.02 BTC`, `0.05 BTC`, and percentage-of-balance sizing (`25%`, `50%`, `100%`).

### 2.4 Hyperparameters & Simulation Configuration

| Parameter | Chosen Value | Purpose & Behavior |
| :--- | :--- | :--- |
| `SYMBOL` | `BTCUSDT` | Spot cryptocurrency pair fetched from Binance public `/api/v3/klines`. |
| `INTERVAL` | `1s` (default; `1s` to `1d` supported) | Candlestick interval; `1s` enables rapid closed-candle verification during live testing. |
| `CANDLES` | `300` candles (`~286` closed) | Historical lookback batch fetched per request to build sliding training windows. |
| `WINDOW` / `HORIZON` | `20` candles / `20` steps | Number of past normalized returns fed into `TinyLSTM` and future steps projected recursively. |
| `EPOCHS_PER_CANDLE` / `LR` | `30` epochs / `0.005` | Incremental BPTT training passes and learning rate run whenever a new candle closes. |
| `Initial Dummy Balance` | `10,000.00 USDT`, `0.000000 BTC` | Starting virtual capital stored strictly in JavaScript state (`PaperTradingBot`). |
| `Signal Threshold` ($\tau$) | `±0.005%` (UI: `±0.002%` to `±0.10%`) | Calibrated to the empirical 20-step return scale (`±0.001%` to `±0.05%`) of the 14-parameter `TinyLSTM` on `1s` candles (`±0.05%` also selectable for `1m`+ intervals). |
| `Trade Size` | `0.01 BTC` fixed lot | Simulated order quantity per closed-candle `BUY` or `SELL` execution. |

---

## 3. How to Run Locally

Because the application uses native ES modules (`<script type="module" src="./app.js">`), serve the folder over a local HTTP server rather than opening `index.html` via `file://`.

### Prerequisites
* Any modern web browser (Chrome, Edge, Firefox, or Safari) with internet access (to fetch public Binance klines and `bzUI` CDN stylesheets/charts).
* One local static server option: **Python 3**, **Node.js**, or **VS Code Live Server**.

### Launch Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shirleyderong/Derong-ITD105-Crypto-Bot
   cd Derong-ITD105-Crypto-Bot
   ```

2. **Start a local HTTP server (choose one):**
   * **Using Python 3:**
     ```bash
     python -m http.server 8080
     ```
   * **Using Node.js (`npx`):**
     ```bash
     npx serve -l 8080 .
     ```
   * **Using VS Code:** Right-click `index.html` and select **Open with Live Server**.

3. **Open the dashboard in your browser:**
   Navigate to `http://localhost:8080`.

4. **Run a Paper-Trading Session:**
   * Verify the green **Live every 1s** indicator activates and the BTC/USDT chart renders.
   * Select your desired **Timeframe** (`1 second` or `1 minute`), **Signal threshold** (e.g., `±0.005%` for `1s` or `±0.05%` for `1m`), and **Order size** (`0.01 BTC (Fixed)`).
   * Click **Start Bot** to begin automated trading on closed candles.
   * Click **Stop Bot** at any time to pause order execution, or **Reset Account** to restore the dummy wallet to `10,000.00 USDT` and `0.000000 BTC`.

---

## 4. Test Results & Screenshots

### Screenshot 1: Dummy Account & Portfolio Summary
![Dummy Account & Portfolio Summary](./screenshots/portfolio-summary.png)

### Screenshot 2: Simulated Trade Execution Log
![Simulated Trade Execution Log](./screenshots/trade-execution-log.png)

### Screenshot 3: LSTM Forecast Chart & Network Visualizations
![LSTM Forecast Chart & Network Visualizations](./screenshots/lstm-forecast-network.png)

### Analysis of Observed Test Trades & Model Predictions

During my live test run on the **`1s` BTC/USDT** timeframe (`WINDOW = 20`, `HORIZON = 20`, `Threshold = ±0.005%`, `Order Size = 0.01 BTC`):

1. **Bullish Accumulation Phase (`Trades #1 to #4`):**
   * As BTC/USDT moved upward from **`43,401.03 USDT`** (`19:14:31 UTC`) to **`43,424.48 USDT`**, positive candle returns drove the `TinyLSTM` hidden state positive and produced 20-step upward forecasts ranging from **`+0.0064%`** to **`+0.0184%`**.
   * Exceeding the `+0.005%` threshold on four consecutive closed candles, the bot accumulated `0.010000 BTC` per candle up to **`0.040000 BTC`** (`8,263.49 USDT` cash remaining, `10,000.47 USDT` peak equity, `+0.47 USDT` unrealized gain).
2. **Reversal Detection & Automated Exit (`Trades #5 to #8`):**
   * When price rolled over from **`43,424.03 USDT`** down through **`43,396.68 USDT`** to **`43,368.34 USDT`** (`19:14:37` to `19:14:40 UTC`), the LSTM gate activations flipped negative and projected 20-step downward moves between **`-0.0084%`** and **`-0.0258%`**.
   * Because those forecasts exceeded the `-0.005%` negative threshold while virtual BTC was held, the bot automatically executed **4 `SELL` orders** (`0.010000 BTC` each), fully liquidating its `0.040000 BTC` position back to cash (`9,998.75 USDT`, `0.000000 BTC`).
3. **Position-Aware `HOLD` Guard & Final Portfolio Performance:**
   * Once all virtual BTC was sold (`Holding Cash`), subsequent bearish forecasts (such as **`-0.0275%`** at `43,361.22 USDT`) properly triggered **`HOLD`** (`Bearish forecast (-0.0275%), but no virtual BTC currently held`), preventing invalid short-selling in a spot wallet, and neutral moves (`-0.0043%` at `43,381.16 USDT`) stayed inside the `±0.005%` band.
   * Across **12 to 13 evaluated closed candles** and **8 executed trades** (`4 BUY`, `4 SELL`), the virtual wallet completed a full round-trip cycle ending at **`9,998.75 USDT`** and **`0.000000 BTC`** (**`-1.25 USDT` / `-0.0125%` net PnL**).
   * Over 14 one-step-ahead checks, `TinyLSTM` recorded **`0.018%` MAPE**, matching the naive repeat-last-close baseline (`0.018%` MAPE). This confirms that while a 14-parameter single-cell LSTM reacts promptly to short-term momentum shifts on 1-second bars, high-frequency price movements remain noisy and are strictly suitable for educational paper-trading simulations.

---

## License

MIT License. Adapted from [msuiit-ph/BZUI-LSTM-BTCUSDT](https://github.com/msuiit-ph/BZUI-LSTM-BTCUSDT) for educational laboratory coursework.
