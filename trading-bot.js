/**
 * In-Code Dummy Account (Virtual Wallet) & LSTM Paper-Trading Bot
 *
 * SAFETY NOTE: Purely local in-memory simulation using public market candles.
 * No real exchange accounts, external testnets, or API keys are used.
 */

export const INITIAL_USDT = 10000.0;
export const INITIAL_BTC = 0.0;
const MIN_ORDER_USDT = 10.0;
const BTC_DUST = 1e-7;
const fmtThresh = (v) => `${Number(v)}%`;

export class PaperTradingBot {
  constructor({
    initialUsdt = INITIAL_USDT,
    initialBtc = INITIAL_BTC,
    thresholdPct = 0.005,
    sizingMode = 'fixed_btc',
    tradeSizeValue = 0.01,
  } = {}) {
    this.initialUsdt = initialUsdt;
    this.initialBtc = initialBtc;
    this.thresholdPct = thresholdPct;
    this.sizingMode = sizingMode; // 'fixed_btc' | 'pct_balance'
    this.tradeSizeValue = tradeSizeValue;

    this.running = false;
    this.resetWallet();
  }

  /** Restores the virtual wallet and trade log to initial starting balances. */
  resetWallet() {
    this.usdt = this.initialUsdt;
    this.btc = this.initialBtc;
    this.tradeHistory = [];
    this.candlesEvaluated = 0;
    this.lastEvaluatedCandleTime = null;
    this.lastSignal = {
      action: 'HOLD',
      expectedPct: 0,
      latestClose: null,
      predictedPrice: null,
      candleTime: null,
      reason: this.running ? 'Waiting for next closed candle…' : 'Bot stopped. Press Start Bot to trade.',
    };
  }

  start() {
    this.running = true;
    this.lastSignal = {
      ...this.lastSignal,
      reason: 'Bot running: awaiting closed candle evaluation…',
    };
  }

  stop() {
    this.running = false;
    this.lastSignal = {
      ...this.lastSignal,
      reason: 'Bot stopped: monitoring forecast only.',
    };
  }

  setConfig({ thresholdPct, sizingMode, tradeSizeValue }) {
    if (Number.isFinite(thresholdPct) && thresholdPct > 0) {
      this.thresholdPct = thresholdPct;
    }
    if (sizingMode === 'fixed_btc' || sizingMode === 'pct_balance') {
      this.sizingMode = sizingMode;
    }
    if (Number.isFinite(tradeSizeValue) && tradeSizeValue > 0) {
      this.tradeSizeValue = tradeSizeValue;
    }
  }

  /** Returns active position state ('Holding BTC' vs. 'Holding Cash'). */
  getPositionState() {
    return this.btc > BTC_DUST ? 'Holding BTC' : 'Holding Cash';
  }

  /** Computes live mark-to-market portfolio valuation and net PnL in USDT. */
  getSummary(currentPrice) {
    const markPrice = Number.isFinite(currentPrice) && currentPrice > 0 ? currentPrice : 0;
    const btcValueUsdt = this.btc * markPrice;
    const totalEquity = markPrice > 0 ? this.usdt + btcValueUsdt : this.usdt;
    const pnlUsdt = totalEquity - this.initialUsdt;
    const pnlPct = (pnlUsdt / this.initialUsdt) * 100;

    return {
      initialUsdt: this.initialUsdt,
      initialBtc: this.initialBtc,
      usdt: this.usdt,
      btc: this.btc,
      btcValueUsdt,
      totalEquity,
      pnlUsdt,
      pnlPct,
      positionState: this.getPositionState(),
      running: this.running,
      thresholdPct: this.thresholdPct,
      sizingMode: this.sizingMode,
      tradeSizeValue: this.tradeSizeValue,
      candlesEvaluated: this.candlesEvaluated,
      tradeCount: this.tradeHistory.length,
      lastSignal: this.lastSignal,
    };
  }

  /** Calculates BTC order quantity from the active sizing rule and wallet balances. */
  _computeBuyQuantity(price) {
    const maxAffordableBtc = this.usdt / price;
    if (this.sizingMode === 'pct_balance') {
      const targetUsdt = this.usdt * Math.min(1, this.tradeSizeValue / 100);
      if (targetUsdt < MIN_ORDER_USDT) {
        return this.usdt >= MIN_ORDER_USDT ? maxAffordableBtc : 0;
      }
      return Math.min(targetUsdt / price, maxAffordableBtc);
    }
    return Math.min(this.tradeSizeValue, maxAffordableBtc);
  }

  _computeSellQuantity() {
    if (this.btc <= BTC_DUST) return 0;
    let qty =
      this.sizingMode === 'pct_balance'
        ? this.btc * Math.min(1, this.tradeSizeValue / 100)
        : Math.min(this.tradeSizeValue, this.btc);
    if (this.btc - qty <= BTC_DUST) {
      qty = this.btc;
    }
    return qty;
  }

  /**
   * Evaluates the LSTM forecast against the latest closed candle price.
   * Executes at most once per closed candle when the bot is running.
   */
  evaluateClosedCandle({ candleTime, latestClose, predictedPrice, interval, horizon }) {
    if (!Number.isFinite(latestClose) || latestClose <= 0 || !Number.isFinite(predictedPrice)) {
      return null;
    }

    const expectedPct = ((predictedPrice - latestClose) / latestClose) * 100;

    if (!this.running) {
      this.lastSignal = {
        action: 'HOLD',
        expectedPct,
        latestClose,
        predictedPrice,
        candleTime,
        reason: 'Bot stopped. Press Start Bot to enable automated execution.',
      };
      return null;
    }

    // Prevent duplicate evaluations on the same closed candle across 1s ticks.
    if (candleTime === this.lastEvaluatedCandleTime) {
      return null;
    }
    this.lastEvaluatedCandleTime = candleTime;
    this.candlesEvaluated += 1;

    // 1. Check BUY threshold
    if (expectedPct >= this.thresholdPct) {
      if (this.usdt >= MIN_ORDER_USDT) {
        const qty = this._computeBuyQuantity(latestClose);
        const costUsdt = qty * latestClose;
        if (qty > BTC_DUST && costUsdt >= MIN_ORDER_USDT) {
          this.usdt = Math.max(0, this.usdt - costUsdt);
          if (this.usdt < 1e-4) this.usdt = 0;
          this.btc += qty;

          const trade = this._recordTrade({
            side: 'BUY',
            candleTime,
            price: latestClose,
            quantity: qty,
            notionalUsdt: costUsdt,
            predictedPrice,
            expectedPct,
            interval,
            horizon,
          });
          this.lastSignal = {
            action: 'BUY',
            expectedPct,
            latestClose,
            predictedPrice,
            candleTime,
            reason: `Forecast +${expectedPct.toFixed(4)}% ≥ +${fmtThresh(this.thresholdPct)} threshold · Bought ${qty.toFixed(6)} BTC`,
          };
          return trade;
        }
      }
      this.lastSignal = {
        action: 'HOLD',
        expectedPct,
        latestClose,
        predictedPrice,
        candleTime,
        reason: `Bullish forecast (+${expectedPct.toFixed(4)}%), but insufficient virtual USDT available`,
      };
      return null;
    }

    // 2. Check SELL threshold
    if (expectedPct <= -this.thresholdPct) {
      if (this.btc > BTC_DUST) {
        const qty = this._computeSellQuantity();
        const proceedsUsdt = qty * latestClose;
        if (qty > BTC_DUST) {
          this.btc = Math.max(0, this.btc - qty);
          if (this.btc <= BTC_DUST) this.btc = 0;
          this.usdt += proceedsUsdt;

          const trade = this._recordTrade({
            side: 'SELL',
            candleTime,
            price: latestClose,
            quantity: qty,
            notionalUsdt: proceedsUsdt,
            predictedPrice,
            expectedPct,
            interval,
            horizon,
          });
          this.lastSignal = {
            action: 'SELL',
            expectedPct,
            latestClose,
            predictedPrice,
            candleTime,
            reason: `Forecast ${expectedPct.toFixed(4)}% ≤ -${fmtThresh(this.thresholdPct)} threshold · Sold ${qty.toFixed(6)} BTC`,
          };
          return trade;
        }
      }
      this.lastSignal = {
        action: 'HOLD',
        expectedPct,
        latestClose,
        predictedPrice,
        candleTime,
        reason: `Bearish forecast (${expectedPct.toFixed(4)}%), but no virtual BTC currently held`,
      };
      return null;
    }

    // 3. Otherwise HOLD
    this.lastSignal = {
      action: 'HOLD',
      expectedPct,
      latestClose,
      predictedPrice,
      candleTime,
      reason: `Forecast ${expectedPct >= 0 ? '+' : ''}${expectedPct.toFixed(4)}% within ±${fmtThresh(this.thresholdPct)} neutral band`,
    };
    return null;
  }

  _recordTrade({ side, candleTime, price, quantity, notionalUsdt, predictedPrice, expectedPct, interval, horizon }) {
    const equityAfter = this.usdt + this.btc * price;
    const pnlAfter = equityAfter - this.initialUsdt;
    const now = new Date();
    const trade = {
      id: this.tradeHistory.length + 1,
      timestamp: now.toLocaleTimeString([], { hour12: false }),
      candleTimeStr: new Date(candleTime).toISOString().slice(11, 19) + ' UTC',
      side,
      price,
      quantity,
      notionalUsdt,
      predictedPrice,
      expectedPct,
      usdtAfter: this.usdt,
      btcAfter: this.btc,
      equityAfter,
      pnlAfter,
      interval,
      horizon,
    };
    this.tradeHistory.unshift(trade);
    return trade;
  }
}
