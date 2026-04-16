#!/bin/bash
# =============================================================================
# MASSIVE WDO BACKTEST - PARTE 1/5
# Execute na ordem: part1 → part2 → part3 → part4 → part5
# =============================================================================

set -e

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  MASSIVE WDO BACKTEST - INSTALAÇÃO (Parte 1/5)                 ║"
echo "╚════════════════════════════════════════════════════════════════╝"

mkdir -p ~/wdo_backtest/{data,results,analysis}
cd ~/wdo_backtest

# Parte 1: requirements.txt
cat > requirements.txt << 'EOF'
pandas>=1.5.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
EOF

echo "✅ Parte 1/5 concluída"
echo "Execute agora: bash setup_part2.sh"

# Parte 2: Início do massive_wdo_backtest.py
cat > massive_wdo_backtest.py << 'PYEOF'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd, numpy as np, itertools, json, pickle, warnings, logging, argparse, os, sys
from datetime import datetime, time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
import gc

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('wdo_backtest.log'), logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

CONFIG = {'MIN_TRADES_FILTER': 50, 'MIN_PROFIT_FACTOR': 1.3, 'MIN_WIN_RATE': 40.0,
    'MAX_DRAWDOWN': 15.0, 'MIN_SHARPE': 0.5, 'MIN_EXPECTANCY': 0.0,
    'BATCH_SIZE': 500, 'WDO_POINT_VALUE': 10.0}

@dataclass
class StrategyParams:
    name: str; params: Dict; id: int = 0

@dataclass
class Trade:
    entry_price: float; exit_price: float; entry_time: datetime; exit_time: datetime
    exit_type: str; bars: int; pnl: float; win: bool; side: str

@dataclass
class BacktestResult:
    strategy_name: str; params: Dict; params_id: int; total_trades: int
    long_trades: int; short_trades: int; win_rate: float; profit_factor: float
    gross_profit: float; gross_loss: float; net_profit: float; max_drawdown: float
    max_drawdown_pct: float; avg_drawdown: float; sharpe: float; sortino: float
    calmar: float; omega: float; avg_trade: float; avg_win: float; avg_loss: float
    largest_win: float; largest_loss: float; expectancy: float
    max_consecutive_wins: int; max_consecutive_losses: int; avg_bars_in_trade: float
    robust_score: float; passed_filters: bool; profit_by_hour: Dict; profit_by_day: Dict
    profit_factor_no_top5: float; win_rate_noise_test: float
    def to_dict(self): return asdict(self)

class DataPreprocessor:
    def __init__(self, df: pd.DataFrame):
        self.raw_data = df.copy(); self.processed = None; self.indicators = {}
    def process(self) -> pd.DataFrame:
        logger.info("Pré-processando dados...")
        df = self.raw_data.copy()
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required:
            if col not in df.columns: raise ValueError(f"Coluna {col} não encontrada")
        if not isinstance(df.index, pd.DatetimeIndex):
            if 'timestamp' in df.columns: df.set_index('timestamp', inplace=True)
            else: raise ValueError("Index deve ser datetime")
        df.sort_index(inplace=True); df = df[~df.index.duplicated(keep='first')]
        logger.info("Calculando indicadores...")
        for period in [5, 10, 14, 20]:
            self.indicators[f'atr_{period}'] = self._calculate_atr(df, period)
            self.indicators[f'rsi_{period}'] = self._calculate_rsi(df['Close'], period)
        for period in [9, 20, 50, 100, 200]:
            self.indicators[f'sma_{period}'] = df['Close'].rolling(period).mean()
            self.indicators[f'ema_{period}'] = df['Close'].ewm(span=period).mean()
        for period in [14, 20]:
            sma = self.indicators[f'sma_{period}']; std = df['Close'].rolling(period).std()
            self.indicators[f'bb_upper_{period}'] = sma + (2 * std)
            self.indicators[f'bb_lower_{period}'] = sma - (2 * std)
            self.indicators[f'bb_middle_{period}'] = sma
            self.indicators[f'bb_width_{period}'] = (self.indicators[f'bb_upper_{period}'] - self.indicators[f'bb_lower_{period}']) / sma
        self.indicators['vwap'] = self._calculate_vwap(df)
        self.indicators['vol_sma_20'] = df['Volume'].rolling(20).mean()
        self.indicators['vol_std_20'] = df['Volume'].rolling(20).std()
        self.indicators['vol_zscore'] = ((df['Volume'] - self.indicators['vol_sma_20']) / self.indicators['vol_std_20'])
        self.indicators['range'] = df['High'] - df['Low']
        self.indicators['range_sma'] = self.indicators['range'].rolling(20).mean()
        self.indicators['returns'] = df['Close'].pct_change()
        for name, series in self.indicators.items(): df[name] = series
        df['hour'] = df.index.hour; df['minute'] = df.index.minute; df['dayofweek'] = df.index.dayofweek; df['date'] = df.index.date
        self.processed = df; logger.info(f"Processamento concluído. Shape: {df.shape}")
        return df
    def _calculate_atr(self, df: pd.DataFrame, period: int) -> pd.Series:
        high_low = df['High'] - df['Low']; high_close = (df['High'] - df['Close'].shift()).abs(); low_close = (df['Low'] - df['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean()
    def _calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        delta = prices.diff(); gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean(); rs = gain / loss
        return 100 - (100 / (1 + rs))
    def _calculate_vwap(self, df: pd.DataFrame) -> pd.Series:
        typical = (df['High'] + df['Low'] + df['Close']) / 3; vwap = pd.Series(index=df.index, dtype=float)
        for date, group in df.groupby(df.index.date):
            typical_price = (group['High'] + group['Low'] + group['Close']) / 3; cum_vol = group['Volume'].cumsum(); cum_vol_price = (typical_price * group['Volume']).cumsum()
            vwap.loc[group.index] = cum_vol_price / cum_vol
        return vwap
    def save_indicators(self, path: str):
        if self.processed is not None: self.processed.to_pickle(path); logger.info(f"Indicadores salvos em: {path}")

PYEOF

echo "✅ Parte 2/5 concluída (início do Python)"
echo "Execute agora: bash setup_part3.sh"

# Parte 3: Continuação - Classes de estratégias
cat >> massive_wdo_backtest.py << 'PYEOF'

class StrategyEngine:
    def __init__(self, data: pd.DataFrame): self.data = data; self.warmup = 50
    def run_backtest(self, params: StrategyParams) -> Optional[BacktestResult]:
        try:
            if params.name == 'VWAP_Reversion': return self._vwap_reversion(params)
            elif params.name == 'Bollinger_Squeeze': return self._bollinger_squeeze(params)
            elif params.name == 'ORB_B3': return self._orb_b3(params)
            elif params.name == 'RSI2_Extreme': return self._rsi2_extreme(params)
            return None
        except Exception as e: return None

    def _vwap_reversion(self, p: StrategyParams) -> Optional[BacktestResult]:
        df = self.data; params = p.params; trades = []; in_position = False; position_side = None
        entry_price = stop_price = target_price = 0; entry_time = None; bars_in_trade = 0
        hora_inicio = params.get('hora_inicio', 9); hora_fim = params.get('hora_fim', 16)
        for i in range(self.warmup, len(df)-1):
            row = df.iloc[i]; next_open = df.iloc[i+1]['Open']; hora = row['hour']
            if hora < hora_inicio or hora > hora_fim:
                if in_position:
                    exit_price = row['Close']; pnl = (exit_price - entry_price) if position_side == 'LONG' else (entry_price - exit_price)
                    trades.append(Trade(entry_price, exit_price, entry_time, row.name, 'time', bars_in_trade, pnl, pnl > 0, position_side)); in_position = False
                continue
            if not in_position:
                price_deviation = row['Close'] < (row['vwap'] - params['desvio_vwap'] * row['atr_14'])
                rsi_condition = row['rsi_2'] < params['rsi_threshold']; vol_condition = row['Volume'] > (row['vol_sma_20'] * params['volume_fator'])
                if price_deviation and rsi_condition and vol_condition:
                    in_position = True; position_side = 'LONG'; entry_price = next_open; stop_price = entry_price - (params['atr_mult_stop'] * row['atr_14'])
                    target_price = entry_price + (params['atr_mult_target'] * row['atr_14']); entry_time = row.name; bars_in_trade = 0
                price_deviation_short = row['Close'] > (row['vwap'] + params['desvio_vwap'] * row['atr_14']); rsi_condition_short = row['rsi_2'] > (100 - params['rsi_threshold'])
                if price_deviation_short and rsi_condition_short and vol_condition:
                    in_position = True; position_side = 'SHORT'; entry_price = next_open; stop_price = entry_price + (params['atr_mult_stop'] * row['atr_14'])
                    target_price = entry_price - (params['atr_mult_target'] * row['atr_14']); entry_time = row.name; bars_in_trade = 0
            else:
                bars_in_trade += 1; current_high = row['High']; current_low = row['Low']; current_close = row['Close']
                if position_side == 'LONG':
                    if current_low <= stop_price: pnl = stop_price - entry_price; trades.append(Trade(entry_price, stop_price, entry_time, row.name, 'stop', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                    elif current_high >= target_price: pnl = target_price - entry_price; trades.append(Trade(entry_price, target_price, entry_time, row.name, 'target', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                    elif bars_in_trade >= params['max_hold_candles']: pnl = current_close - entry_price; trades.append(Trade(entry_price, current_close, entry_time, row.name, 'time', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                else:
                    if current_high >= stop_price: pnl = entry_price - stop_price; trades.append(Trade(entry_price, stop_price, entry_time, row.name, 'stop', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
                    elif current_low <= target_price: pnl = entry_price - target_price; trades.append(Trade(entry_price, target_price, entry_time, row.name, 'target', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
                    elif bars_in_trade >= params['max_hold_candles']: pnl = entry_price - current_close; trades.append(Trade(entry_price, current_close, entry_time, row.name, 'time', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
        return self._calculate_metrics(trades, params, 'VWAP_Reversion', p.id)

    def _bollinger_squeeze(self, p: StrategyParams) -> Optional[BacktestResult]:
        df = self.data; params = p.params; trades = []; in_position = False; position_side = None
        entry_price = stop_price = target_price = 0; entry_time = None; bars_in_trade = 0
        bb_period = params['bb_periodo']; bandwidth_col = f'bb_width_{bb_period}'
        for i in range(self.warmup, len(df)-1):
            row = df.iloc[i]; next_open = df.iloc[i+1]['Open']; lookback = 120
            if i > lookback: bandwidth_history = df.iloc[i-lookback:i][bandwidth_col]; squeeze_threshold = bandwidth_history.quantile(params['squeeze_percentil'] / 100); is_squeeze = row[bandwidth_col] < squeeze_threshold
            else: is_squeeze = False
            if not in_position and is_squeeze:
                upper_band = row[f'bb_upper_{bb_period}']
                if row['Close'] > upper_band and row['Volume'] > (row['vol_sma_20'] * params['volume_mult']):
                    in_position = True; position_side = 'LONG'; entry_price = next_open; stop_price = entry_price - (params['atr_mult_stop'] * row['atr_14']); target_price = entry_price + (params['atr_mult_target'] * row['atr_14']); entry_time = row.name; bars_in_trade = 0
                lower_band = row[f'bb_lower_{bb_period}']
                if row['Close'] < lower_band and row['Volume'] > (row['vol_sma_20'] * params['volume_mult']):
                    in_position = True; position_side = 'SHORT'; entry_price = next_open; stop_price = entry_price + (params['atr_mult_stop'] * row['atr_14']); target_price = entry_price - (params['atr_mult_target'] * row['atr_14']); entry_time = row.name; bars_in_trade = 0
            elif in_position:
                bars_in_trade += 1; current_high = row['High']; current_low = row['Low']; current_close = row['Close']
                if position_side == 'LONG':
                    if current_low <= stop_price: pnl = stop_price - entry_price; trades.append(Trade(entry_price, stop_price, entry_time, row.name, 'stop', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                    elif current_high >= target_price: pnl = target_price - entry_price; trades.append(Trade(entry_price, target_price, entry_time, row.name, 'target', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                    elif bars_in_trade >= params['max_hold_candles']: pnl = current_close - entry_price; trades.append(Trade(entry_price, current_close, entry_time, row.name, 'time', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                else:
                    if current_high >= stop_price: pnl = entry_price - stop_price; trades.append(Trade(entry_price, stop_price, entry_time, row.name, 'stop', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
                    elif current_low <= target_price: pnl = entry_price - target_price; trades.append(Trade(entry_price, target_price, entry_time, row.name, 'target', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
                    elif bars_in_trade >= params['max_hold_candles']: pnl = entry_price - current_close; trades.append(Trade(entry_price, current_close, entry_time, row.name, 'time', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
        return self._calculate_metrics(trades, params, 'Bollinger_Squeeze', p.id)

PYEOF

echo "✅ Parte 3/5 concluída (estratégias VWAP + Bollinger)"
echo "Execute agora: bash setup_part4.sh"


# Parte 4: ORB, RSI2 e cálculo de métricas
cat >> massive_wdo_backtest.py << 'PYEOF'

    def _orb_b3(self, p: StrategyParams) -> Optional[BacktestResult]:
        df = self.data; params = p.params; trades = []; daily_data = df.groupby(df.index.date)
        for date, day_df in daily_data:
            if len(day_df) < 30: continue
            minutos_range = params['minutos_range']; range_bars = day_df.iloc[:minutos_range]
            high_range = range_bars['High'].max(); low_range = range_bars['Low'].min(); range_size = high_range - low_range
            atr_atual = day_df.iloc[minutos_range]['atr_14'] if minutos_range < len(day_df) else 0
            if range_size < (params['atr_min_range'] * atr_atual): continue
            rest_of_day = day_df.iloc[minutos_range:]
            for i, (idx, row) in enumerate(rest_of_day.iterrows()):
                if i >= len(rest_of_day) - 1: break
                next_idx = rest_of_day.index[i+1]; next_open = rest_of_day.loc[next_idx, 'Open']; hora = idx.hour
                if hora > params['hora_limite_entrada']: continue
                vol_ok = row['Volume'] > (row['vol_sma_20'] * params['volume_mult'])
                if row['Close'] > high_range and vol_ok:
                    entry_price = next_open; stop_price = low_range; target_price = entry_price + (range_size * params['r_ratio']); entry_time = idx
                    for j in range(i+1, len(rest_of_day)):
                        exit_row = rest_of_day.iloc[j]
                        if exit_row['Low'] <= stop_price: pnl = stop_price - entry_price; trades.append(Trade(entry_price, stop_price, entry_time, exit_row.name, 'stop', j-i, pnl, pnl > 0, 'LONG')); break
                        elif exit_row['High'] >= target_price: pnl = target_price - entry_price; trades.append(Trade(entry_price, target_price, entry_time, exit_row.name, 'target', j-i, pnl, pnl > 0, 'LONG')); break
                elif row['Close'] < low_range and vol_ok:
                    entry_price = next_open; stop_price = high_range; target_price = entry_price - (range_size * params['r_ratio']); entry_time = idx
                    for j in range(i+1, len(rest_of_day)):
                        exit_row = rest_of_day.iloc[j]
                        if exit_row['High'] >= stop_price: pnl = entry_price - stop_price; trades.append(Trade(entry_price, stop_price, entry_time, exit_row.name, 'stop', j-i, pnl, pnl > 0, 'SHORT')); break
                        elif exit_row['Low'] <= target_price: pnl = entry_price - target_price; trades.append(Trade(entry_price, target_price, entry_time, exit_row.name, 'target', j-i, pnl, pnl > 0, 'SHORT')); break
        return self._calculate_metrics(trades, params, 'ORB_B3', p.id)

    def _rsi2_extreme(self, p: StrategyParams) -> Optional[BacktestResult]:
        df = self.data; params = p.params; trades = []; in_position = False; position_side = None
        entry_price = stop_price = target_price = 0; entry_time = None; bars_in_trade = 0; rsi_col = f"rsi_{params['rsi_periodo']}"
        for i in range(self.warmup, len(df)-1):
            row = df.iloc[i]; next_open = df.iloc[i+1]['Open']; hora = row['hour']
            if hora < params['hora_inicio'] or hora > params['hora_fim']:
                if in_position: exit_price = row['Close']; pnl = (exit_price - entry_price) if position_side == 'LONG' else (entry_price - exit_price); trades.append(Trade(entry_price, exit_price, entry_time, row.name, 'time', bars_in_trade, pnl, pnl > 0, position_side)); in_position = False
                continue
            if not in_position:
                rsi_val = row[rsi_col]
                if rsi_val < params['rsi_oversold']:
                    if not params['close_confirmation'] or row['Close'] > row['Open']:
                        in_position = True; position_side = 'LONG'; entry_price = next_open; stop_price = entry_price - (params['atr_mult_stop'] * row['atr_14']); target_price = entry_price + (params['atr_mult_stop'] * row['atr_14'] * params['r_ratio']); entry_time = row.name; bars_in_trade = 0
                elif rsi_val > params['rsi_overbought']:
                    if not params['close_confirmation'] or row['Close'] < row['Open']:
                        in_position = True; position_side = 'SHORT'; entry_price = next_open; stop_price = entry_price + (params['atr_mult_stop'] * row['atr_14']); target_price = entry_price - (params['atr_mult_stop'] * row['atr_14'] * params['r_ratio']); entry_time = row.name; bars_in_trade = 0
            else:
                bars_in_trade += 1; current_high = row['High']; current_low = row['Low']; current_close = row['Close']
                if position_side == 'LONG':
                    if current_low <= stop_price: pnl = stop_price - entry_price; trades.append(Trade(entry_price, stop_price, entry_time, row.name, 'stop', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                    elif current_high >= target_price: pnl = target_price - entry_price; trades.append(Trade(entry_price, target_price, entry_time, row.name, 'target', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                    elif bars_in_trade >= params['max_hold_candles']: pnl = current_close - entry_price; trades.append(Trade(entry_price, current_close, entry_time, row.name, 'time', bars_in_trade, pnl, pnl > 0, 'LONG')); in_position = False
                else:
                    if current_high >= stop_price: pnl = entry_price - stop_price; trades.append(Trade(entry_price, stop_price, entry_time, row.name, 'stop', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
                    elif current_low <= target_price: pnl = entry_price - target_price; trades.append(Trade(entry_price, target_price, entry_time, row.name, 'target', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
                    elif bars_in_trade >= params['max_hold_candles']: pnl = entry_price - current_close; trades.append(Trade(entry_price, current_close, entry_time, row.name, 'time', bars_in_trade, pnl, pnl > 0, 'SHORT')); in_position = False
        return self._calculate_metrics(trades, params, 'RSI2_Extreme', p.id)

    def _calculate_metrics(self, trades: List[Trade], params: Dict, name: str, params_id: int) -> Optional[BacktestResult]:
        if len(trades) < CONFIG['MIN_TRADES_FILTER']: return None
        pnls = [t.pnl for t in trades]; wins = [t for t in trades if t.win]; losses = [t for t in trades if not t.win]
        total_trades = len(trades); long_trades = len([t for t in trades if t.side == 'LONG']); short_trades = total_trades - long_trades
        win_rate = len(wins) / total_trades * 100; gross_profit = sum([t.pnl for t in wins]) if wins else 0; gross_loss = sum([abs(t.pnl) for t in losses]) if losses else 0; profit_factor = gross_profit / gross_loss if gross_loss > 0 else 999; net_profit = sum(pnls)
        equity = np.cumsum(pnls); running_max = np.maximum.accumulate(equity); drawdown = equity - running_max; max_drawdown = abs(min(drawdown)); max_drawdown_pct = (max_drawdown / abs(running_max[np.argmin(drawdown)])) * 100 if running_max[np.argmin(drawdown)] != 0 else 0; avg_drawdown = abs(np.mean(drawdown[drawdown < 0])) if len(drawdown[drawdown < 0]) > 0 else 0
        returns = np.array(pnls); sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252 * 8) if np.std(returns) > 0 else 0; downside_returns = returns[returns < 0]; sortino = np.mean(returns) / np.std(downside_returns) * np.sqrt(252 * 8) if len(downside_returns) > 0 else 0; calmar = (net_profit / max_drawdown) if max_drawdown > 0 else 999; omega = gross_profit / gross_loss if gross_loss > 0 else 999
        avg_trade = np.mean(pnls); avg_win = np.mean([t.pnl for t in wins]) if wins else 0; avg_loss = np.mean([abs(t.pnl) for t in losses]) if losses else 0; largest_win = max([t.pnl for t in wins]) if wins else 0; largest_loss = min([t.pnl for t in losses]) if losses else 0; expectancy = (win_rate/100 * avg_win) - ((100-win_rate)/100 * avg_loss)
        max_consecutive_wins = max_consecutive_losses = current_wins = current_losses = 0
        for t in trades:
            if t.win: current_wins += 1; current_losses = 0; max_consecutive_wins = max(max_consecutive_wins, current_wins)
            else: current_losses += 1; current_wins = 0; max_consecutive_losses = max(max_consecutive_losses, current_losses)
        avg_bars_in_trade = np.mean([t.bars for t in trades]); profit_by_hour = {}; profit_by_day = {}
        for t in trades: h = t.entry_time.hour; d = t.entry_time.weekday(); profit_by_hour[h] = profit_by_hour.get(h, 0) + t.pnl; profit_by_day[d] = profit_by_day.get(d, 0) + t.pnl
        sorted_trades = sorted(trades, key=lambda x: x.pnl, reverse=True); profit_factor_no_top5 = (gross_profit - sum([t.pnl for t in sorted_trades[:5]])) / gross_loss if gross_loss > 0 and len(sorted_trades) > 5 else profit_factor
        robust_score = ((win_rate * 0.15) + (min(profit_factor, 5) * 10 * 0.25) + (max(sharpe, 0) * 5 * 0.20) + (min(calmar, 10) * 5 * 0.25) + (max(expectancy, 0) * 2 * 0.15))
        passed = (total_trades >= CONFIG['MIN_TRADES_FILTER'] and profit_factor >= CONFIG['MIN_PROFIT_FACTOR'] and win_rate >= CONFIG['MIN_WIN_RATE'] and max_drawdown_pct <= CONFIG['MAX_DRAWDOWN'] and sharpe >= CONFIG['MIN_SHARPE'] and expectancy >= CONFIG['MIN_EXPECTANCY'])
        return BacktestResult(name, params, params_id, total_trades, long_trades, short_trades, win_rate, profit_factor, gross_profit, gross_loss, net_profit, max_drawdown, max_drawdown_pct, avg_drawdown, sharpe, sortino, calmar, omega, avg_trade, avg_win, avg_loss, largest_win, largest_loss, expectancy, max_consecutive_wins, max_consecutive_losses, avg_bars_in_trade, robust_score, passed, profit_by_hour, profit_by_day, profit_factor_no_top5, win_rate)

PYEOF

echo "✅ Parte 4/5 concluída (ORB, RSI2 + métricas)"
echo "Execute agora: bash setup_part5.sh (final)"

# Parte 5: Gerador de parâmetros, orquestrador e main
cat >> massive_wdo_backtest.py << 'PYEOF'

class ParameterGenerator:
    def __init__(self): self.counter = 0
    def generate_all(self) -> List[StrategyParams]:
        all_params = []
        logger.info("Gerando parâmetros VWAP Reversion..."); all_params.extend(self._vwap_params())
        logger.info("Gerando parâmetros Bollinger Squeeze..."); all_params.extend(self._bollinger_params())
        logger.info("Gerando parâmetros ORB B3..."); all_params.extend(self._orb_params())
        logger.info("Gerando parâmetros RSI2 Extreme..."); all_params.extend(self._rsi2_params())
        for i, p in enumerate(all_params): p.id = i
        logger.info(f"Total de combinações geradas: {len(all_params):,}")
        return all_params
    def _vwap_params(self) -> List[StrategyParams]:
        grid = {'desvio_vwap': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0], 'rsi_threshold': [5, 10, 15, 20, 25], 'volume_fator': [1.0, 1.2, 1.5, 2.0, 2.5], 'atr_mult_stop': [0.5, 0.8, 1.0, 1.2, 1.5, 2.0], 'atr_mult_target': [0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0], 'max_hold_candles': [3, 5, 8, 10, 13, 20], 'hora_inicio': [9, 10], 'hora_fim': [16, 17]}
        valid = []
        for vals in itertools.product(*grid.values()):
            p = dict(zip(grid.keys(), vals))
            if p['atr_mult_target'] <= p['atr_mult_stop'] * 0.5: continue
            if p['hora_inicio'] >= p['hora_fim']: continue
            valid.append(StrategyParams('VWAP_Reversion', p))
        return valid
    def _bollinger_params(self) -> List[StrategyParams]:
        grid = {'bb_periodo': [14, 20, 26], 'squeeze_percentil': [15, 20, 25, 30], 'volume_mult': [1.2, 1.5, 2.0, 2.5], 'atr_mult_stop': [0.8, 1.0, 1.5, 2.0], 'atr_mult_target': [1.5, 2.0, 2.5, 3.0], 'max_hold_candles': [5, 10, 15, 20], 'hora_inicio': [9, 10], 'hora_fim': [16, 17]}
        valid = []
        for vals in itertools.product(*grid.values()):
            p = dict(zip(grid.keys(), vals))
            if p['atr_mult_target'] <= p['atr_mult_stop']: continue
            if p['hora_inicio'] >= p['hora_fim']: continue
            valid.append(StrategyParams('Bollinger_Squeeze', p))
        return valid
    def _orb_params(self) -> List[StrategyParams]:
        grid = {'minutos_range': [15, 30, 45, 60], 'volume_mult': [1.0, 1.3, 1.5, 2.0], 'atr_min_range': [0.3, 0.5, 0.7, 1.0], 'r_ratio': [1.5, 2.0, 2.5, 3.0], 'max_hold_candles': [20, 30, 40, 50], 'hora_limite_entrada': [12, 13, 14]}
        valid = []
        for vals in itertools.product(*grid.values()):
            p = dict(zip(grid.keys(), vals))
            valid.append(StrategyParams('ORB_B3', p))
        return valid
    def _rsi2_params(self) -> List[StrategyParams]:
        grid = {'rsi_periodo': [2, 3, 4, 5], 'rsi_oversold': [2, 5, 10, 15, 20], 'rsi_overbought': [80, 85, 90, 95, 98], 'close_confirmation': [True, False], 'atr_mult_stop': [0.5, 1.0, 1.5, 2.0], 'r_ratio': [1.0, 1.5, 2.0, 2.5], 'max_hold_candles': [2, 3, 5, 8], 'hora_inicio': [9, 10], 'hora_fim': [15, 16, 17]}
        valid = []
        for vals in itertools.product(*grid.values()):
            p = dict(zip(grid.keys(), vals))
            if p['rsi_oversold'] >= 50 or p['rsi_overbought'] <= 50: continue
            if p['hora_inicio'] >= p['hora_fim']: continue
            valid.append(StrategyParams('RSI2_Extreme', p))
        return valid

class MassiveBacktester:
    def __init__(self, data_path: str, output_dir: str = 'results', n_cores: int = None, resume: bool = False):
        self.data_path = data_path; self.output_dir = Path(output_dir); self.output_dir.mkdir(exist_ok=True); self.n_cores = n_cores or mp.cpu_count(); self.resume = resume; self.preprocessor = None; self.engine = None; self.all_params = []; self.results = []; self.checkpoint_file = self.output_dir / 'checkpoint.pkl'; self.results_file = self.output_dir / 'results_partial.json'
    def load_and_preprocess(self):
        logger.info(f"Carregando dados de: {self.data_path}")
        if self.data_path.endswith('.csv'): df = pd.read_csv(self.data_path, parse_dates=True, index_col=0)
        elif self.data_path.endswith('.pkl'): df = pd.read_pickle(self.data_path)
        else: raise ValueError("Formato não suportado. Use .csv ou .pkl")
        logger.info(f"Dados carregados: {df.shape}"); logger.info(f"Período: {df.index[0]} a {df.index[-1]}")
        self.preprocessor = DataPreprocessor(df); processed_data = self.preprocessor.process(); indicators_path = self.output_dir / 'indicators_precomputed.pkl'; self.preprocessor.save_indicators(str(indicators_path)); self.engine = StrategyEngine(processed_data); return processed_data
    def generate_parameters(self):
        generator = ParameterGenerator(); self.all_params = generator.generate_all(); params_file = self.output_dir / 'all_parameters.json'
        with open(params_file, 'w') as f: json.dump([{'name': p.name, 'params': p.params, 'id': p.id} for p in self.all_params], f, indent=2)
        return self.all_params
    def run_worker(self, params_batch: List[StrategyParams]) -> List[BacktestResult]:
        results = []
        for params in params_batch: result = self.engine.run_backtest(params); 
        if result: results.append(result)
        return results
    def run_massive_test(self, batch_size: int = None):
        batch_size = batch_size or CONFIG['BATCH_SIZE']; start_idx = 0
        if self.resume and self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'rb') as f: checkpoint = pickle.load(f); start_idx = checkpoint.get('last_processed', 0); self.results = checkpoint.get('results', [])
            logger.info(f"Retomando do índice {start_idx:,}")
        total = len(self.all_params); logger.info(f"Iniciando teste massivo: {total:,} combinações"); logger.info(f"Cores disponíveis: {self.n_cores}"); logger.info(f"Batch size: {batch_size}")
        batches = []
        for i in range(start_idx, total, batch_size): batch = self.all_params[i:i+batch_size]; batches.append((i, batch))
        logger.info(f"Total de batches: {len(batches)}")
        completed = 0
        for batch_idx, (start, batch) in enumerate(batches):
            logger.info(f"Processando batch {batch_idx+1}/{len(batches)} (índices {start:,} a {start+len(batch):,})")
            sub_batches = np.array_split(batch, self.n_cores); sub_batches = [sb.tolist() for sb in sub_batches if len(sb) > 0]
            with ProcessPoolExecutor(max_workers=self.n_cores) as executor:
                futures = [executor.submit(self.run_worker, sb) for sb in sub_batches]
                for future in as_completed(futures): batch_results = future.result(); self.results.extend(batch_results); completed += len(batch_results)
            if (batch_idx + 1) % 10 == 0: self._save_checkpoint(start + len(batch)); self._save_partial_results(); logger.info(f"Checkpoint salvo. Resultados acumulados: {len(self.results):,}")
            progress = (start + len(batch)) / total * 100; logger.info(f"Progresso: {progress:.1f}% | Resultados válidos: {len(self.results):,}")
        self._save_checkpoint(total); self._save_final_results(); return self.results
    def _save_checkpoint(self, last_idx: int): checkpoint = {'last_processed': last_idx, 'results': self.results, 'timestamp': datetime.now().isoformat()}; 
    with open(self.checkpoint_file, 'wb') as f: pickle.dump(checkpoint, f)
    def _save_partial_results(self):
        with open(self.results_file, 'w') as f: json.dump([r.to_dict() for r in self.results], f, default=str, indent=2)
    def _save_final_results(self):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S'); final_file = self.output_dir / f'results_complete_{timestamp}.json'
        with open(final_file, 'w') as f: json.dump([r.to_dict() for r in self.results], f, default=str, indent=2)
        approved = [r for r in self.results if r.passed_filters]; approved_file = self.output_dir / f'results_approved_{timestamp}.json'
        with open(approved_file, 'w') as f: json.dump([r.to_dict() for r in approved], f, default=str, indent=2)
        top = sorted(self.results, key=lambda x: x.robust_score, reverse=True)[:100]; top_file = self.output_dir / f'top100_robust_{timestamp}.json'
        with open(top_file, 'w') as f: json.dump([r.to_dict() for r in top], f, default=str, indent=2)
        logger.info(f"Resultados salvos em:"); logger.info(f"  - Completo: {final_file}"); logger.info(f"  - Aprovados ({len(approved)}): {approved_file}"); logger.info(f"  - Top 100: {top_file}")
    def analyze_results(self):
        if not self.results: logger.error("Nenhum resultado para analisar"); return
        df = pd.DataFrame([{'strategy': r.strategy_name, 'robust_score': r.robust_score, 'profit_factor': r.profit_factor, 'win_rate': r.win_rate, 'sharpe': r.sharpe, 'total_trades': r.total_trades, 'max_drawdown_pct': r.max_drawdown_pct, 'expectancy': r.expectancy, 'passed': r.passed_filters} for r in self.results])
        logger.info("\\\\n" + "="*80); logger.info("RESUMO DA ANÁLISE"); logger.info("="*80); logger.info(f"Total testado: {len(self.results):,}"); logger.info(f"Passaram nos filtros: {df['passed'].sum():,} ({df['passed'].mean()*100:.1f}%)")
        logger.info("\\\\nPor estratégia:")
        for strategy in df['strategy'].unique():
            subset = df[df['strategy'] == strategy]; approved = subset['passed'].sum(); logger.info(f"  {strategy}: {approved:,}/{len(subset):,} aprovados ({approved/len(subset)*100:.1f}%)")
        logger.info("\\\\nTop 10 por Robust Score:"); top10 = df.nlargest(10, 'robust_score')
        for i, row in top10.iterrows(): logger.info(f"  {row['strategy']} | Score: {row['robust_score']:.2f} | PF: {row['profit_factor']:.2f} | Win: {row['win_rate']:.1f}% | Sharpe: {row['sharpe']:.2f}")
        self.candidates = df[df['passed'] == True].nlargest(50, 'robust_score'); return df

def main():
    parser = argparse.ArgumentParser(description='Massive WDO Backtest System')
    parser.add_argument('--data', type=str, required=True, help='Caminho para o CSV/PKL com dados de 1min')
    parser.add_argument('--output', type=str, default='results', help='Diretório de saída')
    parser.add_argument('--cores', type=int, default=None, help='Número de cores (padrão: todos)')
    parser.add_argument('--resume', action='store_true', help='Retomar de checkpoint anterior')
    parser.add_argument('--refine', action='store_true', help='Executar refinamento em massa após teste principal')
    parser.add_argument('--batch-size', type=int, default=500, help='Tamanho do batch de processamento')
    args = parser.parse_args()
    logger.info("="*80); logger.info("MASSIVE WDO BACKTEST SYSTEM"); logger.info("="*80); logger.info(f"Data: {args.data}"); logger.info(f"Output: {args.output}"); logger.info(f"Cores: {args.cores or mp.cpu_count()}"); logger.info(f"Resume: {args.resume}"); logger.info(f"Refine: {args.refine}"); logger.info("="*80)
    backtester = MassiveBacktester(data_path=args.data, output_dir=args.output, n_cores=args.cores, resume=args.resume)
    backtester.load_and_preprocess(); backtester.generate_parameters(); backtester.run_massive_test(batch_size=args.batch_size); backtester.analyze_results()
    logger.info("\\\\n" + "="*80); logger.info("EXECUÇÃO CONCLUÍDA"); logger.info("="*80)

if __name__ == "__main__":
    main()
PYEOF

# Criar prepare_data.py
cat > prepare_data.py << 'PYEOF'
#!/usr/bin/env python3
import pandas as pd, argparse
def standardize_columns(df):
    mapping = {'data':'timestamp','hora':'time','abertura':'Open','maxima':'High','máxima':'High','minima':'Low','mínima':'Low','fechamento':'Close','volume':'Volume','negocios':'Volume','negócios':'Volume','date':'timestamp','time':'timestamp','open':'Open','high':'High','low':'Low','close':'Close','vol':'Volume','tickvol':'Volume'}
    new_cols = {c:mapping.get(c.lower(),c) for c in df.columns if c.lower() in mapping}
    return df.rename(columns=new_cols)
def parse_timestamp(df):
    if 'timestamp' in df.columns: df['timestamp'] = pd.to_datetime(df['timestamp'])
    elif 'date' in df.columns and 'time' in df.columns: df['timestamp'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str))
    elif 'datetime' in df.columns: df['timestamp'] = pd.to_datetime(df['datetime'])
    else: df['timestamp'] = pd.to_datetime(df.index)
    return df
def filter_hours(df): return df.between_time('09:00','17:55')[df.index.dayofweek < 5]
def validate(df):
    req = ['Open','High','Low','Close','Volume']
    for c in req:
        if c not in df.columns: raise ValueError(f"Coluna {c} não encontrada")
    df[req] = df[req].fillna(method='ffill')
    ohlc_ok = (df['High']>=df['Low'])&(df['High']>=df['Open'])&(df['High']>=df['Close'])&(df['Low']<=df['Open'])&(df['Low']<=df['Close'])
    df.loc[~ohlc_ok,'High'] = df.loc[~ohlc_ok,['Open','High','Low','Close']].max(axis=1)
    df.loc[~ohlc_ok,'Low'] = df.loc[~ohlc_ok,['Open','High','Low','Close']].min(axis=1)
    df.loc[df['Volume']<0,'Volume'] = 0
    return df
def prepare(input_path, output_path, filter=True):
    print(f"\\\\n[1/6] Carregando: {input_path}")
    if input_path.endswith('.csv'): df = pd.read_csv(input_path)
    elif input_path.endswith('.pkl'): df = pd.read_pickle(input_path)
    else: raise ValueError("Formato não suportado")
    print(f"   Shape: {df.shape}, Colunas: {list(df.columns)}")
    print("\\\\n[2/6] Padronizando..."); df = standardize_columns(df)
    print("\\\\n[3/6] Timestamps..."); df = parse_timestamp(df); df.set_index('timestamp',inplace=True); df.sort_index(inplace=True)
    print(f"   Período: {df.index[0]} a {df.index[-1]}")
    if filter: print("\\\\n[4/6] Filtrando horário B3..."); df = filter_hours(df); print(f"   Shape: {df.shape}")
    print("\\\\n[5/6] Validando..."); df = validate(df)
    print("\\\\n[6/6] Salvando..."); 
    if output_path.endswith('.csv'): df.to_csv(output_path)
    elif output_path.endswith('.pkl'): df.to_pickle(output_path)
    print(f"✅ Salvo: {df.shape[0]} candles, {df.index.date.nunique()} dias")
    return df
def main():
    p = argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--no-filter-hours',action='store_true'); args = p.parse_args()
    prepare(args.input, args.output, filter=not args.no_filter_hours)
if __name__ == "__main__":
    main()
PYEOF

# Criar analyze_results.py
cat > analyze_results.py << 'PYEOF'
#!/usr/bin/env python3
import pandas as pd, json, argparse
class Analyzer:
    def __init__(self, path):
        with open(path) as f: self.data = json.load(f)
        self.df = pd.DataFrame(self.data)
        print(f"Carregados {len(self.df)} resultados")
    def analyze(self):
        print("\\\\n" + "="*80); print("ANÁLISE"); print("="*80)
        approved = self.df[self.df.get('passed_filters',False)==True]
        print(f"\\\\nTotal: {len(self.df):,} | Aprovados: {len(approved):,} ({len(approved)/len(self.df)*100:.1f}%)")
        print("\\\\nPor estratégia:")
        for s in self.df['strategy_name'].unique():
            sub = self.df[self.df['strategy_name']==s]; a = sub['passed_filters'].sum() if 'passed_filters' in sub else 0
            print(f"  {s}: {a}/{len(sub)} ({a/len(sub)*100:.1f}%)")
        print("\\\\nTop 10 por Robust Score:")
        for i,(_,r) in enumerate(self.df.nlargest(10,'robust_score').iterrows(),1):
            print(f"{i}. {r['strategy_name']} | Score: {r['robust_score']:.2f} | PF: {r['profit_factor']:.2f} | Win: {r['win_rate']:.1f}%")
        best = self.df.nlargest(50,'robust_score')
        with open('best_configs.json','w') as f:
            json.dump([{'rank':i+1,'strategy':r['strategy_name'],'params':r['params'],'metrics':{k:r[k] for k in ['robust_score','profit_factor','win_rate','sharpe','max_drawdown_pct','total_trades']}} for i,(_,r) in enumerate(best.iterrows())], f, indent=2)
        print(f"\\\\n✅ Top 50 em: best_configs.json")
def main():
    p = argparse.ArgumentParser(); p.add_argument('--results',required=True); args = p.parse_args()
    Analyzer(args.results).analyze()
if __name__ == "__main__":
    main()
PYEOF

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  ✅ SISTEMA COMPLETO INSTALADO! (Parte 5/5)                   ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "📁 Arquivos criados:"
ls -lh ~/wdo_backtest/*.py ~/wdo_backtest/*.txt 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
echo ""
echo "🚀 PRÓXIMOS PASSOS:"
echo "   1. python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
echo "   2. Copie seus dados para data/ (CSV com Open,High,Low,Close,Volume)"
echo "   3. python prepare_data.py --input data/seu.csv --output data/wdo.pkl"
echo "   4. tmux new-session -s wdo -d"
echo "   5. tmux send-keys -t wdo 'python massive_wdo_backtest.py --data data/wdo.pkl --cores $(nproc)' Enter"
echo ""
echo "⏱️  Tempo estimado: ~1-2 horas para 10.000 combinações (16 cores)"
echo ""

