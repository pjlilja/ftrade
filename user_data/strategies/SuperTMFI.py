# pragma pylint: disable=missing-docstring, invalid-name
import math

import numpy as np
import pandas as pd
import talib
from pandas import DataFrame

from freqtrade.strategy import IStrategy, IntParameter


class SuperTMFI(IStrategy):
    """
    VPT-SuperTrend + MFI-EMA filter strategy.
    Ported from ebisu SuperTMFI.

    Entry: VPT-based SuperTrend direction change, confirmed by EMA(MFI) fast/slow crossover.
    Exit:  opposite SuperTrend signal.

    Default params from ebisu backtests (365d BTC/USDT 1h, PF=2.41, Calmar=4.49).
    Hyperopt overfit on 1yr data — use defaults until 3+ years of data is available.
    """

    # ── timeframe ────────────────────────────────────────────────────────────
    timeframe = '1h'

    # ── ROI / stoploss ───────────────────────────────────────────────────────
    minimal_roi = {"0": 100}
    stoploss = -0.99

    # ── flags ────────────────────────────────────────────────────────────────
    use_exit_signal      = True
    exit_profit_only     = False
    ignore_roi_after_buy = False
    can_short            = True

    # ── hyperopt search space ─────────────────────────────────────────────────
    mfi_len      = IntParameter(2,  20, default=20, space='buy',  optimize=True)
    ema_mfi_fast = IntParameter(2,  20, default=9,  space='buy',  optimize=False)
    ema_mfi_long = IntParameter(2,  20, default=19, space='sell', optimize=True)
    atr_length   = IntParameter(2,  20, default=8,  space='buy',  optimize=True)
    st_mult      = 2.0   # SuperTrend multiplier (fixed)
    vpt_ema_len  = 111   # VPT smoothing EMA length
    ema_o_len    = 122   # trend filter EMA on open
    bbw_len      = 22
    bbw_mult     = 2.7
    vpt_win      = 28
    vpt_v_len    = 14

    # ── indicators ───────────────────────────────────────────────────────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # ── Bollinger Band Width filter ──────────────────────────────────────
        upper, mid, lower = talib.BBANDS(
            dataframe['close'].values.astype(float),
            timeperiod=self.bbw_len,
            nbdevup=self.bbw_mult,
            nbdevdn=self.bbw_mult,
        )
        dataframe['bbw'] = (upper - lower) / mid

        # ── trend EMA on open ────────────────────────────────────────────────
        dataframe['ema_o'] = talib.EMA(
            dataframe['open'].values.astype(float), self.ema_o_len
        )

        # ── VPT (volume-price trend) → smoothed with EMA → used as price source
        hi = dataframe['high'].values.astype(float)
        lo = dataframe['low'].values.astype(float)
        cl = dataframe['close'].values.astype(float)
        op = dataframe['open'].values.astype(float)
        vol = dataframe['volume'].values.astype(float)

        hilow     = (hi - lo) * 100
        openclose = (cl - op) * 100
        # avoid divide-by-zero
        hilow     = np.where(hilow == 0, np.nan, hilow)
        spread_vol = openclose * (vol / hilow)

        v      = spread_vol + np.nansum(spread_vol)
        smooth = pd.Series(v).rolling(self.vpt_v_len).mean().values
        v_spread = pd.Series(v - smooth).rolling(self.vpt_win).std().values
        p_spread = pd.Series(hi - lo).rolling(self.vpt_win).std().values

        shadow = np.zeros(len(cl))
        vpt_src = hi.copy()
        for i in range(len(cl)):
            if v_spread[i] and not math.isnan(v_spread[i]) and v_spread[i] != 0:
                shadow[i] = (v[i] - smooth[i]) / v_spread[i] * p_spread[i]
            vpt_src[i] = (hi[i] + shadow[i]) if shadow[i] > 0 else (lo[i] + shadow[i])

        dataframe['vpt'] = talib.EMA(vpt_src.astype(float), self.vpt_ema_len)

        # ── VPT SuperTrend ────────────────────────────────────────────────────
        # Compute per hyperopt param value
        for val in self.atr_length.range:
            atr_v = talib.ATR(hi, lo, cl, timeperiod=val)
            hl2   = (hi + lo) / 2.0
            up_lev = dataframe['vpt'].values - (self.st_mult * atr_v)
            dn_lev = dataframe['vpt'].values + (self.st_mult * atr_v)

            up_trend   = np.zeros(len(cl))
            down_trend = np.full(len(cl), 1e9)
            trend      = np.zeros(len(cl))

            for i in range(1, len(cl)):
                up_trend[i]   = (max(up_lev[i], up_trend[i-1])
                                 if cl[i-1] > up_trend[i-1] and not math.isnan(up_lev[i])
                                 else up_lev[i])
                down_trend[i] = (min(dn_lev[i], down_trend[i-1])
                                 if cl[i-1] < down_trend[i-1] and not math.isnan(dn_lev[i])
                                 else dn_lev[i])
                if cl[i] > down_trend[i-1]:
                    trend[i] = up_trend[i]
                elif trend[i-1] == down_trend[i-1]:
                    trend[i] = down_trend[i]
                if cl[i] < up_trend[i-1]:
                    trend[i] = down_trend[i]
                elif trend[i-1] == up_trend[i-1]:
                    trend[i] = up_trend[i]

            dataframe[f'trend_{val}']      = trend
            dataframe[f'up_trend_{val}']   = up_trend
            dataframe[f'down_trend_{val}'] = down_trend

        # ── MFI + EMA filter ─────────────────────────────────────────────────
        for m in self.mfi_len.range:
            mfi_v = talib.MFI(hi, lo, cl, vol, timeperiod=m)
            dataframe[f'mfi_{m}']         = mfi_v
            dataframe[f'ema_mfi_fast_{m}'] = talib.EMA(mfi_v, self.ema_mfi_fast.value)
            dataframe[f'ema_mfi_slow_{m}'] = talib.EMA(mfi_v, self.ema_mfi_long.value)

        return dataframe

    # ── entry signals ─────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        trend_col    = f'trend_{self.atr_length.value}'
        mfi_fast_col = f'ema_mfi_fast_{self.mfi_len.value}'
        mfi_slow_col = f'ema_mfi_slow_{self.mfi_len.value}'

        long_cond  = (dataframe['close'] > dataframe[trend_col]) & (dataframe['close'].shift(1) <= dataframe[trend_col].shift(1))
        short_cond = (dataframe['close'] < dataframe[trend_col]) & (dataframe['close'].shift(1) >= dataframe[trend_col].shift(1))
        mfi_long   = dataframe[mfi_fast_col] > dataframe[mfi_slow_col]
        mfi_short  = dataframe[mfi_fast_col] < dataframe[mfi_slow_col]
        bbw_ok     = dataframe['bbw'] > 0.025
        trend_up   = dataframe['close'] > dataframe['ema_o']
        trend_dn   = dataframe['close'] < dataframe['ema_o']

        dataframe.loc[
            long_cond & mfi_long & bbw_ok & trend_up & (dataframe['volume'] > 0),
            'enter_long'
        ] = 1

        dataframe.loc[
            short_cond & mfi_short & bbw_ok & trend_dn & (dataframe['volume'] > 0),
            'enter_short'
        ] = 1

        return dataframe

    # ── exit signals ──────────────────────────────────────────────────────────

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        trend_col = f'trend_{self.atr_length.value}'

        short_cross = (dataframe['close'] < dataframe[trend_col]) & (dataframe['close'].shift(1) >= dataframe[trend_col].shift(1))
        long_cross  = (dataframe['close'] > dataframe[trend_col]) & (dataframe['close'].shift(1) <= dataframe[trend_col].shift(1))

        dataframe.loc[short_cross & (dataframe['volume'] > 0), 'exit_long']  = 1
        dataframe.loc[long_cross  & (dataframe['volume'] > 0), 'exit_short'] = 1

        return dataframe
