# pragma pylint: disable=missing-docstring, invalid-name
import math
import numpy as np
import pandas as pd
import talib
from pandas import DataFrame
from freqtrade.strategy import IStrategy, IntParameter, informative


class _SuperTMFIRegimeBase(IStrategy):
    """
    VPT-SuperTrend + MFI-EMA filter + 200-bar daily EMA regime gate.
    Ported from ebisu SuperTMFI. Longs only in bull regime, shorts only bear.
    """
    minimal_roi     = {"0": 100}
    stoploss        = -0.08
    can_short       = True
    use_exit_signal = True

    trailing_stop                    = True
    trailing_stop_positive           = 0.02
    trailing_stop_positive_offset    = 0.04
    trailing_only_offset_is_reached  = True

    # ── fixed params ──────────────────────────────────────────────────────────
    st_mult     = 2.0
    vpt_ema_len = 111
    ema_o_len   = 122
    bbw_len     = 22
    bbw_mult    = 2.7
    vpt_win     = 28
    vpt_v_len   = 14

    # ── hyperopt space (overridden per subclass) ──────────────────────────────
    mfi_len:      IntParameter
    ema_mfi_fast: IntParameter
    ema_mfi_long: IntParameter
    atr_length:   IntParameter

    # ── 1d regime ─────────────────────────────────────────────────────────────
    @informative('1d')
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe['ema200'] = talib.EMA(dataframe['close'].values.astype(float), 200)
        return dataframe

    # ── indicators ────────────────────────────────────────────────────────────
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        hi  = dataframe['high'].values.astype(float)
        lo  = dataframe['low'].values.astype(float)
        cl  = dataframe['close'].values.astype(float)
        op  = dataframe['open'].values.astype(float)
        vol = dataframe['volume'].values.astype(float)

        # BBW filter
        upper, mid, lower = talib.BBANDS(cl, self.bbw_len, self.bbw_mult, self.bbw_mult)
        dataframe['bbw'] = (upper - lower) / mid

        # Trend EMA on open
        dataframe['ema_o'] = talib.EMA(op, self.ema_o_len)

        # VPT source
        hilow     = (hi - lo) * 100.0
        openclose = (cl - op) * 100.0
        hilow     = np.where(hilow == 0, np.nan, hilow)
        spread_vol = openclose * (vol / hilow)
        v      = spread_vol + np.nansum(spread_vol)
        smooth = pd.Series(v).rolling(self.vpt_v_len).mean().values
        v_spread = pd.Series(v - smooth).rolling(self.vpt_win).std().values
        p_spread = pd.Series(hi - lo).rolling(self.vpt_win).std().values

        shadow  = np.zeros(len(cl))
        vpt_src = hi.copy()
        for i in range(len(cl)):
            if v_spread[i] and not math.isnan(v_spread[i]) and v_spread[i] != 0:
                shadow[i] = (v[i] - smooth[i]) / v_spread[i] * p_spread[i]
            vpt_src[i] = (hi[i] + shadow[i]) if shadow[i] > 0 else (lo[i] + shadow[i])

        dataframe['vpt'] = talib.EMA(vpt_src.astype(float), self.vpt_ema_len)

        # SuperTrend per atr_length values
        for atr_val in self.atr_length.range:
            atr_v  = talib.ATR(hi, lo, cl, timeperiod=atr_val)
            vpt_v  = dataframe['vpt'].values
            up_lev = vpt_v - self.st_mult * atr_v
            dn_lev = vpt_v + self.st_mult * atr_v

            up   = np.zeros(len(cl))
            dn   = np.full(len(cl), 1e9)
            trend = np.zeros(len(cl))
            for i in range(1, len(cl)):
                up[i]  = (max(up_lev[i], up[i-1])
                          if cl[i-1] > up[i-1] and not math.isnan(up_lev[i])
                          else up_lev[i])
                dn[i]  = (min(dn_lev[i], dn[i-1])
                          if cl[i-1] < dn[i-1] and not math.isnan(dn_lev[i])
                          else dn_lev[i])
                if cl[i] > dn[i-1]:
                    trend[i] = up[i]
                elif trend[i-1] == dn[i-1]:
                    trend[i] = dn[i]
                if cl[i] < up[i-1]:
                    trend[i] = dn[i]
                elif trend[i-1] == up[i-1]:
                    trend[i] = up[i]

            dataframe[f'trend_{atr_val}'] = trend

        # MFI + EMA per mfi_len values
        for m in self.mfi_len.range:
            mfi_v = talib.MFI(hi, lo, cl, vol, timeperiod=m)
            dataframe[f'ema_mfi_fast_{m}'] = talib.EMA(mfi_v, self.ema_mfi_fast.value)
            dataframe[f'ema_mfi_slow_{m}'] = talib.EMA(mfi_v, self.ema_mfi_long.value)

        return dataframe

    # ── entry ─────────────────────────────────────────────────────────────────
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        trend_col = f'trend_{self.atr_length.value}'
        fast_col  = f'ema_mfi_fast_{self.mfi_len.value}'
        slow_col  = f'ema_mfi_slow_{self.mfi_len.value}'

        long_cross  = (dataframe['close'] > dataframe[trend_col]) & \
                      (dataframe['close'].shift(1) <= dataframe[trend_col].shift(1))
        short_cross = (dataframe['close'] < dataframe[trend_col]) & \
                      (dataframe['close'].shift(1) >= dataframe[trend_col].shift(1))

        mfi_long  = dataframe[fast_col] > dataframe[slow_col]
        mfi_short = dataframe[fast_col] < dataframe[slow_col]
        bbw_ok    = dataframe['bbw'] > 0.025
        bull      = dataframe['close'] > dataframe['ema200_1d']
        bear      = dataframe['close'] < dataframe['ema200_1d']
        vol       = dataframe['volume'] > 0

        dataframe.loc[long_cross  & mfi_long  & bbw_ok & bull & vol, 'enter_long']  = 1
        dataframe.loc[short_cross & mfi_short & bbw_ok & bear & vol, 'enter_short'] = 1
        return dataframe

    # ── exit ──────────────────────────────────────────────────────────────────
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        trend_col = f'trend_{self.atr_length.value}'
        vol       = dataframe['volume'] > 0

        short_cross = (dataframe['close'] < dataframe[trend_col]) & \
                      (dataframe['close'].shift(1) >= dataframe[trend_col].shift(1))
        long_cross  = (dataframe['close'] > dataframe[trend_col]) & \
                      (dataframe['close'].shift(1) <= dataframe[trend_col].shift(1))

        dataframe.loc[short_cross & vol, 'exit_long']  = 1
        dataframe.loc[long_cross  & vol, 'exit_short'] = 1
        return dataframe


class SuperTMFIRegime(_SuperTMFIRegimeBase):
    """SuperTMFI + regime filter, 1h."""
    timeframe            = '1h'
    startup_candle_count = 200
    mfi_len      = IntParameter(2, 20, default=20, space='buy',  optimize=True)
    ema_mfi_fast = IntParameter(2, 20, default=9,  space='buy',  optimize=False)
    ema_mfi_long = IntParameter(2, 20, default=19, space='sell', optimize=True)
    atr_length   = IntParameter(2, 20, default=8,  space='buy',  optimize=True)


