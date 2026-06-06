# pragma pylint: disable=missing-docstring, invalid-name
import talib
import pandas as pd
from pandas import DataFrame
from freqtrade.strategy import IStrategy, IntParameter, informative


class _Hei15mBase(IStrategy):
    minimal_roi     = {"0": 100}
    stoploss        = -0.08
    can_short       = True
    use_exit_signal = True

    trailing_stop                   = True
    trailing_stop_positive          = 0.02
    trailing_stop_positive_offset   = 0.04
    trailing_only_offset_is_reached = True

    len: IntParameter

    @informative('1d')
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe['ema200'] = talib.EMA(dataframe['close'].values.astype(float), 200)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        ha_close = (dataframe['close'] + dataframe['open'] +
                    dataframe['high'] + dataframe['low']) / 4.0
        ha_open  = ha_close.ewm(alpha=0.5, adjust=False).mean()
        ha_low   = pd.concat([dataframe['low'], ha_open, ha_close], axis=1).min(axis=1)
        ha_high  = pd.concat([dataframe['high'], ha_open, ha_close], axis=1).max(axis=1)

        src  = (ha_close + ha_open + ha_low + ha_high) / 4.0
        src3 = (ha_close + ha_low  + ha_high) / 3.0

        def dbl_tema(series: pd.Series, n: int) -> pd.Series:
            rm = series.rolling
            s1 = rm(n).mean(); s2 = s1.rolling(n).mean(); s3 = s2.rolling(n).mean()
            t1 = 3*s1 - 3*s2 + s3
            r1 = t1.rolling(n).mean(); r2 = r1.rolling(n).mean(); r3 = r2.rolling(n).mean()
            t2 = 3*r1 - 3*r2 + r3
            return 2.0*t1 - t2

        for val in self.len.range:
            dataframe[f'mavi_{val}']    = dbl_tema(src3, val)
            dataframe[f'kirmizi_{val}'] = dbl_tema(src,  val)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        mavi    = f'mavi_{self.len.value}'
        kirmizi = f'kirmizi_{self.len.value}'
        cross_up   = (dataframe[mavi] > dataframe[kirmizi]) & (dataframe[mavi].shift(1) <= dataframe[kirmizi].shift(1))
        cross_down = (dataframe[mavi] < dataframe[kirmizi]) & (dataframe[mavi].shift(1) >= dataframe[kirmizi].shift(1))
        bull = dataframe['close'] > dataframe['ema200_1d']
        bear = dataframe['close'] < dataframe['ema200_1d']
        vol  = dataframe['volume'] > 0
        dataframe.loc[cross_up   & bull & vol, 'enter_long']  = 1
        dataframe.loc[cross_down & bear & vol, 'enter_short'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        mavi    = f'mavi_{self.len.value}'
        kirmizi = f'kirmizi_{self.len.value}'
        cross_down = (dataframe[mavi] < dataframe[kirmizi]) & (dataframe[mavi].shift(1) >= dataframe[kirmizi].shift(1))
        cross_up   = (dataframe[mavi] > dataframe[kirmizi]) & (dataframe[mavi].shift(1) <= dataframe[kirmizi].shift(1))
        vol = dataframe['volume'] > 0
        dataframe.loc[cross_down & vol, 'exit_long']  = 1
        dataframe.loc[cross_up   & vol, 'exit_short'] = 1
        return dataframe


class Hei15m(_Hei15mBase):
    """Heikin-Ashi double-TEMA + regime filter, 15m."""
    timeframe            = '15m'
    startup_candle_count = 1200
    len = IntParameter(5, 120, default=38, space='buy', optimize=True)
