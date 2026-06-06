# pragma pylint: disable=missing-docstring, invalid-name
import talib
from pandas import DataFrame
from freqtrade.strategy import IStrategy, IntParameter, informative


class _DotenRegimeBase(IStrategy):
    """
    Donchian channel breakout + 200-bar daily EMA regime filter + ADX trend strength.
    Long entries only when close > daily EMA(200), shorts only below it.
    ADX > threshold filters out choppy/sideways markets.
    """
    minimal_roi  = {"0": 100}
    stoploss     = -0.08
    can_short    = True
    use_exit_signal = True

    trailing_stop                   = True
    trailing_stop_positive          = 0.02
    trailing_stop_positive_offset   = 0.04
    trailing_only_offset_is_reached = True

    length:        IntParameter
    adx_threshold: IntParameter

    @informative('1d')
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe['ema200'] = talib.EMA(dataframe['close'].values.astype(float), 200)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        hi = dataframe['high'].values.astype(float)
        lo = dataframe['low'].values.astype(float)
        cl = dataframe['close'].values.astype(float)

        dataframe['adx'] = talib.ADX(hi, lo, cl, timeperiod=14)

        for val in self.length.range:
            dataframe[f'upper_{val}'] = dataframe['high'].rolling(val).max()
            dataframe[f'lower_{val}'] = dataframe['low'].rolling(val).min()
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        upper    = f'upper_{self.length.value}'
        lower    = f'lower_{self.length.value}'
        bull     = dataframe['close'] > dataframe['ema200_1d']
        bear     = dataframe['close'] < dataframe['ema200_1d']
        trending = dataframe['adx'] > self.adx_threshold.value
        vol      = dataframe['volume'] > 0

        dataframe.loc[
            (dataframe['close'] > dataframe[upper].shift(1)) & bull & trending & vol,
            'enter_long'
        ] = 1
        dataframe.loc[
            (dataframe['close'] < dataframe[lower].shift(1)) & bear & trending & vol,
            'enter_short'
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        upper = f'upper_{self.length.value}'
        lower = f'lower_{self.length.value}'
        vol   = dataframe['volume'] > 0

        dataframe.loc[(dataframe['close'] < dataframe[lower].shift(1)) & vol, 'exit_long']  = 1
        dataframe.loc[(dataframe['close'] > dataframe[upper].shift(1)) & vol, 'exit_short'] = 1
        return dataframe


class DotenRegime(_DotenRegimeBase):
    """Donchian + regime + ADX filter, 1h."""
    timeframe            = '1h'
    startup_candle_count = 60
    length        = IntParameter(2,  50, default=50, space='buy', optimize=True)
    adx_threshold = IntParameter(15, 35, default=20, space='buy', optimize=True)
