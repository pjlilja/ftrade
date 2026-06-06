# pragma pylint: disable=missing-docstring, invalid-name
import talib
from pandas import DataFrame
from freqtrade.strategy import IStrategy, IntParameter, informative


class DotenNoRegime(IStrategy):
    """
    Donchian channel breakout + ADX trend filter with a bootstrapped 200-day EMA regime gate.
    Uses ewm(min_periods=1) so the EMA seeds from the first available close rather than
    requiring 200 daily bars. Suitable for newly listed assets (tokenized stocks, metals)
    where full EMA history doesn't exist yet. The regime signal is approximate for the first
    ~100 days and becomes reliable as data accumulates.
    """
    minimal_roi  = {"0": 100}
    stoploss     = -0.323
    can_short    = True
    use_exit_signal = True

    trailing_stop                   = True
    trailing_stop_positive          = 0.01
    trailing_stop_positive_offset   = 0.051
    trailing_only_offset_is_reached = True

    timeframe            = '1h'
    startup_candle_count = 100

    length        = IntParameter(2,  50, default=44, space='buy', optimize=True)
    adx_threshold = IntParameter(15, 35, default=15, space='buy', optimize=True)

    @informative('1d')
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # min_periods=1 seeds from first close — no 200-bar warmup required
        dataframe['ema200'] = dataframe['close'].ewm(span=200, min_periods=1).mean()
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
