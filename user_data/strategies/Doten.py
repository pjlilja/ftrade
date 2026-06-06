# pragma pylint: disable=missing-docstring, invalid-name
from functools import reduce

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.strategy import IStrategy, IntParameter


class Doten(IStrategy):
    """
    Donchian channel breakout strategy.
    Ported from ebisu; hyperopt-tuned length=7 (default was 20).

    Entry: close breaks above (long) or below (short) the N-bar Donchian channel.
    Exit:  opposite channel breach.

    Hyperopt best param (365d BTC/USDT 1h, calmar objective): length=7
    """

    # ── timeframe ────────────────────────────────────────────────────────────
    timeframe = '1h'

    # ── ROI / stoploss ───────────────────────────────────────────────────────
    # No take-profit; the strategy exits via opposite-channel signal.
    minimal_roi = {"0": 100}
    stoploss = -0.99

    # ── position stacking / trailing ─────────────────────────────────────────
    use_exit_signal      = True
    exit_profit_only     = False
    ignore_roi_after_buy = False

    # ── futures ──────────────────────────────────────────────────────────────
    can_short = True

    # ── hyperopt search space ─────────────────────────────────────────────────
    length = IntParameter(1, 30, default=7, space='buy', optimize=True)

    # ── indicators ───────────────────────────────────────────────────────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        for val in self.length.range:
            dataframe[f'upper_{val}'] = dataframe['high'].rolling(val).max()
            dataframe[f'lower_{val}'] = dataframe['low'].rolling(val).min()
        return dataframe

    # ── entry signals ─────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        upper = f'upper_{self.length.value}'
        lower = f'lower_{self.length.value}'

        # Long: close crosses above upper channel
        dataframe.loc[
            (dataframe['close'] > dataframe[upper].shift(1)) &
            (dataframe['volume'] > 0),
            'enter_long'
        ] = 1

        # Short: close crosses below lower channel
        dataframe.loc[
            (dataframe['close'] < dataframe[lower].shift(1)) &
            (dataframe['volume'] > 0),
            'enter_short'
        ] = 1

        return dataframe

    # ── exit signals ──────────────────────────────────────────────────────────

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        lower = f'lower_{self.length.value}'
        upper = f'upper_{self.length.value}'

        # Exit long: close breaks below lower channel
        dataframe.loc[
            (dataframe['close'] < dataframe[lower].shift(1)) &
            (dataframe['volume'] > 0),
            'exit_long'
        ] = 1

        # Exit short: close breaks above upper channel
        dataframe.loc[
            (dataframe['close'] > dataframe[upper].shift(1)) &
            (dataframe['volume'] > 0),
            'exit_short'
        ] = 1

        return dataframe
