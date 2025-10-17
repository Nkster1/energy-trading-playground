from enum import Enum


class MarketType(Enum):
    DAY_AHEAD = 0
    INTRADAY = 1
    INTRADAY_CONTINOUS = 2
