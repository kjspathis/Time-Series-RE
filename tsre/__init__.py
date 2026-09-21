"""Electricity price forecasting for day-ahead and intraday auctions.

The package turns raw market data into delivery-day samples that
respect the information available at each market's gate closure,
trains statistical and neural forecasters on those samples and
evaluates them with walk-forward backtests in market units.
"""

__version__ = "1.0.0"
