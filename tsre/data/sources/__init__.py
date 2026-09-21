"""Adapters that turn external data sources into wall-clock frames.

Every source returns frames indexed by naive wall-clock timestamps in
the market time zone with one column per series name, plus a report of
the cleaning steps it applied.
"""
