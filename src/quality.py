"""Gözlenen veriyi modelin doldurduğu değerlerden ayıran hesaplar."""
import numpy as np
from src.features import BASE


def observed(frame):
    return frame[BASE].replace([np.inf,-np.inf], np.nan).notna().sum(axis=1)


def with_quality(frame):
    result = frame.copy()
    result["observed"] = observed(frame)
    prior = frame[["year", "ticker", "Sector", "Total assets"]].copy()
    prior.year += 1
    prior = prior.rename(columns={"Total assets":"previous_assets"})
    result = result.merge(prior, how="left", on=["year","ticker","Sector"], validate="1:1")
    assets = result["Total assets"]
    valid = assets.gt(0) & result.previous_assets.gt(0)
    average = (assets + result.previous_assets) / 2
    result["computed_roa"] = result["Net Income"] / average.where(valid)
    result["roa_difference"] = result.returnOnAssets - result.computed_roa
    return result


def history_for(frame, ticker, year):
    rows = frame.loc[(frame.ticker==ticker) & (frame.year<=year)].set_index("year")
    return rows.reindex(range(int(rows.index.min()),int(year)+1)).reset_index()
