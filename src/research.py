"""İkinci çalışma için sadece mali yıl ve önceki bilançoları kullanan girdiler."""
import numpy as np
import pandas as pd

from src.features import BASE, inputs


def enrich(data):
    x = inputs(data)
    assets = data["Total assets"].where(data["Total assets"] > 0)
    x["size"] = np.log(assets)
    x["sales_size"] = np.log1p(data.Revenue.clip(lower=0))
    for col in ["Operating Cash Flow", "Free Cash Flow", "Total liabilities",
                "Cash and cash equivalents", "Net Income", "Retained earnings (deficit)",
                "Capital Expenditure", "Stock-based compensation", "Dividend payments"]:
        x[col + "_assets"] = data[col] / assets
    x["accruals"] = (data["Net Income"] - data["Operating Cash Flow"]) / assets
    x["missing_count"] = x[BASE].isna().sum(axis=1)
    x["negative_equity"] = data["Total shareholders equity"].lt(0).astype(float).where(
        data["Total shareholders equity"].notna())
    trend = ["ROE", "Profit Margin", "Debt to Equity", "Revenue Growth", "currentRatio",
             "Gross Margin", "Operating Cash Flow_assets", "Net Income_assets", "size"]
    keys = ["ticker", "Sector", "year"]
    prior = data[keys].join(x[trend])
    prior["year"] += 1
    prior = prior.set_index(keys).reindex(pd.MultiIndex.from_frame(data[keys]))
    prior.index = x.index
    changes = (x[trend] - prior).add_prefix("delta_")
    relative = ["PE ratio", "PB ratio", "ROE", "Profit Margin", "Revenue Growth",
                "Debt to Assets", "Free Cash Flow Yield", "size", "Operating Cash Flow_assets"]
    ranks = x[relative].groupby([data.year, data.Sector]).rank(pct=True)
    return pd.concat([x, changes, ranks.add_prefix("rank_")], axis=1).replace([np.inf, -np.inf], np.nan)


def target(y, years, method):
    """Dönüşümün istatistikleri yalnız eğitim örnekleminden gelir."""
    if method == "log":
        return np.sign(y) * np.log1p(abs(y)), 0.
    if method == "center":
        return (y - y.groupby(years).transform("median")).clip(-80, 80), float(y.median())
    if method == "clip":
        return y.clip(*y.quantile([.02, .98])), 0.
    return y, 0.


def restore(pred, method, offset):
    if method == "log":
        return np.sign(pred) * np.expm1(abs(pred))
    return pred + offset
