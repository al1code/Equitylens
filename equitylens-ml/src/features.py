"""Denetlenmiş girdiler ve yalnız fit sırasında öğrenilen dönüşümler."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from src.data_processing import FINANCIAL
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler

GROUPS = {
    "Kârlılık": ["ROE","returnOnAssets","ROIC","Profit Margin","Gross Margin","EBIT Margin"],
    "Değerleme": ["PE ratio","PB ratio","Enterprise Value over EBITDA","Price to Sales Ratio","Earnings Yield"],
    "Borçluluk": ["Debt to Equity","Debt to Assets","Interest Coverage","Net Debt to EBITDA"],
    "Likidite": ["currentRatio","quickRatio","cashRatio"],
    "Büyüme": ["Revenue Growth","Asset Growth","EPS Growth","Operating Income Growth"],
    "Verimlilik": ["assetTurnover","inventoryTurnover","Receivables Turnover"],
    "Nakit akışı": ["Free Cash Flow Yield","Free Cash Flow margin","Operating Cash Flow per Share","Capex to Revenue"],
}
BASE = sum(GROUPS.values(), [])
EXTRA = ["cash_buffer","equity_deficit"]
PCT = set(GROUPS["Kârlılık"] + GROUPS["Büyüme"] + ["Earnings Yield","Free Cash Flow Yield",
          "Free Cash Flow margin","Capex to Revenue","Debt to Assets"])


def inputs(df, variant="main"):
    if not df.columns.is_unique:
        raise ValueError("Yinelenen başlık")
    if variant == "wide":
        if set(df) != set(FINANCIAL) | {"ticker","year","Sector","Class","next_year_return"}:
            raise ValueError("Geniş deney şeması değişmiş")
        return df[FINANCIAL + ["Sector"]].replace([np.inf,-np.inf],np.nan)
    names = BASE + ["Sector"]
    x = df[names].copy()
    if variant == "engineered":
        assets = df["Total assets"]
        x["cash_buffer"] = (df["Cash and cash equivalents"] - df["Short-term debt"]) / assets.where(assets > 0)
        equity = df["Total shareholders equity"]
        x["equity_deficit"] = (equity < 0).astype(float).where(equity.notna())
    if variant == "year":
        x["year"] = df.year
    allowed = set(names + EXTRA + (["year"] if variant == "year" else []))
    if not set(x).issubset(allowed) or any("PRICE VAR" in c.upper() for c in x):
        raise ValueError("Yasaklı model girdisi")
    return x.replace([np.inf, -np.inf], np.nan)


class NumericFilter(TransformerMixin, BaseEstimator):
    """Eğitimde %60'tan fazla eksik sütunları çıkarıp uçları isteğe bağlı sınırla."""
    def __init__(self, clip=True, decorrelate=False):
        self.clip = clip
        self.decorrelate = decorrelate

    def fit(self, X, y=None):
        keep = (X.isna().mean() <= .60) & (X.nunique() > 1)
        data = X.loc[:, keep]
        if self.decorrelate:
            corr = data.corr(method="spearman").abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            data = data.loc[:, ~(upper > .90).any()]
        self.columns_ = data.columns.tolist()
        self.low_, self.high_ = data.quantile(.01), data.quantile(.99)
        return self

    def transform(self, X):
        d = X[self.columns_]
        return d.clip(self.low_, self.high_, axis=1) if self.clip else d

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


def pipeline(model, x, scale=True, variant="main"):
    numeric = [("filter", NumericFilter(variant != "unclipped", variant == "correlation")),
               ("fill", SimpleImputer(strategy="median")), ("variance", VarianceThreshold())]
    if scale:
        numeric.append(("scale", RobustScaler() if variant == "robust" else StandardScaler()))
    if variant == "pca":
        numeric.append(("reduce", PCA(n_components=.95, svd_solver="full")))
    if variant == "kbest":
        numeric.append(("reduce", SelectKBest(f_classif, k=12)))
    category = Pipeline([("fill",SimpleImputer(strategy="most_frequent")),
                         ("encode",OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("num",Pipeline(numeric),[c for c in x if c != "Sector"]),
                              ("sector",category,["Sector"])])
    return Pipeline([("prep",prep),("model",clone(model))])
