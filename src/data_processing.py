"""Yıllık dosyaları doğrula. Hedefler yalnızca ilgili dönem açıldığında okunur."""
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
RUN_ID = os.getenv("EQUITYLENS_RUN", "")
if RUN_ID and not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_ID):
    raise ValueError("Geçersiz deney adı")
RUN = ROOT / "runs" / RUN_ID if RUN_ID else ROOT
OUT = RUN / "results"
MODELS = RUN / "models"
PANEL = RUN / "data/processed/panel.csv.gz"
FINANCIAL = json.loads(Path(__file__).with_name("financial_columns.json").read_text(encoding="utf8"))
DEV = (2014, 2015, 2016, 2017)
TEST = 2018


def read_year(year, folder=RAW, decisions=None):
    path = folder / f"{year}_Financial_Data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Eksik dosya {path}. Kaggle arşivini data/raw içine açın.")
    # NA geçerli bir hisse kodu olabilir.
    df = pd.read_csv(path, keep_default_na=False, na_values=["", "NaN", "nan"],
                     dtype={"Unnamed: 0": "string", "Sector": "string"})
    price = f"{year+1} PRICE VAR [%]"
    if df.columns[0] != "Unnamed: 0" or df.columns[-3:].tolist() != ["Sector", price, "Class"]:
        raise ValueError(f"{path.name} için başlık veya hedef yılı yanlış.")
    if df.shape[1] != 225 or sum("PRICE VAR" in c.upper() for c in df) != 1:
        raise ValueError("Beklenmedik veri şeması")
    cols = FINANCIAL
    if set(df.columns[1:-3]) != set(cols):
        raise ValueError(f"{year} finansal başlıkları değişmiş veya tekrarlanmış.")
    df = df[["Unnamed: 0", *cols, "Sector", price, "Class"]].copy()
    numerics = cols + [price, "Class"]
    for c in numerics:
        df[c] = pd.to_numeric(df[c], errors="raise")
    df = df.rename(columns={"Unnamed: 0": "ticker", price: "next_year_return"})
    df["ticker"] = df.ticker.str.strip().str.upper()
    df["Sector"] = df.Sector.str.strip().replace("", pd.NA)
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    if df.ticker.isna().any() or df.ticker.eq("").any() or df.ticker.duplicated().any():
        raise ValueError(f"{year} için eksik veya çelişkili ticker")
    df["year"] = year
    num = df[cols]
    inf = np.isinf(num).sum()
    df[cols] = num.replace([np.inf, -np.inf], np.nan)
    r = df.next_year_return
    valid = np.isfinite(r) & (r >= -100)
    mismatches = df.Class.ne(r.gt(0).astype(int)) & valid
    if decisions is not None:
        log = df[["ticker","year","Sector","Class","next_year_return"]].rename(columns={"Class":"original_class"})
        log["csv_row"] = df.index + 2
        log["clean_class"] = r.gt(0).astype("Int64").where(valid)
        log["decision"] = np.select([~np.isfinite(r), r < -100, mismatches],
                                    ["nonfinite", "below_minus100", "corrected"], default="kept")
        log["above_1000"] = r > 1000
        log["loss"] = df["Net Income"].lt(0).astype("boolean").where(df["Net Income"].notna())
        log["negative_equity"] = df["Total shareholders equity"].lt(0).astype("boolean").where(df["Total shareholders equity"].notna())
        decisions.append(log)
    clean = df.loc[valid].copy()
    clean["Class"] = (clean.next_year_return > 0).astype(int)
    summary = dict(year=year, rows=len(df)+duplicates, columns=225, tickers=df.ticker.nunique(),
                   duplicates=duplicates, duplicate_keys=df.ticker.duplicated().sum(),
                   missing_features=df[cols].isna().mean().mean(), infinite=inf.sum(),
                   invalid_class=(~df.Class.isin([0, 1])).sum(), zero_return=r.eq(0).sum(),
                   invalid_return=(~valid).sum(), below_minus100=(r < -100).sum(),
                   above_1000=(r > 1000).sum(), sign_mismatch=mismatches.sum(),
                   negative_equity=(df["Total shareholders equity"] < 0).sum(),
                   usable=len(clean), positive=clean.Class.sum(), positive_rate=clean.Class.mean(),
                   price_column=price, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    audit = pd.DataFrame({"dtype":df.dtypes.astype(str), "missing": df.isna().mean(),
                          "unique":df.nunique(), "infinite":inf.reindex(df.columns, fill_value=0)})
    audit["dominant_share"] = [s.value_counts(normalize=True).max() for _,s in df.items()]
    audit["constant"] = audit.unique <= 1
    audit["near_constant"] = audit.dominant_share >= .99
    audit["year"] = year
    audit["source"] = audit.index.to_series().replace({"ticker":"(ilk sütun)", "next_year_return":price})
    audit = audit.join(df.select_dtypes("number").quantile([0,.01,.25,.5,.75,.99,1]).T)
    return clean, summary, audit.rename_axis("column").reset_index()


def panel(years=DEV, save=False):
    years = tuple(years)
    pieces, summaries, audits = [], [], []
    decisions = []
    for y in years:
        data, summary, audit = read_year(y, decisions=decisions if save else None)
        if pieces and not data.columns.equals(pieces[0].columns):
            raise ValueError(f"{y} sütun yapısı değişmiş.")
        pieces.append(data)
        summaries.append(summary)
        audits.append(audit)
    data = pd.concat(pieces, ignore_index=True)
    if data.duplicated(["ticker", "year"]).any():
        raise ValueError("Yinelenen ticker-yıl anahtarı")
    if save:
        OUT.mkdir(exist_ok=True)
        if tuple(years) != (*DEV, TEST):
            raise ValueError("Eksik dönem ile tam denetim dosyalarının üzerine yazılamaz.")
        PANEL.parent.mkdir(exist_ok=True, parents=True)
        pd.concat(decisions).to_csv(PANEL.parent/"decisions.csv",index=False)
        if RUN_ID:
            pd.DataFrame(summaries).to_csv(OUT/"audit.csv", index=False)
            pd.concat(audits).to_csv(OUT/"columns.csv", index=False)
            data.groupby(["year","Sector"], dropna=False).size().to_csv(OUT/"sectors.csv")
        data.to_csv(PANEL, index=False)
        from src.quality import with_quality
        quality = with_quality(data)
        quality[["year","ticker","Sector","observed","returnOnAssets","computed_roa","roa_difference"]].to_csv(
            PANEL.parent/"quality.csv", index=False)
    return data


if __name__ == "__main__":
    for y in DEV:
        print(read_year(y)[1])
