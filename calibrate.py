from datetime import datetime
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, HuberRegressor
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, r2_score

from direction import features, learner, REFERENCE
from src.bundle import digest
from src.data_processing import ROOT, DEV, TEST, panel
from audit_direction import verify_archive
from src.evaluation import folds


def past_scores():
    data = panel(DEV)
    x = features(data.drop(columns=["Class","next_year_return"]))
    parts = []
    for train,valid in folds(data):
        _, score = learner(REFERENCE,data.iloc[train],data.iloc[valid],x)
        parts.append(data.iloc[valid][["year","Class","next_year_return"]].assign(score=score))
    return pd.concat(parts,ignore_index=True)


def fit(past,year):
    if past.empty or past.year.max()>=year:
        raise ValueError("Kalibrasyon yalnız daha eski tahminleri kullanmalı")
    x = past[["score"]]
    sigmoid = LogisticRegression(C=1.,solver="lbfgs",tol=1e-9).fit(x,past.Class)
    robust = HuberRegressor(epsilon=1.35,max_iter=500).fit(x,past.next_year_return)
    return sigmoid,robust


def measure(past,valid,year,median):
    sigmoid,robust = fit(past,year)
    prob = sigmoid.predict_proba(valid[["score"]])[:,1]
    estimate = robust.predict(valid[["score"]])
    actual = valid.next_year_return
    stats = dict(year=year+1,n=len(valid),n_fit=len(past),
                 raw_brier=brier_score_loss(valid.Class,valid.score),
                 brier=brier_score_loss(valid.Class,prob),
                 logloss=log_loss(valid.Class,prob),
                 raw_logloss=log_loss(valid.Class,valid.score),
                 mae=mean_absolute_error(actual,estimate),
                 median_mae=float(abs(actual-median).mean()),r2=r2_score(actual,estimate))
    return stats,prob,estimate,sigmoid,robust


def run():
    choice = verify_archive()
    if choice["name"]!=REFERENCE:
        raise ValueError("Yön modeli değişti")
    out = ROOT/"runs"/datetime.now().strftime("calibration_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(out,flush=True)
    past = past_scores()
    data = panel(DEV)
    stats = []
    for year in sorted(past.year.unique())[1:]:
        result,*_ = measure(past[past.year<year],past[past.year==year],int(year),
                            data.loc[data.year<year,"next_year_return"].median())
        stats.append(result)
    source = ROOT/"results/study_03/predictions.csv"
    valid = pd.read_csv(source,keep_default_na=False)
    if not valid.year.eq(TEST).all() or not valid.ticker.is_unique:
        raise ValueError("Beklenmeyen test arşivi")
    final,prob,estimate,sigmoid,robust = measure(past,valid,TEST,data.next_year_return.median())
    stats.append(final)
    scores = pd.DataFrame(stats)
    print(scores.round(5).to_string(index=False))
    scores.to_csv(out/"metrics.csv",index=False)
    confident = bool((scores.mae<scores.median_mae).all() and (scores.r2>0).all())
    meta = dict(source=digest(source),slope=float(sigmoid.coef_[0,0]),
                intercept=float(sigmoid.intercept_[0]),return_slope=float(robust.coef_[0]),
                return_intercept=float(robust.intercept_),publish_return=confident,
                training_years=sorted(map(int,past.year.unique())),
                direction=choice["name"],threshold=choice["threshold"])
    print(meta)
    (out/"calibration.json").write_text(json.dumps(meta,indent=2))
    hashes = {name:digest(out/name) for name in ["calibration.json","metrics.csv"]}
    (out/"checksums.json").write_text(json.dumps(hashes,indent=2))
    valid[["ticker","score"]].assign(probability=prob,estimate=estimate).to_csv(out/"checks.csv",index=False)


if __name__=="__main__":
    run()
