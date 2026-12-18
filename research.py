"""Kronolojik aday karşılaştırması. Ana eğitim dosyalarına yazmaz."""
import argparse
from datetime import datetime
import json
from time import perf_counter
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.linear_model import Ridge, HuberRegressor, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_auc_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from src.data_processing import DEV, ROOT, TEST, RAW, panel
from src.bundle import digest
from src.evaluation import folds, regress
from src.features import inputs, pipeline
from src.research import enrich, target, restore


def candidates(packages):
    trees = dict(n_jobs=3, random_state=42, n_estimators=150)
    forest = RandomForestClassifier(**{**trees, "n_estimators":100}, max_depth=6,
                                    min_samples_leaf=20, min_samples_split=40, class_weight="balanced")
    cls = {"Forest": forest, "Forest+": clone(forest),
           "Logistic+": LogisticRegression(C=.05, max_iter=1000, random_state=42)}
    reg = {"Median": (DummyRegressor(strategy="median"), "raw"),
           "Ridge": (Ridge(alpha=100), "log"), "Huber": (HuberRegressor(max_iter=500), "raw")}
    for depth, leaf in [(5,40), (9,15), (14,8)]:
        cls[f"ExtraTrees-{depth}"] = ExtraTreesClassifier(**trees, max_depth=depth, min_samples_leaf=leaf)
        cls[f"Forest-{depth}"] = RandomForestClassifier(**trees, max_depth=depth, min_samples_leaf=leaf)
    for key in ("Forest-5","Forest-9","ExtraTrees-5","ExtraTrees-9","Logistic+"):
        cls["Annual-"+key] = clone(cls[key])
    reg["Ridge-strong"] = (Ridge(alpha=2500), "log")
    reg["Ridge-balanced"] = (Ridge(alpha=500), "log")
    for method in ["clip", "center", "log"]:
        reg["ExtraTrees-"+method] = (ExtraTreesRegressor(**trees, max_depth=9, min_samples_leaf=15), method)
    for depth, iters in [(2,60),(3,100),(5,75)]:
        common = dict(random_state=42, learning_rate=.055, max_depth=depth)
        hist = dict(**common, max_iter=iters, early_stopping=False, l2_regularization=5)
        cls[f"Hist-{depth}"] = HistGradientBoostingClassifier(**hist)
        reg[f"Hist-{depth}"] = (HistGradientBoostingRegressor(**hist, loss="absolute_error"), "raw")
        if "xgb" in packages:
            from xgboost import XGBClassifier, XGBRegressor
            kw = dict(**common, n_estimators=iters, n_jobs=3, reg_lambda=6, min_child_weight=15,
                      colsample_bytree=.8, subsample=.85)
            cls[f"XGBoost-{depth}"] = XGBClassifier(**kw)
            reg[f"XGBoost-{depth}"] = (XGBRegressor(**kw, objective="reg:absoluteerror"), "raw")
        if "cat" in packages:
            from catboost import CatBoostClassifier, CatBoostRegressor
            kw = dict(depth=depth, iterations=iters, random_seed=42, thread_count=3, learning_rate=.08,
                      l2_leaf_reg=5, verbose=False, allow_writing_files=False)
            cls[f"CatBoost-{depth}"] = CatBoostClassifier(**kw)
            reg[f"CatBoost-{depth}"] = (CatBoostRegressor(**kw, loss_function="MAE"), "raw")
        if "lgb" in packages:
            from lightgbm import LGBMClassifier, LGBMRegressor
            kw = dict(**common, n_estimators=iters, n_jobs=3, num_leaves=min(15,2**depth),
                      reg_lambda=5, min_child_samples=40, verbosity=-1)
            cls[f"LightGBM-{depth}"] = LGBMClassifier(**kw)
            reg[f"LightGBM-{depth}"] = (LGBMRegressor(**kw, objective="mae"), "raw")
    for key in ("XGBoost-3","CatBoost-3","LightGBM-3"):
        if key in cls:
            cls["Annual-"+key] = clone(cls[key])
    return cls, reg


def evaluate(train, valid, packages, save=None, selected=None):
    cls, reg = candidates(packages)
    # Her görünümde filtre, tamamlama ve ölçekleme yalnız eğitimde öğrenilir.
    both = pd.concat([train,valid], ignore_index=True)
    split = len(train)
    enriched = enrich(both)
    views = {}
    for key, x, scale in [("original", inputs(both), False), ("plus", enriched, False),
                          ("scale", enriched, True)]:
        prep = pipeline(cls["Forest"], x, scale)["prep"]
        xt = prep.fit_transform(x.iloc[:split])
        xv = prep.transform(x.iloc[split:])
        views[key] = (xt, xv)
        if save:
            joblib.dump(prep, save/(key+".joblib"))
    yc = train.Class.to_numpy()
    weights = compute_sample_weight("balanced", yc)
    # Her mali yılın her sınıfı eşit toplam ağırlık alır.
    annual = compute_sample_weight("balanced", train.year.to_numpy()*2 + yc)
    y = train.next_year_return
    rows = []
    outputs = {}
    for task, specs, ref in [("direction",cls,"Forest"), ("return",reg,"Median")]:
        estimates = {}
        elapsed = {}
        members = (["Forest+", "ExtraTrees-9", "Hist-3"] if task=="direction"
                   else ["ExtraTrees-center", "Huber", "Hist-3"])
        members += [k for k in specs if k.endswith("-3") and not k.startswith("Annual-") and k not in members]
        wanted = selected[task] if selected else None
        for name, spec in specs.items():
            if selected and name not in [ref,wanted] and not (wanted=="Blend" and name in members):
                continue
            view = "original" if name==ref else "scale" if name.endswith("Logistic+") or name.startswith(("Ridge","Huber")) else "plus"
            a,b = views[view]
            if "LightGBM" in name:
                a,b = pd.DataFrame(a),pd.DataFrame(b)
            method, offset = "raw", 0.
            start = perf_counter()
            if task=="direction":
                model = spec
                weight = annual if name.startswith("Annual-") else weights
                model.fit(a, yc, sample_weight=None if name in ["Forest","Forest+"] else weight)
                pred = model.predict_proba(b)[:,1]
            else:
                model, method = spec
                transformed, offset = target(y, train.year, method)
                kwargs = {"sample_weight":annual} if name=="Ridge-balanced" else {}
                model.fit(a, transformed.to_numpy(), **kwargs)
                pred = restore(model.predict(b), method, offset)
            estimates[name] = pred
            elapsed[name] = perf_counter()-start
            if save:
                joblib.dump(dict(model=model,view=view,method=method,offset=offset),
                            save/f"{task}_{name}.joblib", compress=3)
        if not selected or wanted=="Blend":
            estimates["Blend"] = np.mean([estimates[m] for m in members],axis=0)
            elapsed["Blend"] = sum(elapsed[m] for m in members)
            if save:
                (save/f"{task}_members.json").write_text(json.dumps(members))
        for name, pred in estimates.items():
            if selected and name not in [ref,wanted]:
                continue
            outputs[task+"_"+name] = pred
            if task=="direction":
                labels = pred > .5
                truth = valid.Class
                metrics = dict(ba=balanced_accuracy_score(truth,labels), accuracy=accuracy_score(truth,labels),
                               macro_f1=f1_score(truth,labels,average="macro"), auc=roc_auc_score(truth,pred))
            else:
                metrics = regress(valid.next_year_return,pred)
                metrics["median_ae"] = np.median(abs(valid.next_year_return - pred))
            rows.append(dict(task=task, name=name, year=int(valid.year.iloc[0]), n=len(valid),
                             seconds=elapsed[name], **metrics))
    return pd.DataFrame(rows), outputs


def compare(scores):
    summaries = []
    selected = {}
    for task, metric, ref in [("direction","ba","Forest"), ("return","mae","Median")]:
        part = scores[scores.task==task]
        per_year = part.pivot(index="name",columns="year",values=metric)
        if set(per_year.columns)!=set(DEV[1:]) or per_year.isna().any().any():
            raise ValueError("Eksik doğrulama dilimi")
        means = part.groupby("name").mean(numeric_only=True).drop(columns=["year","n"])
        diff = per_year - per_year.loc[ref]
        if task=="return":
            diff *= -1
        means["wins"] = (diff>0).sum(axis=1)
        limit = .005 if task=="direction" else .01*means.loc[ref,metric]
        means["passed"] = (means.wins>=2) & (diff.mean(axis=1)>=limit)
        means = means.sort_values(["passed",metric], ascending=[False,task=="return"])
        selected[task] = means.drop(index=ref).index[0]
        summaries.append(means.assign(task=task).reset_index())
    return pd.concat(summaries,ignore_index=True), selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packages", nargs="*", choices=["cat","xgb","lgb"],default=["cat","xgb","lgb"])
    parser.add_argument("--history",action="store_true")
    args = parser.parse_args()
    out = ROOT/"runs"/datetime.now().strftime("research_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(out,flush=True)
    data = panel()
    cls, reg = candidates(args.packages)
    packages = ["numpy","scikit-learn","pandas","joblib"] + [
        {"cat":"catboost","xgb":"xgboost","lgb":"lightgbm"}[p] for p in args.packages]
    details = dict(versions={p:version(p) for p in packages},
                   files={str(y):digest(RAW/f"{y}_Financial_Data.csv") for y in DEV},
                   features=enrich(data).dtypes.astype(str).to_dict(),
                   classification={k:v.get_params() for k,v in cls.items()},
                   regression={k:dict(params=v.get_params(),target=t) for k,(v,t) in reg.items()})
    (out/"parameters.json").write_text(json.dumps(details,default=str,indent=2).replace("NaN","null"))
    current = []
    for a,b in folds(data):
        result,_ = evaluate(data.iloc[a], data.iloc[b], args.packages)
        print("Mali yıl", int(data.year.iloc[b[0]]),flush=True)
        current.append(result)
    scores = pd.concat(current,ignore_index=True)
    scores.to_csv(out/"folds.csv",index=False)
    summary, selected = compare(scores)
    summary.to_csv(out/"summary.csv",index=False)
    print(summary.round(5).to_string(index=False),flush=True)
    (out/"choice.json").write_text(json.dumps(dict(packages=args.packages, selected=selected), indent=2))
    if args.history:
        test = panel([TEST])
        history, predictions = evaluate(data,test,args.packages,out,selected)
        history.to_csv(out/"history.csv",index=False)
        test[["ticker","year","Class","next_year_return"]].assign(**predictions).to_csv(out/"predictions.csv",index=False)
        verify_saved(out, data, test, selected, predictions)
        print(history.round(5).to_string(index=False))
    hashes = {f.name:digest(f) for f in out.iterdir() if f.is_file()}
    if args.history:
        hashes["2018_Financial_Data.csv"] = digest(RAW/"2018_Financial_Data.csv")
    (out/"checksums.json").write_text(json.dumps(hashes,indent=2))


def verify_saved(out, data, test, selected, predictions):
    """Yerel olarak yeni üretilen dosyalardan tüm tahminleri tekrar hesapla."""
    combined = pd.concat([data,test],ignore_index=True)
    features = enrich(combined).iloc[len(data):]
    for task,ref in [("direction","Forest"),("return","Median")]:
        for name in [ref,selected[task]]:
            members = [name]
            if name=="Blend":
                members = json.loads((out/f"{task}_members.json").read_text())
            values = []
            for member in members:
                obj = joblib.load(out/f"{task}_{member}.joblib")
                view = obj["view"]
                prep = joblib.load(out/(view+".joblib"))
                x = prep.transform(inputs(test) if view=="original" else features)
                if "LightGBM" in member:
                    x = pd.DataFrame(x)
                if task=="direction":
                    values.append(obj["model"].predict_proba(x)[:,1])
                else:
                    values.append(restore(obj["model"].predict(x), obj["method"], obj["offset"]))
            np.testing.assert_allclose(np.mean(values,axis=0),predictions[task+"_"+name],rtol=1e-8,atol=1e-8)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
