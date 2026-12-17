"""Tanımlayıcı analiz, ayrılmış dönem değerlendirmesi ve model açıklamaları."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from src.data_processing import OUT, MODELS, PANEL, TEST
from src.features import inputs, BASE, pipeline
from src.evaluation import families, folds

FIG = OUT/"figures"
BLUE, GREEN = "#215883", "#078570"


def finish(fig,name):
    fig.tight_layout(pad=1.4)
    fig.savefig(FIG/(name+".png"),dpi=160)
    plt.close(fig)


def explore(dev):
    stats = dev.groupby("year")[BASE].median()
    stats.to_csv(OUT/"annual_medians.csv")
    dev.groupby("Sector")[BASE].median().to_csv(OUT/"sector_medians.csv")
    corr = dev[BASE+["Class"]].corr(method="spearman")
    corr.to_csv(OUT/"spearman.csv")
    q1,q3 = dev[BASE].quantile(.25),dev[BASE].quantile(.75)
    outside = (dev[BASE] < q1-1.5*(q3-q1)) | (dev[BASE] > q3+1.5*(q3-q1))
    pd.DataFrame({"outside_iqr":outside.sum(),"missing":dev[BASE].isna().mean(),
                  "rho_class":corr.Class[BASE]}).to_csv(OUT/"indicators.csv")
    fig,axes = plt.subplots(1,2,figsize=(9,3.3))
    for ax,c in zip(axes,["ROE","Revenue Growth"]):
        x = 100*dev[c].dropna()
        ax.hist(x[x.between(*x.quantile([.01,.99]))],bins=45,color=BLUE)
        ax.set(xlabel=c+" (%)",ylabel="Kayıt",title="Merkezdeki %98")
    finish(fig,"histograms")
    fig,axes = plt.subplots(1,2,figsize=(9,3.3))
    for ax,c in zip(axes,["ROE","Profit Margin"]):
        ax.boxplot([g[c].dropna()*100 for _,g in dev.groupby("year")],
                   tick_labels=stats.index,showfliers=False,medianprops={"color":GREEN,"linewidth":2})
        ax.set(ylabel=c+" (%)",xlabel="Finansal yıl",title="Çeyrekler ve medyan")
    finish(fig,"boxes")
    names = ["ROE","ROIC","returnOnAssets","Profit Margin","Debt to Assets","currentRatio","quickRatio","Class"]
    fig,ax = plt.subplots(figsize=(7,5))
    sub = corr.loc[names,names].to_numpy()
    ax.imshow(sub,vmin=-1,vmax=1,cmap="RdBu")
    for (i,j),value in np.ndenumerate(sub):
        ax.text(j,i,f"{value:.2f}",ha="center",va="center",color="white" if abs(value)>.55 else "#13243d")
    ax.set_xticks(range(len(names)),names,rotation=30,ha="right")
    ax.set_yticks(range(len(names)),names)
    finish(fig,"correlation")


def explain(dev,test,model):
    X,y = inputs(test),test.Class
    result = permutation_importance(model,X,y,scoring="balanced_accuracy",n_repeats=5,random_state=42)
    importance = pd.DataFrame({"indicator":X.columns,"mean":result.importances_mean,
                               "std":result.importances_std}).sort_values("mean",ascending=False)
    importance.to_csv(OUT/"importance.csv",index=False)
    fig,ax = plt.subplots(figsize=(8,3.6))
    top = importance.head(8).iloc[::-1]
    ax.barh(top.indicator,100*top["mean"],xerr=100*top["std"],color=GREEN)
    ax.set_xlabel("Dengeli doğruluk kaybı (yüzde puan)")
    finish(fig,"importance")
    for name,attr in [("Logistic","coef_"),("Forest","feature_importances_")]:
        m,scale,_=families()[name]
        fitted = pipeline(m,inputs(dev),scale).fit(inputs(dev),dev.Class)
        pd.Series(getattr(fitted["model"],attr).ravel(),
                  index=fitted["prep"].get_feature_names_out()).to_csv(OUT/(name+".csv"))
    learning=[]
    for a,b in folds(dev):
        m,scale,_=families()["Logistic"]
        pipe = pipeline(m,inputs(dev),scale).fit(inputs(dev.iloc[a]),dev.Class.iloc[a])
        row = dict(n=len(a),validation=dev.year.iloc[b].min())
        for part,idx in [("train",a),("valid",b)]:
            row[part] = metrics.balanced_accuracy_score(dev.Class.iloc[idx],pipe.predict(inputs(dev.iloc[idx])))
        learning.append(row)
    pd.DataFrame(learning).to_csv(OUT/"learning.csv",index=False)


def evaluate(dev,pred,meta):
    y,s = pred.Class,pred.score
    fig,axes = plt.subplots(1,3,figsize=(11,3.6))
    fpr,tpr,_ = metrics.roc_curve(y,s)
    precision,recall,_ = metrics.precision_recall_curve(y,s)
    axes[0].plot(fpr,tpr,color=BLUE)
    axes[0].plot([0,1],[0,1],"--",color="gray")
    axes[0].set(xlabel="Yanlış pozitif oranı",ylabel="Duyarlılık",title="ROC")
    axes[1].plot(recall,precision,color=BLUE)
    axes[1].axhline(y.mean(),ls="--",color="gray")
    axes[1].set(xlabel="Duyarlılık",ylabel="Kesinlik",title="Kesinlik – duyarlılık")
    if meta["classification"]["score_type"]=="raw_probability":
        true,prob=calibration_curve(y,s,n_bins=10,strategy="quantile")
        axes[2].plot(prob,true,"o-",color=GREEN)
        axes[2].plot([0,1],[0,1],"--",color="gray")
        axes[2].set(xlabel="Ham skor",ylabel="Gerçek pozitif oranı",title="Kalibrasyon")
    else:
        axes[2].hist(s,bins=40,color=GREEN)
        axes[2].set(title="Karar skoru")
    finish(fig,"curves")
    rows=[]
    pred["seen"]=pred.ticker.isin(dev.ticker)
    for col in ["Sector","seen"]:
        for label,g in pred.groupby(col):
            rows.append(dict(group=col,label=label,n=len(g),positive_rate=g.Class.mean(),
                             accuracy=metrics.accuracy_score(g.Class,g.prediction),
                             balanced_accuracy=metrics.balanced_accuracy_score(g.Class,g.prediction)))
    pd.DataFrame(rows).to_csv(OUT/"subgroups.csv",index=False)
    y,p = pred.next_year_return,pred.return_prediction
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    axes[0].scatter(y,p,s=5,alpha=.3,color=BLUE)
    axes[0].plot([y.min(),y.max()],[y.min(),y.max()],"--",color="gray")
    axes[0].set(xscale="symlog",yscale="symlog",xlabel="Gerçek (%)",ylabel="Tahmin (%)")
    axes[1].scatter(p,y-p,s=5,alpha=.3,color=GREEN)
    axes[1].axhline(0,ls="--",color="gray")
    axes[1].set(yscale="symlog",xlabel="Tahmin (%)",ylabel="Artık (yüzde puan)")
    finish(fig,"residuals")


if __name__=="__main__":
    from src.data_processing import RUN_ID
    if not RUN_ID:
        raise SystemExit("Temel koşu korunuyor. Tüm adımlar için python train.py çalıştırın.")
    FIG.mkdir(exist_ok=True)
    df=pd.read_csv(PANEL,keep_default_na=False,na_values=[""])
    dev,test=df[df.year<TEST],df[df.year==TEST]
    meta=json.loads((MODELS/"model_metadata.json").read_text(encoding="utf8"))
    with threadpool_limits(limits=1):
        explore(dev)
        evaluate(dev,pd.read_csv(OUT/"predictions.csv",keep_default_na=False),meta)
        explain(dev,test,joblib.load(MODELS/"classification_model.joblib"))
