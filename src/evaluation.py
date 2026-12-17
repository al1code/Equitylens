"""Kronolojik kıyas, model aileleri ve ölçütler."""
import numpy as np
from sklearn import metrics as m
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              RandomForestRegressor, GradientBoostingRegressor)
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from src.features import pipeline
from src.data_processing import DEV

SEED = 42


def folds(data, gap=0):
    years = data.year.to_numpy()
    if not isinstance(gap,int) or gap < 0 or not data.year.isin(DEV).all():
        raise ValueError("Yalnız geliştirme yılları ve negatif olmayan boşluk kullanılabilir.")
    pairs = []
    for val in sorted(set(years))[1:]:
        train = np.flatnonzero(years < val-gap)
        valid = np.flatnonzero(years == val)
        if not len(train):
            continue
        if years[train].max()+gap >= val:
            raise ValueError("Zaman sırası ihlali")
        pairs.append((train,valid))
    if not pairs:
        raise ValueError("Doğrulama için yeterli yıl yok.")
    return pairs


def families():
    # Küçük, önceden tanımlı aday listeleri. İlk koşu her zaman başlangıç ayarıdır.
    return {
        "Dummy": (DummyClassifier(strategy="prior"),False,[]),
        "Logistic": (LogisticRegression(max_iter=1200,solver="liblinear",random_state=SEED),True,
                     [dict(C=.05,l1_ratio=0,class_weight="balanced"),
                      dict(C=.1,l1_ratio=1,class_weight="balanced"),dict(C=1,class_weight="balanced")]),
        "KNN": (KNeighborsClassifier(),True,[dict(n_neighbors=k,weights=w,metric=d)
              for k,w,d in [(31,"distance","euclidean"),(75,"uniform","manhattan"),(101,"uniform","euclidean")]]),
        "Tree": (DecisionTreeClassifier(random_state=SEED),False,
                 [dict(max_depth=d,min_samples_split=s,min_samples_leaf=l,criterion=c,class_weight="balanced")
                  for d,s,l,c in [(3,50,25,"gini"),(6,80,40,"entropy"),(10,100,35,"gini")]]),
        "Forest": (RandomForestClassifier(n_estimators=80,random_state=SEED,n_jobs=3),False,
                   [dict(n_estimators=n,max_depth=d,min_samples_split=s,min_samples_leaf=l,
                         max_features=f,class_weight="balanced")
                    for n,d,s,l,f in [(100,6,40,20,"sqrt"),(120,12,20,8,.35),(100,None,10,5,"sqrt")]]),
        "SVM": (SVC(),True,[dict(C=c,kernel=k,gamma=g,class_weight="balanced") for c,k,g in
                           [(.1,"rbf","scale"),(1,"rbf",.01),(.1,"linear","scale")]]),
        "Boost": (GradientBoostingClassifier(random_state=SEED,n_estimators=60),False,
                  [dict(n_estimators=n,learning_rate=r,max_depth=d,subsample=s) for n,r,d,s in
                   [(55,.05,2,.8),(80,.08,3,.7),(60,.1,1,1.)]])}


def regressors():
    return {"Median":(DummyRegressor(strategy="median"),False),
            "Linear":(LinearRegression(),True), "Ridge":(Ridge(alpha=10),True),
            "KNN":(KNeighborsRegressor(n_neighbors=51),True),
            "Forest":(RandomForestRegressor(n_estimators=80,max_depth=7,min_samples_leaf=15,
                                             random_state=SEED,n_jobs=3),False),
            "Boost":(GradientBoostingRegressor(loss="absolute_error",n_estimators=60,
                                                max_depth=2,random_state=SEED),False)}


def search(model, scale, settings, X, y, cv, years, regression=False):
    grid = [{"model__"+k:[v] for k,v in params.items()} for params in settings] or [{}]
    score = "neg_mean_absolute_error" if regression else "balanced_accuracy"
    run = GridSearchCV(pipeline(model,X,scale),grid,scoring=score,cv=cv,
                       error_score="raise",refit=False,return_train_score=True)
    run.fit(X,y)
    i = run.best_index_
    r = run.cv_results_
    direction = -1 if regression else 1
    details = []
    for k in range(len(r["params"])):
        scores = {f"val_{int(years.iloc[b[0]])}":direction*r[f"split{j}_test_score"][k]
                  for j, (_, b) in enumerate(cv)}
        details.append(dict(mean=direction*r["mean_test_score"][k], std=r["std_test_score"][k],
                            train=direction*r["mean_train_score"][k], **scores))
    history = [dict(**row, params=r["params"][k], mean_fit_seconds=r["mean_fit_time"][k],
                    mean_score_seconds=r["mean_score_time"][k]) for k,row in enumerate(details)]
    return details[i], run.best_params_, history


def classify(pipe, X, y):
    pred = pipe.predict(X)
    probability = hasattr(pipe,"predict_proba")
    score = pipe.predict_proba(X)[:,1] if probability else pipe.decision_function(X)
    out = dict(accuracy=m.accuracy_score(y,pred),balanced_accuracy=m.balanced_accuracy_score(y,pred),
               precision=m.precision_score(y,pred,zero_division=0),recall=m.recall_score(y,pred),
               f1=m.f1_score(y,pred),macro_f1=m.f1_score(y,pred,average="macro"),
               roc_auc=m.roc_auc_score(y,score),average_precision=m.average_precision_score(y,score),
               brier=m.brier_score_loss(y,score) if probability else None,
               matrix=m.confusion_matrix(y,pred,labels=[0,1]).tolist(),
               report=m.classification_report(y,pred,output_dict=True,zero_division=0))
    return out,pred,score


def regress(y,pred):
    return dict(mae=m.mean_absolute_error(y,pred),mse=m.mean_squared_error(y,pred),
                rmse=m.root_mean_squared_error(y,pred),r2=m.r2_score(y,pred))
