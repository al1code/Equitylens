import json
import numpy as np
import pandas as pd
from scipy.special import expit
from src.bundle import digest
from src.data_processing import ROOT

STUDY = ROOT / "results/study_03"
CALIBRATION = ROOT / "results/calibration"


def calibration_for(choice):
    checks = json.loads((CALIBRATION/"checksums.json").read_text())
    for filename in ["calibration.json","metrics.csv"]:
        if digest(CALIBRATION/filename)!=checks[filename]:
            raise ValueError("Kalibrasyon dosyası doğrulanamadı")
    meta = json.loads((CALIBRATION/"calibration.json").read_text())
    if (meta["source"]!=digest(STUDY/"predictions.csv") or meta["direction"]!=choice["name"]
            or meta["threshold"]!=choice["threshold"] or meta["training_years"]!=[2015,2016,2017]
            or not np.isfinite([meta["slope"],meta["intercept"]]).all() or meta["slope"]<=0):
        raise ValueError("Kalibrasyon yön modeliyle uyuşmuyor")
    return meta,pd.read_csv(CALIBRATION/"metrics.csv")


def probability(score,meta):
    result = expit(meta["slope"]*score+meta["intercept"])
    return float(result) if np.ndim(result)==0 else result
