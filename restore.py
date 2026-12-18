import hashlib
import argparse
from zipfile import BadZipFile
from pathlib import Path
from zipfile import ZipFile
import joblib
import pandas as pd
from src.data_processing import RAW, MODELS, OUT, TEST, DEV, panel
from src.features import inputs
from src.bundle import verify_models, write_manifest, verify


def prepare_raw(archive):
    audit = pd.read_csv(Path(__file__).parent/"results/audit.csv").set_index("year")
    RAW.mkdir(exist_ok=True,parents=True)
    for year in (*DEV,TEST):
        dest = RAW/f"{year}_Financial_Data.csv"
        if not dest.exists():
            if not archive.exists():
                raise FileNotFoundError(f"{dest.name} eksik. Kaggle ZIP dosyasını data/raw/archive.zip olarak kaydedin.")
            with ZipFile(archive) as z:
                if z.getinfo(dest.name).file_size > 80_000_000:
                    raise ValueError("Beklenmedik dosya boyutu")
                data = z.read(dest.name)
        else:
            data = dest.read_bytes()
        if hashlib.sha256(data).hexdigest() != audit.loc[year,"sha256"]:
            raise ValueError(f"{dest.name} beklenen sürümle eşleşmiyor. Kendi verilerinizle yeniden eğitim yapın.")
        if not dest.exists():
            dest.write_bytes(data)


def restore(archive):
    verify_models()
    prepare_raw(archive)
    df=panel((*DEV,TEST),save=True)
    test=df.loc[df.year==TEST]
    x=inputs(test)
    clf=joblib.load(MODELS/"classification_model.joblib")
    reg=joblib.load(MODELS/"regression_model.joblib")
    out=test[["ticker","year","Sector","Class","next_year_return"]].copy()
    out["prediction"]=clf.predict(x)
    out["score"]=clf.predict_proba(x)[:,1] if hasattr(clf,"predict_proba") else clf.decision_function(x)
    out["return_prediction"]=reg.predict(x)
    out.to_csv(OUT/"predictions.csv",index=False)
    write_manifest()
    print("Veri ve test çıktıları hazır.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", nargs="?", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw-only", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--check-base", action="store_true")
    args = parser.parse_args()
    archive = args.archive or RAW/"archive.zip"
    if not args.archive and not archive.exists():
        archive = Path.home()/"Downloads/archive.zip"
    try:
        if args.check or args.check_base:
            verify()
            from src.data_processing import RUN_ID
            if args.check and not RUN_ID:
                from audit_direction import replay
                replay()
        elif args.raw_only:
            prepare_raw(archive)
        else:
            restore(archive)
    except (BadZipFile, OSError, ValueError, KeyError, ImportError, EOFError) as exc:
        parser.error(f"{exc} • README.md içindeki kurulum ve geri yükleme adımlarını kontrol edin.")
