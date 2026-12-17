"""Aynı koşuya ait dosyaların bütünlüğünü doğrula. Yalnız güvenilir modelleri açın."""
import hashlib
import json

from src.data_processing import MODELS, OUT, PANEL, RUN, RUN_ID

MODEL_FILES = ("classification_model.joblib", "regression_model.joblib", "model_metadata.json")
TABLES = ("audit.csv", "model_comparison.csv", "regression_cv.csv", "best_parameters.json",
          "selection.json", "predictions.csv", "experiments.csv", "importance.csv", "subgroups.csv",
          "learning.csv", "figures/importance.png", "figures/curves.png", "figures/residuals.png",
          "figures/histograms.png", "figures/boxes.png", "figures/correlation.png")
MANIFEST = PANEL.parent / "manifest.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paths():
    files = [PANEL, *(MODELS / name for name in MODEL_FILES), *(OUT / name for name in TABLES)]
    if RUN_ID:
        files.extend([OUT/"classification_candidates.json", OUT/"regression_candidates.json"])
    return files


def verify_models():
    expected = json.loads((MODELS / "baseline_hashes.json").read_text(encoding="utf8"))
    for name in MODEL_FILES:
        if digest(MODELS / name) != expected[name]:
            raise ValueError(f"Model sürümü eşleşmiyor: {name}")


def write_manifest():
    verify_models()
    hashes = {p.relative_to(RUN).as_posix(): digest(p) for p in paths()}
    # Önceki modeller başka bir deneyin sonuçlarıyla eşleştirilmemeli.
    if not RUN_ID:
        expected = json.loads((MODELS/"baseline_hashes.json").read_text(encoding="utf8"))
        for name, signature in expected["results"].items():
            if hashes.get(name) != signature:
                raise ValueError(f"Temel sonuç değişmiş: {name}")
    MANIFEST.write_text(json.dumps(dict(run=RUN_ID or "baseline", files=hashes), indent=2), encoding="utf8")


def version():
    return tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in [MANIFEST, MODELS/"baseline_hashes.json", *paths()])


def verify():
    verify_models()
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    if manifest["run"] != (RUN_ID or "baseline"):
        raise ValueError("Koşu adı eşleşmiyor.")
    for path in paths():
        if digest(path) != manifest["files"][path.relative_to(RUN).as_posix()]:
            raise ValueError(f"Dosya koşu ile eşleşmiyor: {path.name}")
