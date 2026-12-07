import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, jaccard_score
from sklearn.model_selection import train_test_split

from training.dataset import normalize_s2_channels


def train_random_forest(
    image_path: str,
    mask_path: str,
    out_model_path: str,
    n_estimators: int = 100,
    max_samples: int = 200_000,
) -> dict:
    """Train a pixel-wise Random Forest baseline ignoring label 0 (background)."""
    with rasterio.open(image_path) as src:
        img = normalize_s2_channels(src.read())
    with rasterio.open(mask_path) as msrc:
        mask = msrc.read(1)

    features = np.transpose(img, (1, 2, 0)).reshape(-1, 6)
    labels = mask.reshape(-1)

    valid = labels > 0
    x_valid = features[valid]
    y_valid = labels[valid]
    if len(y_valid) == 0:
        raise ValueError("Mask has no labeled pixels (> 0).")

    if len(y_valid) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_valid), size=max_samples, replace=False)
        x_valid = x_valid[idx]
        y_valid = y_valid[idx]

    x_train, x_val, y_train, y_val = train_test_split(
        x_valid, y_valid, test_size=0.2, random_state=42, stratify=y_valid if len(np.unique(y_valid)) > 1 else None
    )

    clf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=42)
    clf.fit(x_train, y_train)
    preds = clf.predict(x_val)

    macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
    miou = float(jaccard_score(y_val, preds, average="macro", zero_division=0))
    report = classification_report(y_val, preds, zero_division=0, output_dict=True)

    out_path = Path(out_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_path)

    metrics = {
        "model": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "train_pixels": int(len(y_train)),
        "val_pixels": int(len(y_val)),
        "macro_f1": round(macro_f1, 4),
        "miou": round(miou, 4),
        "per_class": report,
    }
    out_path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Random Forest pixel baseline")
    parser.add_argument("--image", required=True, help="Path to 6-channel GeoTIFF")
    parser.add_argument("--mask", required=True, help="Path to uint8 label mask GeoTIFF")
    parser.add_argument("--out-model", default="/app/data/models/rf_baseline.joblib")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=200_000)
    args = parser.parse_args()

    metrics = train_random_forest(
        args.image,
        args.mask,
        args.out_model,
        n_estimators=args.n_estimators,
        max_samples=args.max_samples,
    )
    print(json.dumps({"macro_f1": metrics["macro_f1"], "miou": metrics["miou"]}, indent=2))


if __name__ == "__main__":
    main()
