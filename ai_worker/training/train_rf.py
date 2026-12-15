import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, jaccard_score
from sklearn.model_selection import train_test_split

from worker.inference import normalize_s2_channels
from training.spatial_split import (
    IGNORE_INDEX,
    apply_channel_standardization,
    build_split_masks,
    compute_channel_stats,
)


def extract_spatial_context_features(img: np.ndarray, windows: tuple = (3, 7)) -> np.ndarray:
    """Augment (C, H, W) bands with local 3x3 and 7x7 focal mean & std for Spatial-Context RF."""
    from scipy.ndimage import uniform_filter

    bands = [img]
    for w in windows:
        mean_w = np.stack([uniform_filter(img[c], size=w, mode="nearest") for c in range(img.shape[0])], axis=0)
        sq_w = np.stack([uniform_filter(img[c] ** 2, size=w, mode="nearest") for c in range(img.shape[0])], axis=0)
        std_w = np.sqrt(np.maximum(0.0, sq_w - mean_w ** 2)).astype(np.float32)
        bands.extend([mean_w.astype(np.float32), std_w])
    return np.concatenate(bands, axis=0)


def train_random_forest(
    image_path: str,
    mask_path: str,
    out_model_path: str,
    n_estimators: int = 100,
    max_samples: int = 200_000,
    fold: int = 0,
    n_folds: int = 5,
    block_size_m: float = 1000.0,
    buffer_m: float = 250.0,
) -> dict:
    """Train a pixel-wise Random Forest baseline ignoring IGNORE_INDEX=255 and 0."""
    with rasterio.open(image_path) as src:
        img = normalize_s2_channels(src.read())
        transform = src.transform
    with rasterio.open(mask_path) as msrc:
        mask = msrc.read(1).astype(np.uint8)

    mask = np.where((mask >= 1) & (mask <= 7), mask, np.uint8(IGNORE_INDEX))
    train_mask, val_mask, _, split_meta = build_split_masks(
        mask,
        transform=transform,
        fold=fold,
        n_folds=n_folds,
        block_size_m=block_size_m,
        buffer_m=buffer_m,
    )

    use_spatial = int(((train_mask >= 1) & (train_mask <= 7)).sum()) > 0 and int(((val_mask >= 1) & (val_mask <= 7)).sum()) > 0
    if use_spatial:
        channel_mean, channel_std = compute_channel_stats([img], [train_mask], ignore_index=IGNORE_INDEX)
        img_std = apply_channel_standardization(img, channel_mean, channel_std)
        features = np.transpose(img_std, (1, 2, 0)).reshape(-1, 6)
        tr_flat = train_mask.reshape(-1)
        va_flat = val_mask.reshape(-1)
        tr_valid = (tr_flat >= 1) & (tr_flat <= 7)
        va_valid = (va_flat >= 1) & (va_flat <= 7)
        x_train, y_train = features[tr_valid], tr_flat[tr_valid]
        x_val, y_val = features[va_valid], va_flat[va_valid]
    else:
        channel_mean, channel_std = compute_channel_stats([img], [mask], ignore_index=IGNORE_INDEX)
        img_std = apply_channel_standardization(img, channel_mean, channel_std)
        features = np.transpose(img_std, (1, 2, 0)).reshape(-1, 6)
        labels = mask.reshape(-1)
        valid = (labels >= 1) & (labels <= 7)
        x_valid = features[valid]
        y_valid = labels[valid]
        if len(y_valid) == 0:
            raise ValueError("Mask has no labeled pixels (1..7).")
        x_train, x_val, y_train, y_val = train_test_split(
            x_valid,
            y_valid,
            test_size=0.2,
            random_state=42,
            stratify=y_valid if len(np.unique(y_valid)) > 1 else None,
        )

    if len(y_train) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_train), size=max_samples, replace=False)
        x_train = x_train[idx]
        y_train = y_train[idx]

    clf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=42)
    clf.fit(x_train, y_train)
    preds = clf.predict(x_val)

    macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
    miou = float(jaccard_score(y_val, preds, average="macro", zero_division=0))
    report = classification_report(y_val, preds, zero_division=0, output_dict=True)

    out_path = Path(out_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": clf,
            "channel_mean": channel_mean,
            "channel_std": channel_std,
            "ignore_index": IGNORE_INDEX,
        },
        out_path,
    )

    metrics = {
        "model": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "ignore_index": IGNORE_INDEX,
        "spatial_split": use_spatial,
        "spatial_split_meta": split_meta,
        "channel_mean": channel_mean,
        "channel_std": channel_std,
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
