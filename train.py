"""
Train and export the COVID-19 Chest X-Ray classification pipeline.

Mirrors the architecture from `covid 19 X-ray -final.ipynb`:
  1. Load grayscale chest X-ray images resized to 64x64 (4,096 features)
  2. Stratified 80/20 train/test split (random_state=42)
  3. Fit StandardScaler and PCA(n_components=100) on TRAINING data only (leak-free)
  4. Fit BaggingClassifier(SVC(), n_estimators=100, max_samples=0.5, bootstrap=True)
  5. Evaluate on the held-out test set and save artifacts + metadata

Usage:
    python train.py --data-dir "C:\\Users\\User\\Downloads\\covid 2"
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

IMAGE_SIZE = (64, 64)
SUPPORTED_EXTS = (".png", ".jpg", ".jpeg")


def preprocess_image_file(path: Path) -> np.ndarray:
    """EXIF-safe grayscale conversion and resize to 64x64, flattened to 4,096 uint8 features."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L").resize(IMAGE_SIZE)
        return np.array(img, dtype=np.float32).flatten()


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    features: list[np.ndarray] = []
    labels: list[str] = []
    filenames: list[str] = []
    skipped = 0

    for entry in sorted(os.listdir(data_dir)):
        if not entry.lower().endswith(SUPPORTED_EXTS):
            continue
        img_path = data_dir / entry
        if not img_path.is_file():
            continue
        try:
            vec = preprocess_image_file(img_path)
        except Exception as exc:
            skipped += 1
            print(f"[WARN] Skipping unreadable image {entry}: {exc}")
            continue

        label = "covid" if "covid" in entry.lower() else "non_covid"
        features.append(vec)
        labels.append(label)
        filenames.append(entry)

    if not features:
        raise ValueError(f"No valid images found in {data_dir}")

    if skipped:
        print(f"[INFO] Skipped {skipped} unreadable image(s).")

    X = np.vstack(features)
    y = np.array(labels)
    return X, y, filenames


def export_sample_images(
    data_dir: Path,
    test_filenames: list[str],
    test_labels: np.ndarray,
    sample_dir: Path,
    per_class: int = 2,
) -> list[dict]:
    """Copy a small set of held-out test images for instant 1-click UI demos."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    # Remove old samples so repeated runs stay clean
    for old in sample_dir.glob("*"):
        if old.is_file():
            old.unlink()

    exported: list[dict] = []
    for cls in ("covid", "non_covid"):
        indices = [i for i, lbl in enumerate(test_labels) if lbl == cls]
        # Pick evenly spaced samples for diversity
        if not indices:
            continue
        step = max(1, len(indices) // (per_class + 1))
        chosen = [indices[min((k + 1) * step, len(indices) - 1)] for k in range(per_class)]
        for k, idx in enumerate(chosen, start=1):
            src_name = test_filenames[idx]
            src_path = data_dir / src_name
            dst_name = f"sample_{cls}_{k}.png"
            dst_path = sample_dir / dst_name
            with Image.open(src_path) as img:
                img = ImageOps.exif_transpose(img).convert("L")
                img.thumbnail((512, 512))
                img.save(dst_path, format="PNG", optimize=True)
            exported.append(
                {
                    "filename": dst_name,
                    "original_filename": src_name,
                    "true_label": cls,
                    "display_name": f"{'COVID-19' if cls == 'covid' else 'Non-COVID'} Sample #{k}",
                }
            )
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Train COVID-19 X-Ray Bagging-SVC pipeline.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("COVID_DATA_DIR", r"C:\Users\User\Downloads\covid 2")),
        help="Folder containing COVID and Normal X-ray images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "picklescovid19",
        help="Directory to write scale.pkl, pca.pkl, bag.pkl, and model_metadata.json.",
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "static" / "samples",
        help="Directory to export a few held-out test X-ray thumbnails for demo mode.",
    )
    parser.add_argument("--n-components", type=int, default=100)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-samples", type=float, default=0.5)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--no-samples", action="store_true", help="Skip exporting demo samples.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[1/5] Loading images from {args.data_dir} ...")
    X, y, filenames = load_dataset(args.data_dir)
    n_total = len(y)
    n_covid = int(np.sum(y == "covid"))
    n_non_covid = int(np.sum(y == "non_covid"))
    print(f"      Loaded {n_total} images (covid={n_covid}, non_covid={n_non_covid}) in {time.perf_counter() - t0:.1f}s")

    print(f"[2/5] Splitting dataset ({int((1-args.test_size)*100)}/{int(args.test_size*100)}, stratified) ...")
    idx_all = np.arange(n_total)
    idx_train, idx_test = train_test_split(
        idx_all,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )
    X_train_raw, X_test_raw = X[idx_train], X[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    test_filenames = [filenames[i] for i in idx_test]

    print(f"[3/5] Fitting StandardScaler + PCA(n_components={args.n_components}) on training set only ...")
    t_pca = time.perf_counter()
    scale = StandardScaler()
    X_train_scaled = scale.fit_transform(X_train_raw)
    X_test_scaled = scale.transform(X_test_raw)

    pca = PCA(n_components=args.n_components, random_state=args.random_state)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    explained_total = float(np.sum(pca.explained_variance_ratio_))
    print(f"      PCA captured {explained_total * 100:.2f}% variance in {time.perf_counter() - t_pca:.1f}s")

    print(
        f"[4/5] Training BaggingClassifier(SVC(), n_estimators={args.n_estimators}, "
        f"max_samples={args.max_samples}) ..."
    )
    t_fit = time.perf_counter()
    bag = BaggingClassifier(
        estimator=SVC(),
        n_estimators=args.n_estimators,
        max_samples=args.max_samples,
        bootstrap=True,
        random_state=args.random_state,
        n_jobs=-1,
        verbose=0,
    )
    bag.fit(X_train_pca, y_train)
    fit_seconds = time.perf_counter() - t_fit
    print(f"      Training completed in {fit_seconds:.1f}s")

    print("[5/5] Evaluating on held-out test set and saving artifacts ...")
    y_pred = bag.predict(X_test_pca)
    # Compute hard-vote fraction for covid class for ROC-AUC
    classes = list(bag.classes_)
    covid_idx = classes.index("covid")
    y_proba = bag.predict_proba(X_test_pca)
    y_score_covid = y_proba[:, covid_idx]
    y_true_bin = (y_test == "covid").astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    roc_auc = float(roc_auc_score(y_true_bin, y_score_covid))
    cm = confusion_matrix(y_test, y_pred, labels=["covid", "non_covid"]).tolist()
    report = classification_report(
        y_test, y_pred, labels=["covid", "non_covid"], output_dict=True, zero_division=0
    )

    print(f"\n      Held-out Test Accuracy : {acc * 100:.2f}%")
    print(f"      ROC-AUC (vote share)   : {roc_auc:.4f}")
    print(f"      Confusion Matrix       : {cm}  (rows=actual [covid, non_covid], cols=predicted)")
    print(classification_report(y_test, y_pred, labels=["covid", "non_covid"], zero_division=0))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "scale.pkl", "wb") as f:
        pickle.dump(scale, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(args.output_dir / "pca.pkl", "wb") as f:
        pickle.dump(pca, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(args.output_dir / "bag.pkl", "wb") as f:
        pickle.dump(bag, f, protocol=pickle.HIGHEST_PROTOCOL)

    sizes_mb = {
        name: round((args.output_dir / name).stat().st_size / (1024 * 1024), 2)
        for name in ("scale.pkl", "pca.pkl", "bag.pkl")
    }
    print(f"      Artifact sizes (MB)    : {sizes_mb}")

    exported_samples: list[dict] = []
    if not args.no_samples:
        exported_samples = export_sample_images(
            args.data_dir, test_filenames, y_test, args.sample_dir, per_class=2
        )
        print(f"      Exported {len(exported_samples)} demo samples to {args.sample_dir}")

    metadata = {
        "model_name": "BaggingClassifier (100× RBF SVC) + PCA (100 PCs)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "fit_seconds": round(fit_seconds, 2),
        "leak_free_split": True,
        "image_size": list(IMAGE_SIZE),
        "num_raw_features": int(IMAGE_SIZE[0] * IMAGE_SIZE[1]),
        "pca_n_components": int(args.n_components),
        "pca_explained_variance_total": round(explained_total, 6),
        "pca_explained_variance_ratio": [round(float(v), 6) for v in pca.explained_variance_ratio_],
        "n_estimators": int(args.n_estimators),
        "max_samples": float(args.max_samples),
        "test_size": float(args.test_size),
        "random_state": int(args.random_state),
        "classes": classes,
        "dataset": {
            "total_images": n_total,
            "covid_count": n_covid,
            "non_covid_count": n_non_covid,
            "train_count": int(len(y_train)),
            "test_count": int(len(y_test)),
        },
        "metrics": {
            "accuracy": round(acc, 6),
            "roc_auc": round(roc_auc, 6),
            "confusion_matrix": cm,
            "confusion_matrix_labels": ["covid", "non_covid"],
            "covid": {
                "precision": round(float(report["covid"]["precision"]), 6),
                "recall": round(float(report["covid"]["recall"]), 6),
                "f1_score": round(float(report["covid"]["f1-score"]), 6),
                "support": int(report["covid"]["support"]),
            },
            "non_covid": {
                "precision": round(float(report["non_covid"]["precision"]), 6),
                "recall": round(float(report["non_covid"]["recall"]), 6),
                "f1_score": round(float(report["non_covid"]["f1-score"]), 6),
                "support": int(report["non_covid"]["support"]),
            },
            "macro_avg": {
                "precision": round(float(report["macro avg"]["precision"]), 6),
                "recall": round(float(report["macro avg"]["recall"]), 6),
                "f1_score": round(float(report["macro avg"]["f1-score"]), 6),
            },
            "weighted_avg": {
                "precision": round(float(report["weighted avg"]["precision"]), 6),
                "recall": round(float(report["weighted avg"]["recall"]), 6),
                "f1_score": round(float(report["weighted avg"]["f1-score"]), 6),
            },
        },
        "notebook_baseline": {
            "source_notebook": "covid 19 X-ray -final.ipynb",
            "accuracy": 0.888006,
            "note": "Original notebook fitted StandardScaler & PCA prior to train_test_split and passed (y_pred, y_test) to classification_report/confusion_matrix.",
            "confusion_matrix_corrected": [[602, 54], [87, 516]],
            "covid_support": 656,
            "non_covid_support": 603,
            "covid_precision": round(602 / 689, 6),
            "covid_recall": round(602 / 656, 6),
            "non_covid_precision": round(516 / 570, 6),
            "non_covid_recall": round(516 / 603, 6),
        },
        "artifact_sizes_mb": sizes_mb,
        "samples": exported_samples,
    }

    with open(args.output_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[DONE] Saved artifacts and metadata to {args.output_dir}")


if __name__ == "__main__":
    main()
