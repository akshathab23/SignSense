"""
train_local.py - Local Model Training & Export Script for SignSense

Run this script locally on Windows to train Models A, B, and C on the verified
12,637-image, 26-class dataset and export a lightweight pre-trained bundle
(signsense_pretrained.joblib) without large feature matrices.

Usage:
    python train_local.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

# Ensure local imports resolve regardless of working directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import data_utils
import ml_model

OUTPUT_FILENAME = "signsense_pretrained.joblib"
OUTPUT_PATH = os.path.join(PROJECT_ROOT, OUTPUT_FILENAME)


def main() -> None:
    print("=== SignSense Local Model Training & Export ===")

    # 1. Obtain the verified official dataset (downloads if not cached locally)
    def _on_download_progress(msg: str, frac: float) -> None:
        print(f"[Dataset {frac * 100:5.1f}%] {msg}", flush=True)

    dataset_res = data_utils.download_and_prepare_official_dataset(
        progress_callback=_on_download_progress
    )
    info = dataset_res["dataset_info"]
    source_note = "local cache" if dataset_res["from_cache"] else "fresh GitHub Release download"
    print(
        f"Dataset ready ({source_note}): {info['total_images']:,} images, "
        f"{info['num_classes']} classes."
    )

    # 2. Train Models A, B, and C using the exact existing run_model_comparison()
    def _on_train_progress(msg: str, frac: float) -> None:
        print(f"[Train   {frac * 100:5.1f}%] {msg}", flush=True)

    comp = ml_model.run_model_comparison(
        image_paths_dict=info["image_paths"],
        class_names=info["class_names"],
        train_ratio=0.80,
        random_state=42,
        image_size=(32, 32),
        n_estimators=100,
        max_depth=25,
        num_augmentations=1,
        progress_callback=_on_train_progress,
    )

    # 3. Exclude large feature matrices / feature cache before saving
    comp.pop("feature_bundle", None)

    # 4. Build exact comparison_config expected by app.py + record package versions
    comparison_config = {
        "dataset_signature": "official_v1.0_dataset_ISL",
        "train_ratio_pct": 80,
        "random_seed": 42,
        "image_size": (32, 32),
        "n_estimators": 100,
        "max_depth": 25,
        "num_augmentations": 1,
    }

    versions = {
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }

    bundle = {
        "comparison_results": comp,
        "comparison_config": comparison_config,
        "versions": versions,
    }

    # 5. Save compressed artifact
    joblib.dump(bundle, OUTPUT_PATH, compress=3)

    artifact_size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
    artifact_sha256 = data_utils.compute_file_sha256(OUTPUT_PATH)

    # 6. Print summary report
    print("\n=== Training Complete ===")
    for key in sorted(comp["results"].keys()):
        r = comp["results"][key]
        print(
            f"  {r['label']}: Accuracy = {r['accuracy'] * 100:.2f}% "
            f"(Time: {r['training_time_sec']}s)"
        )

    best_key = comp["best_key"]
    best_res = comp["results"][best_key]
    print(f"\nBest Model: {best_res['label']} ({best_res['accuracy'] * 100:.2f}%)")
    print(f"Saved Artifact: {OUTPUT_PATH}")
    print(f"Artifact Size: {artifact_size_mb:.2f} MB")
    print(f"SHA-256: {artifact_sha256}")
    print(f"Package Versions: {versions}")


if __name__ == "__main__":
    main()
