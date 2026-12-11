"""
ml_model.py - Machine Learning Training, Evaluation, and Prediction

This module handles:
1. Stratified train/test splitting on file paths (before augmentation is applied).
2. Training a Scikit-learn Random Forest Classifier on feature matrices.
3. Measuring actual training time and evaluating on the untouched test split.
4. Comparing a raw-pixel baseline against a HOG + augmentation model.
5. Generating a readable Confusion Matrix plot (Matplotlib / Seaborn).
6. Predicting sign letters for new uploaded images.

Beginner Tips:
- Adjust DEFAULT_N_ESTIMATORS to change how many trees the Random Forest uses.
- Adjust DEFAULT_MAX_DEPTH to limit tree depth (None = unlimited).
- Both are editable without touching any other part of the code.
"""

import gc
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from data_utils import (
    DEFAULT_IMAGE_SIZE,
    NUM_AUGMENTATIONS,
    compute_file_sha256,
    extract_raw_and_hog_from_paths,
)

# ==============================================================================
# EDITABLE MODEL SETTINGS
# ==============================================================================
DEFAULT_N_ESTIMATORS: int = 100   # Balanced size for fast training and accuracy
DEFAULT_MAX_DEPTH: Optional[int] = 25   # Bounded depth prevents memory bloat & freezing
DEFAULT_RANDOM_STATE: int = 42


# ==============================================================================
# INTERNAL HELPERS
# ==============================================================================
def _stratified_path_split(
    file_paths: List[str],
    labels: List[str],
    class_names: List[str],
    train_ratio: float,
    random_state: int,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """
    Perform a stratified split on file paths (not on feature vectors).

    Splitting on paths — before feature extraction — ensures that augmented
    copies are generated only for training images and can NEVER leak into the
    test set.

    Returns: train_paths, test_paths, y_train (array), y_test (array)
    """
    if len(class_names) < 2:
        raise ValueError("At least 2 sign classes are required to train a classifier.")

    test_ratio = round(1.0 - train_ratio, 4)
    if test_ratio <= 0.0 or train_ratio <= 0.0:
        raise ValueError(
            "Train-test split must leave samples for both training and testing."
        )

    y_arr = np.array(labels)
    unique_labels, counts = np.unique(y_arr, return_counts=True)

    too_small = [
        f"{lbl} ({cnt})" for lbl, cnt in zip(unique_labels, counts) if cnt < 2
    ]
    if too_small:
        raise ValueError(
            "Stratified splitting requires at least 2 images in every class. "
            f"Classes with too few samples: {', '.join(too_small)}."
        )

    n = len(y_arr)
    n_classes = len(unique_labels)
    if int(np.floor(n * test_ratio)) < n_classes:
        raise ValueError(
            f"Test split ({int(test_ratio * 100)}%) too small to hold one sample "
            f"from each of the {n_classes} classes. Add more images or reduce test %."
        )
    if int(np.floor(n * train_ratio)) < n_classes:
        raise ValueError(
            f"Training split ({int(train_ratio * 100)}%) too small for {n_classes} classes."
        )

    try:
        train_paths, test_paths, y_train, y_test = train_test_split(
            file_paths,
            y_arr,
            test_size=test_ratio,
            random_state=random_state,
            stratify=y_arr,
        )
    except ValueError as exc:
        raise ValueError(f"Could not perform stratified split: {exc}") from exc

    return train_paths, test_paths, y_train, y_test


def _fit_rf_and_evaluate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    n_estimators: int,
    max_depth: Optional[int],
    random_state: int,
    label: str = "model",
    feature_method: str = "raw",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    augmented: bool = False,
    tree_progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> Dict:
    """
    Fit a Random Forest Classifier and return a full evaluation result dict.
    Uses incremental warm_start batches when tree_progress_callback is provided
    so the UI can display live tree-training progress without freezing.
    """
    t0 = time.perf_counter()

    if tree_progress_callback is not None and n_estimators >= 10:
        model = RandomForestClassifier(
            n_estimators=0,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=1,
            warm_start=True,
        )
        batch_size = max(1, n_estimators // 5)
        built = 0
        while built < n_estimators:
            built = min(n_estimators, built + batch_size)
            model.set_params(n_estimators=built)
            model.fit(X_train, y_train)
            tree_progress_callback(built, n_estimators, time.perf_counter() - t0)
    else:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(X_train, y_train)

    training_time = round(time.perf_counter() - t0, 3)

    y_pred = model.predict(X_test)

    accuracy          = float(accuracy_score(y_test, y_pred))
    precision_macro   = float(precision_score(y_test, y_pred, average="macro",    zero_division=0))
    precision_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_macro      = float(recall_score(y_test, y_pred, average="macro",    zero_division=0))
    recall_weighted   = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro          = float(f1_score(y_test, y_pred, average="macro",    zero_division=0))
    f1_weighted       = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    report_dict = classification_report(
        y_test, y_pred, labels=class_names, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose().round(4)
    cm = confusion_matrix(y_test, y_pred, labels=class_names)

    return {
        # The trained model — used for prediction
        "model": model,
        # Configuration stored so prediction uses identical preprocessing
        "feature_method": feature_method,
        "image_size": image_size,
        "augmented": augmented,
        "label": label,
        # Sizes
        "n_features": int(X_train.shape[1]),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        # Timing
        "training_time_sec": training_time,
        # Metrics — all computed from actual test predictions
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "precision_weighted": precision_weighted,
        "recall_macro": recall_macro,
        "recall_weighted": recall_weighted,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        # Detailed outputs
        "report_df": report_df,
        "confusion_matrix": cm,
        "class_names": class_names,
    }


# ==============================================================================
# PUBLIC API
# ==============================================================================
def train_and_evaluate_model(
    X: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    train_ratio: float = 0.80,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    max_depth: Optional[int] = DEFAULT_MAX_DEPTH,
) -> Dict:
    """
    Legacy entry point: split a precomputed feature matrix, train, and evaluate.

    Used by test_pipeline.py and older callers.
    Does NOT support augmentation (use run_model_comparison for the full pipeline).
    """
    # Validate and split
    if len(class_names) < 2:
        raise ValueError("At least 2 sign classes are required to train a classifier.")
    test_ratio = round(1.0 - train_ratio, 4)
    if test_ratio <= 0.0 or train_ratio <= 0.0:
        raise ValueError("Train-test split must leave samples for both training and testing.")

    unique_labels, counts = np.unique(y, return_counts=True)
    too_small = [f"{l} ({c})" for l, c in zip(unique_labels, counts) if c < 2]
    if too_small:
        raise ValueError(
            "Stratified splitting requires at least 2 images in every class. "
            f"Classes with too few samples: {', '.join(too_small)}."
        )
    n, n_classes = len(y), len(unique_labels)
    if int(np.floor(n * test_ratio)) < n_classes:
        raise ValueError(
            f"The test split ({int(test_ratio*100)}%) is too small to contain at least "
            f"one sample from each of the {n_classes} classes."
        )
    if int(np.floor(n * train_ratio)) < n_classes:
        raise ValueError(
            f"The training split ({int(train_ratio*100)}%) is too small for {n_classes} classes."
        )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=random_state, stratify=y
        )
    except ValueError as exc:
        raise ValueError(f"Could not perform stratified train-test split: {exc}") from exc

    return _fit_rf_and_evaluate(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        class_names=class_names,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        label="Raw Pixels (legacy)",
        feature_method="raw",
        image_size=DEFAULT_IMAGE_SIZE,
        augmented=False,
    )


def run_model_comparison(
    image_paths_dict: Dict,
    class_names: List[str],
    train_ratio: float = 0.80,
    random_state: int = DEFAULT_RANDOM_STATE,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    max_depth: Optional[int] = DEFAULT_MAX_DEPTH,
    num_augmentations: int = NUM_AUGMENTATIONS,
    cached_features: Optional[Dict] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict:
    """
    Train and compare 3 model configurations on the SAME untouched test split:
      A. Raw pixels at image_size (baseline)
      B. HOG features at image_size
      C. HOG features + training-only augmentation at image_size

    Data-leakage & performance guarantees:
      1. Collects file paths without double-decoding every image on disk.
      2. Performs ONE stratified split on PATHS before feature extraction.
      3. Loads each train and test image ONCE (single-pass Raw + HOG extraction).
      4. Augmentation is applied ONLY to training images; test images are NEVER augmented.
      5. Reports live progress (images processed, current model, trees, elapsed time).
    """
    run_start = time.perf_counter()

    def _notify(msg: str, frac: float) -> None:
        if progress_callback is not None:
            elapsed = time.perf_counter() - run_start
            progress_callback(f"{msg} ({elapsed:.1f}s elapsed)", min(1.0, max(0.0, frac)))

    if cached_features is not None:
        _notify("Using cached Raw & HOG features", 0.35)
        valid_classes = cached_features["valid_classes"]
        skipped = cached_features["skipped"]
        orig_train_count = cached_features["orig_train_count"]
        orig_test_count = cached_features["orig_test_count"]
        X_tr_raw = cached_features["X_tr_raw"]
        X_tr_hog = cached_features["X_tr_hog"]
        y_tr_orig = cached_features["y_tr_orig"]
        X_tr_hog_aug = cached_features["X_tr_hog_aug"]
        y_tr_aug = cached_features["y_tr_aug"]
        X_te_raw = cached_features["X_te_raw"]
        X_te_hog = cached_features["X_te_hog"]
        y_te_orig = cached_features["y_te_orig"]
    else:
        _notify("Preparing stratified train/test split...", 0.03)
        all_paths: List[str] = []
        all_labels: List[str] = []
        for cls in sorted(image_paths_dict.keys()):
            for p in image_paths_dict[cls]:
                all_paths.append(p)
                all_labels.append(cls)

        if not all_paths:
            raise ValueError("No valid, readable images could be loaded from the dataset.")

        valid_classes = sorted(list(set(all_labels)))
        train_paths, test_paths, y_train_orig, y_test_orig = _stratified_path_split(
            file_paths=all_paths,
            labels=all_labels,
            class_names=valid_classes,
            train_ratio=train_ratio,
            random_state=random_state,
        )
        orig_train_count = len(train_paths)
        orig_test_count = len(test_paths)

        skipped_train: List[int] = []
        skipped_test: List[int] = []

        def _on_train_extract(done: int, total: int, _dt: float) -> None:
            aug_note = f" + {num_augmentations}x aug" if num_augmentations > 0 else ""
            _notify(
                f"Extracting training features{aug_note}: {done:,} / {total:,} images",
                0.05 + 0.25 * (done / max(1, total)),
            )

        X_tr_raw, X_tr_hog, y_tr_orig, X_tr_hog_aug, y_tr_aug = extract_raw_and_hog_from_paths(
            train_paths,
            y_train_orig.tolist(),
            image_size=image_size,
            augment_hog=(num_augmentations > 0),
            num_augmentations=num_augmentations,
            random_state=random_state,
            progress_callback=_on_train_extract,
            skipped_counter=skipped_train,
        )

        def _on_test_extract(done: int, total: int, _dt: float) -> None:
            _notify(
                f"Extracting untouched test features: {done:,} / {total:,} images",
                0.30 + 0.10 * (done / max(1, total)),
            )

        X_te_raw, X_te_hog, y_te_orig, _, _ = extract_raw_and_hog_from_paths(
            test_paths,
            y_test_orig.tolist(),
            image_size=image_size,
            augment_hog=False,
            progress_callback=_on_test_extract,
            skipped_counter=skipped_test,
        )
        skipped = sum(skipped_train) + sum(skipped_test)
        valid_classes = sorted(list(set(y_tr_orig.tolist()) & set(y_te_orig.tolist())))

    feature_bundle = {
        "valid_classes": valid_classes,
        "skipped": skipped,
        "orig_train_count": len(y_tr_orig),
        "orig_test_count": len(y_te_orig),
        "X_tr_raw": X_tr_raw,
        "X_tr_hog": X_tr_hog,
        "y_tr_orig": y_tr_orig,
        "X_tr_hog_aug": X_tr_hog_aug,
        "y_tr_aug": y_tr_aug,
        "X_te_raw": X_te_raw,
        "X_te_hog": X_te_hog,
        "y_te_orig": y_te_orig,
    }

    results: Dict[str, Dict] = {}
    errors: Dict[str, str] = {}

    # ---- A. Baseline: Raw pixels, no augmentation ----
    def _on_tree_a(done: int, total: int, _dt: float) -> None:
        _notify(
            f"Training Model A (Raw Pixels {image_size[0]}×{image_size[1]}): "
            f"{done}/{total} trees",
            0.40 + 0.20 * (done / max(1, total)),
        )

    _notify(f"Training Model A (Raw Pixels {image_size[0]}×{image_size[1]})...", 0.40)
    try:
        results["A"] = _fit_rf_and_evaluate(
            X_tr_raw, y_tr_orig, X_te_raw, y_te_orig,
            class_names=valid_classes,
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state,
            label=f"A: Raw Pixels {image_size[0]}×{image_size[1]}",
            feature_method="raw", image_size=image_size, augmented=False,
            tree_progress_callback=_on_tree_a,
        )
    except Exception as exc:
        errors["A"] = str(exc)

    # ---- B. HOG features, no augmentation ----
    def _on_tree_b(done: int, total: int, _dt: float) -> None:
        _notify(
            f"Training Model B (HOG {image_size[0]}×{image_size[1]}): "
            f"{done}/{total} trees",
            0.60 + 0.20 * (done / max(1, total)),
        )

    _notify(f"Training Model B (HOG {image_size[0]}×{image_size[1]})...", 0.60)
    try:
        results["B"] = _fit_rf_and_evaluate(
            X_tr_hog, y_tr_orig, X_te_hog, y_te_orig,
            class_names=valid_classes,
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state,
            label=f"B: HOG {image_size[0]}×{image_size[1]}",
            feature_method="hog", image_size=image_size, augmented=False,
            tree_progress_callback=_on_tree_b,
        )
    except Exception as exc:
        errors["B"] = str(exc)

    # ---- C. HOG features + training augmentation ----
    aug_label = f"+{num_augmentations}x aug" if num_augmentations > 0 else "no aug"

    def _on_tree_c(done: int, total: int, _dt: float) -> None:
        _notify(
            f"Training Model C (HOG {image_size[0]}×{image_size[1]} {aug_label}): "
            f"{done}/{total} trees",
            0.80 + 0.20 * (done / max(1, total)),
        )

    _notify(f"Training Model C (HOG {image_size[0]}×{image_size[1]} {aug_label})...", 0.80)
    try:
        results["C"] = _fit_rf_and_evaluate(
            X_tr_hog_aug, y_tr_aug, X_te_hog, y_te_orig,
            class_names=valid_classes,
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state,
            label=f"C: HOG {image_size[0]}×{image_size[1]} ({aug_label})",
            feature_method="hog", image_size=image_size, augmented=(num_augmentations > 0),
            tree_progress_callback=_on_tree_c,
        )
    except Exception as exc:
        errors["C"] = str(exc)

    if not results:
        raise ValueError(
            "All model configurations failed. Errors: " + "; ".join(
                f"{k}: {v}" for k, v in errors.items()
            )
        )

    rows = []
    for key in sorted(results.keys()):
        r = results[key]
        rows.append({
            "Config": r["label"],
            "Features": f"{'HOG' if r['feature_method'] == 'hog' else 'Raw pixels'} "
                        f"({r['n_features']} dims)",
            "Resolution": f"{r['image_size'][0]}×{r['image_size'][1]}",
            "Aug": "Yes" if r["augmented"] else "No",
            "Train samples": r["train_samples"],
            "Test samples": r["test_samples"],
            "Accuracy %": round(r["accuracy"] * 100, 2),
            "Precision % (macro)": round(r["precision_macro"] * 100, 2),
            "Recall % (macro)": round(r["recall_macro"] * 100, 2),
            "F1 % (macro)": round(r["f1_macro"] * 100, 2),
            "Time (s)": r["training_time_sec"],
        })
    comparison_df = pd.DataFrame(rows)
    best_key = max(results.keys(), key=lambda k: results[k]["accuracy"])

    return {
        "results": results,
        "comparison_df": comparison_df,
        "best_key": best_key,
        "best_result": results[best_key],
        "skipped_images": skipped,
        "errors": errors,
        "orig_train_count": len(y_tr_orig),
        "orig_test_count": len(y_te_orig),
        "valid_classes": valid_classes,
        "feature_bundle": feature_bundle,
    }


# ==============================================================================
# VISUALISATION
# ==============================================================================
def plot_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> plt.Figure:
    """
    Create a readable Confusion Matrix heatmap (Matplotlib + Seaborn).

    Automatically scales figure size and font size for datasets with many classes.
    """
    num_classes = len(class_names)
    fig_size = max(7.0, min(18.0, num_classes * 0.52))
    annot_sz = 10 if num_classes <= 12 else (8 if num_classes <= 26 else 6.5)
    tick_sz  = 10 if num_classes <= 15 else (8 if num_classes <= 28 else 7)

    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        cbar=True, square=True,
        linewidths=0.4, linecolor="#e2e8f0",
        annot_kws={"size": annot_sz},
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Sign", fontsize=11, labelpad=10)
    ax.set_ylabel("Actual Sign",    fontsize=11, labelpad=10)
    ax.tick_params(axis="x", labelsize=tick_sz, rotation=45 if num_classes > 10 else 0)
    ax.tick_params(axis="y", labelsize=tick_sz, rotation=0)
    fig.tight_layout()
    return fig


# ==============================================================================
# PREDICTION
# ==============================================================================
def predict_sign(
    model: RandomForestClassifier,
    feature_vector: np.ndarray,
) -> Tuple[str, Optional[pd.DataFrame]]:
    """
    Predict the sign language class for a single preprocessed feature vector.

    Returns:
        predicted_label (str): Predicted class name (the actual folder/alphabet label).
        probabilities_df (pd.DataFrame or None): All class probabilities, sorted descending.
    """
    predicted_label = str(model.predict(feature_vector)[0])

    probabilities_df = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feature_vector)[0]
        probabilities_df = (
            pd.DataFrame({
                "Sign Class": [str(c) for c in model.classes_],
                "Probability": probs,
            })
            .sort_values("Probability", ascending=False)
            .reset_index(drop=True)
        )

    return predicted_label, probabilities_df


def load_pretrained_bundle(
    bundle_path: str,
    expected_sha256: Optional[str] = None,
) -> Dict:
    """
    Verify SHA-256 (when provided), load a pre-trained SignSense .joblib bundle,
    and validate all required keys and Model A/B/C entries.
    """
    if not bundle_path or not os.path.isfile(bundle_path):
        raise ValueError(f"Pre-trained model file not found: '{bundle_path}'.")

    if expected_sha256:
        actual_sha256 = compute_file_sha256(bundle_path)
        if actual_sha256 != expected_sha256.lower():
            raise ValueError(
                f"Pre-trained model SHA-256 mismatch. Expected {expected_sha256}, "
                f"got {actual_sha256}."
            )

    try:
        bundle = joblib.load(bundle_path)
    except Exception as exc:
        raise ValueError(f"Failed to load pre-trained model file: {exc}") from exc

    if not isinstance(bundle, dict):
        raise ValueError("Invalid pre-trained model format: expected a dictionary.")

    for req_key in ("comparison_results", "comparison_config", "versions"):
        if req_key not in bundle:
            raise ValueError(f"Pre-trained model bundle is missing '{req_key}'.")

    comp = bundle["comparison_results"]
    if not isinstance(comp, dict):
        raise ValueError("Invalid 'comparison_results' in pre-trained bundle.")

    for req_comp_key in ("results", "comparison_df", "best_key", "best_result"):
        if req_comp_key not in comp:
            raise ValueError(f"Pre-trained 'comparison_results' is missing '{req_comp_key}'.")

    results = comp["results"]
    if not isinstance(results, dict):
        raise ValueError("Invalid 'results' mapping in pre-trained bundle.")

    required_entry_keys = (
        "model",
        "feature_method",
        "image_size",
        "label",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "training_time_sec",
        "test_samples",
        "confusion_matrix",
        "report_df",
        "class_names",
    )
    for model_key in ("A", "B", "C"):
        if model_key not in results:
            raise ValueError(f"Pre-trained bundle is missing Model '{model_key}'.")
        entry = results[model_key]
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid entry for Model '{model_key}' in pre-trained bundle.")
        for field in required_entry_keys:
            if field not in entry:
                raise ValueError(
                    f"Model '{model_key}' in pre-trained bundle is missing '{field}'."
                )

    if comp["best_key"] not in results:
        raise ValueError(f"Invalid best_key '{comp['best_key']}' in pre-trained bundle.")

    versions = bundle.get("versions", {})
    saved_sklearn = versions.get("scikit_learn")
    version_warning = None
    if saved_sklearn and saved_sklearn != sklearn.__version__:
        version_warning = (
            f"Model was trained with scikit-learn {saved_sklearn}, "
            f"but current runtime has {sklearn.__version__}."
        )
    bundle["version_warning"] = version_warning

    return bundle


def load_pretrained_metadata(
    meta_path: str,
    expected_sha256: Optional[str] = None,
) -> Dict:
    """
    Verify SHA-256 and load only the lightweight (~3.4 KB) comparison metadata
    and genuine evaluation metrics for Models A, B, and C (without loading any
    RandomForestClassifier trees into RAM).
    """
    if not meta_path or not os.path.isfile(meta_path):
        raise ValueError(f"Pre-trained metadata file not found: '{meta_path}'.")

    if expected_sha256:
        actual = compute_file_sha256(meta_path)
        if actual != expected_sha256.lower():
            raise ValueError(
                f"Metadata SHA-256 mismatch. Expected {expected_sha256}, got {actual}."
            )

    meta = joblib.load(meta_path)
    if not isinstance(meta, dict) or "comparison_results" not in meta or "comparison_config" not in meta:
        raise ValueError("Invalid pre-trained metadata format.")

    comp = meta["comparison_results"]
    for k in ("A", "B", "C"):
        if k not in comp.get("results", {}):
            raise ValueError(f"Metadata missing entry for Model '{k}'.")
        comp["results"][k].setdefault("model", None)

    best_key = comp.get("best_key")
    if best_key not in comp["results"]:
        raise ValueError(f"Invalid best_key '{best_key}' in metadata.")
    comp["best_result"] = comp["results"][best_key]

    versions = meta.get("versions", {})
    saved_sklearn = versions.get("scikit_learn")
    meta["version_warning"] = (
        f"Model was trained with scikit-learn {saved_sklearn}, "
        f"but current runtime has {sklearn.__version__}."
        if saved_sklearn and saved_sklearn != sklearn.__version__
        else None
    )
    return meta


def load_single_pretrained_model(
    model_path: str,
    expected_sha256: Optional[str] = None,
) -> RandomForestClassifier:
    """
    Verify SHA-256 and load a single fitted RandomForestClassifier from disk,
    running gc.collect() to free temporary decompression buffers.
    """
    if not model_path or not os.path.isfile(model_path):
        raise ValueError(f"Pre-trained model file not found: '{model_path}'.")

    if expected_sha256:
        actual = compute_file_sha256(model_path)
        if actual != expected_sha256.lower():
            raise ValueError(
                f"Model SHA-256 mismatch. Expected {expected_sha256}, got {actual}."
            )

    model = joblib.load(model_path)
    if not hasattr(model, "predict"):
        raise ValueError("Loaded artifact is not a valid scikit-learn classifier.")
    gc.collect()
    return model
