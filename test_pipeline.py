"""
test_pipeline.py – Verification tests for SignSense

Run with:
    python test_pipeline.py

Tests:
  1. Invalid ZIP rejection
  2. Zip-slip path traversal blocked
  3. Invalid dataset structure rejected (< 2 classes)
  4. HOG feature extraction — dimensions and dtype
  5. Raw-pixel feature extraction — dimensions and dtype
  6. Feature method consistency: training extract == prediction extract
  7. No data leakage: test paths never appear in training paths after split
  8. Augmentation only on training, not test
  9. Correct alphabet label returned (not numeric index)
  10. Invalid image rejected on prediction
  11. run_model_comparison runs A/B/C configurations and returns comparison_df
  12. Selected model predicts using correct feature method
"""

import io
import os
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import data_utils
import ml_model


# ==============================================================================
# IMAGE FACTORY
# ==============================================================================
def _make_image_bytes(
    cls_idx: int,
    sample_idx: int,
    size: int = 96,
    mode: str = "RGB",
) -> bytes:
    """
    Create a small synthetic image that is visually distinct per class.
    Uses a unique rectangular marker positioned by class index so the
    Random Forest can perfectly separate them in unit tests.
    """
    if mode == "RGBA":
        bg = (240, 240, 240, 255)
        fill = (20 + cls_idx * 8, 20 + cls_idx * 8, 20 + cls_idx * 8, 255)
    else:
        bg = (240, 240, 240)
        fill = (20 + cls_idx * 8, 20 + cls_idx * 8, 20 + cls_idx * 8)

    img = Image.new(mode, (size, size), color=bg)
    draw = ImageDraw.Draw(img)
    # Each class gets a unique rectangle position
    x0 = (cls_idx % 5) * 16 + 6 + (sample_idx % 2)
    y0 = (cls_idx // 5) * 16 + 6
    draw.rectangle([x0, y0, x0 + 14, y0 + 14], fill=fill)

    buf = io.BytesIO()
    fmt = "PNG" if mode == "RGBA" else "JPEG"
    img.save(buf, format=fmt, quality=95)
    return buf.getvalue()


def _build_test_zip(
    classes=("A", "B", "C", "D", "E"),
    samples_per_class: int = 10,
) -> io.BytesIO:
    """Build an in-memory ZIP with the given classes and samples."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for ci, cls in enumerate(classes):
            for i in range(samples_per_class):
                mode = "RGBA" if i % 3 == 0 else "RGB"
                ext = "png" if mode == "RGBA" else "jpg"
                zf.writestr(
                    f"dataset/{cls}/sample_{i}.{ext}",
                    _make_image_bytes(ci, i, mode=mode),
                )
    buf.seek(0)
    return buf


# ==============================================================================
# TESTS
# ==============================================================================
def test_1_invalid_zip():
    bad = io.BytesIO(b"this is not a zip file")
    try:
        data_utils.safe_extract_zip(bad)
        raise AssertionError("Expected ValueError for invalid ZIP")
    except ValueError as e:
        assert "Invalid ZIP" in str(e), str(e)
    print("[PASS] 1. Invalid ZIP rejected")


def test_2_zip_slip_blocked():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../evil.txt", "bad content")
    buf.seek(0)
    try:
        data_utils.safe_extract_zip(buf)
        raise AssertionError("Expected ValueError for zip-slip")
    except ValueError as e:
        assert "Unsafe" in str(e), str(e)
    print("[PASS] 2. Zip-slip blocked")


def test_3_invalid_dataset_structure():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "hello")
        zf.writestr("only_one/img1.jpg", _make_image_bytes(0, 0))
    buf.seek(0)
    ex = data_utils.safe_extract_zip(buf)
    try:
        data_utils.find_dataset_structure(ex)
        raise AssertionError("Expected ValueError for < 2 class folders")
    except ValueError as e:
        assert "at least 2 class folders" in str(e), str(e)
    finally:
        data_utils.cleanup_temp_dir(ex)
    print("[PASS] 3. Invalid dataset structure rejected")


def test_4_hog_feature_dimensions():
    """HOG on a 64x64 image with default settings must yield a fixed-length vector."""
    img = Image.new("RGB", (96, 96), color=(128, 128, 128))
    # Raw 32x32
    arr32 = np.zeros((32, 32), dtype=np.float32)
    hog32 = data_utils.compute_hog_features(arr32)
    assert hog32.ndim == 1, "HOG must return 1D array"
    assert hog32.dtype == np.float32, "HOG must return float32"

    # Raw 64x64
    arr64 = np.zeros((64, 64), dtype=np.float32)
    hog64 = data_utils.compute_hog_features(arr64)
    assert hog64.ndim == 1
    assert hog64.dtype == np.float32
    # 64x64 should produce more cells → longer descriptor than 32x32
    assert len(hog64) > len(hog32), f"64x64 HOG ({len(hog64)}) not > 32x32 ({len(hog32)})"
    print(f"[PASS] 4. HOG dims — 32x32: {len(hog32)} dims, 64x64: {len(hog64)} dims")


def test_5_raw_pixel_dimensions():
    """Raw pixels at 32x32 → 1024, at 64x64 → 4096."""
    img = Image.new("RGB", (96, 96), color=(128, 128, 128))
    vec32 = data_utils.extract_features_from_pil(img, image_size=(32, 32), feature_method="raw")
    vec64 = data_utils.extract_features_from_pil(img, image_size=(64, 64), feature_method="raw")
    assert vec32.shape == (1024,), f"Expected (1024,) got {vec32.shape}"
    assert vec64.shape == (4096,), f"Expected (4096,) got {vec64.shape}"
    assert vec32.dtype == np.float32
    print("[PASS] 5. Raw-pixel dims — 32x32: 1024, 64x64: 4096")


def test_6_feature_consistency_training_vs_prediction():
    """
    extract_features_from_paths and preprocess_single_uploaded_image must produce
    bit-for-bit identical vectors for the same image.
    """
    buf = _build_test_zip(classes=["A", "B", "C"], samples_per_class=6)
    ex = data_utils.safe_extract_zip(buf)
    try:
        info = data_utils.find_dataset_structure(ex)
        paths, labels, classes, skipped = data_utils.collect_valid_image_samples(info["image_paths"])
        assert skipped == 0

        for method in ("raw", "hog"):
            # Extract via training path (no augmentation)
            X, y = data_utils.extract_features_from_paths(
                paths, labels, image_size=(64, 64), feature_method=method, augment=False
            )
            # Extract via single-image prediction path, compare each vector
            for i, path in enumerate(paths):
                with open(path, "rb") as f:
                    raw_bytes = io.BytesIO(f.read())
                _, pred_vec = data_utils.preprocess_single_uploaded_image(
                    raw_bytes, image_size=(64, 64), feature_method=method
                )
                assert pred_vec.shape == (1, X.shape[1]), \
                    f"Shape mismatch: {pred_vec.shape} vs (1,{X.shape[1]})"
                assert np.allclose(pred_vec[0], X[i], atol=1e-6), \
                    f"Vector mismatch for method={method} path={path}"
        print("[PASS] 6. Feature consistency: training == prediction (raw + hog)")
    finally:
        data_utils.cleanup_temp_dir(ex)


def test_7_no_data_leakage():
    """
    After splitting on paths, no test path must appear in training paths.
    Also verify that augmentation doesn't create phantom test-side samples.
    """
    from sklearn.model_selection import train_test_split

    buf = _build_test_zip(classes=["A", "B", "C", "D"], samples_per_class=12)
    ex = data_utils.safe_extract_zip(buf)
    try:
        info = data_utils.find_dataset_structure(ex)
        all_paths, all_labels, classes, _ = data_utils.collect_valid_image_samples(info["image_paths"])

        y = np.array(all_labels)
        train_paths, test_paths, _, _ = train_test_split(
            all_paths, y, test_size=0.2, random_state=42, stratify=y
        )
        test_set = set(test_paths)
        train_set = set(train_paths)

        # No overlap
        assert len(test_set & train_set) == 0, "Data leakage: test paths appear in training paths"

        # Augmented training X should have more rows than original training paths
        X_aug, y_aug = data_utils.extract_features_from_paths(
            train_paths, [all_labels[all_paths.index(p)] for p in train_paths],
            image_size=(32, 32), feature_method="raw", augment=True, num_augmentations=2,
        )
        assert len(X_aug) == len(train_paths) * 3, \
            f"Expected {len(train_paths)*3} rows, got {len(X_aug)}"

        print(f"[PASS] 7. No data leakage: {len(test_paths)} test paths isolated; "
              f"augmented train = {len(X_aug)} rows")
    finally:
        data_utils.cleanup_temp_dir(ex)


def test_8_augmentation_only_on_training():
    """
    Verify that extract_features_from_paths with augment=False returns exactly
    len(paths) rows, while augment=True returns len(paths)*(1+num_augmentations) rows.
    """
    buf = _build_test_zip(classes=["A", "B"], samples_per_class=8)
    ex = data_utils.safe_extract_zip(buf)
    try:
        info = data_utils.find_dataset_structure(ex)
        paths, labels, _, _ = data_utils.collect_valid_image_samples(info["image_paths"])

        X_no_aug, _ = data_utils.extract_features_from_paths(
            paths, labels, image_size=(32, 32), feature_method="raw",
            augment=False,
        )
        X_aug, _ = data_utils.extract_features_from_paths(
            paths, labels, image_size=(32, 32), feature_method="raw",
            augment=True, num_augmentations=3,
        )
        assert len(X_no_aug) == len(paths), f"Expected {len(paths)}, got {len(X_no_aug)}"
        assert len(X_aug) == len(paths) * 4, f"Expected {len(paths)*4}, got {len(X_aug)}"
        print(f"[PASS] 8. Augmentation: no-aug={len(X_no_aug)}, aug(3x)={len(X_aug)} rows")
    finally:
        data_utils.cleanup_temp_dir(ex)


def test_9_correct_alphabet_label():
    """
    Model predictions must return actual class name strings (e.g. 'A'),
    not numeric indices.
    """
    buf = _build_test_zip(classes=["A", "B", "C", "D", "E"], samples_per_class=10)
    ex = data_utils.safe_extract_zip(buf)
    try:
        info = data_utils.find_dataset_structure(ex)
        paths, labels, classes, skipped = data_utils.collect_valid_image_samples(info["image_paths"])
        assert skipped == 0

        X, y = data_utils.extract_features_from_paths(
            paths, labels, image_size=(32, 32), feature_method="hog", augment=False
        )
        res = ml_model.train_and_evaluate_model(
            X=X, y=y, class_names=classes, train_ratio=0.80, random_state=42,
            n_estimators=50,
        )
        model = res["model"]

        for cls_name, img_paths in info["image_paths"].items():
            with open(img_paths[0], "rb") as f:
                raw = io.BytesIO(f.read())
            _, vec = data_utils.preprocess_single_uploaded_image(
                raw, image_size=(32, 32), feature_method="hog"
            )
            pred, probs = ml_model.predict_sign(model, vec)
            assert isinstance(pred, str) and pred in classes, \
                f"Predicted '{pred}' — must be a class name string in {classes}"
            assert probs is not None
            assert probs.iloc[0]["Sign Class"] == pred

        print("[PASS] 9. Predictions return alphabet label strings, not indices")
    finally:
        data_utils.cleanup_temp_dir(ex)


def test_10_invalid_image_rejected():
    """preprocess_single_uploaded_image must raise ValueError for a corrupt file."""
    junk = io.BytesIO(b"\x00\x01\x02\x03 not an image")
    try:
        data_utils.preprocess_single_uploaded_image(junk, image_size=(32, 32))
        raise AssertionError("Expected ValueError for invalid image bytes")
    except ValueError:
        pass
    print("[PASS] 10. Invalid image bytes rejected with ValueError")


def test_11_run_model_comparison():
    """
    run_model_comparison must return configs A, B, C with:
    - Same test count across all configs (same test split).
    - Comparison DataFrame with correct columns.
    - best_key pointing to an existing result.
    """
    buf = _build_test_zip(classes=["A", "B", "C", "D", "E"], samples_per_class=12)
    ex = data_utils.safe_extract_zip(buf)
    try:
        info = data_utils.find_dataset_structure(ex)
        comp = ml_model.run_model_comparison(
            image_paths_dict=info["image_paths"],
            class_names=info["class_names"],
            train_ratio=0.80,
            random_state=42,
            image_size=(32, 32),
            n_estimators=30,
            num_augmentations=1,
        )
        assert "results" in comp
        assert set(comp["results"].keys()) == {"A", "B", "C"}, comp["results"].keys()
        assert comp["best_key"] in comp["results"]

        # All configs must use the same number of test images
        test_counts = {k: v["test_samples"] for k, v in comp["results"].items()}
        # (augmented training inflates train count but test count must stay constant)
        # Raw test count is from original images only
        expected_test = comp["orig_test_count"]
        for k, tc in test_counts.items():
            assert tc == expected_test, \
                f"Config {k}: test_samples={tc} != orig_test_count={expected_test}"

        # Check comparison_df columns
        required_cols = {
            "Config", "Accuracy %", "Precision % (macro)",
            "Recall % (macro)", "F1 % (macro)", "Time (s)",
        }
        assert required_cols.issubset(set(comp["comparison_df"].columns)), \
            f"Missing columns: {required_cols - set(comp['comparison_df'].columns)}"

        # All accuracy values must be in [0, 100]
        for _, row in comp["comparison_df"].iterrows():
            assert 0.0 <= row["Accuracy %"] <= 100.0, f"Accuracy out of range: {row}"

        print(
            f"[PASS] 11. run_model_comparison: configs={list(comp['results'].keys())}, "
            f"best={comp['best_key']}, "
            f"test count consistent={expected_test}"
        )
    finally:
        data_utils.cleanup_temp_dir(ex)


def test_12_selected_model_uses_correct_feature_method():
    """
    The model selected from run_model_comparison must use its own feature method
    for prediction, not a different one.
    """
    buf = _build_test_zip(classes=["A", "B", "C"], samples_per_class=10)
    ex = data_utils.safe_extract_zip(buf)
    try:
        info = data_utils.find_dataset_structure(ex)
        comp = ml_model.run_model_comparison(
            image_paths_dict=info["image_paths"],
            class_names=info["class_names"],
            train_ratio=0.80, random_state=42,
            image_size=(32, 32), n_estimators=20, num_augmentations=0,
        )
        for key, res in comp["results"].items():
            model = res["model"]
            feat  = res["feature_method"]
            isize = res["image_size"]

            # Predict a known image using the config's own method
            sample_path = info["image_paths"]["A"][0]
            with open(sample_path, "rb") as f:
                raw = io.BytesIO(f.read())
            _, vec = data_utils.preprocess_single_uploaded_image(
                raw, image_size=isize, feature_method=feat
            )
            pred, _ = ml_model.predict_sign(model, vec)
            assert isinstance(pred, str) and pred in comp["valid_classes"], \
                f"Config {key}: bad prediction '{pred}'"

        print("[PASS] 12. Each selected model uses its own feature method correctly")
    finally:
        data_utils.cleanup_temp_dir(ex)


def test_13_rgba_transparency_white_background():
    """
    Transparent RGBA pixels (0,0,0,0) must composite onto white (1.0), not black (0.0),
    and produce identical vectors in both training and prediction.
    """
    img = Image.new("RGBA", (64, 64), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 44, 44], fill=(20, 20, 20, 255))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    _, pred_raw = data_utils.preprocess_single_uploaded_image(
        buf, image_size=(32, 32), feature_method="raw"
    )
    grid = pred_raw[0].reshape(32, 32)
    # Corner (transparent) must be white (~1.0), center (dark square) must be dark (<0.2)
    assert grid[0, 0] > 0.99, f"Expected white corner (1.0), got {grid[0, 0]}"
    assert grid[16, 16] < 0.2, f"Expected dark center, got {grid[16, 16]}"

    # Also verify parity with extract_raw_and_hog_from_paths
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("ds/A/a.png", buf.getvalue())
        zf.writestr("ds/B/b.png", buf.getvalue())
    zbuf.seek(0)
    ex = data_utils.safe_extract_zip(zbuf)
    try:
        info = data_utils.find_dataset_structure(ex)
        X_raw, X_hog, _, _, _ = data_utils.extract_raw_and_hog_from_paths(
            [info["image_paths"]["A"][0]], ["A"], image_size=(32, 32), augment_hog=False
        )
        assert np.allclose(X_raw[0], pred_raw[0], atol=1e-6)
        buf.seek(0)
        _, pred_hog = data_utils.preprocess_single_uploaded_image(
            buf, image_size=(32, 32), feature_method="hog"
        )
        assert np.allclose(X_hog[0], pred_hog[0], atol=1e-6)
    finally:
        data_utils.cleanup_temp_dir(ex)

    print("[PASS] 13. RGBA transparency composites onto white with train/pred parity")


def test_14_nonsquare_letterboxing_preserves_aspect_ratio():
    """
    A non-square portrait image (40x80) with a 20x20 square in the center must
    remain square (equal width and height) after letterboxing and resizing to 32x32.
    """
    img = Image.new("RGB", (40, 80), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 30, 30, 50], fill=(10, 10, 10))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    _, raw_vec = data_utils.preprocess_single_uploaded_image(
        buf, image_size=(32, 32), feature_method="raw"
    )
    grid = raw_vec[0].reshape(32, 32)
    dark_mask = grid < 0.5
    dark_rows = np.where(dark_mask.any(axis=1))[0]
    dark_cols = np.where(dark_mask.any(axis=0))[0]
    height_px = int(dark_rows[-1] - dark_rows[0] + 1)
    width_px = int(dark_cols[-1] - dark_cols[0] + 1)
    assert abs(height_px - width_px) <= 1, (
        f"Expected square aspect ratio after letterboxing, got width={width_px}, height={height_px}"
    )
    print(f"[PASS] 14. Non-square letterboxing preserves aspect ratio (w={width_px}, h={height_px})")


def test_15_sha256_and_official_validation():
    """Verify SHA-256 computation and 26-class / 12,637-image validation."""
    import hashlib
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"signsense-sha256-test")
        tmp_path = tf.name
    try:
        expected = hashlib.sha256(b"signsense-sha256-test").hexdigest()
        assert data_utils.compute_file_sha256(tmp_path) == expected
    finally:
        import os
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Reject wrong class count / missing classes
    try:
        data_utils.validate_official_dataset({"num_classes": 5, "class_names": ["a", "b", "c", "d", "e"], "total_images": 12637})
        raise AssertionError("Expected ValueError for missing classes")
    except ValueError as e:
        assert "26 classes" in str(e)

    # Reject wrong image count
    all_26 = [chr(c) for c in range(ord("a"), ord("z") + 1)]
    try:
        data_utils.validate_official_dataset({"num_classes": 26, "class_names": all_26, "total_images": 100})
        raise AssertionError("Expected ValueError for wrong image count")
    except ValueError as e:
        assert "12,637" in str(e)

    # Accept valid 26 classes + 12,637 images
    data_utils.validate_official_dataset({"num_classes": 26, "class_names": all_26, "total_images": 12637})
    print("[PASS] 15. SHA-256 and official 26-class / 12,637-image validation")


def test_16_download_caching_checksum_and_interruption():
    """
    Verify automatic download workflow:
    - Successful download + SHA-256 verification + extraction + validation
    - Repeated load reuses local cache without calling urlopen again
    - Checksum mismatch removes corrupted archive and raises ValueError
    - Interrupted download cleans up .part file and raises ValueError
    """
    import hashlib
    import os
    import tempfile
    import urllib.error
    from unittest.mock import patch

    # Build a minimal valid 26-class ZIP in memory
    zbuf = io.BytesIO()
    all_26 = [chr(c) for c in range(ord("a"), ord("z") + 1)]
    img_bytes = _make_image_bytes(0, 0, size=32, mode="RGB")
    with zipfile.ZipFile(zbuf, "w") as zf:
        for cls in all_26:
            zf.writestr(f"{cls}/img_1.jpg", img_bytes)
    zip_bytes = zbuf.getvalue()
    zip_sha256 = hashlib.sha256(zip_bytes).hexdigest()

    class _FakeResp:
        def __init__(self, payload: bytes, advertised_len: int = None):
            self._buf = io.BytesIO(payload)
            cl = str(len(payload) if advertised_len is None else advertised_len)
            self.headers = {"Content-Length": cl}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    cache_dir = tempfile.mkdtemp(prefix="signsense_dl_test_")
    try:
        # Temporarily set expected count to 26 for this small test ZIP
        with patch.object(data_utils, "OFFICIAL_DATASET_EXPECTED_IMAGES", 26):
            # 1. Successful download
            with patch("urllib.request.urlopen", return_value=_FakeResp(zip_bytes)) as mock_open:
                res1 = data_utils.download_and_prepare_official_dataset(
                    cache_dir=cache_dir,
                    url="https://example.com/dataset_ISL.zip",
                    expected_sha256=zip_sha256,
                )
                assert res1["from_cache"] is False
                assert res1["dataset_info"]["num_classes"] == 26
                assert res1["dataset_info"]["total_images"] == 26
                assert mock_open.call_count == 1

            # 2. Repeated load must reuse local cache without redownloading
            with patch("urllib.request.urlopen") as mock_open2:
                res2 = data_utils.download_and_prepare_official_dataset(
                    cache_dir=cache_dir,
                    url="https://example.com/dataset_ISL.zip",
                    expected_sha256=zip_sha256,
                )
                assert res2["from_cache"] is True
                assert mock_open2.call_count == 0

            # 3. Checksum mismatch must fail and remove bad ZIP
            data_utils.cleanup_temp_dir(os.path.join(cache_dir, "extracted"))
            with patch("urllib.request.urlopen", return_value=_FakeResp(zip_bytes)):
                try:
                    data_utils.download_and_prepare_official_dataset(
                        cache_dir=cache_dir,
                        url="https://example.com/dataset_ISL.zip",
                        expected_sha256="0" * 64,
                    )
                    raise AssertionError("Expected ValueError for SHA-256 mismatch")
                except ValueError as e:
                    assert "SHA-256" in str(e)
            assert not os.path.exists(os.path.join(cache_dir, "dataset_ISL.zip"))

            # 4. Interrupted download must fail and clean up .part file
            with patch("urllib.request.urlopen", return_value=_FakeResp(zip_bytes[:100], advertised_len=len(zip_bytes))):
                try:
                    data_utils.download_and_prepare_official_dataset(
                        cache_dir=cache_dir,
                        url="https://example.com/dataset_ISL.zip",
                        expected_sha256=zip_sha256,
                    )
                    raise AssertionError("Expected ValueError for interrupted download")
                except ValueError as e:
                    assert "interrupted" in str(e).lower()
            assert not os.path.exists(os.path.join(cache_dir, "dataset_ISL.zip.part"))

            # 5. Network error must raise understandable ValueError
            with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
                try:
                    data_utils.download_and_prepare_official_dataset(
                        cache_dir=cache_dir,
                        url="https://example.com/dataset_ISL.zip",
                        expected_sha256=zip_sha256,
                    )
                    raise AssertionError("Expected ValueError for URLError")
                except ValueError as e:
                    assert "Could not download dataset" in str(e)
    finally:
        data_utils.cleanup_temp_dir(cache_dir)

    print("[PASS] 16. Download, SHA-256 check, local caching, and interruption handling")


def test_17_balanced_subset_sampling():
    """
    Verify balanced 1,000-image subset creation:
    - Selects exactly 1,000 images across all 26 classes (38-39 per class)
    - Reproducible with fixed random_state
    - Does not delete or modify original files
    - Produces an 80/20 split (800 train / 200 test) with zero leakage
    """
    all_26 = tuple(chr(c) for c in range(ord("a"), ord("z") + 1))
    buf = _build_test_zip(classes=all_26, samples_per_class=50)  # 1,300 images
    ex = data_utils.safe_extract_zip(buf)
    try:
        info = data_utils.find_dataset_structure(ex)
        assert info["total_images"] == 1300

        sub1 = data_utils.create_balanced_subset(
            info["image_paths"], target_total=1000, random_state=42
        )
        sub2 = data_utils.create_balanced_subset(
            info["image_paths"], target_total=1000, random_state=42
        )
        assert sub1 == sub2, "Balanced subset must be reproducible with same seed"
        assert sorted(sub1.keys()) == list(all_26), "All 26 classes must be represented"
        counts = [len(sub1[c]) for c in all_26]
        assert sum(counts) == 1000, f"Expected 1000 images, got {sum(counts)}"
        assert all(c in (38, 39) for c in counts), f"Unexpected per-class counts: {set(counts)}"

        # Original dataset untouched
        info_after = data_utils.find_dataset_structure(ex)
        assert info_after["total_images"] == 1300

        # Run 80/20 comparison on 1,000-image subset
        comp = ml_model.run_model_comparison(
            image_paths_dict=sub1,
            class_names=sorted(sub1.keys()),
            train_ratio=0.80,
            random_state=42,
            image_size=(32, 32),
            n_estimators=20,
            max_depth=25,
            num_augmentations=1,
        )
        assert comp["orig_train_count"] == 800, f"Expected 800 train, got {comp['orig_train_count']}"
        assert comp["orig_test_count"] == 200, f"Expected 200 test, got {comp['orig_test_count']}"
        print("[PASS] 17. Balanced 1,000-image subset (26 classes, 38-39/class, 800/200 split)")
    finally:
        data_utils.cleanup_temp_dir(ex)


# ==============================================================================
# RUNNER
# ==============================================================================
if __name__ == "__main__":
    tests = [
        test_1_invalid_zip,
        test_2_zip_slip_blocked,
        test_3_invalid_dataset_structure,
        test_4_hog_feature_dimensions,
        test_5_raw_pixel_dimensions,
        test_6_feature_consistency_training_vs_prediction,
        test_7_no_data_leakage,
        test_8_augmentation_only_on_training,
        test_9_correct_alphabet_label,
        test_10_invalid_image_rejected,
        test_11_run_model_comparison,
        test_12_selected_model_uses_correct_feature_method,
        test_13_rgba_transparency_white_background,
        test_14_nonsquare_letterboxing_preserves_aspect_ratio,
        test_15_sha256_and_official_validation,
        test_16_download_caching_checksum_and_interruption,
        test_17_balanced_subset_sampling,
    ]
    failures = []
    for t in tests:
        try:
            t()
        except Exception as exc:
            failures.append((t.__name__, exc))
            print(f"[FAIL] {t.__name__}: {exc}")

    print()
    if failures:
        print(f"FAILED: {len(failures)}/{len(tests)} tests")
        sys.exit(1)
    else:
        print(f"ALL {len(tests)} TESTS PASSED")
