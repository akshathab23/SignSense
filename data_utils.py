"""
data_utils.py - Dataset Extraction, Loading, and Image Preprocessing

This module handles:
1. Safely extracting an uploaded ZIP file (zip-slip protection).
2. Auto-detecting sign language class folders inside the extracted ZIP.
3. Computing dataset statistics (classes, sample counts, size, previews).
4. Two feature-extraction methods used consistently in BOTH training and prediction:
      "raw"  - flattened normalised grayscale pixels (simple baseline)
      "hog"  - Histogram of Oriented Gradients (better for hand shapes / edges)
5. Training-only image augmentation (rotation, shift, brightness) that is NEVER
   applied to test images, preventing data leakage.

Beginner Tips:
- To change the default image size, update DEFAULT_IMAGE_SIZE below.
- To change HOG cell/block sizes, update HOG_PIXELS_PER_CELL and HOG_CELLS_PER_BLOCK.
- To change how many augmented copies are made per training image, see
  NUM_AUGMENTATIONS in this file and pass num_augmentations= to extract_features_from_paths.
"""

import hashlib
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError

# ==============================================================================
# EDITABLE CONFIGURATION
# ==============================================================================
# Resize resolution used for BOTH training and prediction.
# 32x32 is fast and practical for Random Forest comparison.
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (32, 32)

# HOG settings — these must stay the same for every extract_features_from_pil call.
HOG_ORIENTATIONS: int = 9        # Number of gradient orientation bins
HOG_PIXELS_PER_CELL: Tuple[int, int] = (8, 8)   # Cell size in pixels
HOG_CELLS_PER_BLOCK: Tuple[int, int] = (2, 2)   # Cells per normalisation block

# Default augmentation copies generated per training image (0 = no augmentation).
NUM_AUGMENTATIONS: int = 1

# Supported image file extensions (case-insensitive)
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# Minimum recommended genuine images for this project
MIN_RECOMMENDED_IMAGES = 1000

# Default balanced subset size for fast local training from scratch
DEFAULT_BALANCED_SUBSET_SIZE = 1000

# Official SignSense dataset (GitHub Release v1.0-dataset)
OFFICIAL_DATASET_URL = (
    "https://github.com/akshathab23/SignSense/releases/download/v1.0-dataset/dataset_ISL.zip"
)
OFFICIAL_DATASET_SHA256 = (
    "b6e253c70ee65d6cbd3805e6ed2a0656673bbf3e0684c6e9ea2011f3caa6fb78"
)
OFFICIAL_DATASET_EXPECTED_IMAGES = 12637
OFFICIAL_DATASET_EXPECTED_CLASSES = [chr(c) for c in range(ord("a"), ord("z") + 1)]
OFFICIAL_DATASET_CACHE_DIR = os.path.join(
    tempfile.gettempdir(), "signsense_official_dataset"
)

# Pre-trained model bundle (optional remote URL configurable when published)
PRETRAINED_MODEL_FILENAME = "signsense_pretrained.joblib"
PRETRAINED_MODEL_SHA256 = (
    "10a96ccc72420f936de10fa84dae83aa77abf19f63beff470c176534ac4998de"
)
PRETRAINED_MODEL_URL: Optional[str] = (
    "https://github.com/akshathab23/SignSense/releases/download/v1.0-models/signsense_pretrained.joblib"
)
PRETRAINED_MODEL_CACHE_DIR = os.path.join(
    tempfile.gettempdir(), "signsense_pretrained_model"
)

# Split pre-trained assets on v1.0-models (keeps Render Free RAM < 512 MB by loading 1 model at a time)
PRETRAINED_SPLIT_ASSETS = {
    "meta": (
        "signsense_meta.joblib",
        "https://github.com/akshathab23/SignSense/releases/download/v1.0-models/signsense_meta.joblib",
        "778a0cb63ea60bdb793fbeda8a634e2c3815f7831615a37206611232e5e1c137",
    ),
    "A": (
        "signsense_model_A.joblib",
        "https://github.com/akshathab23/SignSense/releases/download/v1.0-models/signsense_model_A.joblib",
        "18575cbec141306b954c579ed8d684b27f1138d721d752069da802622423f404",
    ),
    "B": (
        "signsense_model_B.joblib",
        "https://github.com/akshathab23/SignSense/releases/download/v1.0-models/signsense_model_B.joblib",
        "83c2dff26fae75ad61ced404812229fb3c5971be44e4ef572ee4e744d93a6c0d",
    ),
    "C": (
        "signsense_model_C.joblib",
        "https://github.com/akshathab23/SignSense/releases/download/v1.0-models/signsense_model_C.joblib",
        "a2494fb41a7383ec7d70737d1b3f9dac2ebd75d4fb8fb3091bd105d866e1ed66",
    ),
}


# ==============================================================================
# ZIP EXTRACTION
# ==============================================================================
def cleanup_temp_dir(dir_path: str) -> None:
    """Safely remove a temporary directory if it exists."""
    if dir_path and os.path.exists(dir_path):
        shutil.rmtree(dir_path, ignore_errors=True)


def safe_extract_zip(uploaded_zip, extract_to: str = None) -> str:
    """
    Safely extract a ZIP file to a temporary directory.

    Protects against:
    - Invalid or corrupted ZIP files.
    - Zip-slip path traversal attacks (../../ or absolute paths).
    - Does not execute any extracted files.

    Args:
        uploaded_zip: A file-like object (from Streamlit file_uploader) or path.
        extract_to:   Optional destination directory. Creates a temp dir if None.

    Returns:
        str: Path to the directory containing the extracted files.
    """
    if extract_to is None:
        extract_to = tempfile.mkdtemp(prefix="signsense_dataset_")

    real_extract_root = os.path.realpath(extract_to)

    try:
        with zipfile.ZipFile(uploaded_zip, "r") as zip_ref:
            members = zip_ref.infolist()
            if not members:
                raise ValueError("The uploaded ZIP file is empty.")

            for member in members:
                member_name = member.filename
                # Skip macOS metadata and empty entries
                if not member_name or member_name.startswith("__MACOSX"):
                    continue

                # Reject absolute paths or parent-traversal segments
                if os.path.isabs(member_name) or ".." in member_name.replace("\\", "/").split("/"):
                    raise ValueError(
                        f"Unsafe file path detected in ZIP archive: '{member_name}'. "
                        "Extraction aborted."
                    )

                target_path = os.path.realpath(
                    os.path.join(real_extract_root, member_name)
                )
                # Ensure the resolved path stays inside the extraction root
                if not (
                    target_path == real_extract_root
                    or target_path.startswith(real_extract_root + os.sep)
                ):
                    raise ValueError(
                        f"Unsafe extraction path detected for '{member_name}'. "
                        "Extraction aborted."
                    )

                if member.is_dir():
                    os.makedirs(target_path, exist_ok=True)
                else:
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    with zip_ref.open(member, "r") as src, open(target_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    except zipfile.BadZipFile as exc:
        cleanup_temp_dir(extract_to)
        raise ValueError("Invalid ZIP file. Please upload a valid .zip archive.") from exc
    except Exception:
        cleanup_temp_dir(extract_to)
        raise

    return extract_to


def compute_file_sha256(file_path: str) -> str:
    """Compute the SHA-256 hex digest of a file using streaming chunks."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest().lower()


def validate_official_dataset(dataset_info: Dict) -> None:
    """
    Verify that the extracted official dataset contains all 26 classes (a-z)
    and the expected 12,637 images.
    """
    actual_classes = dataset_info.get("class_names", [])
    missing_classes = [
        c for c in OFFICIAL_DATASET_EXPECTED_CLASSES if c not in actual_classes
    ]
    if missing_classes or dataset_info.get("num_classes") != len(OFFICIAL_DATASET_EXPECTED_CLASSES):
        raise ValueError(
            f"Dataset class validation failed. Expected 26 classes (a-z), "
            f"found {dataset_info.get('num_classes')} classes. "
            f"Missing: {', '.join(missing_classes) if missing_classes else 'none'}."
        )

    total_images = dataset_info.get("total_images", 0)
    if total_images != OFFICIAL_DATASET_EXPECTED_IMAGES:
        raise ValueError(
            f"Dataset image count mismatch. Expected {OFFICIAL_DATASET_EXPECTED_IMAGES:,} "
            f"images, found {total_images:,}."
        )


def download_file_with_progress(
    url: str,
    dest_path: str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    timeout: int = 30,
) -> str:
    """
    Download a file from url to dest_path using a temporary .part file.
    Raises ValueError on network errors or interrupted/incomplete transfers.
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    part_path = dest_path + ".part"
    if os.path.exists(part_path):
        os.remove(part_path)

    req = urllib.request.Request(url, headers={"User-Agent": "SignSense/1.0"})
    downloaded = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as response, open(part_path, "wb") as out_f:
            content_length = response.headers.get("Content-Length")
            total_bytes = int(content_length) if content_length and content_length.isdigit() else 0

            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if progress_callback is not None:
                    progress_callback(downloaded, total_bytes)

        if total_bytes > 0 and downloaded != total_bytes:
            raise ValueError(
                f"Download interrupted: received {downloaded:,} of {total_bytes:,} bytes."
            )
        if downloaded == 0:
            raise ValueError("Downloaded file is empty (0 bytes).")

        os.replace(part_path, dest_path)
        return dest_path

    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        if os.path.exists(part_path):
            os.remove(part_path)
        raise ValueError(
            f"Could not download dataset from '{url}': {exc}. "
            "You can still upload the dataset ZIP manually below."
        ) from exc
    except Exception:
        if os.path.exists(part_path):
            os.remove(part_path)
        raise


def download_and_prepare_official_dataset(
    cache_dir: str = OFFICIAL_DATASET_CACHE_DIR,
    url: str = OFFICIAL_DATASET_URL,
    expected_sha256: str = OFFICIAL_DATASET_SHA256,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict:
    """
    Download (if not already cached locally), verify SHA-256 checksum, safely
    extract, and validate the official 12,637-image, 26-class SignSense dataset.
    """
    def _notify(msg: str, frac: float) -> None:
        if progress_callback is not None:
            progress_callback(msg, min(1.0, max(0.0, frac)))

    extract_dir = os.path.join(cache_dir, "extracted")
    zip_path = os.path.join(cache_dir, "dataset_ISL.zip")

    # 1. Reuse already-extracted local cache if valid
    if os.path.isdir(extract_dir):
        try:
            info = find_dataset_structure(extract_dir)
            validate_official_dataset(info)
            _notify("Loaded official dataset from local cache.", 1.0)
            return {
                "extracted_dir": extract_dir,
                "dataset_info": info,
                "from_cache": True,
            }
        except ValueError:
            cleanup_temp_dir(extract_dir)

    os.makedirs(cache_dir, exist_ok=True)

    # 2. Download ZIP if not already cached (or if cached ZIP fails checksum)
    need_download = True
    if os.path.isfile(zip_path):
        _notify("Verifying cached archive checksum...", 0.70)
        if compute_file_sha256(zip_path) == expected_sha256.lower():
            need_download = False
        else:
            os.remove(zip_path)

    if need_download:
        def _on_chunk(done: int, total: int) -> None:
            mb_done = done / (1024 * 1024)
            if total > 0:
                mb_total = total / (1024 * 1024)
                _notify(
                    f"Downloading dataset_ISL.zip: {mb_done:.1f} / {mb_total:.1f} MB",
                    0.70 * (done / total),
                )
            else:
                _notify(f"Downloading dataset_ISL.zip: {mb_done:.1f} MB", 0.35)

        _notify("Starting download from GitHub Release...", 0.01)
        download_file_with_progress(url, zip_path, progress_callback=_on_chunk)

    # 3. Verify SHA-256 checksum BEFORE extraction
    _notify("Verifying SHA-256 checksum...", 0.75)
    actual_sha256 = compute_file_sha256(zip_path)
    if actual_sha256 != expected_sha256.lower():
        if os.path.isfile(zip_path):
            os.remove(zip_path)
        raise ValueError(
            f"SHA-256 checksum verification failed! Expected {expected_sha256}, "
            f"got {actual_sha256}. Archive removed."
        )

    # 4. Safe extraction & dataset validation
    _notify("Safely extracting dataset archive...", 0.85)
    cleanup_temp_dir(extract_dir)
    safe_extract_zip(zip_path, extract_to=extract_dir)

    _notify("Validating 26 classes (a-z) and 12,637 images...", 0.95)
    info = find_dataset_structure(extract_dir)
    validate_official_dataset(info)

    # Remove ZIP after successful extraction to save ephemeral /tmp space
    if os.path.isfile(zip_path):
        os.remove(zip_path)

    _notify("Official dataset ready!", 1.0)
    return {
        "extracted_dir": extract_dir,
        "dataset_info": info,
        "from_cache": False,
    }


def resolve_pretrained_model_path(
    local_dir: str = os.path.dirname(os.path.abspath(__file__)),
    url: Optional[str] = PRETRAINED_MODEL_URL,
    expected_sha256: str = PRETRAINED_MODEL_SHA256,
    cache_dir: str = PRETRAINED_MODEL_CACHE_DIR,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    filename: str = PRETRAINED_MODEL_FILENAME,
) -> str:
    """
    Locate and SHA-256-verify a pre-trained model artifact.

    Resolution order:
    1. Local artifact in local_dir/filename (verified by SHA-256).
    2. Cached remote artifact in cache_dir/filename (verified by SHA-256).
    3. Optional remote download from url (if configured), verified by SHA-256.
    """
    def _notify(msg: str, frac: float) -> None:
        if progress_callback is not None:
            progress_callback(msg, min(1.0, max(0.0, frac)))

    expected = expected_sha256.lower()

    # 1. Check local artifact first
    local_path = os.path.join(local_dir, filename)
    if os.path.isfile(local_path):
        _notify(f"Verifying local {filename} SHA-256 checksum...", 0.50)
        actual = compute_file_sha256(local_path)
        if actual != expected:
            raise ValueError(
                f"Local model checksum mismatch for '{local_path}'. "
                f"Expected {expected}, got {actual}."
            )
        _notify(f"Verified local {filename}.", 1.0)
        return local_path

    # 2. Check cached remote artifact
    cache_path = os.path.join(cache_dir, filename)
    if os.path.isfile(cache_path):
        _notify(f"Verifying cached {filename} SHA-256 checksum...", 0.50)
        if compute_file_sha256(cache_path) == expected:
            _notify(f"Verified cached {filename}.", 1.0)
            return cache_path
        os.remove(cache_path)

    # 3. Optional verified remote download
    if url and url.strip():
        def _on_chunk(done: int, total: int) -> None:
            mb_done = done / (1024 * 1024)
            if total > 0:
                mb_total = total / (1024 * 1024)
                _notify(
                    f"Downloading {filename}: {mb_done:.1f} / {mb_total:.1f} MB",
                    0.85 * (done / total),
                )
            else:
                _notify(f"Downloading {filename}: {mb_done:.1f} MB", 0.40)

        _notify(f"Downloading {filename}...", 0.05)
        download_file_with_progress(url.strip(), cache_path, progress_callback=_on_chunk)

        _notify(f"Verifying {filename} SHA-256 checksum...", 0.92)
        actual = compute_file_sha256(cache_path)
        if actual != expected:
            if os.path.isfile(cache_path):
                os.remove(cache_path)
            raise ValueError(
                f"Downloaded checksum mismatch for {filename}! Expected {expected}, got {actual}."
            )
        _notify(f"{filename} verified!", 1.0)
        return cache_path

    raise ValueError(
        f"Pre-trained artifact '{filename}' was not found locally "
        "and no remote download URL is configured."
    )


def resolve_pretrained_asset_path(
    asset_key: str,
    local_dir: str = os.path.dirname(os.path.abspath(__file__)),
    cache_dir: str = PRETRAINED_MODEL_CACHE_DIR,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> str:
    """
    Locate, download if needed, and SHA-256-verify a single split pre-trained
    asset ('meta', 'A', 'B', or 'C').
    """
    if asset_key not in PRETRAINED_SPLIT_ASSETS:
        raise ValueError(f"Unknown pre-trained asset key: '{asset_key}'.")

    filename, url, expected_sha256 = PRETRAINED_SPLIT_ASSETS[asset_key]
    return resolve_pretrained_model_path(
        local_dir=local_dir,
        url=url,
        expected_sha256=expected_sha256,
        cache_dir=cache_dir,
        progress_callback=progress_callback,
        filename=filename,
    )


# ==============================================================================
# DATASET STRUCTURE DETECTION
# ==============================================================================
def _is_valid_image_filename(filename: str) -> bool:
    """Return True if filename has a supported image extension and is not hidden."""
    if filename.startswith("."):
        return False
    return filename.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)


def find_dataset_structure(extracted_dir: str) -> Dict:
    """
    Auto-detect the dataset root containing sign class sub-folders.

    Supports nested layouts such as:
      - A/, B/, C/ directly at ZIP root
      - dataset/A/, dataset/B/ ...
      - dataset/asl_dataset/A/, B/ ...

    Returns a dict with:
        dataset_root, relative_root, class_names, class_counts,
        image_paths, total_images, num_classes, dataset_size_mb
    """
    best_candidate = None
    best_score = -1

    for current_dir, dir_names, _ in os.walk(extracted_dir):
        dir_names[:] = [
            d for d in dir_names if not d.startswith(".") and d != "__MACOSX"
        ]

        class_map: Dict[str, List[str]] = {}
        total_imgs_here = 0

        for subdir in sorted(dir_names):
            subdir_path = os.path.join(current_dir, subdir)
            try:
                entries = os.listdir(subdir_path)
            except OSError:
                continue

            imgs = [
                os.path.join(subdir_path, f)
                for f in sorted(entries)
                if os.path.isfile(os.path.join(subdir_path, f))
                and _is_valid_image_filename(f)
            ]

            if imgs:
                class_map[subdir] = imgs
                total_imgs_here += len(imgs)

        # Need at least 2 class folders with images to be a valid dataset
        if len(class_map) >= 2 and total_imgs_here > best_score:
            best_score = total_imgs_here
            best_candidate = (current_dir, class_map)

    if best_candidate is None:
        raise ValueError(
            "Could not find a valid sign language dataset structure in the ZIP file. "
            "Expected at least 2 class folders (e.g., A/, B/, C/) containing "
            ".jpg, .jpeg, or .png images."
        )

    dataset_root, image_paths = best_candidate
    class_names = sorted(image_paths.keys())
    class_counts = {cls: len(image_paths[cls]) for cls in class_names}
    total_images = sum(class_counts.values())

    total_bytes = 0
    for paths in image_paths.values():
        for path in paths:
            try:
                total_bytes += os.path.getsize(path)
            except OSError:
                pass
    dataset_size_mb = round(total_bytes / (1024 * 1024), 2)

    rel_root = os.path.relpath(dataset_root, extracted_dir)
    if rel_root == ".":
        rel_root = "ZIP Root"

    return {
        "dataset_root": dataset_root,
        "relative_root": rel_root,
        "class_names": class_names,
        "class_counts": class_counts,
        "image_paths": image_paths,
        "total_images": total_images,
        "num_classes": len(class_names),
        "dataset_size_mb": dataset_size_mb,
    }


# ==============================================================================
# HOG FEATURE EXTRACTION  (pure NumPy — no external dependencies)
# ==============================================================================
def compute_hog_features(
    gray_norm: np.ndarray,
    orientations: int = HOG_ORIENTATIONS,
    pixels_per_cell: Tuple[int, int] = HOG_PIXELS_PER_CELL,
    cells_per_block: Tuple[int, int] = HOG_CELLS_PER_BLOCK,
) -> np.ndarray:
    """
    Compute HOG features from a 2D float32 grayscale image (values in [0, 1]).

    HOG describes local edge directions and is far more robust to lighting,
    minor position changes, and slight appearance variation than raw pixels.
    It captures the shape of fingers and hand contours that distinguish signs.

    Steps:
    1. Compute horizontal (gx) and vertical (gy) image gradients.
    2. Compute gradient magnitude and unsigned angle (0–180°).
    3. Accumulate per-cell orientation histograms with bilinear bin weighting.
    4. Normalise over overlapping blocks (L2-Hys) to reduce lighting sensitivity.
    5. Return the concatenated block descriptors as a 1D float32 vector.
    """
    height, width = gray_norm.shape
    cell_h, cell_w = pixels_per_cell
    n_cells_y = height // cell_h
    n_cells_x = width // cell_w

    if n_cells_y < cells_per_block[0] or n_cells_x < cells_per_block[1]:
        raise ValueError(
            f"Image size {gray_norm.shape} is too small for "
            f"HOG pixels_per_cell={pixels_per_cell}. "
            f"Use a larger image size (e.g. 64x64)."
        )

    # --- Gradients ---
    gx = np.zeros_like(gray_norm, dtype=np.float32)
    gy = np.zeros_like(gray_norm, dtype=np.float32)
    gx[:, 1:-1] = gray_norm[:, 2:] - gray_norm[:, :-2]
    gy[1:-1, :] = gray_norm[2:, :] - gray_norm[:-2, :]

    magnitude = np.hypot(gx, gy)
    # Unsigned orientation: map to [0, 180)
    angle = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    # --- Per-cell orientation histograms (vectorized across all cells) ---
    bin_width = np.float32(180.0 / orientations)
    bin_float = angle / bin_width
    bin_low = np.floor(bin_float).astype(np.int32) % orientations
    bin_high = (bin_low + 1) % orientations
    weight_high = (bin_float - np.floor(bin_float)).astype(np.float32)
    weight_low = np.float32(1.0) - weight_high

    # Reshape into (n_cells, cell_h * cell_w) so one np.bincount computes all cells
    n_cells = n_cells_y * n_cells_x
    mag_cells = (
        magnitude[: n_cells_y * cell_h, : n_cells_x * cell_w]
        .reshape(n_cells_y, cell_h, n_cells_x, cell_w)
        .transpose(0, 2, 1, 3)
        .reshape(n_cells, cell_h * cell_w)
    )
    bl_cells = (
        bin_low[: n_cells_y * cell_h, : n_cells_x * cell_w]
        .reshape(n_cells_y, cell_h, n_cells_x, cell_w)
        .transpose(0, 2, 1, 3)
        .reshape(n_cells, cell_h * cell_w)
    )
    bh_cells = (
        bin_high[: n_cells_y * cell_h, : n_cells_x * cell_w]
        .reshape(n_cells_y, cell_h, n_cells_x, cell_w)
        .transpose(0, 2, 1, 3)
        .reshape(n_cells, cell_h * cell_w)
    )
    wl_cells = (
        weight_low[: n_cells_y * cell_h, : n_cells_x * cell_w]
        .reshape(n_cells_y, cell_h, n_cells_x, cell_w)
        .transpose(0, 2, 1, 3)
        .reshape(n_cells, cell_h * cell_w)
    )
    wh_cells = (
        weight_high[: n_cells_y * cell_h, : n_cells_x * cell_w]
        .reshape(n_cells_y, cell_h, n_cells_x, cell_w)
        .transpose(0, 2, 1, 3)
        .reshape(n_cells, cell_h * cell_w)
    )

    cell_offsets = (np.arange(n_cells, dtype=np.int32) * orientations)[:, None]
    hist_flat = np.bincount(
        (cell_offsets + bl_cells).ravel(),
        weights=(mag_cells * wl_cells).ravel(),
        minlength=n_cells * orientations,
    ).astype(np.float32)
    hist_flat += np.bincount(
        (cell_offsets + bh_cells).ravel(),
        weights=(mag_cells * wh_cells).ravel(),
        minlength=n_cells * orientations,
    ).astype(np.float32)
    cell_hist = hist_flat.reshape(n_cells_y, n_cells_x, orientations)

    # --- Block normalisation (L2-Hys, vectorized across all blocks) ---
    by, bx = cells_per_block
    n_blocks_y = n_cells_y - by + 1
    n_blocks_x = n_cells_x - bx + 1
    blocks = np.concatenate(
        [
            cell_hist[dy : dy + n_blocks_y, dx : dx + n_blocks_x, :]
            for dy in range(by)
            for dx in range(bx)
        ],
        axis=-1,
    )

    eps2 = np.float32(1e-10)
    norm1 = np.sqrt(np.sum(blocks * blocks, axis=-1, keepdims=True) + eps2)
    blocks = np.minimum(blocks / norm1, np.float32(0.2))
    norm2 = np.sqrt(np.sum(blocks * blocks, axis=-1, keepdims=True) + eps2)
    blocks = blocks / norm2

    return blocks.ravel().astype(np.float32)


def _prepare_grayscale_square(
    pil_image: Image.Image,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Image.Image:
    """
    Standardize any PIL image into a square grayscale image of size image_size.

    Applied identically to training, testing, and prediction images:
    1. Apply EXIF orientation if present.
    2. Composite transparent images (RGBA, LA, or palette transparency) onto
       a white background so transparent pixels do not turn black.
    3. Convert to grayscale ("L").
    4. Center-pad (letterbox) non-square images to a square before resizing so
       hand proportions are preserved without stretching.
    5. Resize to image_size with BILINEAR resampling.
    """
    oriented = ImageOps.exif_transpose(pil_image)

    has_alpha = (
        oriented.mode in ("RGBA", "LA")
        or (oriented.mode == "P" and "transparency" in oriented.info)
    )
    if has_alpha:
        rgba = oriented.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        white_bg.paste(rgba, mask=rgba.split()[3])
        gray = white_bg.convert("L")
    else:
        gray = oriented.convert("L")

    w, h = gray.size
    if w != h:
        side = max(w, h)
        arr = np.asarray(gray)
        border_fill = int(np.median([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]]))
        square = Image.new("L", (side, side), color=border_fill)
        square.paste(gray, ((side - w) // 2, (side - h) // 2))
    else:
        square = gray

    return square.resize(image_size, resample=Image.Resampling.BILINEAR)


# ==============================================================================
# UNIFIED FEATURE EXTRACTION  (single function used by BOTH training and prediction)
# ==============================================================================
def extract_features_from_pil(
    pil_image: Image.Image,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    feature_method: str = "hog",
) -> np.ndarray:
    """
    Preprocess one PIL Image and return a 1D float32 feature vector.

    THIS FUNCTION IS THE SINGLE SOURCE OF TRUTH for feature extraction.
    It is called identically for training images, test images, and uploaded
    prediction images, so there can be no preprocessing mismatch.
    """
    resized = _prepare_grayscale_square(pil_image, image_size=image_size)
    arr = np.ascontiguousarray(resized, dtype=np.float32) / 255.0

    if feature_method == "raw":
        return arr.flatten(order="C")
    if feature_method == "hog":
        return compute_hog_features(arr)

    raise ValueError(
        f"Unknown feature_method '{feature_method}'. Use 'hog' or 'raw'."
    )


# ==============================================================================
# BACKWARDS-COMPATIBLE WRAPPER (kept so test_pipeline.py still works)
# ==============================================================================
def preprocess_image_pil(
    pil_image: Image.Image,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """Backwards-compatible wrapper — returns raw-pixel features."""
    return extract_features_from_pil(pil_image, image_size=image_size, feature_method="raw")


# ==============================================================================
# AUGMENTATION  (training images only — never test images)
# ==============================================================================
def augment_pil_image(
    pil_image: Image.Image,
    rng: np.random.Generator,
) -> Image.Image:
    """
    Return one augmented copy of a training sign image.

    Transformations are intentionally conservative:
      - Small rotation (-10° to +10°): simulates camera tilt.
      - Small translation (-4 to +4 px): simulates off-centre framing.
      - Slight brightness variation (0.80x to 1.20x): simulates lighting.

    NOT applied:
      - Horizontal flip (flipping can change sign meaning, e.g. J vs J mirrored).
      - Large rotations, perspective warp, or extreme brightness changes.
    """
    img = ImageOps.exif_transpose(pil_image).convert("L")

    # Estimate background fill from image corners to avoid black borders
    arr = np.asarray(img)
    border_fill = int(
        np.median([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    )

    # 1. Rotation
    angle = float(rng.uniform(-10.0, 10.0))
    img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=border_fill)

    # 2. Translation
    dx = float(rng.uniform(-4.0, 4.0))
    dy = float(rng.uniform(-4.0, 4.0))
    img = img.transform(
        img.size,
        Image.Transform.AFFINE,
        (1, 0, dx, 0, 1, dy),
        resample=Image.Resampling.BILINEAR,
        fillcolor=border_fill,
    )

    # 3. Brightness
    img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.80, 1.20)))
    return img


# ==============================================================================
# DATASET VALIDATION & PATH-BASED FEATURE EXTRACTION
# ==============================================================================
def collect_valid_image_samples(
    image_paths: Dict[str, List[str]],
) -> Tuple[List[str], List[str], List[str], int]:
    """
    Scan all image files and return aligned (file_paths, labels, valid_classes, skipped).

    Uses a quick open+load check (not verify, which consumes the file handle).
    Call this BEFORE splitting so split indices correspond to file_paths.
    """
    valid_paths: List[str] = []
    labels: List[str] = []
    skipped_count = 0

    for class_name in sorted(image_paths.keys()):
        for img_path in image_paths[class_name]:
            try:
                with Image.open(img_path) as img:
                    img.load()   # Force decode — catches truncated/corrupt files
                valid_paths.append(img_path)
                labels.append(class_name)
            except (UnidentifiedImageError, OSError, ValueError):
                skipped_count += 1

    if not valid_paths:
        raise ValueError("No valid, readable images could be loaded from the dataset.")

    valid_classes = sorted(list(set(labels)))
    return valid_paths, labels, valid_classes, skipped_count


def create_balanced_subset(
    image_paths: Dict[str, List[str]],
    target_total: int = DEFAULT_BALANCED_SUBSET_SIZE,
    random_state: int = 42,
) -> Dict[str, List[str]]:
    """
    Create a reproducible, balanced subset of target_total image paths across
    all classes without modifying or deleting any original dataset files.

    For 26 classes and target_total=1000:
    - 12 classes receive 39 images, 14 classes receive 38 images (total = 1,000).
    - If total available images <= target_total, returns all available paths.
    """
    classes = sorted(image_paths.keys())
    if not classes:
        raise ValueError("No classes found in dataset.")

    total_available = sum(len(image_paths[c]) for c in classes)
    if total_available <= target_total:
        return {c: list(image_paths[c]) for c in classes}

    n_classes = len(classes)
    base = target_total // n_classes
    remainder = target_total % n_classes

    quotas: Dict[str, int] = {}
    for idx, cls in enumerate(classes):
        want = base + (1 if idx < remainder else 0)
        quotas[cls] = min(want, len(image_paths[cls]))

    # Redistribute any shortfall if a class had fewer images than its quota
    assigned = sum(quotas.values())
    while assigned < target_total:
        progressed = False
        for cls in classes:
            if assigned >= target_total:
                break
            if quotas[cls] < len(image_paths[cls]):
                quotas[cls] += 1
                assigned += 1
                progressed = True
        if not progressed:
            break

    rng = np.random.default_rng(random_state)
    subset: Dict[str, List[str]] = {}
    for cls in classes:
        paths = image_paths[cls]
        k = quotas[cls]
        chosen_idx = sorted(rng.choice(len(paths), size=k, replace=False).tolist())
        subset[cls] = [paths[i] for i in chosen_idx]

    return subset


def extract_features_from_paths(
    file_paths: List[str],
    labels: List[str],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    feature_method: str = "hog",
    augment: bool = False,
    num_augmentations: int = NUM_AUGMENTATIONS,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load images from file_paths and extract features using extract_features_from_pil.

    IMPORTANT: Only call with augment=True for the TRAINING split.
    Test images must NEVER be augmented — doing so would inflate test accuracy
    and give a false impression of how well the model generalises.

    Args:
        file_paths:       List of image file paths (training or test only, never mixed).
        labels:           Corresponding class label for each file path.
        image_size:       Resize target — must match what training used.
        feature_method:   "hog" or "raw" — must match what training used.
        augment:          If True, generate extra copies of each image (training only).
        num_augmentations: How many augmented copies per original image.
        random_state:     Seed for reproducible augmentation.

    Returns:
        X (np.ndarray): Feature matrix of shape (n_samples, n_features).
        y (np.ndarray): Label array of shape (n_samples,).
    """
    rng = np.random.default_rng(random_state)
    features: List[np.ndarray] = []
    out_labels: List[str] = []

    for img_path, label in zip(file_paths, labels):
        try:
            with Image.open(img_path) as img:
                img.load()
                # Original image
                features.append(
                    extract_features_from_pil(img, image_size=image_size, feature_method=feature_method)
                )
                out_labels.append(label)

                # Augmented copies (training only)
                if augment and num_augmentations > 0:
                    for _ in range(num_augmentations):
                        aug = augment_pil_image(img, rng)
                        features.append(
                            extract_features_from_pil(aug, image_size=image_size, feature_method=feature_method)
                        )
                        out_labels.append(label)
        except (UnidentifiedImageError, OSError, ValueError):
            pass  # Skip unreadable images silently (already reported by collect_valid_image_samples)

    if not features:
        raise ValueError("No features could be extracted from the provided file paths.")

    return np.array(features, dtype=np.float32), np.array(out_labels)


def extract_raw_and_hog_from_paths(
    file_paths: List[str],
    labels: List[str],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    augment_hog: bool = False,
    num_augmentations: int = NUM_AUGMENTATIONS,
    random_state: int = 42,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
    skipped_counter: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-pass feature extractor: opens each image from disk ONCE and computes
    both Raw-pixel and HOG features together (avoiding repeated disk I/O and
    redundant HOG computations across model comparisons).

    When augment_hog=True (training split only), also generates augmented HOG
    vectors from the already-opened image without re-reading from disk.
    """
    rng = np.random.default_rng(random_state)
    raw_list: List[np.ndarray] = []
    hog_list: List[np.ndarray] = []
    orig_labels: List[str] = []

    aug_hog_list: List[np.ndarray] = []
    aug_labels: List[str] = []

    total = len(file_paths)
    skipped = 0
    t0 = time.perf_counter()
    report_every = max(1, min(100, total // 10 if total >= 10 else 1))

    for idx, (img_path, label) in enumerate(zip(file_paths, labels), start=1):
        try:
            with Image.open(img_path) as img:
                resized = _prepare_grayscale_square(img, image_size=image_size)
                arr = np.ascontiguousarray(resized, dtype=np.float32) / 255.0

                raw_vec = arr.flatten(order="C")
                hog_vec = compute_hog_features(arr)

                raw_list.append(raw_vec)
                hog_list.append(hog_vec)
                orig_labels.append(label)

                if augment_hog and num_augmentations > 0:
                    aug_hog_list.append(hog_vec)
                    aug_labels.append(label)
                    for _ in range(num_augmentations):
                        aug_img = augment_pil_image(resized, rng)
                        aug_vec = extract_features_from_pil(
                            aug_img, image_size=image_size, feature_method="hog"
                        )
                        aug_hog_list.append(aug_vec)
                        aug_labels.append(label)
        except (UnidentifiedImageError, OSError, ValueError):
            skipped += 1

        if progress_callback is not None and (idx % report_every == 0 or idx == total):
            progress_callback(idx, total, time.perf_counter() - t0)

    if skipped_counter is not None:
        skipped_counter.append(skipped)

    if not raw_list:
        raise ValueError("No features could be extracted from the provided file paths.")

    X_raw = np.array(raw_list, dtype=np.float32)
    X_hog = np.array(hog_list, dtype=np.float32)
    y_orig = np.array(orig_labels)

    if augment_hog and num_augmentations > 0:
        X_hog_aug = np.array(aug_hog_list, dtype=np.float32)
        y_aug = np.array(aug_labels)
    else:
        X_hog_aug = X_hog
        y_aug = y_orig

    return X_raw, X_hog, y_orig, X_hog_aug, y_aug


# ==============================================================================
# LEGACY FUNCTION  (kept so old app.py code still compiles)
# ==============================================================================
def load_and_preprocess_dataset(
    image_paths: Dict[str, List[str]],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, List[str], int]:
    """
    Load all dataset images and return raw-pixel features (legacy helper).

    Prefer using collect_valid_image_samples + extract_features_from_paths
    for the full training pipeline (which supports HOG and augmentation).
    """
    features: List[np.ndarray] = []
    labels: List[str] = []
    skipped_count = 0

    for class_name in sorted(image_paths.keys()):
        for img_path in image_paths[class_name]:
            try:
                with Image.open(img_path) as img:
                    vector = preprocess_image_pil(img, image_size=image_size)
                features.append(vector)
                labels.append(class_name)
            except (UnidentifiedImageError, OSError, ValueError):
                skipped_count += 1

    if not features:
        raise ValueError("No valid, readable images could be loaded from the dataset.")

    X = np.array(features, dtype=np.float32)
    y = np.array(labels)
    valid_classes = sorted(list(set(labels)))
    return X, y, valid_classes, skipped_count


# ==============================================================================
# SINGLE-IMAGE PREDICTION HELPER
# ==============================================================================
def preprocess_single_uploaded_image(
    uploaded_file,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    feature_method: str = "hog",
) -> Tuple[Image.Image, np.ndarray]:
    """
    Read and preprocess one uploaded image for sign prediction.

    Uses extract_features_from_pil with the SAME image_size and feature_method
    that was recorded in trained_config during training.

    Returns:
        pil_image (PIL.Image.Image): Opened image for display in the UI.
        feature_vector (np.ndarray): Shape (1, n_features), ready for model.predict().
    """
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        image = Image.open(uploaded_file)
        image.load()  # Force decode so corrupt files fail here, not inside the model
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "The uploaded file is not a valid or readable image "
            "(supported formats: JPG, JPEG, PNG)."
        ) from exc

    vec = extract_features_from_pil(image, image_size=image_size, feature_method=feature_method)
    return image, vec.reshape(1, -1)
