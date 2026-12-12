"""
app.py - SignSense Main Streamlit Website

Run from the SignSense folder:
    streamlit run app.py

Beginner Tips:
- Change APP_TITLE, APP_SUBTITLE or PRIMARY_COLOR below to rebrand the site.
- Change IMAGE_SIZE to (32, 32) or (64, 64) to experiment with resolution.
- Change N_ESTIMATORS / MAX_DEPTH to adjust Random Forest settings.
"""

import gc
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from data_utils import (
    DEFAULT_BALANCED_SUBSET_SIZE,
    DEFAULT_IMAGE_SIZE,
    MIN_RECOMMENDED_IMAGES,
    NUM_AUGMENTATIONS,
    OFFICIAL_DATASET_CACHE_DIR,
    PRETRAINED_SPLIT_ASSETS,
    cleanup_temp_dir,
    collect_valid_image_samples,
    create_balanced_subset,
    download_and_prepare_official_dataset,
    find_dataset_structure,
    load_and_preprocess_dataset,
    preprocess_single_uploaded_image,
    resolve_pretrained_asset_path,
    safe_extract_zip,
)
from ml_model import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_N_ESTIMATORS,
    DEFAULT_RANDOM_STATE,
    load_pretrained_metadata,
    load_single_pretrained_model,
    plot_confusion_matrix,
    predict_sign,
    run_model_comparison,
)

# ==============================================================================
# EDITABLE SETTINGS
# ==============================================================================
APP_TITLE = "SignSense"
APP_SUBTITLE = "Sign Language Recognition Using Machine Learning"
PRIMARY_COLOR = "#2563EB"           # Accent colour — easy to change

# Default image resolution fed to the model (width, height).
# 64×64 gives HOG more cells and usually better accuracy; 32×32 trains faster.
IMAGE_SIZE = DEFAULT_IMAGE_SIZE     # Imported from data_utils.py

N_ESTIMATORS = DEFAULT_N_ESTIMATORS
MAX_DEPTH    = DEFAULT_MAX_DEPTH


# ==============================================================================
# PAGE CONFIG & CSS
# ==============================================================================
st.set_page_config(
    page_title=f"{APP_TITLE} – {APP_SUBTITLE}",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
        .main-title {{
            font-size: 2.2rem; font-weight: 700;
            color: {PRIMARY_COLOR}; margin-bottom: 0.1rem;
        }}
        .sub-title {{
            font-size: 1.05rem; color: #475569; margin-bottom: 1.5rem;
        }}
        .prediction-box {{
            padding: 1.25rem; border-radius: 0.75rem;
            background-color: #EFF6FF; border: 1px solid #BFDBFE;
            text-align: center; margin-top: 0.5rem; margin-bottom: 1rem;
        }}
        .prediction-letter {{
            font-size: 3rem; font-weight: 800;
            color: {PRIMARY_COLOR}; margin: 0;
        }}
        .best-badge {{
            display: inline-block; padding: 0.15rem 0.55rem;
            border-radius: 0.4rem; background-color: #DCFCE7;
            color: #15803D; font-size: 0.82rem; font-weight: 600;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# SESSION STATE
# ==============================================================================
def _init_state() -> None:
    defaults = {
        "extracted_dir": None,
        "dataset_signature": None,
        "dataset_info": None,
        # Comparison run results (all models)
        "comparison_results": None,
        "comparison_config": None,
        "feature_cache": None,
        "feature_cache_key": None,
        # The single selected model for prediction
        "selected_result": None,
        "selected_key": None,
        # UI settings
        "train_ratio_pct": 80,
        "random_seed": DEFAULT_RANDOM_STATE,
        "num_augmentations": NUM_AUGMENTATIONS,
        "use_balanced_subset": True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_training() -> None:
    st.session_state["comparison_results"] = None
    st.session_state["comparison_config"] = None
    st.session_state["selected_result"] = None
    st.session_state["selected_key"] = None


def _comparison_is_current() -> bool:
    """Return True if comparison results exist and match current settings."""
    comp = st.session_state.get("comparison_results")
    cfg  = st.session_state.get("comparison_config")
    if comp is None or cfg is None:
        return False
    want = {
        "dataset_signature": st.session_state.get("dataset_signature"),
        "train_ratio_pct":   st.session_state.get("train_ratio_pct"),
        "random_seed":       st.session_state.get("random_seed"),
        "image_size":        IMAGE_SIZE,
        "n_estimators":      N_ESTIMATORS,
        "max_depth":         MAX_DEPTH,
        "num_augmentations": st.session_state.get("num_augmentations"),
    }
    if "use_balanced_subset" in cfg:
        want["use_balanced_subset"] = bool(st.session_state.get("use_balanced_subset"))
    return cfg == want


def _selected_model_is_current() -> bool:
    return (
        _comparison_is_current()
        and st.session_state.get("selected_result") is not None
    )


_init_state()


# ==============================================================================
# SIDEBAR
# ==============================================================================
st.sidebar.markdown(f"## {APP_TITLE}")
st.sidebar.caption(APP_SUBTITLE)
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Dataset", "Train Model", "Results", "Prediction"],
    index=0,
)

st.sidebar.divider()
st.sidebar.markdown("**Project Status**")
_sidebar_status_box = st.sidebar.empty()


def _render_sidebar_status() -> None:
    """Render sidebar Project Status AFTER page actions have updated session_state."""
    with _sidebar_status_box.container():
        ds = st.session_state.get("dataset_info")
        if ds:
            st.success(f"Dataset: {ds['total_images']:,} images · {ds['num_classes']} classes")
        else:
            st.info("Dataset: not uploaded yet")

        sel = st.session_state.get("selected_result")
        if _selected_model_is_current() and sel:
            st.success(
                f"Model: trained — {sel['label']}\n\n"
                f"Accuracy: {sel['accuracy']*100:.1f}%"
            )
        elif st.session_state.get("comparison_results") is not None:
            st.warning("Model outdated — retrain needed")
        else:
            st.info("Model: not trained yet")


# ==============================================================================
# HEADER
# ==============================================================================
st.markdown(f'<div class="main-title">{APP_TITLE}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-title">{APP_SUBTITLE}</div>', unsafe_allow_html=True)


# ==============================================================================
# HOME
# ==============================================================================
if page == "Home":
    st.header("Welcome to SignSense")
    st.write(
        "SignSense is an Activity-Based Learning (ABL) web application that shows how a "
        "classical **Random Forest Classifier** can be trained locally to recognise sign-language "
        "alphabets — with no AI APIs, pretrained models, or cloud services."
    )

    st.subheader("Project Objective")
    st.write(
        "- Upload a real sign language image dataset (ZIP with class folders).\n"
        "- Explore dataset statistics, class balance, and sample images.\n"
        "- Compare two feature-extraction methods: **raw pixels** vs **HOG features**.\n"
        "- Train and evaluate a **Scikit-learn Random Forest** using the best method.\n"
        "- Test the trained model on new sign language images."
    )

    st.subheader("How the Website Works")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.info("**1. Dataset**\n\nLoad the official 12,637-image dataset or upload your own `.zip` in **Dataset**.")
    c2.info("**2. Load / Train**\n\nLoad pre-trained models instantly or train locally in **Train Model**.")
    c3.info("**3. Compare**\n\nCompare Raw Pixels vs. HOG vs. HOG + Augmentation on the same test split.")
    c4.info("**4. Evaluate**\n\nInspect accuracy, macro metrics, and confusion matrix in **Results**.")
    c5.info("**5. Predict**\n\nUpload a sign image in **Prediction** to see the predicted letter.")

    st.subheader("Why Does Raw-Pixel Training Give Wrong Predictions on New Images?")
    st.markdown(
        "Raw flattened pixels are very sensitive to small differences in lighting, "
        "hand position, and camera angle. **HOG features** describe the *directions* "
        "of edges in the image (finger and hand contours) rather than exact pixel values, "
        "so they generalise much better to unseen images taken in different conditions."
    )

    st.subheader("Suggested Dataset")
    st.markdown(
        "- **SignAlphaSet – Mendeley Data**: "
        "[https://data.mendeley.com/datasets/8fmvr9m98w/2]"
        "(https://data.mendeley.com/datasets/8fmvr9m98w/2)\n"
        "- Ensure the dataset contains **more than 1,000 genuine images** organised into "
        "class folders (e.g., `A/`, `B/`, `C/`, …)."
    )


# ==============================================================================
# DATASET
# ==============================================================================
elif page == "Dataset":
    st.header("Dataset Upload & Explorer")
    st.write(
        "Load the official **SignSense Dataset** automatically from GitHub Releases, "
        "or upload a `.zip` file manually as a fallback. Folder names are used as class labels "
        "(supported: `.jpg`, `.jpeg`, `.png`)."
    )

    st.subheader("Option 1: Automatic Dataset Download (Recommended)")
    st.caption(
        "Downloads the verified 12,637-image, 26-class (`a`–`z`) dataset (~115 MB), "
        "verifies its SHA-256 checksum, and caches it locally for this runtime. "
        "Note: On cloud platforms like Render, temporary storage is ephemeral, so the dataset "
        "may need to be downloaded again after an instance restart or redeployment."
    )

    if st.button("⬇️ Load Official SignSense Dataset (12,637 images, 26 classes)", type="primary"):
        if (
            st.session_state.get("dataset_signature") == "official_v1.0_dataset_ISL"
            and st.session_state.get("dataset_info") is not None
        ):
            st.info("Official dataset is already loaded in this session.")
        else:
            dl_box = st.empty()
            dl_bar = st.progress(0.0)

            def _on_dl_progress(msg: str, frac: float) -> None:
                dl_box.info(msg)
                dl_bar.progress(frac)

            try:
                res_dl = download_and_prepare_official_dataset(
                    progress_callback=_on_dl_progress
                )
                prev_dir = st.session_state.get("extracted_dir")
                if prev_dir and not prev_dir.startswith(OFFICIAL_DATASET_CACHE_DIR):
                    cleanup_temp_dir(prev_dir)

                st.session_state["feature_cache"] = None
                st.session_state["feature_cache_key"] = None
                _reset_training()

                st.session_state["extracted_dir"] = res_dl["extracted_dir"]
                st.session_state["dataset_info"] = res_dl["dataset_info"]
                st.session_state["dataset_signature"] = "official_v1.0_dataset_ISL"

                if res_dl["from_cache"]:
                    st.success("Loaded official dataset from local runtime cache (12,637 images, 26 classes)!")
                else:
                    st.success("Official dataset downloaded, verified (SHA-256), and extracted successfully!")
            except ValueError as err:
                st.error(f"Automatic Download Error: {err}")
            except Exception as err:
                st.error(f"Unexpected error during download: {err}")
            finally:
                dl_box.empty()
                dl_bar.empty()

    st.divider()
    st.subheader("Option 2: Manual ZIP Upload (Fallback)")
    uploaded_zip = st.file_uploader(
        "Upload Sign Language Dataset (.zip)", type=["zip"],
        help="Fallback option: upload a ZIP archive containing folders named by sign class (A/, B/, C/, …).",
    )

    if uploaded_zip is not None:
        sig = f"{uploaded_zip.name}_{uploaded_zip.size}"
        if st.session_state["dataset_signature"] != sig:
            with st.spinner("Safely extracting and analysing dataset…"):
                prev_dir = st.session_state.get("extracted_dir")
                if prev_dir and not prev_dir.startswith(OFFICIAL_DATASET_CACHE_DIR):
                    cleanup_temp_dir(prev_dir)
                for k in ("extracted_dir", "dataset_info", "dataset_signature",
                          "feature_cache", "feature_cache_key"):
                    st.session_state[k] = None
                _reset_training()

                try:
                    path = safe_extract_zip(uploaded_zip)
                    info = find_dataset_structure(path)
                    st.session_state["extracted_dir"]    = path
                    st.session_state["dataset_info"]     = info
                    st.session_state["dataset_signature"] = sig
                    st.success("Dataset uploaded and analysed successfully!")
                except ValueError as err:
                    st.error(f"Dataset Error: {err}")
                except Exception as err:
                    st.error(f"Unexpected error: {err}")

    info = st.session_state.get("dataset_info")
    if info:
        st.divider()
        st.subheader("Dataset Overview")

        if info["total_images"] < MIN_RECOMMENDED_IMAGES:
            st.warning(
                f"Only **{info['total_images']:,}** images detected — fewer than the "
                f"recommended **{MIN_RECOMMENDED_IMAGES:,}**."
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Images",    f"{info['total_images']:,}")
        m2.metric("Classes",          info["num_classes"])
        m3.metric("Dataset Size",    f"{info['dataset_size_mb']} MB")
        m4.metric("Detected Root",    info["relative_root"])

        st.write("**Class Labels:**", ", ".join(info["class_names"]))

        st.subheader("Class Distribution")
        df_counts = pd.DataFrame({
            "Sign Class":        list(info["class_counts"].keys()),
            "Number of Images":  list(info["class_counts"].values()),
        })
        col_chart, col_table = st.columns([2, 1])
        with col_chart:
            w = max(7.0, min(14.0, len(df_counts) * 0.4))
            fig, ax = plt.subplots(figsize=(w, 4.2))
            ax.bar(df_counts["Sign Class"], df_counts["Number of Images"], color=PRIMARY_COLOR)
            ax.set_title("Images per Sign Class", fontweight="bold")
            ax.set_xlabel("Sign Class")
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=45 if len(df_counts) > 10 else 0)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_table:
            st.dataframe(df_counts, use_container_width=True, height=320, hide_index=True)

        st.subheader("Example Images")
        preview = info["class_names"][:12]
        for start in range(0, len(preview), 6):
            row = preview[start: start + 6]
            cols = st.columns(6)
            for col, cls in zip(cols, row):
                try:
                    with Image.open(info["image_paths"][cls][0]) as img:
                        col.image(img.copy(), caption=f"Class: {cls}", use_container_width=True)
                except Exception:
                    col.caption(f"{cls} (unreadable)")
        if len(info["class_names"]) > 12:
            st.caption(f"Showing first 12 of {info['num_classes']} classes.")
    else:
        st.info("Upload a dataset ZIP above to view statistics and sample images.")


# ==============================================================================
# TRAIN MODEL
# ==============================================================================
elif page == "Train Model":
    st.header("Train & Compare Models")

    st.subheader("Option 1: Load Pre-trained Models (Recommended for Render)")
    st.caption(
        "Loads the pre-trained comparison metrics and the active model into memory "
        "(one model at a time to stay within Render Free's 512 MB RAM limit). "
        "Works directly without downloading the dataset."
    )
    if st.button("📦 Load Pre-trained Models", type="primary"):
        if (
            _selected_model_is_current()
            and st.session_state.get("dataset_signature") == "official_v1.0_dataset_ISL"
            and st.session_state.get("selected_result", {}).get("model") is not None
        ):
            st.info("Pre-trained models are already loaded in this session.")
        else:
            pt_box = st.empty()
            pt_bar = st.progress(0.0)

            def _on_pt_progress(msg: str, frac: float) -> None:
                pt_box.info(msg)
                pt_bar.progress(frac)

            try:
                _reset_training()
                st.session_state["feature_cache"] = None
                st.session_state["feature_cache_key"] = None
                gc.collect()

                meta_path = resolve_pretrained_asset_path(
                    "meta",
                    local_dir=os.path.dirname(os.path.abspath(__file__)),
                    progress_callback=lambda m, f: _on_pt_progress(m, 0.15 * f),
                )
                _, _, expected_meta_sha = PRETRAINED_SPLIT_ASSETS["meta"]
                meta = load_pretrained_metadata(meta_path, expected_sha256=expected_meta_sha)

                comp = meta["comparison_results"]
                cfg = meta["comparison_config"]
                best_key = comp["best_key"]

                model_path = resolve_pretrained_asset_path(
                    best_key,
                    local_dir=os.path.dirname(os.path.abspath(__file__)),
                    progress_callback=lambda m, f: _on_pt_progress(m, 0.15 + 0.75 * f),
                )
                _on_pt_progress(f"Loading Model {best_key} into memory...", 0.95)
                _, _, expected_model_sha = PRETRAINED_SPLIT_ASSETS[best_key]
                model = load_single_pretrained_model(
                    model_path, expected_sha256=expected_model_sha
                )
                comp["results"][best_key]["model"] = model
                comp["best_result"] = comp["results"][best_key]

                st.session_state["dataset_signature"]  = cfg["dataset_signature"]
                st.session_state["train_ratio_pct"]    = cfg["train_ratio_pct"]
                st.session_state["random_seed"]        = cfg["random_seed"]
                st.session_state["num_augmentations"]  = cfg["num_augmentations"]
                st.session_state["comparison_results"] = comp
                st.session_state["comparison_config"]  = cfg
                st.session_state["selected_key"]       = best_key
                st.session_state["selected_result"]    = comp["results"][best_key]

                if meta.get("version_warning"):
                    st.warning(meta["version_warning"])

                st.success(
                    f"Pre-trained comparison metrics and active Model **{best_key}** loaded! "
                    f"({comp['results'][best_key]['label']} — "
                    f"{comp['results'][best_key]['accuracy']*100:.2f}% accuracy)."
                )
            except MemoryError:
                st.error(
                    "Out of memory while loading the pre-trained model. "
                    "Please try restarting the session."
                )
            except ValueError as err:
                st.error(f"Pre-trained Model Error: {err}")
            except Exception as err:
                st.error(f"Failed to load pre-trained models: {err}")
            finally:
                pt_box.empty()
                pt_bar.empty()
                gc.collect()

    st.divider()
    st.subheader("Option 2: Train Models Locally from Uploaded/Downloaded Dataset")

    info = st.session_state.get("dataset_info")
    if not info:
        st.warning("To train from scratch, please upload or download a dataset in the **Dataset** section first.")
    else:
        # --- Explain the approach ---
        with st.expander("How the two feature methods work", expanded=False):
            st.markdown(
                "### Raw Pixels (baseline)\n"
                "Every image is resized, converted to grayscale, and its pixel values are "
                "flattened into a long number list. Simple but sensitive to lighting and position.\n\n"
                "### HOG Features (recommended)\n"
                "HOG (**Histogram of Oriented Gradients**) describes the *directions* of "
                "edges in small regions of the image. It captures hand/finger contours "
                "that distinguish signs, while being much more robust to lighting changes "
                "and small position differences.\n\n"
                "### Training-only augmentation\n"
                "Before training, extra copies of each **training** image are created with "
                "small rotations, shifts, and brightness changes. This teaches the model to "
                "handle natural variation. **Test images are never augmented** so the "
                "evaluation stays honest.\n\n"
                "⚠️ Horizontal flipping is **not** applied because it can change the "
                "meaning of a sign-language alphabet letter."
            )

        st.subheader("Settings")
        c1, c2, c3 = st.columns(3)
        with c1:
            train_pct = st.slider(
                "Training %", min_value=50, max_value=90,
                value=st.session_state["train_ratio_pct"], step=5,
                help="80% training / 20% testing is a good default.",
            )
            st.caption(f"Split: **{train_pct}% train / {100-train_pct}% test**")
        with c2:
            random_seed = st.number_input(
                "Random Seed", min_value=0, max_value=99999,
                value=int(st.session_state["random_seed"]), step=1,
            )
        with c3:
            num_aug = st.slider(
                "Augmentation copies per training image",
                min_value=0, max_value=5,
                value=int(st.session_state["num_augmentations"]),
                help="0 = no augmentation.  2–3 is a good balance.",
            )

        st.session_state["train_ratio_pct"]   = int(train_pct)
        st.session_state["random_seed"]       = int(random_seed)
        st.session_state["num_augmentations"] = int(num_aug)

        use_balanced_subset = st.checkbox(
            f"Use fast balanced {DEFAULT_BALANCED_SUBSET_SIZE:,}-image subset (recommended for quick training)",
            value=bool(st.session_state["use_balanced_subset"]),
            help=(
                "Samples a balanced subset (~38–39 images per class, 1,000 total) using "
                "reproducible stratified sampling (~800 train / ~200 test). "
                "The original dataset is never modified."
            ),
        )
        st.session_state["use_balanced_subset"] = bool(use_balanced_subset)

        active_image_paths = info["image_paths"]
        if use_balanced_subset and info["total_images"] > DEFAULT_BALANCED_SUBSET_SIZE:
            active_image_paths = create_balanced_subset(
                info["image_paths"],
                target_total=DEFAULT_BALANCED_SUBSET_SIZE,
                random_state=int(random_seed),
            )
            subset_total = sum(len(v) for v in active_image_paths.values())
            st.info(
                f"Training subset active: **{subset_total:,}** images across "
                f"**{len(active_image_paths)}** classes "
                f"(original {info['total_images']:,}-image dataset remains untouched)."
            )
            with st.expander("View Reduced Subset Per-Class Sample Counts", expanded=False):
                sub_df = pd.DataFrame(
                    {
                        "Sign Class": sorted(active_image_paths.keys()),
                        "Subset Samples": [
                            len(active_image_paths[c]) for c in sorted(active_image_paths.keys())
                        ],
                    }
                )
                st.dataframe(sub_df, use_container_width=True, hide_index=True, height=260)

        if st.session_state["comparison_results"] is not None and not _comparison_is_current():
            st.warning("Settings changed — click **Run Comparison** to retrain.")

        if st.button("🚀 Run Comparison (Raw Pixels vs HOG vs HOG+Augmentation)", type="primary"):
            _reset_training()
            try:
                cache_key = (
                    st.session_state["dataset_signature"],
                    int(train_pct),
                    int(random_seed),
                    IMAGE_SIZE,
                    int(num_aug),
                    bool(use_balanced_subset),
                )
                cached = (
                    st.session_state.get("feature_cache")
                    if st.session_state.get("feature_cache_key") == cache_key
                    else None
                )

                progress_box = st.empty()
                progress_bar = st.progress(0.0)

                def _on_progress(msg: str, frac: float) -> None:
                    progress_box.info(msg)
                    progress_bar.progress(frac)

                try:
                    comp = run_model_comparison(
                        image_paths_dict=active_image_paths,
                        class_names=sorted(active_image_paths.keys()),
                        train_ratio=train_pct / 100.0,
                        random_state=int(random_seed),
                        image_size=IMAGE_SIZE,
                        n_estimators=N_ESTIMATORS,
                        max_depth=MAX_DEPTH,
                        num_augmentations=int(num_aug),
                        cached_features=cached,
                        progress_callback=_on_progress,
                    )
                finally:
                    progress_box.empty()
                    progress_bar.empty()

                is_reduced = use_balanced_subset and info["total_images"] > DEFAULT_BALANCED_SUBSET_SIZE
                comp["training_source"] = (
                    f"Reduced {sum(len(v) for v in active_image_paths.values()):,}-image balanced subset "
                    f"(sampled from {info['total_images']:,} images)"
                    if is_reduced
                    else f"Full uploaded/downloaded dataset ({info['total_images']:,} images)"
                )

                st.session_state["feature_cache"] = comp.get("feature_bundle")
                st.session_state["feature_cache_key"] = cache_key
                st.session_state["comparison_results"] = comp
                st.session_state["comparison_config"] = {
                    "dataset_signature": st.session_state["dataset_signature"],
                    "train_ratio_pct":   int(train_pct),
                    "random_seed":       int(random_seed),
                    "image_size":        IMAGE_SIZE,
                    "n_estimators":      N_ESTIMATORS,
                    "max_depth":         MAX_DEPTH,
                    "num_augmentations": int(num_aug),
                    "use_balanced_subset": bool(use_balanced_subset),
                }

                if comp.get("skipped_images", 0) > 0:
                    st.warning(f"Skipped {comp['skipped_images']} corrupt/unreadable image(s).")
                if comp.get("errors"):
                    for cfg, err in comp["errors"].items():
                        st.warning(f"Config {cfg} failed: {err}")

                st.success(
                    f"Comparison complete! "
                    f"{comp['orig_train_count']} training images, "
                    f"{comp['orig_test_count']} test images (same split for all models)."
                )

                # Auto-select best model
                best_key = comp["best_key"]
                st.session_state["selected_key"]    = best_key
                st.session_state["selected_result"] = comp["results"][best_key]
                st.info(
                    f"Best model auto-selected: **{comp['results'][best_key]['label']}** "
                    f"({comp['results'][best_key]['accuracy']*100:.2f}% accuracy). "
                    "You can change this in the **Results** section."
                )

            except ValueError as err:
                st.error(f"Training Error: {err}")
            except Exception as err:
                st.error(f"Unexpected error: {err}")

        elif _comparison_is_current():
            comp = st.session_state["comparison_results"]
            sel  = st.session_state["selected_result"]
            st.success(
                f"Models trained. Selected: **{sel['label']}** "
                f"({sel['accuracy']*100:.2f}% accuracy)"
            )


# ==============================================================================
# RESULTS
# ==============================================================================
elif page == "Results":
    st.header("Model Evaluation Results")

    comp = st.session_state.get("comparison_results")
    if not _comparison_is_current():
        if comp is not None:
            st.warning("Results are outdated — please retrain in **Train Model**.")
        else:
            st.info("No results yet — train the models in **Train Model** first.")
    else:
        # --- Comparison table ---
        st.subheader("Model Comparison (same test split for all)")
        training_source = comp.get(
            "training_source",
            "Pre-trained models (full 12,637-image official dataset)",
        )
        st.info(f"**Evaluation Source:** {training_source}")
        df_cmp = comp["comparison_df"]
        best_key = comp["best_key"]

        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

        st.caption(
            "All metrics are calculated from actual predictions on the **untouched test set**. "
            "No results were fabricated or hardcoded."
        )

        # --- Model selector ---
        st.subheader("Select Model for Prediction")
        config_labels = {k: v["label"] for k, v in comp["results"].items()}
        current_key = st.session_state.get("selected_key") or best_key

        chosen_key = st.radio(
            "Choose the model to use on the Prediction page:",
            options=list(config_labels.keys()),
            format_func=lambda k: (
                f"{'★ ' if k == best_key else ''}{config_labels[k]}  "
                f"— Accuracy: {comp['results'][k]['accuracy']*100:.2f}%"
            ),
            index=list(config_labels.keys()).index(current_key)
                  if current_key in config_labels else 0,
        )

        if st.button("✅ Use Selected Model for Prediction"):
            if comp["results"][chosen_key].get("model") is None:
                sw_box = st.empty()
                sw_bar = st.progress(0.0)
                try:
                    # Release any other loaded model before loading the new one
                    for k, entry in comp["results"].items():
                        if k != chosen_key:
                            entry["model"] = None
                    st.session_state["selected_result"] = None
                    gc.collect()

                    model_path = resolve_pretrained_asset_path(
                        chosen_key,
                        local_dir=os.path.dirname(os.path.abspath(__file__)),
                        progress_callback=lambda m, f: (
                            sw_box.info(m),
                            sw_bar.progress(0.90 * f),
                        ),
                    )
                    sw_box.info(f"Loading Model {chosen_key} into memory...")
                    sw_bar.progress(0.95)
                    _, _, expected_sha = PRETRAINED_SPLIT_ASSETS[chosen_key]
                    comp["results"][chosen_key]["model"] = load_single_pretrained_model(
                        model_path, expected_sha256=expected_sha
                    )
                    st.session_state["selected_key"]    = chosen_key
                    st.session_state["selected_result"] = comp["results"][chosen_key]
                    st.success(f"Model **{config_labels[chosen_key]}** is now active for prediction.")
                except MemoryError:
                    st.error(
                        f"Not enough memory to load Model {chosen_key} on this instance. "
                        "Try Model A or Model B instead."
                    )
                except Exception as err:
                    st.error(f"Failed to load Model {chosen_key}: {err}")
                finally:
                    sw_box.empty()
                    sw_bar.empty()
                    gc.collect()
            else:
                st.session_state["selected_key"]    = chosen_key
                st.session_state["selected_result"] = comp["results"][chosen_key]
                st.success(f"Model **{config_labels[chosen_key]}** is now active for prediction.")

        st.divider()

        # --- Detailed metrics for chosen model ---
        sel_key = st.session_state.get("selected_key") or best_key
        res = comp["results"].get(sel_key, comp["best_result"])

        st.subheader(f"Detailed Metrics — {res['label']}")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy",           f"{res['accuracy']*100:.2f}%")
        c2.metric("Precision (Macro)", f"{res['precision_macro']*100:.2f}%")
        c3.metric("Recall (Macro)",    f"{res['recall_macro']*100:.2f}%")
        c4.metric("F1-Score (Macro)",  f"{res['f1_macro']*100:.2f}%")
        c5.metric("Training Time",     f"{res['training_time_sec']} s")

        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Precision (Weighted)", f"{res['precision_weighted']*100:.2f}%")
        w2.metric("Recall (Weighted)",    f"{res['recall_weighted']*100:.2f}%")
        w3.metric("F1-Score (Weighted)",  f"{res['f1_weighted']*100:.2f}%")
        w4.metric("Test Samples",         f"{res['test_samples']:,}")

        with st.expander("What do these metrics mean?"):
            st.markdown(
                "- **Accuracy** – % of test images predicted correctly.\n"
                "- **Precision** – Out of all predictions for a class, how many were correct.\n"
                "- **Recall** – Out of all actual images of a class, how many were found.\n"
                "- **F1-score** – Harmonic mean of precision and recall.\n"
                "- **Macro** – Each class weighted equally (good when classes are balanced).\n"
                "- **Weighted** – Each class weighted by its sample count.\n"
                "- **Confusion Matrix** – Rows = actual sign, Columns = predicted sign. "
                "High diagonal = good; off-diagonal = mistakes."
            )

        st.subheader("Confusion Matrix")
        fig_cm = plot_confusion_matrix(res["confusion_matrix"], res["class_names"])
        st.pyplot(fig_cm)
        plt.close(fig_cm)

        st.subheader("Per-Class Classification Report")
        st.dataframe(res["report_df"], use_container_width=True)


# ==============================================================================
# PREDICTION
# ==============================================================================
elif page == "Prediction":
    st.header("Sign Language Prediction")

    if not _selected_model_is_current() or st.session_state["selected_result"].get("model") is None:
        if st.session_state.get("comparison_results") is not None:
            st.warning(
                "The model is outdated or no model has been selected. "
                "Go to **Results** to select a model, or **Train Model** to retrain."
            )
        else:
            st.info("Train and select a model in **Train Model** → **Results** first.")
    else:
        sel = st.session_state["selected_result"]
        feat_method = sel["feature_method"]
        img_size    = sel["image_size"]

        st.write(
            f"**Active model:** {sel['label']}  \n"
            f"**Feature method:** {'HOG (edge-based)' if feat_method == 'hog' else 'Raw pixels'}  \n"
            f"**Resolution:** {img_size[0]}×{img_size[1]}  \n"
            f"**Test accuracy:** {sel['accuracy']*100:.2f}%"
        )
        st.info(
            "Upload a sign image (`.jpg`, `.jpeg`, `.png`). "
            "The same preprocessing used at training time will be applied automatically."
        )
        st.caption(
            "⚠️ This model was trained on a specific dataset. Predictions on images "
            "that look significantly different (different background, lighting, hand size) "
            "may be less reliable."
        )

        uploaded_img = st.file_uploader(
            "Upload Sign Image", type=["jpg", "jpeg", "png"],
            key="prediction_uploader",
        )

        if uploaded_img is not None:
            try:
                pil_img, feat_vec = preprocess_single_uploaded_image(
                    uploaded_img, image_size=img_size, feature_method=feat_method
                )
                model = sel["model"]
                predicted_label, probs_df = predict_sign(model, feat_vec)

                confidence_pct = None
                if probs_df is not None and not probs_df.empty:
                    row = probs_df[probs_df["Sign Class"] == predicted_label]
                    if not row.empty:
                        confidence_pct = float(row.iloc[0]["Probability"]) * 100.0

                col_img, col_pred = st.columns([1, 1.5])
                with col_img:
                    st.subheader("Uploaded Image")
                    st.image(pil_img, caption=uploaded_img.name, width=260)

                with col_pred:
                    st.subheader("Prediction")
                    conf_html = (
                        f"<div style='margin-top:0.35rem;color:#334155;font-size:0.95rem;'>"
                        f"Confidence: <strong>{confidence_pct:.1f}%</strong></div>"
                        if confidence_pct is not None else ""
                    )
                    st.markdown(
                        f"""
                        <div class="prediction-box">
                            <div style="color:#475569;margin-bottom:0.3rem;">Predicted Sign</div>
                            <div class="prediction-letter">{predicted_label}</div>
                            {conf_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Confidence = fraction of Random Forest trees that voted for this class. "
                        "It is not a statistical guarantee of correctness."
                    )

                    if probs_df is not None:
                        st.write("**Top 5 Class Probabilities:**")
                        top5 = probs_df.head(5).copy()
                        top5["Probability (%)"] = (top5["Probability"] * 100).round(2)
                        st.dataframe(
                            top5[["Sign Class", "Probability (%)"]],
                            use_container_width=True, hide_index=True,
                        )

            except ValueError as err:
                st.error(f"Invalid Image: {err}")
            except Exception as err:
                st.error(f"Prediction failed: {err}")


# Populate sidebar Project Status after all page state updates have completed
_render_sidebar_status()
