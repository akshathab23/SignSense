# SignSense – Sign Language Recognition Using Machine Learning

## 1. Project Introduction
**SignSense** is a beginner-friendly Activity-Based Learning (ABL) web application built with **Python** and **Streamlit**. It lets you upload a real sign language image dataset, explore the dataset, preprocess images, train a **Random Forest Classifier** locally, evaluate its performance with real metrics and a confusion matrix, and test predictions on new sign images.

All Machine Learning operations run **100% locally** on your machine—no AI APIs, LLMs, cloud ML services, or pretrained models are used.

---

## 2. Project Objective
- Load a genuine sign language dataset (>1,000 images) downloaded from an external dataset repository.
- Automatically detect sign class folders and display dataset statistics and class distributions.
- Preprocess images in an explainable way (grayscale conversion, resizing, normalization, flattening).
- Train and evaluate a Scikit-learn Random Forest Classifier on a configurable train/test split.
- Visualize evaluation metrics (Accuracy, Precision, Recall, F1-score, Classification Report, Confusion Matrix).
- Predict sign language letters for newly uploaded images using the trained model.

---

## 3. Technologies Used
- **Python**
- **Streamlit** (Web interface)
- **Pandas** (Tabular data & classification reports)
- **NumPy** (Numerical feature arrays)
- **Scikit-learn** (Train-test split, Random Forest Classifier, evaluation metrics)
- **Pillow (PIL)** (Image reading, grayscale conversion, resizing)
- **Matplotlib & Seaborn** (Class distribution chart & confusion matrix heatmap)

---

## 4. Project Folder Structure
```text
SignSense/
├── app.py              # Main Streamlit website and UI sections
├── ml_model.py         # Random Forest training, evaluation, confusion matrix, prediction
├── data_utils.py       # Safe ZIP extraction, class folder detection, image preprocessing
├── requirements.txt    # Required Python libraries
└── README.md           # Project guide and instructions
```

---

## 5. External Dataset Download & ZIP Preparation
Download a real sign language dataset with **more than 1,000 genuine images**, such as:

- **SignAlphaSet – Mendeley Data**: [https://data.mendeley.com/datasets/8fmvr9m98w/2](https://data.mendeley.com/datasets/8fmvr9m98w/2)

### How to Prepare the ZIP
Make sure your `.zip` archive contains folders named after each sign class (for example `A/`, `B/`, `C/`, ...), where each folder holds `.jpg`, `.jpeg`, or `.png` images:

```text
dataset.zip
└── dataset/
    ├── A/
    │   ├── img1.jpg
    │   └── img2.jpg
    ├── B/
    │   ├── img1.jpg
    │   └── img2.jpg
    └── ...
```

Nested layouts such as `dataset/asl_dataset/A/` are also supported automatically.

---

## 6. Installation & Running the Website

Open a terminal inside the `SignSense` directory:

```bash
cd SignSense
```

### Install Required Libraries
```bash
pip install -r requirements.txt
```

### Run the Streamlit Website
```bash
streamlit run app.py
```

Your browser will open automatically (usually at `http://localhost:8501`).

---

## 7. How to Use the Website

1. **Home**: Read the project overview and workflow.
2. **Dataset**: Upload your `.zip` dataset. Inspect total images, number of classes, dataset size, class distribution bar chart, and sample images.
3. **Train Model**:
   - Adjust the **Training Set Percentage** slider (default: `80%` training / `20%` testing) and **Random Seed** (default: `42`).
   - Click **Train Model**.
4. **Results**:
   - View **Accuracy**, **Precision**, **Recall**, **F1-score**, **Training Time**, **Confusion Matrix**, and **Classification Report**.
5. **Prediction**:
   - Upload a single sign language image (`.jpg`, `.jpeg`, `.png`).
   - View the predicted sign class and the model's class probability scores.

---

## 8. Understanding the Evaluation Metrics
- **Accuracy**: The percentage of test images predicted correctly.
- **Precision**: How reliable the model's predictions are for a particular sign.
- **Recall**: How many actual samples of a particular sign the model correctly identifies.
- **F1-score**: A combined score (harmonic mean) balancing precision and recall.
- **Confusion Matrix**: A grid showing which signs the model predicts correctly (diagonal) and which signs it confuses with others.

---

## 9. How to Edit & Customize the Project
You can easily customize key settings without changing the core logic:

- **Website Title, Subtitle & Accent Colour**: Edit `APP_TITLE`, `APP_SUBTITLE`, and `PRIMARY_COLOR` at the top of `app.py`.
- **UI Labels & Section Text**: Edit the headings and text inside `app.py`.
- **Image Size**: Edit `DEFAULT_IMAGE_SIZE = (32, 32)` at the top of `data_utils.py`.
- **Random Forest Settings**: Edit `DEFAULT_N_ESTIMATORS`, `DEFAULT_MAX_DEPTH`, or `DEFAULT_RANDOM_STATE` at the top of `ml_model.py`.
