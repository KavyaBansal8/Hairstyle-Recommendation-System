# Hairstyle Recommendation System

A computer-vision + machine-learning web app that detects a person's **face shape** from a photo and recommends, previews, and overlays suitable hairstyles. Built with dlib facial landmarks, a PCA + SVM classifier, and a Streamlit interface.

The model classifies faces into five shapes: **oval, round, square, heart, and oblong**.

---

## Features

- **Face-shape classification** from a single uploaded photo
- **68-point facial landmark detection** (dlib) plus a custom hairline point
- **Geometric feature descriptor** — distance ratios and jawline angles that are scale/rotation tolerant
- **Hairstyle overlay** — recommended hairstyles rendered onto the user's face, aligned to the detected hairline
- **Similar-face retrieval** — KNN surfaces the most similar faces of the same shape from the dataset
- **Interactive UI** built with Streamlit

---

## How it works

```
Uploaded image
      │
      ▼
Preprocess (grayscale + histogram equalization)
      │
      ▼
Detect face + 68 landmarks (dlib)  ──►  Add 68th "hairline" point
      │
      ▼
Compute geometric feature vector (F1–F19)
      │
      ▼
StandardScaler ──► PCA ──► SVM (RBF)  ──►  Predicted face shape
      │
      ├──►  Overlay recommended hairstyles for that shape
      └──►  KNN: retrieve most similar faces from the dataset
```

**Feature vector (19 features):**
- `F1` – face height : face width ratio
- `F2` – jaw width : face width ratio
- `F3` – chin-to-mouth : jaw-width ratio
- `F4–F19` – angles between the chin point and the 16 jawline boundary points

---

## Tech stack

| Area | Tools |
|------|-------|
| Language | Python 3.13 |
| Computer vision | OpenCV, dlib |
| Machine learning | scikit-learn (SVM, PCA, KNN, Random Forest) |
| Data | pandas, NumPy |
| Web UI | Streamlit |

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/KavyaBansal8/Hairstyle-Recommendation-System.git
cd Hairstyle-Recommendation-System

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** `dlib` requires CMake and a C++ build toolchain to compile. On Windows, installing a prebuilt wheel is usually easiest.

---

## Usage

```bash
streamlit run app.py
```

This opens the app at `http://localhost:8501`. Upload a clear, front-facing photo (JPG/PNG); the app returns the predicted face shape, recommended hairstyle overlays, and similar faces from the dataset.

---

## Project structure

```
.
├── app.py                          # Streamlit web app (main entry point)
├── main.py                         # CLI/debug variant (OpenCV windows)
├── requirements.txt
│
├── shape_predictor_68_face_landmarks.dat   # dlib 68-point landmark model
├── scaler.pkl                      # StandardScaler
├── pca.pkl                         # PCA transform
├── svm_rbf_best.pkl                # Trained SVM (RBF) classifier
├── features_dataset.csv            # Precomputed feature vectors + labels
│
├── ML_part_*.py                    # Model training/experiment scripts
│                                   #   (SVM linear/rbf/poly, RF, KNN; with & without PCA)
├── PCA_analysis.py                 # PCA component analysis
│
├── hair_extraction.py              # Hairstyle/hair-region extraction experiments
├── hair_overlaying*.py             # Hairstyle overlay experiments
├── clahe.py, extract.py            # Preprocessing experiments
│
├── combined_dataset/               # Face images used for KNN similarity
├── hair_suggestions_extracted_*/   # Per-shape hairstyle images + parameter CSVs
└── reference papers/               # Background literature
```

`app.py` is the deployed application. The `ML_part_*.py` files are the offline training/evaluation scripts used to build the saved models; the `hair_*` and `extract`/`clahe` scripts are standalone preprocessing experiments.

---

## Models explored

The classifier shipped in the app is an **SVM with an RBF kernel** (trained on PCA-reduced features), selected after comparing several models offline:

- SVM — linear, RBF, and polynomial kernels
- Random Forest
- K-Nearest Neighbors

Each was evaluated with and without PCA (see the `ML_part_*.py` scripts).

---

## Face shapes

| Shape | Characteristic |
|-------|----------------|
| Oval | Balanced proportions, gently rounded; slightly longer than wide |
| Round | Width ≈ height, soft curves, fuller cheeks |
| Square | Strong, angular jaw; forehead and jaw similar width |
| Heart | Wider forehead tapering to a narrower, pointed chin |
| Oblong | Noticeably longer than wide — an elongated oval |

---

## License

This project was developed for educational purposes as a Computer Vision & Machine Learning project.
