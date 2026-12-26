# PulmoScan AI — COVID-19 Chest X-Ray Classifier

A full-stack machine learning web application featuring a custom dark/light **radiology lightbox frontend** connected to a **Flask REST API** powered by **StandardScaler + PCA (100 components) + BaggingClassifier (100× RBF SVC)**.

> **Medical Disclaimer:** This project is an educational and research prototype only. It is **not** a certified medical device and must not be used for clinical diagnosis or treatment decisions.

---

## Features

- **Analyze Scan:** Drag-and-drop, browse, or paste (`Ctrl+V`) PNG/JPG/JPEG chest radiographs, or click one of the bundled held-out demo samples for instant testing.
- **Interactive Radiology Lightbox:** Switch between **Original**, **64×64 Grayscale Input**, **PCA Reconstruction (100 PCs)**, **Residual Error Heatmap**, and **Side-by-Side** comparison — plus display-only **Brightness**, **Contrast**, and **Invert** sliders.
- **Real-Time Ensemble Diagnostics:** Animated radial vote-share gauge, class probability bars, **100-SVC decision margin histogram**, 32-bin pixel intensity histogram, **top-12 PCA component activations**, inference latency, and single-scan JSON/CSV export.
- **Batch Screening Queue:** Upload multiple radiographs at once, run sequential API classification with live progress and cancel support, inspect any result, and export a consolidated CSV report.
- **Model Insights & Transparency:** Interactive **Actual × Predicted Confusion Matrix**, classification report, live **PCA explained variance scree curve** computed directly from `pca.pkl`, and methodological improvement notes comparing against the original notebook.
- **Pipeline & API Explorer:** Visual inference pipeline, REST API reference, live `/api/health` tester, and copy-ready run/deploy commands.
- **Ready for GitHub & Cloud Deployment:** Includes `requirements.txt`, `.gitignore`, `Procfile`, `render.yaml`, and `Dockerfile`.

---

## Model Performance (Leak-Free Held-Out Split)

Trained via `train.py` on **6,292 chest X-ray images** (`3,282` COVID-19, `3,010` Non-COVID) using a **stratified 80/20 split** (`5,033` train / `1,259` test), fitting `StandardScaler` and `PCA(n_components=100)` **strictly on the training set**:

| Metric | Value |
| :--- | :---: |
| **Test Accuracy** | **88.56%** |
| **ROC-AUC (vote share)** | **0.9550** |
| **COVID-19 Precision / Recall / F1** | 87% / **92%** / 89% |
| **Non-COVID Precision / Recall / F1** | **91%** / 85% / 88% |
| **PCA Explained Variance (100 PCs)** | **94.08%** |

**Confusion Matrix** (`rows = Actual`, `cols = Predicted`):

| | Pred: COVID-19 | Pred: Non-COVID |
| :--- | :---: | :---: |
| **Actual: COVID-19** | **605** (TP) | 52 (FN) |
| **Actual: Non-COVID** | 92 (FP) | **510** (TN) |

### Improvements over the Original Notebook (`covid 19 X-ray -final.ipynb`)
1. **Leak-free preprocessing:** Original notebook fitted `StandardScaler` and `PCA` on all 6,292 images before `train_test_split`. `train.py` splits first and fits transforms on training data only.
2. **Corrected metric ordering:** Original notebook called `classification_report(bag_pred, y_test)` and `confusion_matrix(bag_pred, y_test)` with swapped arguments. Both `train.py` and the UI use standard `(y_true, y_pred)` orientation.
3. **Fast single-request inference:** `app.py` sets `bag.n_jobs = 1` in memory after loading so API requests do not spawn 12 Loky worker processes per image.

---

## Project Structure

```text
covid19-xray-app/
├── app.py                     # Flask backend REST API + static frontend server
├── train.py                   # Leak-free training script & sample exporter
├── requirements.txt           # Python dependencies
├── Procfile                   # Gunicorn entrypoint (Heroku / Railway / Render)
├── render.yaml                # One-click Render deployment blueprint
├── Dockerfile                 # Containerized deployment (Docker / HF Spaces)
├── .gitignore                 # Excludes caches, venvs, and raw image datasets
├── picklescovid19/
│   ├── scale.pkl              # Fitted StandardScaler (0.09 MB)
│   ├── pca.pkl                # Fitted PCA(100) (1.58 MB)
│   ├── bag.pkl                # Fitted BaggingClassifier(100× SVC) (81.25 MB)
│   └── model_metadata.json    # Real evaluation metrics & PCA variance curve
├── templates/
│   └── index.html             # Custom radiology lightbox UI
└── static/
    ├── styles.css             # Dark/light clinical theme system
    ├── app.js                 # Frontend logic, SVG charts & API client
    └── samples/               # 4 held-out demo X-rays for quick testing
```

---

## Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Retrain the model on your local dataset
python train.py --data-dir "path/to/covid 2"

# 3. Start the Flask backend + frontend
python app.py
```

Open **http://127.0.0.1:8000** in your browser.

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Model load state, artifact sizes, PCA summary, runtime versions |
| `GET` | `/api/metrics` | Full evaluation metrics, confusion matrix, and PCA scree curve |
| `GET` | `/api/samples` | List bundled demo chest X-ray images |
| `POST` | `/api/predict` | Classify an uploaded image (`multipart/form-data` `file` or JSON `image_base64`) |
| `POST` | `/api/predict-sample` | Run inference on a bundled sample by filename |
| `POST` | `/api/reload` | Reload `.pkl` artifacts from disk |

---

## Publish to GitHub

```bash
git init
git add .
git commit -m "Initial commit: PulmoScan AI COVID-19 X-ray Classifier"
git branch -M main
git remote add origin https://github.com/<your-username>/covid19-xray-app.git
git push -u origin main
```

> **Note on `bag.pkl` (81.25 MB):** It is below GitHub's 100 MB per-file hard limit, so standard `git push` works. Because GitHub displays a warning for files above 50 MB, you can optionally track `.pkl` files with **Git LFS**:
> ```bash
> git lfs install
> git lfs track "*.pkl"
> git add .gitattributes
> ```

---

## Author & Contact

**Hammad Fakhar**

- **Gmail:** [hammadfakharkhan@gmail.com](mailto:hammadfakharkhan@gmail.com)
- **LinkedIn:** [linkedin.com/in/hammad-fakhar-631bb7328](https://www.linkedin.com/in/hammad-fakhar-631bb7328/)
