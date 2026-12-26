"""
PulmoScan AI — Flask Backend for COVID-19 Chest X-Ray Classification.

Author: Hammad Fakhar
Email:  hammadfakharkhan@gmail.com
LinkedIn: https://www.linkedin.com/in/hammad-fakhar-631bb7328/
"""

from __future__ import annotations

import base64
import io
import json
import os
import pickle
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("COVID_MODEL_DIR", BASE_DIR / "picklescovid19"))
SAMPLES_DIR = BASE_DIR / "static" / "samples"
IMAGE_SIZE = (64, 64)
MAX_UPLOAD_BYTES = 12 * 1024 * 1024  # 12 MB
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg"}

REQUIRED_ARTIFACTS = ("scale.pkl", "pca.pkl", "bag.pkl")

AUTHOR_INFO = {
    "name": "Hammad Fakhar",
    "email": "hammadfakharkhan@gmail.com",
    "linkedin": "https://www.linkedin.com/in/hammad-fakhar-631bb7328/",
}

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


class ModelBundle:
    """Thread-safe container for StandardScaler, PCA, BaggingClassifier(SVC), and metadata."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self.loaded = False
        self.error: str | None = None
        self.warnings: list[str] = []
        self.scale: Any = None
        self.pca: Any = None
        self.bag: Any = None
        self.metadata: dict[str, Any] = {}
        self.classes: list[str] = ["covid", "non_covid"]
        self.covid_index: int = 0
        self.load()

    def artifact_status(self) -> dict[str, dict[str, Any]]:
        status: dict[str, dict[str, Any]] = {}
        for name in REQUIRED_ARTIFACTS:
            path = self.model_dir / name
            exists = path.is_file()
            size_mb = round(path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
            status[name] = {
                "exists": exists,
                "size_mb": size_mb,
            }
        return status

    def load(self) -> None:
        with self._lock:
            self.loaded = False
            self.error = None
            self.warnings = []
            self.scale = None
            self.pca = None
            self.bag = None
            self.metadata = {}

            meta_path = self.model_dir / "model_metadata.json"
            if meta_path.is_file():
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        self.metadata = json.load(f)
                except Exception as exc:
                    self.warnings.append(f"Could not read model_metadata.json: {exc}")

            missing = [n for n in REQUIRED_ARTIFACTS if not (self.model_dir / n).is_file()]
            if missing:
                self.error = (
                    f"Missing model artifact(s) in {self.model_dir.name}/: {', '.join(missing)}. "
                    "Run train.py or copy your notebook's pickle files into picklescovid19/."
                )
                return

            try:
                with open(self.model_dir / "scale.pkl", "rb") as f:
                    scale = pickle.load(f)
                with open(self.model_dir / "pca.pkl", "rb") as f:
                    pca = pickle.load(f)
                with open(self.model_dir / "bag.pkl", "rb") as f:
                    bag = pickle.load(f)

                # Disable multiprocessing for single-image online inference so requests
                # don't spawn 12 Loky worker processes per upload.
                if hasattr(bag, "n_jobs"):
                    bag.n_jobs = 1
                if hasattr(bag, "verbose"):
                    bag.verbose = 0

                classes = [str(c) for c in getattr(bag, "classes_", ["covid", "non_covid"])]
                covid_idx = classes.index("covid") if "covid" in classes else 0

                trained_sk = self.metadata.get("sklearn_version")
                if trained_sk and trained_sk != sklearn.__version__:
                    self.warnings.append(
                        f"Model trained with scikit-learn {trained_sk}; running with {sklearn.__version__}."
                    )

                self.scale = scale
                self.pca = pca
                self.bag = bag
                self.classes = classes
                self.covid_index = covid_idx
                self.loaded = True
            except Exception as exc:
                self.error = f"Failed to load model artifacts: {exc}"


bundle = ModelBundle(MODEL_DIR)


def _encode_png_data_url(arr_2d_or_3d: np.ndarray, mode: str = "L") -> str:
    clipped = np.clip(np.rint(arr_2d_or_3d), 0, 255).astype(np.uint8)
    img = Image.fromarray(clipped, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_residual_heatmap(residual_abs: np.ndarray) -> str:
    """Map absolute PCA reconstruction error (64x64) to a clinical cyan→amber→rose RGB heatmap."""
    p98 = float(np.percentile(residual_abs, 98))
    norm = np.clip(residual_abs / max(p98, 1e-6), 0.0, 1.0)

    # 3-stop clinical colormap: deep navy -> cyan -> amber -> rose
    r = np.interp(norm, [0.0, 0.35, 0.72, 1.0], [10, 14, 245, 244])
    g = np.interp(norm, [0.0, 0.35, 0.72, 1.0], [18, 182, 158, 63])
    b = np.interp(norm, [0.0, 0.35, 0.72, 1.0], [34, 212, 11, 94])
    rgb = np.stack([r, g, b], axis=-1)
    return _encode_png_data_url(rgb, mode="RGB")


def _compute_pixel_stats(gray_arr: np.ndarray) -> dict[str, Any]:
    flat = gray_arr.astype(np.float32).flatten()
    hist_counts, _ = np.histogram(flat, bins=32, range=(0, 256))
    return {
        "bins": [int(c) for c in hist_counts],
        "mean": round(float(np.mean(flat)), 2),
        "std": round(float(np.std(flat)), 2),
        "min": int(np.min(flat)),
        "max": int(np.max(flat)),
        "median": round(float(np.median(flat)), 2),
    }


def _compute_ensemble_margins(X_pca: np.ndarray) -> dict[str, Any]:
    """Compute per-estimator SVC decision margins oriented so positive => COVID-19."""
    estimators = getattr(bundle.bag, "estimators_", [])
    features_list = getattr(bundle.bag, "estimators_features_", None)
    if not estimators:
        return {"available": False}

    # For binary SVC, decision_function is positive for classes_[1].
    # Flip sign if 'covid' is classes_[0] so positive always means COVID-19 evidence.
    sign = 1.0 if bundle.covid_index == 1 else -1.0
    margins: list[float] = []
    covid_votes = 0

    for idx, est in enumerate(estimators):
        if features_list is not None and idx < len(features_list):
            Xi = X_pca[:, features_list[idx]]
        else:
            Xi = X_pca
        try:
            score = float(est.decision_function(Xi)[0]) * sign
            margins.append(score)
            if score >= 0.0:
                covid_votes += 1
        except Exception:
            continue

    if not margins:
        return {"available": False}

    arr = np.array(margins, dtype=np.float32)
    abs_max = max(float(np.max(np.abs(arr))), 1.5)
    edges = np.linspace(-abs_max, abs_max, 21)
    counts, _ = np.histogram(arr, bins=edges)

    return {
        "available": True,
        "count": len(margins),
        "covid_votes_from_margin": covid_votes,
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "histogram": [
            {
                "x0": round(float(edges[i]), 3),
                "x1": round(float(edges[i + 1]), 3),
                "mid": round(float((edges[i] + edges[i + 1]) / 2.0), 3),
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ],
    }


def _run_inference(image_bytes: bytes, filename: str) -> dict[str, Any]:
    t_start = time.perf_counter()

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        orig_w, orig_h = raw_img.size
        orig_mode = raw_img.mode
        img = ImageOps.exif_transpose(raw_img).convert("L")
        img_64 = img.resize(IMAGE_SIZE)
        gray_64 = np.array(img_64, dtype=np.float32)

    pixel_stats = _compute_pixel_stats(gray_64)
    grayscale_64_url = _encode_png_data_url(gray_64, mode="L")

    if not bundle.loaded:
        return {
            "ready": False,
            "filename": filename,
            "image_info": {"width": orig_w, "height": orig_h, "mode": orig_mode},
            "grayscale_64_base64": grayscale_64_url,
            "pixel_stats": pixel_stats,
            "error": bundle.error,
        }

    flat = gray_64.flatten().reshape(1, -1)
    X_scaled = bundle.scale.transform(flat)
    X_pca = bundle.pca.transform(X_scaled)

    # Hard-vote ensemble probabilities across all 100 base SVC estimators
    proba_row = bundle.bag.predict_proba(X_pca)[0]
    prob_map = {cls: float(proba_row[i]) for i, cls in enumerate(bundle.classes)}
    p_covid = prob_map.get("covid", 0.0)
    p_non_covid = prob_map.get("non_covid", max(0.0, 1.0 - p_covid))

    n_est = len(getattr(bundle.bag, "estimators_", [])) or int(
        bundle.metadata.get("n_estimators", 100)
    )
    covid_votes = int(round(p_covid * n_est))
    non_covid_votes = n_est - covid_votes

    pred_class = "covid" if p_covid >= p_non_covid else "non_covid"
    confidence = p_covid if pred_class == "covid" else p_non_covid

    # Reconstruct the 64x64 image from the 100 principal components
    X_recon_scaled = bundle.pca.inverse_transform(X_pca)
    X_recon = bundle.scale.inverse_transform(X_recon_scaled).reshape(IMAGE_SIZE)
    recon_url = _encode_png_data_url(X_recon, mode="L")

    residual_abs = np.abs(gray_64 - X_recon)
    heatmap_url = _build_residual_heatmap(residual_abs)
    recon_rmse = float(np.sqrt(np.mean((gray_64 - X_recon) ** 2)))

    # Top 12 PCA components by absolute activation magnitude
    pca_vec = X_pca[0]
    evr = getattr(bundle.pca, "explained_variance_ratio_", None)
    top_idx = np.argsort(np.abs(pca_vec))[::-1][:12]
    top_components = [
        {
            "component": f"PC{int(i) + 1}",
            "index": int(i),
            "activation": round(float(pca_vec[i]), 3),
            "explained_variance_pct": round(float(evr[i] * 100.0), 2) if evr is not None else 0.0,
        }
        for i in top_idx
    ]

    margins = _compute_ensemble_margins(X_pca)
    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    return {
        "ready": True,
        "filename": filename,
        "image_info": {"width": orig_w, "height": orig_h, "mode": orig_mode},
        "prediction": pred_class,
        "label": "COVID-19 Detected" if pred_class == "covid" else "Non-COVID / Normal",
        "risk_level": (
            "High"
            if pred_class == "covid" and confidence >= 0.75
            else "Moderate"
            if pred_class == "covid"
            else "Low"
        ),
        "confidence": round(confidence, 4),
        "probabilities": {
            "covid": round(p_covid, 4),
            "non_covid": round(p_non_covid, 4),
        },
        "votes": {
            "covid": covid_votes,
            "non_covid": non_covid_votes,
            "total": n_est,
        },
        "decision_margins": margins,
        "grayscale_64_base64": grayscale_64_url,
        "pca_reconstruction_base64": recon_url,
        "residual_heatmap_base64": heatmap_url,
        "reconstruction_rmse": round(recon_rmse, 2),
        "pixel_stats": pixel_stats,
        "top_pca_components": top_components,
        "latency_ms": latency_ms,
        "disclaimer": (
            "Research and educational prototype only. Do not use for clinical diagnosis or treatment decisions."
        ),
    }


def _decode_base64_image(data_url: str) -> bytes:
    if "," in data_url and data_url.strip().startswith("data:"):
        data_url = data_url.split(",", 1)[1]
    return base64.b64decode(data_url, validate=True)


def _list_samples() -> list[dict[str, Any]]:
    meta_samples = {
        s["filename"]: s for s in bundle.metadata.get("samples", []) if isinstance(s, dict) and "filename" in s
    }
    if not SAMPLES_DIR.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(SAMPLES_DIR.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        info = meta_samples.get(path.name, {})
        true_lbl = info.get("true_label") or ("covid" if "covid" in path.name.lower() else "non_covid")
        out.append(
            {
                "filename": path.name,
                "display_name": info.get(
                    "display_name",
                    path.stem.replace("_", " ").title(),
                ),
                "true_label": true_lbl,
                "url": url_for("static", filename=f"samples/{path.name}"),
            }
        )
    return out


@app.after_request
def _add_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.errorhandler(413)
def _too_large(_err):
    return jsonify({"error": "Image file exceeds the 12 MB upload limit."}), 413


@app.route("/")
def index():
    return render_template("index.html", author=AUTHOR_INFO)


@app.route("/api/health", methods=["GET"])
def api_health():
    evr = getattr(bundle.pca, "explained_variance_ratio_", None)
    return jsonify(
        {
            "status": "ready" if bundle.loaded else "missing_artifacts",
            "model_loaded": bundle.loaded,
            "error": bundle.error,
            "warnings": bundle.warnings,
            "artifacts": bundle.artifact_status(),
            "runtime": {
                "sklearn_version": sklearn.__version__,
                "numpy_version": np.__version__,
                "pca_components": int(getattr(bundle.pca, "n_components_", 0)) if bundle.loaded else 0,
                "pca_explained_variance_pct": (
                    round(float(np.sum(evr) * 100.0), 2) if evr is not None else None
                ),
                "n_estimators": len(getattr(bundle.bag, "estimators_", [])) if bundle.loaded else 0,
                "classes": bundle.classes if bundle.loaded else [],
                "image_size": list(IMAGE_SIZE),
            },
            "author": AUTHOR_INFO,
        }
    )


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    if bundle.metadata:
        payload = dict(bundle.metadata)
    else:
        payload = {
            "model_name": "BaggingClassifier (100× RBF SVC) + PCA (100 PCs)",
            "leak_free_split": False,
            "metrics": None,
            "notebook_baseline": {
                "source_notebook": "covid 19 X-ray -final.ipynb",
                "accuracy": 0.888006,
                "confusion_matrix_corrected": [[602, 54], [87, 516]],
                "covid_support": 656,
                "non_covid_support": 603,
            },
        }
    # Always attach live PCA curve if loaded
    if bundle.loaded and hasattr(bundle.pca, "explained_variance_ratio_"):
        payload["pca_explained_variance_ratio"] = [
            round(float(v), 6) for v in bundle.pca.explained_variance_ratio_
        ]
        payload["pca_explained_variance_total"] = round(
            float(np.sum(bundle.pca.explained_variance_ratio_)), 6
        )
    payload["model_loaded"] = bundle.loaded
    payload["author"] = AUTHOR_INFO
    return jsonify(payload)


@app.route("/api/samples", methods=["GET"])
def api_samples():
    return jsonify({"samples": _list_samples()})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    filename = "uploaded_xray.png"
    image_bytes: bytes | None = None

    if request.files and "file" in request.files:
        file_obj = request.files["file"]
        filename = os.path.basename(file_obj.filename or filename)
        ext = Path(filename).suffix.lower()
        if ext and ext not in SUPPORTED_EXTS:
            return jsonify({"error": f"Unsupported file type '{ext}'. Upload PNG, JPG, or JPEG."}), 400
        image_bytes = file_obj.read()
    else:
        data = request.get_json(silent=True) or {}
        b64 = data.get("image_base64")
        if data.get("filename"):
            filename = os.path.basename(str(data["filename"]))
        if b64:
            try:
                image_bytes = _decode_base64_image(str(b64))
            except Exception:
                return jsonify({"error": "Invalid base64 image payload."}), 400

    if not image_bytes:
        return jsonify({"error": "No image provided. Send a multipart 'file' or JSON 'image_base64'."}), 400

    try:
        result = _run_inference(image_bytes, filename)
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Could not decode image. Please upload a valid PNG or JPEG chest X-ray."}), 400
    except Exception as exc:
        return jsonify({"error": f"Inference failed: {exc}"}), 500

    status_code = 200 if result.get("ready") else 503
    return jsonify(result), status_code


@app.route("/api/predict-sample", methods=["POST"])
def api_predict_sample():
    data = request.get_json(silent=True) or {}
    requested = os.path.basename(str(data.get("filename", "")))
    if not requested:
        return jsonify({"error": "Missing sample filename."}), 400

    allowed = {s["filename"]: s for s in _list_samples()}
    if requested not in allowed:
        return jsonify({"error": "Sample not found."}), 404

    sample_path = SAMPLES_DIR / requested
    image_bytes = sample_path.read_bytes()
    result = _run_inference(image_bytes, requested)
    result["true_label"] = allowed[requested]["true_label"]
    result["sample_display_name"] = allowed[requested]["display_name"]
    result["sample_url"] = allowed[requested]["url"]
    status_code = 200 if result.get("ready") else 503
    return jsonify(result), status_code


@app.route("/api/reload", methods=["POST"])
def api_reload():
    bundle.load()
    return jsonify(
        {
            "model_loaded": bundle.loaded,
            "error": bundle.error,
            "warnings": bundle.warnings,
            "artifacts": bundle.artifact_status(),
        }
    ), (200 if bundle.loaded else 503)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"Starting PulmoScan AI on http://127.0.0.1:{port} (model_loaded={bundle.loaded})")
    app.run(host="0.0.0.0", port=port, debug=debug)
