import importlib.util
import json
from pathlib import Path
import re
import time
from typing import Any

import joblib
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

BASE_DIR = Path(__file__).resolve().parent
MODELS_ROOT = BASE_DIR / "phishing_models"
METADATA_PATH = MODELS_ROOT / "metadata.json"
PREPROCESS_PATH = MODELS_ROOT / "preprocess.py"

_metadata: dict[str, Any] | None = None
_clean_body_fn = None
_tokenizer: DistilBertTokenizerFast | None = None
_distilbert_model: DistilBertForSequenceClassification | None = None
_sklearn_models: dict[str, Any] = {}
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_clean_body():
    global _clean_body_fn
    if _clean_body_fn is not None:
        return _clean_body_fn
    spec = importlib.util.spec_from_file_location("phishing_preprocess", PREPROCESS_PATH)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Unable to load preprocess.py at {PREPROCESS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _clean_body_fn = module.clean_body
    return _clean_body_fn


def get_metadata() -> dict[str, Any]:
    global _metadata
    if _metadata is None:
        if not METADATA_PATH.exists():
            raise FileNotFoundError(f"Model metadata not found at {METADATA_PATH}")
        _metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return _metadata


def load_models() -> None:
    """Load DistilBERT, TF-IDF + Logistic Regression, and TF-IDF + Naive Bayes from phishing_models/."""
    global _tokenizer, _distilbert_model
    meta = get_metadata()
    _load_clean_body()

    if _tokenizer is None or _distilbert_model is None:
        db_cfg = meta["models"]["distilbert"]
        db_dir = MODELS_ROOT / db_cfg["path"]
        if not (db_dir / "config.json").exists():
            raise FileNotFoundError(f"DistilBERT weights missing at {db_dir}")
        _tokenizer = DistilBertTokenizerFast.from_pretrained(str(db_dir), local_files_only=True)
        _distilbert_model = DistilBertForSequenceClassification.from_pretrained(
            str(db_dir), local_files_only=True
        ).to(_device)
        _distilbert_model.eval()

    for key in ("tfidf_logreg", "tfidf_nb"):
        if key not in _sklearn_models:
            artifact_path = MODELS_ROOT / meta["models"][key]["path"]
            if not artifact_path.exists():
                raise FileNotFoundError(f"Model artifact missing at {artifact_path}")
            _sklearn_models[key] = joblib.load(artifact_path)


def preprocess_email(text: str) -> str:
    """Clean and truncate raw email text identically to the notebook training pipeline."""
    meta = get_metadata()
    clean_body = _load_clean_body()
    max_chars = int(meta.get("max_chars", 20_000))
    return clean_body(text)[:max_chars]


def extract_email_signals(text: str) -> dict[str, int]:
    """Extract lightweight lexical signals from the raw email text for display."""
    urls = re.findall(r"https?://\S+|www\.\S+", text, flags=re.IGNORECASE)
    emails = re.findall(r"[\w.\-]+@[\w.\-]+\.\w+", text)
    words = text.split()
    return {
        "char_count": len(text),
        "word_count": len(words),
        "url_count": len(urls),
        "email_count": len(emails),
    }


def _risk_level(phishing_prob: float) -> str:
    if phishing_prob >= 0.85:
        return "High Risk"
    if phishing_prob >= 0.50:
        return "Elevated Risk"
    if phishing_prob >= 0.20:
        return "Low Risk"
    return "Safe"


def _build_entry(
    key: str,
    display: str,
    family: str,
    phishing_prob: float,
    non_phishing_prob: float,
    threshold: float,
    inference_ms: float,
    benchmark_accuracy: float,
) -> dict[str, Any]:
    predicted_label = 1 if phishing_prob >= threshold else 0
    predicted_class = "Phishing" if predicted_label == 1 else "Non-Phishing"
    confidence = max(phishing_prob, non_phishing_prob)
    return {
        "key": key,
        "display": display,
        "family": family,
        "predicted_label": predicted_label,
        "predicted_class": predicted_class,
        "phishing_probability": phishing_prob,
        "non_phishing_probability": non_phishing_prob,
        "confidence": confidence,
        "risk_level": _risk_level(phishing_prob),
        "inference_ms": round(inference_ms, 2),
        "benchmark_accuracy": benchmark_accuracy,
        "is_best": False,
    }


def predict_all_models(text: str) -> dict[str, Any]:
    """Run all 3 saved models on the email and highlight the highest-confidence prediction."""
    load_models()
    meta = get_metadata()
    processed = preprocess_email(text)
    if not processed:
        raise ValueError("Email text cannot be empty after cleaning.")

    max_len = int(meta.get("max_len", 256))
    threshold = float(meta.get("threshold", 0.5))
    models_meta = meta["models"]

    total_start = time.perf_counter()
    results: list[dict[str, Any]] = []

    # 1. DistilBERT
    assert _tokenizer is not None and _distilbert_model is not None
    t0 = time.perf_counter()
    encoded = _tokenizer(
        processed,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(_device)
    attention_mask = encoded["attention_mask"].to(_device)
    with torch.no_grad():
        outputs = _distilbert_model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=1)[0]
    db_ms = (time.perf_counter() - t0) * 1000
    results.append(
        _build_entry(
            key="distilbert",
            display=models_meta["distilbert"]["display"],
            family="Transformer (Neural)",
            phishing_prob=float(probs[1].item()),
            non_phishing_prob=float(probs[0].item()),
            threshold=threshold,
            inference_ms=db_ms,
            benchmark_accuracy=float(models_meta["distilbert"]["test_metrics"]["Accuracy"]),
        )
    )

    # 2 & 3. Classical TF-IDF models
    sklearn_families = {
        "tfidf_logreg": "Linear TF-IDF (C=50)",
        "tfidf_nb": "Multinomial NB (alpha=0.01)",
    }
    for key in ("tfidf_logreg", "tfidf_nb"):
        pipe = _sklearn_models[key]
        t_sk = time.perf_counter()
        proba = pipe.predict_proba([processed])[0]
        sk_ms = (time.perf_counter() - t_sk) * 1000
        results.append(
            _build_entry(
                key=key,
                display=models_meta[key]["display"],
                family=sklearn_families[key],
                phishing_prob=float(proba[1]),
                non_phishing_prob=float(proba[0]),
                threshold=threshold,
                inference_ms=sk_ms,
                benchmark_accuracy=float(models_meta[key]["test_metrics"]["Accuracy"]),
            )
        )

    total_ms = round((time.perf_counter() - total_start) * 1000, 2)

    # Highlight the model with the highest confidence score
    best_idx = max(range(len(results)), key=lambda idx: results[idx]["confidence"])
    results[best_idx]["is_best"] = True
    best_result = results[best_idx]

    phish_votes = sum(1 for r in results if r["predicted_label"] == 1)
    safe_votes = len(results) - phish_votes
    if phish_votes == 3:
        consensus = "Unanimous Phishing (3/3 models)"
    elif safe_votes == 3:
        consensus = "Unanimous Non-Phishing (3/3 models)"
    elif phish_votes > safe_votes:
        consensus = f"Majority Phishing ({phish_votes}/3 models)"
    else:
        consensus = f"Majority Non-Phishing ({safe_votes}/3 models)"

    return {
        "best_result": best_result,
        "all_results": results,
        "consensus": consensus,
        "phish_votes": phish_votes,
        "safe_votes": safe_votes,
        "total_inference_ms": total_ms,
        "cleaned_preview": processed[:280] + ("..." if len(processed) > 280 else ""),
        "signals": extract_email_signals(text),
    }
