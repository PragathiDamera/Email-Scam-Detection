from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import secrets
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from auth import get_current_user, hash_password, verify_password
from database import (
    clear_user_history,
    create_user,
    delete_history_entry,
    get_user_by_identifier,
    get_user_history,
    get_user_history_stats,
    init_db,
    save_prediction,
)
from predictor import load_models, predict_all_models

BASE_DIR = Path(__file__).resolve().parent
SECRET_FILE = BASE_DIR / ".session_secret"


def get_or_create_secret_key() -> str:
    env_secret = os.environ.get("ESD_SECRET_KEY")
    if env_secret:
        return env_secret
    if SECRET_FILE.exists():
        return SECRET_FILE.read_text(encoding="utf-8").strip()
    generated = secrets.token_hex(32)
    SECRET_FILE.write_text(generated, encoding="utf-8")
    return generated


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    load_models()
    yield


app = FastAPI(
    title="ShieldMail AI — Multi-Model Phishing Email Detection",
    description="Comparative DistilBERT, TF-IDF + Logistic Regression, and TF-IDF + Naive Bayes phishing email detection platform",
    lifespan=lifespan,
)
app.add_middleware(
    SessionMiddleware,
    secret_key=get_or_create_secret_key(),
    session_cookie="esd_session",
    same_site="lax",
    https_only=False,
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.mount("/plots", StaticFiles(directory=str(BASE_DIR / "plots")), name="plots")

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

SAMPLE_EMAILS = {
    "phishing_bank": (
        "Dear People's Bank Client, For your security, the profile that you are using to access "
        "People's Bank Online Banking has been locked because of too many failed login attempts. "
        "You can unlock this profile online by selecting an option below: Unlock your profile with: "
        "My ATM/Visa Check Card number and PIN. Other personal information (Social Security Number, "
        "Account #, etc) E-mail address. We regret any inconvenience this may cause you. Sincerely, "
        "People's Bank Account Review Department. We are requesting this information to verify and "
        "protect your identity. Need help? Use Site Helper or call customer service at 1.800.788.7000."
    ),
    "phishing_url": (
        "URGENT: Your corporate webmail account has been flagged for suspicious sign-in activity. "
        "Failure to verify your credentials within 24 hours will result in permanent suspension. "
        "Click immediately to confirm your password and billing details: "
        "http://secure-mail-verify-portal.example.com/login?session=94821"
    ),
    "legitimate_mckinsey": (
        "Thanks for registering. Now make the most of your account.\n"
        "Explore these benefits to uncover the insights that matter most in business and management:\n"
        "Read and download unlimited articles and reports\n"
        "Enjoy free emails tailored to your interests\n"
        "Access your personalized feed on the McKinsey Insights app\n"
        "Receive a complimentary McKinsey Quarterly membership\n"
        "Tap into our Publishing Guides to maximize your impact"
    ),
    "legitimate_work": (
        "Hi team,\n\n"
        "Please find attached the agenda for Thursday's quarterly engineering review at 10:00 AM in Room 4B. "
        "Let me know by Wednesday afternoon if you would like to add any roadmap items or architecture notes.\n\n"
        "Best regards,\nAlex Morgan"
    ),
}

NOTEBOOK_METRICS = [
    {"name": "Accuracy", "value": "0.9917", "pct": "99.17%", "category": "Core"},
    {"name": "Precision", "value": "0.9919", "pct": "99.19%", "category": "Core"},
    {"name": "Recall / Sensitivity", "value": "0.9919", "pct": "99.19%", "category": "Core"},
    {"name": "F1 Score", "value": "0.9919", "pct": "99.19%", "category": "Core"},
    {"name": "Specificity", "value": "0.9914", "pct": "99.14%", "category": "Class Balance"},
    {"name": "Negative Predictive Value", "value": "0.9914", "pct": "99.14%", "category": "Class Balance"},
    {"name": "Balanced Accuracy", "value": "0.9917", "pct": "99.17%", "category": "Class Balance"},
    {"name": "Macro F1", "value": "0.9917", "pct": "99.17%", "category": "Macro & Weighted"},
    {"name": "Weighted F1", "value": "0.9917", "pct": "99.17%", "category": "Macro & Weighted"},
    {"name": "Macro Precision", "value": "0.9917", "pct": "99.17%", "category": "Macro & Weighted"},
    {"name": "Macro Recall", "value": "0.9917", "pct": "99.17%", "category": "Macro & Weighted"},
    {"name": "ROC-AUC", "value": "0.9994", "pct": "99.94%", "category": "Ranking"},
    {"name": "PR-AUC", "value": "0.9993", "pct": "99.93%", "category": "Ranking"},
    {"name": "Matthews Correlation (MCC)", "value": "0.9834", "pct": "—", "category": "Agreement"},
    {"name": "Cohen's Kappa", "value": "0.9834", "pct": "—", "category": "Agreement"},
    {"name": "Error Rate", "value": "0.0083", "pct": "0.83%", "category": "Error & Loss"},
    {"name": "False Positive Rate", "value": "0.0086", "pct": "0.86%", "category": "Error & Loss"},
    {"name": "False Negative Rate", "value": "0.0081", "pct": "0.81%", "category": "Error & Loss"},
    {"name": "Log Loss", "value": "0.0400", "pct": "—", "category": "Error & Loss"},
    {"name": "Brier Score", "value": "0.0075", "pct": "—", "category": "Error & Loss"},
    {"name": "Test Loss", "value": "0.0400", "pct": "—", "category": "Error & Loss"},
]

TRAINING_EPOCHS = [
    {
        "epoch": 1,
        "train_loss": "0.1364",
        "val_loss": "0.0535",
        "val_accuracy": "98.14%",
        "val_precision": "99.44%",
        "val_recall": "96.94%",
        "val_f1": "98.18%",
        "best": False,
    },
    {
        "epoch": 2,
        "train_loss": "0.0258",
        "val_loss": "0.0418",
        "val_accuracy": "98.91%",
        "val_precision": "99.40%",
        "val_recall": "98.48%",
        "val_f1": "98.94%",
        "best": False,
    },
    {
        "epoch": 3,
        "train_loss": "0.0076",
        "val_loss": "0.0377",
        "val_accuracy": "99.14%",
        "val_precision": "99.31%",
        "val_recall": "99.03%",
        "val_f1": "99.17%",
        "best": True,
    },
]

COMPARISON_METRICS = [
    {"metric": "Accuracy", "db": "0.9917", "lr": "0.9870", "nb": "0.9756", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Error Rate", "db": "0.0083", "lr": "0.0130", "nb": "0.0244", "best": "DistilBERT", "direction": "Lower is better"},
    {"metric": "Precision", "db": "0.9919", "lr": "0.9845", "nb": "0.9961", "best": "TF-IDF + Naive Bayes", "direction": "Higher is better"},
    {"metric": "Recall / Sensitivity", "db": "0.9919", "lr": "0.9905", "nb": "0.9564", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "F1 Score", "db": "0.9919", "lr": "0.9875", "nb": "0.9758", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Specificity", "db": "0.9914", "lr": "0.9833", "nb": "0.9960", "best": "TF-IDF + Naive Bayes", "direction": "Higher is better"},
    {"metric": "Negative Predictive Value", "db": "0.9914", "lr": "0.9898", "nb": "0.9554", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Balanced Accuracy", "db": "0.9917", "lr": "0.9869", "nb": "0.9762", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Macro F1", "db": "0.9917", "lr": "0.9870", "nb": "0.9755", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Weighted F1", "db": "0.9917", "lr": "0.9870", "nb": "0.9756", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Macro Precision", "db": "0.9917", "lr": "0.9871", "nb": "0.9757", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Macro Recall", "db": "0.9917", "lr": "0.9869", "nb": "0.9762", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "ROC-AUC", "db": "0.9994", "lr": "0.9988", "nb": "0.9984", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "PR-AUC", "db": "0.9993", "lr": "0.9989", "nb": "0.9984", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "MCC", "db": "0.9834", "lr": "0.9741", "nb": "0.9519", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Cohen Kappa", "db": "0.9834", "lr": "0.9741", "nb": "0.9511", "best": "DistilBERT", "direction": "Higher is better"},
    {"metric": "Log Loss", "db": "0.0400", "lr": "0.0398", "nb": "0.0825", "best": "TF-IDF + Logistic Regression", "direction": "Lower is better"},
    {"metric": "Brier Score", "db": "0.0075", "lr": "0.0101", "nb": "0.0186", "best": "DistilBERT", "direction": "Lower is better"},
    {"metric": "False Positive Rate", "db": "0.0086", "lr": "0.0167", "nb": "0.0040", "best": "TF-IDF + Naive Bayes", "direction": "Lower is better"},
    {"metric": "False Negative Rate", "db": "0.0081", "lr": "0.0095", "nb": "0.0436", "best": "DistilBERT", "direction": "Lower is better"},
    {"metric": "Test Loss", "db": "0.0400", "lr": "0.0398", "nb": "0.0825", "best": "TF-IDF + Logistic Regression", "direction": "Lower is better"},
]

MODEL_BENCHMARKS = [
    {
        "key": "distilbert",
        "name": "DistilBERT",
        "architecture": "Transformer (distilbert-base-uncased, 6 layers)",
        "features": "WordPiece subwords (MAX_LEN = 256)",
        "hyperparams": "AdamW lr=2e-5, batch=32, 3 epochs",
        "accuracy": "99.17%",
        "precision": "99.19%",
        "recall": "99.19%",
        "f1": "99.19%",
        "roc_auc": "0.9994",
        "mcc": "0.9834",
        "train_time": "~39 min (3 epochs, T4 CUDA)",
        "latency_ms": "6.94 ms (CUDA)",
        "artifact_size": "268.5 MB",
        "wins": 16,
        "badge": "Best Overall (16/21 metrics)",
    },
    {
        "key": "tfidf_logreg",
        "name": "TF-IDF + Logistic Regression",
        "architecture": "Linear Classifier + Sparse TF-IDF",
        "features": "1–2 n-grams, 200,000 max features",
        "hyperparams": "C=50, liblinear solver, sublinear_tf=True",
        "accuracy": "98.70%",
        "precision": "98.45%",
        "recall": "99.05%",
        "f1": "98.75%",
        "roc_auc": "0.9988",
        "mcc": "0.9741",
        "train_time": "32.3 s (CPU)",
        "latency_ms": "0.35 ms (CPU)",
        "artifact_size": "3.9 MB",
        "wins": 2,
        "badge": "Lowest Log Loss (0.0398)",
    },
    {
        "key": "tfidf_nb",
        "name": "TF-IDF + Naive Bayes",
        "architecture": "Multinomial Naive Bayes + Sparse TF-IDF",
        "features": "1–2 n-grams, 200,000 max features",
        "hyperparams": "alpha=0.01 Laplace smoothing",
        "accuracy": "97.56%",
        "precision": "99.61%",
        "recall": "95.64%",
        "f1": "97.58%",
        "roc_auc": "0.9984",
        "mcc": "0.9519",
        "train_time": "26.2 s (CPU)",
        "latency_ms": "0.31 ms (CPU)",
        "artifact_size": "6.3 MB",
        "wins": 3,
        "badge": "Highest Precision (99.61%)",
    },
]

PLOTS_INFO = [
    {
        "file": "12_all_metrics_comparison.png",
        "title": "3-Model Normalized Metrics Comparison",
        "category": "Comparison",
        "description": "Side-by-side comparison of DistilBERT, TF-IDF + Logistic Regression, and TF-IDF + Naive Bayes across all 21 normalized metrics.",
    },
    {
        "file": "09_report_distilbert.png",
        "title": "DistilBERT Full Evaluation Report",
        "category": "Comparison",
        "description": "Consolidated 21-metric bar chart, confusion matrix (TN=3,925, TP=4,187), ROC curve (0.9994), and PR curve (0.9993).",
    },
    {
        "file": "10_report_tfidf_logreg.png",
        "title": "TF-IDF + Logistic Regression Full Report",
        "category": "Comparison",
        "description": "Test metrics, confusion matrix, ROC (0.9988), and Precision–Recall (0.9989) curves for Logistic Regression (C=50).",
    },
    {
        "file": "11_report_tfidf_nb.png",
        "title": "TF-IDF + Naive Bayes Full Report",
        "category": "Comparison",
        "description": "Test metrics, confusion matrix, ROC (0.9984), and Precision–Recall (0.9984) curves for Multinomial Naive Bayes (alpha=0.01).",
    },
    {
        "file": "06_confusion_matrix.png",
        "title": "DistilBERT Test Confusion Matrix",
        "category": "Evaluation",
        "description": "True Negatives (3,925), False Positives (34), False Negatives (34), and True Positives (4,187) across 8,180 held-out test emails.",
    },
    {
        "file": "07_roc_pr_curves.png",
        "title": "DistilBERT ROC & Precision–Recall Curves",
        "category": "Evaluation",
        "description": "Near-ideal discrimination across all decision thresholds with ROC-AUC of 0.9994 and PR-AUC of 0.9993.",
    },
    {
        "file": "05_comprehensive_test_metrics.png",
        "title": "DistilBERT Comprehensive Test Metrics",
        "category": "Evaluation",
        "description": "Consolidated view of all 21 normalised higher-is-better test evaluation scores on the unseen test split.",
    },
    {
        "file": "04_training_history.png",
        "title": "DistilBERT Training & Validation Curves",
        "category": "Training",
        "description": "Epoch-by-epoch loss convergence and validation Accuracy, Precision, Recall, and F1 progression across Epochs 1–3.",
    },
    {
        "file": "08_prediction_results.png",
        "title": "Prediction Confidence & Error Analysis",
        "category": "Evaluation",
        "description": "Correct vs. incorrect counts (8,112 vs. 68), class distribution, confidence density (mean 0.9982), and probability separation.",
    },
    {
        "file": "01_eda_overview.png",
        "title": "Exploratory Data Analysis (8 Panels)",
        "category": "Dataset & EDA",
        "description": "Class balance, source volume across 6 email corpora, character/word lengths, URL counts, and email address frequency.",
    },
    {
        "file": "02_feature_correlation_heatmap.png",
        "title": "Email Feature Correlation Heatmap",
        "category": "Dataset & EDA",
        "description": "Pairwise Pearson correlation between character length, word count, URL occurrences, email mentions, and phishing label.",
    },
    {
        "file": "03_token_length_distribution.png",
        "title": "DistilBERT Token Length Distribution",
        "category": "Dataset & EDA",
        "description": "Token count histogram from 2,000 sampled training emails relative to the MAX_LEN = 256 truncation boundary.",
    },
]


def _safe_next_url(next_url: Optional[str]) -> str:
    if next_url and next_url.startswith("/") and not next_url.startswith("//"):
        return next_url
    return "/predict"


@app.get("/", response_class=HTMLResponse)
async def root():
    return RedirectResponse(url="/predict", status_code=302)


@app.get("/signup", response_class=HTMLResponse)
async def signup_page(request: Request):
    user = get_current_user(request)
    if user:
        return RedirectResponse(url="/predict", status_code=302)
    return templates.TemplateResponse(
        request,
        "signup.html",
        {"user": None, "active_page": "signup", "error": None, "form": {}},
    )


@app.post("/signup", response_class=HTMLResponse)
async def signup_submit(
    request: Request,
    full_name: str = Form(...),
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
):
    full_name_clean = full_name.strip()
    username_clean = username.strip()
    email_clean = email.strip().lower()
    form_data = {
        "full_name": full_name_clean,
        "username": username_clean,
        "email": email_clean,
    }

    error = None
    if len(full_name_clean) < 2:
        error = "Full name must be at least 2 characters."
    elif not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", username_clean):
        error = "Username must be 3–30 characters using letters, numbers, dots, underscores, or hyphens."
    elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email_clean):
        error = "Please enter a valid email address."
    elif len(password) < 6:
        error = "Password must be at least 6 characters long."
    elif password != confirm_password:
        error = "Passwords do not match."
    elif get_user_by_identifier(username_clean):
        error = "That username is already taken."
    elif get_user_by_identifier(email_clean):
        error = "An account with that email already exists."

    if error:
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"user": None, "active_page": "signup", "error": error, "form": form_data},
            status_code=400,
        )

    user_id = create_user(
        full_name=full_name_clean,
        username=username_clean,
        email=email_clean,
        password_hash=hash_password(password),
    )
    request.session["user_id"] = user_id
    return RedirectResponse(url="/predict?welcome=1", status_code=303)


@app.get("/login", response_class=HTMLResponse)
async def login_page(
    request: Request,
    next: Optional[str] = Query(default="/predict"),
    msg: Optional[str] = Query(default=None),
):
    user = get_current_user(request)
    if user:
        return RedirectResponse(url=_safe_next_url(next), status_code=302)

    notice = None
    if msg == "auth_required":
        notice = "Please log in to view and manage your saved prediction history."
    elif msg == "logged_out":
        notice = "You have been logged out securely."

    return templates.TemplateResponse(
        request,
        "login.html",
        {
            "user": None,
            "active_page": "login",
            "error": None,
            "notice": notice,
            "next_url": _safe_next_url(next),
            "identifier": "",
        },
    )


@app.post("/login", response_class=HTMLResponse)
async def login_submit(
    request: Request,
    identifier: str = Form(...),
    password: str = Form(...),
    next_url: str = Form(default="/predict"),
):
    identifier_clean = identifier.strip()
    user_record = get_user_by_identifier(identifier_clean)

    if not user_record or not verify_password(password, user_record["password_hash"]):
        return templates.TemplateResponse(
            request,
            "login.html",
            {
                "user": None,
                "active_page": "login",
                "error": "Invalid username/email or password.",
                "notice": None,
                "next_url": _safe_next_url(next_url),
                "identifier": identifier_clean,
            },
            status_code=401,
        )

    request.session["user_id"] = user_record["id"]
    return RedirectResponse(url=_safe_next_url(next_url), status_code=303)


@app.post("/logout")
async def logout_post(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login?msg=logged_out", status_code=303)


@app.get("/logout")
async def logout_get(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login?msg=logged_out", status_code=302)


@app.get("/about", response_class=HTMLResponse)
async def about_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(
        request,
        "about.html",
        {"user": user, "active_page": "about"},
    )


@app.get("/workflow", response_class=HTMLResponse)
async def workflow_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(
        request,
        "workflow.html",
        {"user": user, "active_page": "workflow"},
    )


@app.get("/comparisons", response_class=HTMLResponse)
async def comparisons_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(
        request,
        "comparisons.html",
        {
            "user": user,
            "active_page": "comparisons",
            "benchmarks": MODEL_BENCHMARKS,
            "comparison_rows": COMPARISON_METRICS,
            "comparison_plots": [p for p in PLOTS_INFO if p["category"] == "Comparison"],
        },
    )


@app.get("/predict", response_class=HTMLResponse)
async def predict_page(request: Request, welcome: Optional[str] = Query(default=None)):
    user = get_current_user(request)
    return templates.TemplateResponse(
        request,
        "predict.html",
        {
            "user": user,
            "active_page": "predict",
            "email_text": "",
            "analysis": None,
            "error": None,
            "saved_to_history": False,
            "welcome": bool(welcome and user),
            "samples": SAMPLE_EMAILS,
        },
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict_submit(request: Request, email_text: str = Form(...)):
    user = get_current_user(request)
    cleaned_input = email_text.strip()

    if not cleaned_input:
        return templates.TemplateResponse(
            request,
            "predict.html",
            {
                "user": user,
                "active_page": "predict",
                "email_text": email_text,
                "analysis": None,
                "error": "Please paste or enter email content before running analysis.",
                "saved_to_history": False,
                "welcome": False,
                "samples": SAMPLE_EMAILS,
            },
            status_code=400,
        )

    analysis = predict_all_models(cleaned_input)
    best = analysis["best_result"]
    saved_to_history = False

    if user:
        compact_models = [
            {
                "key": m["key"],
                "display": m["display"],
                "predicted_label": m["predicted_label"],
                "predicted_class": m["predicted_class"],
                "phishing_probability": round(m["phishing_probability"], 6),
                "non_phishing_probability": round(m["non_phishing_probability"], 6),
                "confidence": round(m["confidence"], 6),
                "inference_ms": m["inference_ms"],
                "is_best": m["is_best"],
            }
            for m in analysis["all_results"]
        ]
        save_prediction(
            user_id=user["id"],
            email_text=cleaned_input,
            predicted_label=best["predicted_label"],
            predicted_class=best["predicted_class"],
            phishing_probability=best["phishing_probability"],
            non_phishing_probability=best["non_phishing_probability"],
            confidence=best["confidence"],
            inference_ms=analysis["total_inference_ms"],
            best_model=best["display"],
            consensus=analysis["consensus"],
            model_results=compact_models,
        )
        saved_to_history = True

    return templates.TemplateResponse(
        request,
        "predict.html",
        {
            "user": user,
            "active_page": "predict",
            "email_text": email_text,
            "analysis": analysis,
            "error": None,
            "saved_to_history": saved_to_history,
            "welcome": False,
            "samples": SAMPLE_EMAILS,
        },
    )


@app.get("/history", response_class=HTMLResponse)
async def history_page(
    request: Request,
    filter_label: str = Query(default="all"),
    q: str = Query(default=""),
):
    user = get_current_user(request)
    if not user:
        target = quote("/history", safe="")
        return RedirectResponse(url=f"/login?next={target}&msg=auth_required", status_code=302)

    label_int: Optional[int] = None
    if filter_label == "phishing":
        label_int = 1
    elif filter_label == "safe":
        label_int = 0

    entries = get_user_history(user["id"], label_filter=label_int, query=q)
    stats = get_user_history_stats(user["id"])

    return templates.TemplateResponse(
        request,
        "history.html",
        {
            "user": user,
            "active_page": "history",
            "entries": entries,
            "stats": stats,
            "filter_label": filter_label,
            "search_query": q,
        },
    )


@app.post("/history/delete/{entry_id}")
async def history_delete_item(request: Request, entry_id: int):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login?msg=auth_required", status_code=302)
    delete_history_entry(entry_id=entry_id, user_id=user["id"])
    return RedirectResponse(url="/history", status_code=303)


@app.post("/history/clear")
async def history_clear_all(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login?msg=auth_required", status_code=302)
    clear_user_history(user_id=user["id"])
    return RedirectResponse(url="/history", status_code=303)


@app.get("/metrics", response_class=HTMLResponse)
async def metrics_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(
        request,
        "metrics.html",
        {
            "user": user,
            "active_page": "metrics",
            "plots": PLOTS_INFO,
            "metrics": NOTEBOOK_METRICS,
            "epochs": TRAINING_EPOCHS,
        },
    )
