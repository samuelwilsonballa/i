import json
import re
from io import BytesIO
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Financial Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
px.defaults.template = "plotly_dark"


# ============================================================
# DARK FRAUD-INTELLIGENCE DESIGN SYSTEM
# ============================================================
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #080d18; color: #e8edf7; }
[data-testid="stHeader"] { background: rgba(8,13,24,.92); }
[data-testid="stSidebar"] { background: #0b1220; border-right: 1px solid #1c2940; }
[data-testid="stSidebar"] * { color: #dce5f4 !important; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1600px; }
h1, h2, h3 { color: #f4f7ff !important; letter-spacing: -.025em; }
p, label, .stCaption { color: #aab7cc; }
[data-testid="stMetric"] { background: linear-gradient(145deg,#111c2e,#0d1625); border: 1px solid #24334c; padding: 17px 19px; border-radius: 14px; box-shadow: 0 8px 24px rgba(0,0,0,.18); }
[data-testid="stMetricLabel"] { color: #8fa2bd !important; font-size: .82rem; }
[data-testid="stMetricValue"] { color: #f5f8ff !important; font-weight: 700; }
[data-testid="stMetricDelta"] { font-size: .78rem; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #263650; border-radius: 12px; overflow: hidden; }
.stButton > button, .stDownloadButton > button { border-radius: 9px; border: 1px solid #304766; background: #14243a; color: #edf4ff; font-weight: 600; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #38bdf8; color: white; }
.stButton > button[kind="primary"] { background: linear-gradient(90deg,#e11d48,#f97316); border: 0; color: white; }
[data-testid="stFileUploader"] { background: #101b2c; border: 1px dashed #3a506e; border-radius: 12px; padding: 12px; }
[data-testid="stAlert"] { border-radius: 10px; }
hr { border-color: #263650; }
.dashboard-kicker { color:#8ca3c2; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; margin-bottom:.3rem; }
.dashboard-title { color:#f7f9ff; font-size:2rem; font-weight:800; letter-spacing:-.04em; margin:0; }
.dashboard-subtitle { color:#91a2bb; font-size:.92rem; margin-top:.35rem; }
.panel { background:linear-gradient(145deg,#111c2e,#0c1524); border:1px solid #24334c; border-radius:15px; padding:17px 19px; min-height:100%; }
.panel-title { color:#e8effb; font-size:1rem; font-weight:700; margin-bottom:.2rem; }
.panel-note { color:#8497b3; font-size:.76rem; margin-bottom:.65rem; }
[data-testid="stPlotlyChart"] { background:linear-gradient(145deg,rgba(17,28,46,.62),rgba(12,21,36,.45)); border:1px solid #24334c; border-radius:14px; padding:8px; }
.empty-state { min-height:220px; display:flex; align-items:center; justify-content:center; text-align:center; color:#8295b2; border:1px dashed #263650; border-radius:12px; padding:18px; background:rgba(17,28,46,.35); }
.status-dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:#22c55e; margin-right:7px; box-shadow:0 0 10px #22c55e; }
.agent-chip { background:#102b2a; border:1px solid #1d514a; border-radius:9px; padding:10px 12px; color:#a7f3d0; font-size:.82rem; margin-bottom:8px; }
div[data-testid="stRadio"] label { background:#111c2e; border-radius:9px; padding:5px 9px; margin:3px 0; }
</style>
""", unsafe_allow_html=True)


def style_chart(fig, height=300):
    """Apply the same transparent dark visual style to every Plotly chart."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=12, r=12, t=42, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#b9c7dc", family="Arial"),
        title=dict(font=dict(color="#eef4ff", size=16), x=0.02, xanchor="left"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#aab7cc")),
        xaxis=dict(showgrid=False, zeroline=False, linecolor="#263650",
                   tickfont=dict(color="#91a2bb")),
        yaxis=dict(showgrid=True, gridcolor="rgba(133,153,181,.13)",
                   zeroline=False, linecolor="#263650",
                   tickfont=dict(color="#91a2bb")),
    )
    return fig


# ============================================================
# LOAD TRAINED MODEL COMPONENTS
# ============================================================

@st.cache_resource
def load_components():
    required_files = {
        "model": "financial_fraud_model.pkl",
        "scaler": "financial_fraud_scaler.pkl",
        "threshold": "fraud_threshold.pkl",
        "features": "feature_names.pkl",
    }

    missing = [
        filename for filename in required_files.values()
        if not (BASE_DIR / filename).exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing)
            + ". Run the model-training and save-artifacts cells "
              "in your Colab notebook first."
        )

    model = joblib.load(BASE_DIR / required_files["model"])
    scaler = joblib.load(BASE_DIR / required_files["scaler"])
    threshold = float(joblib.load(BASE_DIR / required_files["threshold"]))
    feature_names = list(joblib.load(BASE_DIR / required_files["features"]))

    explainer = None
    explainer_path = BASE_DIR / "fraud_explainer.pkl"
    if explainer_path.exists():
        try:
            explainer = joblib.load(explainer_path)
        except Exception:
            explainer = None

    # If the saved explainer cannot be loaded, try rebuilding it.
    if explainer is None:
        try:
            import shap
            explainer = shap.TreeExplainer(model)
        except Exception:
            explainer = None

    return model, scaler, threshold, feature_names, explainer


try:
    model, scaler, threshold, feature_names, explainer = load_components()
except Exception as exc:
    st.error("The fraud detection model could not be loaded.")
    st.exception(exc)
    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_results" not in st.session_state:
    st.session_state.latest_results = None

if "latest_explanation" not in st.session_state:
    st.session_state.latest_explanation = None

if "latest_trace" not in st.session_state:
    st.session_state.latest_trace = []


# ============================================================
# AGENT 1 — DATA VALIDATION
# ============================================================

class DataValidationAgent:
    """Checks transaction structure and values before prediction."""

    name = "Data Validation Agent"

    def process(self, transactions):
        if not isinstance(transactions, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if transactions.empty:
            raise ValueError("The uploaded CSV contains no transactions.")

        if len(transactions) > 5000:
            raise ValueError(
                "For this academic prototype, upload no more than "
                "5,000 transactions at a time."
            )

        missing = [c for c in feature_names if c not in transactions.columns]
        extra = [c for c in transactions.columns if c not in feature_names]

        if missing:
            raise ValueError("Missing required columns: " + ", ".join(missing))
        if extra:
            raise ValueError("Unexpected columns: " + ", ".join(extra))

        clean = transactions[feature_names].copy()

        for column in feature_names:
            clean[column] = pd.to_numeric(clean[column], errors="coerce")

        if clean.isnull().any().any():
            bad_columns = clean.columns[clean.isnull().any()].tolist()
            raise ValueError(
                "Missing or non-numeric values found in: "
                + ", ".join(bad_columns)
            )

        values = clean.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Infinite or invalid numerical values detected.")

        if "Amount" in clean and (clean["Amount"] < 0).any():
            raise ValueError("Transaction Amount cannot be negative.")

        if "Time" in clean and (clean["Time"] < 0).any():
            raise ValueError("Transaction Time cannot be negative.")

        return {
            "status": "PASSED",
            "transactions": clean,
            "message": f"Validated {len(clean):,} transaction(s).",
        }


# ============================================================
# AGENT 2 — FRAUD DETECTION
# ============================================================

class FraudDetectionAgent:
    """Applies the saved preprocessing and trained classifier."""

    name = "Fraud Detection Agent"

    def process(self, transactions):
        model_input = transactions[feature_names].copy()

        scale_columns = [
            col for col in ["Amount", "Time"] if col in model_input.columns
        ]
        if scale_columns:
            model_input[scale_columns] = scaler.transform(
                model_input[scale_columns]
            )

        probabilities = model.predict_proba(model_input)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        results = transactions.copy()
        results["Fraud Probability"] = probabilities
        results["Prediction"] = np.where(
            predictions == 1, "Suspicious", "Legitimate"
        )

        return {
            "status": "COMPLETED",
            "results": results,
            "model_input": model_input,
            "message": "Fraud probabilities generated.",
        }


# ============================================================
# AGENT 3 — RISK ASSESSMENT
# ============================================================

class RiskAssessmentAgent:
    """Maps model probability to transparent prototype review bands."""

    name = "Risk Assessment Agent"

    def process(self, fraud_results):
        results = fraud_results.copy()
        probability = results["Fraud Probability"].to_numpy()

        results["Risk Level"] = np.select(
            [
                probability >= threshold,
                probability >= threshold * 0.5,
            ],
            ["HIGH", "MEDIUM"],
            default="LOW",
        )

        results["Review Priority"] = np.select(
            [
                results["Risk Level"] == "HIGH",
                results["Risk Level"] == "MEDIUM",
            ],
            [
                "Urgent human investigation",
                "Further review recommended",
            ],
            default="Routine monitoring",
        )

        return {
            "status": "COMPLETED",
            "results": results,
            "message": "Risk categories and review priorities assigned.",
        }


# ============================================================
# AGENT 4 — SHAP EXPLAINABILITY
# ============================================================

class ExplainabilityAgent:
    """Explains one selected transaction using SHAP contributions."""

    name = "Explainability Agent"

    def process(self, model_input, row_index=0):
        if explainer is None:
            return {
                "status": "UNAVAILABLE",
                "explanation": None,
                "message": (
                    "SHAP explainer is unavailable. Install SHAP and "
                    "run the notebook cell that saves fraud_explainer.pkl."
                ),
            }

        one_row = model_input.iloc[[row_index]]

        try:
            raw_values = explainer.shap_values(one_row)

            # SHAP versions return either a list by class, a 2-D array,
            # or a 3-D array with the class dimension last.
            if isinstance(raw_values, list):
                values = np.asarray(raw_values[1])[0]
            elif hasattr(raw_values, "values"):
                values = np.asarray(raw_values.values)
            else:
                values = np.asarray(raw_values)

            if values.ndim == 3:
                if values.shape[-1] > 1:
                    values = values[0, :, 1]
                else:
                    values = values[0, :, 0]
            elif values.ndim == 2:
                values = values[0]

            values = np.asarray(values).reshape(-1)

            if len(values) != len(feature_names):
                raise ValueError(
                    "SHAP output does not match the model feature count."
                )

            explanation = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Contribution": values,
                "Absolute Impact": np.abs(values),
                "Transaction Value": (
                    one_row[feature_names].iloc[0].to_numpy()
                ),
            }).sort_values(
                "Absolute Impact", ascending=False
            ).reset_index(drop=True)

            return {
                "status": "COMPLETED",
                "explanation": explanation,
                "message": "SHAP explanation generated for the selected row.",
            }

        except Exception as exc:
            return {
                "status": "ERROR",
                "explanation": None,
                "message": f"SHAP explanation failed: {exc}",
            }


# ============================================================
# AGENT 5 — ALERT AND REPORTING
# ============================================================

class AlertReportingAgent:
    """Creates an alert and report-ready transaction records."""

    name = "Alert and Reporting Agent"

    def process(self, risk_results):
        results = risk_results.copy()
        results["Alert"] = np.where(
            results["Prediction"] == "Suspicious",
            "INVESTIGATION REQUIRED",
            "NO FRAUD FLAG - ROUTINE MONITORING",
        )
        results["Analysed At"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        results["Transaction ID"] = [
            f"TXN-{datetime.now().strftime('%Y%m%d%H%M%S')}-{i + 1:04d}"
            for i in range(len(results))
        ]

        return {
            "status": "COMPLETED",
            "results": results,
            "message": "Alerts and report records generated.",
        }


# ============================================================
# MULTI-AGENT ORCHESTRATOR
# ============================================================

class FinancialFraudOrchestrator:
    """Runs the five agents in a defined sequence."""

    def __init__(self):
        self.validation = DataValidationAgent()
        self.detection = FraudDetectionAgent()
        self.risk = RiskAssessmentAgent()
        self.explainability = ExplainabilityAgent()
        self.reporting = AlertReportingAgent()

    def run(self, transactions, explanation_row=0):
        trace = []

        validated = self.validation.process(transactions)
        trace.append({
            "Agent": self.validation.name,
            "Status": validated["status"],
            "Output": validated["message"],
        })

        detected = self.detection.process(validated["transactions"])
        trace.append({
            "Agent": self.detection.name,
            "Status": detected["status"],
            "Output": detected["message"],
        })

        assessed = self.risk.process(detected["results"])
        trace.append({
            "Agent": self.risk.name,
            "Status": assessed["status"],
            "Output": assessed["message"],
        })

        explanation = self.explainability.process(
            detected["model_input"], explanation_row
        )
        trace.append({
            "Agent": self.explainability.name,
            "Status": explanation["status"],
            "Output": explanation["message"],
        })

        reported = self.reporting.process(assessed["results"])
        trace.append({
            "Agent": self.reporting.name,
            "Status": reported["status"],
            "Output": reported["message"],
        })

        return {
            "results": reported["results"],
            "explanation": explanation,
            "trace": trace,
        }


orchestrator = FinancialFraudOrchestrator()



# ============================================================
# BILL / INVOICE OCR AND DATASET CONVERSION
# ============================================================

def _normalise_money(value):
    """Convert a money-like string to a float, or None if it is not usable."""
    if value is None:
        return None
    cleaned = str(value).replace(",", "").replace("£", "").replace("$", "").replace("€", "").strip()
    try:
        return float(cleaned)
    except (TypeError, ValueError):
        return None


def extract_bill_text(uploaded_file):
    """Read text from a PDF or image. Scanned PDFs/images use Tesseract OCR."""
    filename = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if filename.endswith(".pdf"):
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError(
                "PDF support requires PyMuPDF. Install it with: pip install pymupdf"
            ) from exc

        document = fitz.open(stream=raw, filetype="pdf")
        pages = []
        for page in document:
            page_text = page.get_text("text").strip()
            if not page_text:
                try:
                    import pytesseract
                    from PIL import Image
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    image = Image.open(BytesIO(pix.tobytes("png")))
                    page_text = pytesseract.image_to_string(image)
                except ImportError as exc:
                    raise RuntimeError(
                        "This appears to be a scanned PDF. Install OCR dependencies "
                        "with: pip install pytesseract pillow pymupdf, and install "
                        "the Tesseract system package."
                    ) from exc
            pages.append(page_text)
        return "\n".join(pages).strip()

    try:
        from PIL import Image
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "Image OCR requires Pillow and pytesseract. Install them with: "
            "pip install pillow pytesseract"
        ) from exc

    image = Image.open(BytesIO(raw)).convert("RGB")
    return pytesseract.image_to_string(image).strip()


def parse_bill_fields(text):
    """Extract common invoice fields using transparent, editable text patterns."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    joined = "\n".join(lines)

    merchant = lines[0][:120] if lines else "Unknown merchant"

    invoice_number = ""
    invoice_patterns = [
        r"(?i)(?:invoice|bill|receipt)\s*(?:no\.?|number|#|:)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/_-]{2,})",
        r"(?i)(?:reference|ref)\s*(?:no\.?|#)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/_-]{2,})",
    ]
    for pattern in invoice_patterns:
        match = re.search(pattern, joined)
        if match:
            invoice_number = match.group(1).strip(".,:")
            break

    date_value = ""
    date_patterns = [
        r"\b(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\b",
        r"\b(\d{1,2}[-/]\d{1,2}[-/](?:20)?\d{2})\b",
        r"\b(\d{1,2}\s+[A-Za-z]{3,9}\s+20\d{2})\b",
    ]
    for pattern in date_patterns:
        match = re.search(pattern, joined)
        if match:
            date_value = match.group(1)
            break

    def find_amount(patterns):
        for pattern in patterns:
            matches = re.findall(pattern, joined, flags=re.IGNORECASE | re.MULTILINE)
            if matches:
                value = _normalise_money(matches[-1])
                if value is not None:
                    return value
        return None

    total = find_amount([
        r"(?im)^\s*(?:grand\s+total|amount\s+due|total\s+due|invoice\s+total|total)\s*[:\-]?\s*[£$€]?\s*([0-9][0-9,]*\.?[0-9]{0,2})\s*$",
        r"(?i)(?:grand\s+total|amount\s+due|total\s+due|invoice\s+total)\s*[:\-]?\s*[£$€]?\s*([0-9][0-9,]*\.?[0-9]{0,2})",
    ])
    tax = find_amount([
        r"(?im)^\s*(?:vat|tax)\s*(?:amount)?\s*[:\-]?\s*[£$€]?\s*([0-9][0-9,]*\.?[0-9]{0,2})\s*$",
        r"(?i)(?:vat|tax)\s*(?:amount)?\s*[:\-]?\s*[£$€]?\s*([0-9][0-9,]*\.?[0-9]{0,2})",
    ])

    # Conservative line-item parsing: capture rows that visibly contain a price.
    item_rows = []
    for line in lines:
        if re.search(r"(?i)\b(subtotal|grand total|amount due|total due|invoice total|total|vat|tax|change|cash|card)\b", line):
            continue
        match = re.match(
            r"^(?P<description>.+?)\s+(?P<quantity>\d+(?:\.\d+)?)\s*[xX@]\s*[£$€]?(?P<unit>[0-9][0-9,]*\.?[0-9]{0,2})\s*(?:[£$€]?(?P<line>[0-9][0-9,]*\.?[0-9]{0,2}))?$",
            line,
        )
        if match:
            quantity = float(match.group("quantity"))
            unit_price = _normalise_money(match.group("unit"))
            line_total = _normalise_money(match.group("line"))
            if line_total is None and unit_price is not None:
                line_total = quantity * unit_price
            item_rows.append({
                "Description": match.group("description").strip(),
                "Quantity": quantity,
                "Unit Price": unit_price,
                "Line Total": line_total,
            })
            continue

        # Common receipt format: description followed by a currency amount.
        match = re.match(
            r"^(?P<description>[A-Za-z][A-Za-z0-9 &'()/.,-]{1,})\s+[£$€](?P<amount>[0-9][0-9,]*\.[0-9]{2})$",
            line,
        )
        if match:
            item_rows.append({
                "Description": match.group("description").strip(),
                "Quantity": 1.0,
                "Unit Price": _normalise_money(match.group("amount")),
                "Line Total": _normalise_money(match.group("amount")),
            })

    if not item_rows and total is not None:
        item_rows.append({
            "Description": "Invoice total (individual items not detected)",
            "Quantity": 1.0,
            "Unit Price": total,
            "Line Total": total,
        })

    return {
        "Merchant": merchant,
        "Invoice Number": invoice_number,
        "Date": date_value,
        "Tax": tax,
        "Invoice Total": total,
        "items": item_rows,
    }


# ============================================================
# SIDEBAR AND HEADER
# ============================================================

st.sidebar.title("🛡️ Fraud Intelligence")
page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Transaction Analysis",
        "Bill Scanner & Dataset Converter",
        "Risk Assessment",
        "Investigation Reports",
        "Model Information",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption("CN7050 | Intelligent Systems")
st.sidebar.caption("MSc Artificial Intelligence")
st.sidebar.caption(f"Decision threshold: {threshold:.4f}")

st.title("🛡️ AI Financial Fraud Detection System")
st.caption(
    "Multi-agent fraud screening with supervised machine learning "
    "and SHAP-based explanations"
)
st.markdown("---")


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":
    st.markdown('<div class="dashboard-kicker">Fraud intelligence / command centre</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-title">Financial Fraud Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-subtitle"><span class="status-dot"></span>Model loaded · Five-agent workflow ready · Academic prototype</div>', unsafe_allow_html=True)
    st.write("")

    history_df = pd.DataFrame(st.session_state.history) if st.session_state.history else pd.DataFrame()
    latest_df = (
        st.session_state.latest_results.copy()
        if st.session_state.latest_results is not None
        else pd.DataFrame()
    )
    # Prefer cumulative saved records. Otherwise show the latest run.
    dashboard_df = history_df if not history_df.empty else latest_df
    data_label = "saved session records" if not history_df.empty else "latest analysis (not yet saved)"
    total = len(dashboard_df)
    suspicious = int((dashboard_df["Prediction"] == "Suspicious").sum()) if total and "Prediction" in dashboard_df else 0
    high_risk = int((dashboard_df["Risk Level"] == "HIGH").sum()) if total and "Risk Level" in dashboard_df else 0
    legitimate = max(total - suspicious, 0)
    avg_probability = float(dashboard_df["Fraud Probability"].mean()) if total and "Fraud Probability" in dashboard_df else 0.0

    # KPI cards: every value is derived from actual model output/session records.
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Transactions analysed", f"{total:,}", help=f"Based on {data_label}")
    k2.metric("Flagged suspicious", f"{suspicious:,}", help="Transactions classified as suspicious by the trained model")
    k3.metric("High-risk reviews", f"{high_risk:,}", help="Transactions assigned the HIGH prototype review band")
    k4.metric("Avg fraud probability", f"{avg_probability:.2%}", help="Mean predicted fraud probability for the displayed records")
    st.caption(f"Dashboard data: {data_label} · Decision threshold: {threshold:.2%}")
    st.write("")

    left, right = st.columns([1.75, 1])
    with left:
        st.markdown('<div class="panel-title">Detection timeline</div><div class="panel-note">Legitimate and suspicious transaction assessments over time</div>', unsafe_allow_html=True)
        time_col = "Saved At" if "Saved At" in dashboard_df.columns else "Analysed At"
        if total and time_col in dashboard_df.columns and "Prediction" in dashboard_df.columns:
            timeline = dashboard_df.copy()
            timeline[time_col] = pd.to_datetime(timeline[time_col], errors="coerce")
            timeline = timeline.dropna(subset=[time_col])
            if not timeline.empty:
                timeline = (
                    timeline.groupby([pd.Grouper(key=time_col, freq="h"), "Prediction"])
                    .size().reset_index(name="Transactions")
                )
                fig = px.line(
                    timeline, x=time_col, y="Transactions", color="Prediction",
                    markers=True, title="Transaction assessments",
                    color_discrete_map={"Suspicious": "#fb416b", "Legitimate": "#22c55e"},
                )
                st.plotly_chart(style_chart(fig, 315), use_container_width=True)
            else:
                st.markdown("<div class='empty-state'>No valid transaction timestamps are available yet.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='empty-state'>Run a transaction analysis to populate the detection timeline.</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel-title">Risk distribution</div><div class="panel-note">Risk bands assigned by the risk assessment agent</div>', unsafe_allow_html=True)
        if total and "Risk Level" in dashboard_df.columns:
            risk_counts = (
                dashboard_df["Risk Level"].value_counts()
                .reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
                .rename_axis("Risk Level").reset_index(name="Transactions")
            )
            fig = px.pie(
                risk_counts, names="Risk Level", values="Transactions", hole=.68,
                color="Risk Level",
                color_discrete_map={"HIGH": "#fb416b", "MEDIUM": "#f59e0b", "LOW": "#22c55e"},
                title="Risk category mix",
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(style_chart(fig, 315), use_container_width=True)
        else:
            st.markdown("<div class='empty-state'>Risk categories will appear after the first analysis.</div>", unsafe_allow_html=True)

    st.write("")
    bottom_left, bottom_mid, bottom_right = st.columns([1.1, 1.0, 1.45])
    with bottom_left:
        st.markdown('<div class="panel-title">Fraud probability profile</div><div class="panel-note">Distribution of model-generated probabilities</div>', unsafe_allow_html=True)
        if total and "Fraud Probability" in dashboard_df.columns:
            prob_fig = px.histogram(
                dashboard_df, x="Fraud Probability", nbins=12,
                title="Predicted probability distribution",
                color_discrete_sequence=["#f59e0b"],
            )
            prob_fig.update_xaxes(tickformat=".0%", title="Fraud probability")
            prob_fig.update_yaxes(title="Transactions")
            st.plotly_chart(style_chart(prob_fig, 260), use_container_width=True)
        else:
            st.markdown("<div class='empty-state'>Probability data will appear after analysis.</div>", unsafe_allow_html=True)

    with bottom_mid:
        st.markdown('<div class="panel-title">System readiness</div><div class="panel-note">Loaded model components</div>', unsafe_allow_html=True)
        st.metric("Classifier", "Random Forest")
        st.metric("Input features", f"{len(feature_names):,}")
        st.metric("Decision threshold", f"{threshold:.2%}")
        st.metric("SHAP explainer", "Available" if explainer is not None else "Unavailable")

    with bottom_right:
        st.markdown('<div class="panel-title">Recent investigations</div><div class="panel-note">Latest transaction assessments</div>', unsafe_allow_html=True)
        if total:
            recent_cols = [c for c in ["Transaction ID", "Prediction", "Fraud Probability", "Risk Level", "Review Priority"] if c in dashboard_df.columns]
            recent = dashboard_df[recent_cols].tail(6).iloc[::-1].copy()
            if "Fraud Probability" in recent:
                recent["Fraud Probability"] = recent["Fraud Probability"].map(lambda value: f"{value:.1%}")
            st.dataframe(recent, hide_index=True, use_container_width=True, height=260)
        else:
            st.markdown("<div class='empty-state'>No investigations yet. Upload a transaction CSV to begin.</div>", unsafe_allow_html=True)

    st.caption("Academic prototype · Dashboard values are calculated from actual model outputs. No live banking feed or external fraud-origin intelligence is connected.")

# ============================================================
# TRANSACTION ANALYSIS
# ============================================================

elif page == "Transaction Analysis":
    st.subheader("Transaction Fraud Analysis")
    st.write(
        "Upload a CSV containing one or more transactions. "
        "The file must contain the model's required feature columns "
        "and must not include the target column."
    )

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        help="Maximum 5,000 transactions per upload.",
    )

    if uploaded_file is not None:
        try:
            raw_transactions = pd.read_csv(uploaded_file)

            st.write(
                f"Uploaded {len(raw_transactions):,} row(s) "
                f"and {len(raw_transactions.columns):,} column(s)."
            )

            if st.button("Run Five-Agent Investigation", type="primary"):
                with st.spinner("Running the five-agent workflow..."):
                    workflow_result = orchestrator.run(raw_transactions)

                st.session_state.latest_results = workflow_result["results"]
                st.session_state.latest_explanation = (
                    workflow_result["explanation"]
                )
                st.session_state.latest_trace = workflow_result["trace"]

                st.success("The multi-agent workflow has completed.")

            results = st.session_state.latest_results

            if results is not None:
                st.markdown("### Agent Execution Trace")
                trace_df = pd.DataFrame(st.session_state.latest_trace)
                st.dataframe(trace_df, hide_index=True, use_container_width=True)

                st.markdown("### Analysis Results")

                suspicious_count = int(
                    (results["Prediction"] == "Suspicious").sum()
                )
                legitimate_count = len(results) - suspicious_count
                high_count = int((results["Risk Level"] == "HIGH").sum())

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Transactions", f"{len(results):,}")
                m2.metric("Suspicious", f"{suspicious_count:,}")
                m3.metric("Legitimate", f"{legitimate_count:,}")
                m4.metric("High Risk", f"{high_count:,}")

                if suspicious_count:
                    st.warning(
                        f"{suspicious_count:,} transaction(s) were flagged as suspicious. "
                        "Review the evidence and complete human investigation before taking action."
                    )
                else:
                    st.success("No transactions were flagged as suspicious in this analysis.")

                display_columns = [
                    "Fraud Probability",
                    "Prediction",
                    "Risk Level",
                    "Review Priority",
                    "Alert",
                ]
                st.dataframe(
                    results[display_columns].style.format({
                        "Fraud Probability": "{:.2%}"
                    }),
                    use_container_width=True,
                )

                chart_data = (
                    results["Risk Level"]
                    .value_counts()
                    .reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
                    .rename_axis("Risk Level")
                    .reset_index(name="Transactions")
                )
                risk_fig = px.bar(
                    chart_data,
                    x="Risk Level",
                    y="Transactions",
                    title="Risk Category Distribution",
                    text="Transactions",
                    color="Risk Level",
                    template="plotly_dark",
                    color_discrete_map={"HIGH":"#fb416b", "MEDIUM":"#f59e0b", "LOW":"#22c55e"},
                )
                risk_fig.update_traces(textposition="outside")
                st.plotly_chart(style_chart(risk_fig, 340), use_container_width=True)

                st.markdown("### SHAP Transaction Explanation")
                if st.session_state.latest_explanation:
                    explanation_result = st.session_state.latest_explanation

                    if explanation_result["explanation"] is not None:
                        explanation_df = explanation_result["explanation"]
                        st.caption(
                            "Positive SHAP contributions generally push the "
                            "model output towards the fraud class; negative "
                            "contributions push it away. SHAP values explain "
                            "the model, not causation."
                        )
                        top_features = explanation_df.head(12).sort_values(
                            "SHAP Contribution"
                        )
                        shap_fig = px.bar(
                            top_features,
                            x="SHAP Contribution",
                            y="Feature",
                            orientation="h",
                            color="SHAP Contribution",
                            color_continuous_scale="RdBu",
                            title="Features influencing the selected transaction",
                            template="plotly_dark",
                        )
                        shap_fig.update_layout(yaxis={"categoryorder": "total ascending"})
                        st.plotly_chart(style_chart(shap_fig, 420), use_container_width=True)
                        st.dataframe(
                            explanation_df,
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.warning(explanation_result["message"])

                left, right = st.columns(2)
                with left:
                    if st.button("Save Results to Investigation History"):
                        saved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        records = results.copy()
                        records["Saved At"] = saved_at
                        st.session_state.history.extend(
                            records.to_dict(orient="records")
                        )
                        st.success(
                            f"Saved {len(records):,} investigation record(s) "
                            "for this session."
                        )
                with right:
                    csv_data = results.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Analysis CSV",
                        data=csv_data,
                        file_name="fraud_analysis_results.csv",
                        mime="text/csv",
                    )

        except Exception as exc:
            st.error("The transaction file could not be processed.")
            st.exception(exc)


# ============================================================
# BILL SCANNER & DATASET CONVERTER
# ============================================================

elif page == "Bill Scanner & Dataset Converter":
    st.subheader("Bill Scanner & Dataset Converter")
    st.write(
        "Upload a receipt or invoice. The application extracts visible text, "
        "organises detected fields into a reviewable table, and exports a CSV dataset."
    )
    st.info(
        "OCR is an extraction aid, not a guaranteed accounting parser. "
        "Please check and correct every field before using or exporting the data."
    )

    bill_file = st.file_uploader(
        "Upload a bill or invoice",
        type=["pdf", "png", "jpg", "jpeg"],
        help="Supports text-based PDFs and scanned/image bills. One document per upload.",
        key="bill_upload",
    )

    if bill_file is not None:
        st.caption(f"Selected file: {bill_file.name} · {bill_file.size / 1024:.1f} KB")
        if st.button("Scan Bill and Extract Dataset", type="primary", key="scan_bill"):
            try:
                with st.spinner("Reading the bill and extracting fields..."):
                    extracted_text = extract_bill_text(bill_file)
                    if not extracted_text.strip():
                        raise ValueError("No readable text was detected in this document.")
                    parsed = parse_bill_fields(extracted_text)
                    st.session_state.bill_extracted_text = extracted_text
                    st.session_state.bill_fields = {
                        key: value for key, value in parsed.items() if key != "items"
                    }
                    st.session_state.bill_items = pd.DataFrame(parsed["items"])
                    st.session_state.bill_source_name = bill_file.name
                st.success("Bill scanned. Review the extracted values below.")
            except Exception as exc:
                st.error("The bill could not be scanned.")
                st.exception(exc)

    if "bill_items" in st.session_state and isinstance(st.session_state.bill_items, pd.DataFrame):
        st.markdown("### Extracted invoice details")
        fields = st.session_state.bill_fields
        f1, f2 = st.columns(2)
        with f1:
            merchant_value = st.text_input("Merchant / business", value=str(fields.get("Merchant", "")))
            invoice_value = st.text_input("Invoice / receipt number", value=str(fields.get("Invoice Number", "")))
        with f2:
            date_value = st.text_input("Transaction date", value=str(fields.get("Date", "")))
            tax_value = st.number_input(
                "Tax / VAT amount",
                min_value=0.0,
                value=float(fields.get("Tax") or 0.0),
                step=0.01,
                format="%.2f",
            )
        total_default = float(fields.get("Invoice Total") or 0.0)
        total_value = st.number_input(
            "Invoice total",
            min_value=0.0,
            value=total_default,
            step=0.01,
            format="%.2f",
        )

        st.markdown("### Extracted line items")
        st.caption("Edit any OCR mistakes. Add or remove rows as needed.")
        edited_items = st.data_editor(
            st.session_state.bill_items,
            num_rows="dynamic",
            use_container_width=True,
            key="bill_items_editor",
            column_config={
                "Quantity": st.column_config.NumberColumn("Quantity", min_value=0.0, step=1.0),
                "Unit Price": st.column_config.NumberColumn("Unit Price", min_value=0.0, format="£%.2f"),
                "Line Total": st.column_config.NumberColumn("Line Total", min_value=0.0, format="£%.2f"),
            },
        )

        if not edited_items.empty:
            dataset = edited_items.copy()
            dataset.insert(0, "Merchant", merchant_value)
            dataset.insert(1, "Invoice Number", invoice_value)
            dataset.insert(2, "Date", date_value)
            dataset["Tax"] = tax_value
            dataset["Invoice Total"] = total_value
            dataset["Source File"] = st.session_state.get("bill_source_name", bill_file.name if bill_file else "")
            st.markdown("### Converted dataset preview")
            st.dataframe(dataset, hide_index=True, use_container_width=True)
            csv_bytes = dataset.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Download Bill Dataset (CSV)",
                data=csv_bytes,
                file_name="bill_to_dataset.csv",
                mime="text/csv",
                type="primary",
            )
        else:
            st.warning("No line items are currently in the table. Add at least one row to export a dataset.")

        with st.expander("View original extracted text"):
            st.text(st.session_state.get("bill_extracted_text", ""))

        st.markdown("---")
        st.markdown("### About using this data for fraud analysis")
        st.warning(
            "This bill dataset is not automatically compatible with the existing Random Forest model. "
            "That model requires its original trained feature columns (including the anonymised features "
            "where applicable). Receipt fields such as merchant, item, tax and total cannot be substituted "
            "for those features. Use the CSV export for record keeping or a separately trained receipt-risk model."
        )
    else:
        st.markdown(
            "<div class='empty-state'>Upload a bill to extract merchant, date, invoice number, "
            "tax, total and any recognisable line items.</div>",
            unsafe_allow_html=True,
        )


# ============================================================
# RISK ASSESSMENT
# ============================================================

elif page == "Risk Assessment":
    st.subheader("Risk Assessment Centre")
    st.metric("Fraud Decision Threshold", f"{threshold:.2%}")
    st.caption("The threshold is loaded from the saved validation artefact; it is not adjusted on this page.")

    st.write(
        "The risk categories below are prototype review bands based "
        "on the validation-selected model threshold."
    )

    risk_rules = pd.DataFrame({
        "Risk Level": ["LOW", "MEDIUM", "HIGH"],
        "Rule": [
            "Probability below half the threshold",
            "Probability at least half the threshold but below threshold",
            "Probability at or above threshold",
        ],
        "Suggested Action": [
            "Routine monitoring",
            "Further review recommended",
            "Urgent human investigation",
        ],
    })
    st.dataframe(risk_rules, hide_index=True, use_container_width=True)

    if st.session_state.latest_results is not None:
        latest = st.session_state.latest_results
        st.markdown("### Latest Risk Assessment")
        risk_counts = (
            latest["Risk Level"]
            .value_counts()
            .reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
            .rename_axis("Risk Level")
            .reset_index(name="Transactions")
        )
        st.plotly_chart(
            style_chart(px.bar(
                risk_counts,
                x="Risk Level",
                y="Transactions",
                text="Transactions",
                title="Latest risk distribution",
                color="Risk Level",
                template="plotly_dark",
                color_discrete_map={"HIGH":"#fb416b", "MEDIUM":"#f59e0b", "LOW":"#22c55e"},
            ), 340),
            use_container_width=True,
        )
    else:
        st.info("Run a transaction analysis to populate risk assessment results.")

    st.warning(
        "These are prototype review categories, not calibrated banking "
        "risk ratings. A human reviewer should make consequential decisions."
    )


# ============================================================
# INVESTIGATION REPORTS
# ============================================================

elif page == "Investigation Reports":
    st.subheader("Investigation History")

    if st.session_state.history:
        report = pd.DataFrame(st.session_state.history)
        report_columns = [
            c for c in [
                "Transaction ID", "Analysed At", "Prediction",
                "Fraud Probability", "Risk Level", "Review Priority", "Alert",
            ] if c in report.columns
        ]
        display_report = report[report_columns].copy() if report_columns else report.copy()
        if "Fraud Probability" in display_report:
            display_report["Fraud Probability"] = display_report["Fraud Probability"].map(lambda x: f"{x:.2%}")
        st.dataframe(display_report, hide_index=True, use_container_width=True)

        with st.expander("View full transaction feature records"):
            st.dataframe(report, hide_index=True, use_container_width=True)

        csv_data = report.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Investigation Report (CSV)",
            data=csv_data,
            file_name="fraud_investigation_report.csv",
            mime="text/csv",
        )

        if st.button("Clear Session Investigation History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info(
            "No saved investigation records in this session. "
            "Run an analysis and select Save Results."
        )

    st.caption(
        "Investigation history is held in Streamlit session state. "
        "It is not a permanent database and may be cleared when the "
        "session or Colab runtime ends."
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

elif page == "Model Information":
    st.subheader("Machine Learning Information")

    info = {
        "Model": "Random Forest Classifier",
        "Dataset": "Credit Card Fraud Detection",
        "Learning type": "Supervised Machine Learning",
        "Decision threshold": f"{threshold:.8f}",
        "Preprocessing": "StandardScaler applied to Amount and Time",
        "Explainability": (
            "SHAP available" if explainer is not None
            else "SHAP explainer unavailable"
        ),
    }
    st.table(pd.DataFrame(
        list(info.items()), columns=["Component", "Configuration"]
    ))

    st.markdown("### System Technologies")
    st.write(
        "Python · Pandas · NumPy · Scikit-learn · Random Forest · "
        "SHAP · Streamlit · Plotly · Joblib"
    )

    st.markdown("### Model Artifact Status")
    artifact_status = []
    for filename in [
        "financial_fraud_model.pkl",
        "financial_fraud_scaler.pkl",
        "fraud_threshold.pkl",
        "feature_names.pkl",
        "fraud_explainer.pkl",
    ]:
        artifact_status.append({
            "Artifact": filename,
            "Status": (
                "Available" if (BASE_DIR / filename).exists()
                else "Optional / missing"
                if filename == "fraud_explainer.pkl"
                else "Missing"
            ),
        })
    st.dataframe(
        pd.DataFrame(artifact_status),
        hide_index=True,
        use_container_width=True,
    )

    st.info(
        "The model threshold was selected on validation data in the "
        "training notebook. Final performance should be reported using "
        "the held-out test set, not the validation set."
    )


st.markdown("---")
st.caption(
    "Academic prototype | UEL CN7050 Intelligent Systems | "
    "Predictions support investigation and do not replace human review."
)
