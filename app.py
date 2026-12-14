#importing the libraries
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from io import BytesIO
import sqlite3
# ============================================================
# TOXICHECK 2.2 — EXPLAINABLE COMMENT ANALYSIS
# Python + Streamlit + HTML/CSS.
# ============================================================

st.set_page_config(
    page_title="ToxiCheck | AI Comment Safety",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>
/* Main page background */
.stApp {
    background: linear-gradient(135deg, #f7f8fc 0%, #eef2ff 100%);
    color: #1f2937 !important;
}

/* Force dark text throughout the application */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stSidebar"],
.stMarkdown,
.stMarkdown p,
.stMarkdown span,
.stMarkdown label,
label,
h1, h2, h3, h4, h5, h6,
p, li, span, div {
    color: #1f2937;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #ffffff !important;
}

/* Text area and input fields */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    color: #1f2937 !important;
    background-color: #ffffff !important;
    -webkit-text-fill-color: #1f2937 !important;
}

/* Placeholder text */
textarea::placeholder,
input::placeholder {
    color: #9ca3af !important;
    opacity: 1;
}

/* Select boxes */
[data-baseweb="select"] * {
    color: #1f2937 !important;
}

/* Buttons */
.stButton button {
    color: #ffffff !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #ffffff;
    color: #1f2937 !important;
}

/* Metrics */
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {
    color: #1f2937 !important;
}

/* Dataframes and tables */
[data-testid="stDataFrame"] {
    color: #1f2937 !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #ffffff;
    color: #1f2937 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #1f2937 !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL --------------------
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "toxic_comment_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            "toxic_comment_model.pkl was not found. Keep it in the same folder as this app."
        )
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

MODEL_CLASSES = [str(label) for label in model.classes_]
# -------------------- LOCAL MODERATION DATABASE --------------------

DB_PATH = Path(__file__).parent / "toxicheck_history.db"


def init_database():
    """Create local database and required tables."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS moderation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analyzed_at TEXT NOT NULL,
                comment TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS incorrect_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                history_id INTEGER NOT NULL,
                reported_at TEXT NOT NULL,
                expected_prediction TEXT NOT NULL,
                reason TEXT,
                FOREIGN KEY (history_id)
                    REFERENCES moderation_history(id)
            )
        """)


def save_analysis(comment, prediction, confidence):
    """Save a single-comment prediction permanently."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("""
            INSERT INTO moderation_history
            (analyzed_at, comment, prediction, confidence)
            VALUES (?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            comment,
            str(prediction).upper(),
            float(confidence)
        ))
        return cursor.lastrowid


def get_moderation_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT id, analyzed_at, comment, prediction, confidence
            FROM moderation_history
            ORDER BY id DESC
        """, conn)


def save_incorrect_report(history_id, expected_prediction, reason):
    """Save user feedback separately from the original prediction."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO incorrect_reports
            (history_id, reported_at, expected_prediction, reason)
            VALUES (?, ?, ?, ?)
        """, (
            int(history_id),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            str(expected_prediction).upper(),
            reason.strip()
        ))


def get_incorrect_reports():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT
                r.id AS report_id,
                r.history_id,
                h.comment,
                h.prediction AS original_prediction,
                r.expected_prediction,
                r.reason,
                r.reported_at
            FROM incorrect_reports r
            JOIN moderation_history h
                ON r.history_id = h.id
            ORDER BY r.id DESC
        """, conn)


def delete_history_record(record_id):
    """Delete a record and its associated feedback."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "DELETE FROM incorrect_reports WHERE history_id = ?",
            (int(record_id),)
        )
        conn.execute(
            "DELETE FROM moderation_history WHERE id = ?",
            (int(record_id),)
        )


def clear_all_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM incorrect_reports")
        conn.execute("DELETE FROM moderation_history")


init_database()
# -------------------- SESSION STATE --------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "single_result" not in st.session_state:
    st.session_state.single_result = None
if "bulk_results" not in st.session_state:
    st.session_state.bulk_results = None
if "bulk_filename" not in st.session_state:
    st.session_state.bulk_filename = None
    

# -------------------- HELPERS --------------------
def classify_comments(comments):
    """Return model labels and per-class probabilities for a list of comments."""
    clean_comments = [str(comment) for comment in comments]
    predictions = model.predict(clean_comments)
    probabilities = model.predict_proba(clean_comments)

    output = pd.DataFrame({
        "comment": clean_comments,
        "predicted_class": [str(value) for value in predictions]
    })

    for index, label in enumerate(MODEL_CLASSES):
        output[f"probability_{label}"] = probabilities[:, index]

    output["predicted_probability"] = [
        float(probabilities[row, list(model.classes_).index(predictions[row])])
        for row in range(len(predictions))
    ]
    return output


def make_excel_report(results):
    """Create a formatted two-sheet Excel report in memory."""
    summary = (
        results["predicted_class"]
        .value_counts()
        .rename_axis("Predicted class")
        .reset_index(name="Number of comments")
    )
    total = len(results)
    summary.loc[len(summary)] = ["TOTAL", total]

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        results.to_excel(writer, index=False, sheet_name="Comment Analysis")
        summary.to_excel(writer, index=False, sheet_name="Summary")

        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column_cells in sheet.columns:
                max_length = max(
                    (len(str(cell.value)) if cell.value is not None else 0)
                    for cell in column_cells
                )
                sheet.column_dimensions[column_cells[0].column_letter].width = min(max(max_length + 2, 14), 55)

    buffer.seek(0)
    return buffer.getvalue()


def class_style(label):
    normalized = str(label).strip().lower()
    if normalized == "safe":
        return "result-safe", "🟢", "SAFE COMMENT"
    if normalized == "abusive":
        return "result-abusive", "🟠", "ABUSIVE COMMENT"
    if normalized == "toxic":
        return "result-toxic", "🔴", "TOXIC COMMENT"
    return "result-toxic", "⚠️", normalized.upper()


def moderation_recommendation(label):
    """A simple human-review suggestion based on the predicted class."""
    normalized = str(label).strip().lower()
    if normalized == "safe":
        return "ALLOW", "No strong toxicity signal was detected. Normal platform rules still apply."
    if normalized == "abusive":
        return "REVIEW", "Send for human review. Consider the conversation context before taking action."
    if normalized == "toxic":
        return "PRIORITY REVIEW", "Prioritize human review. Do not automatically punish a user based only on this prediction."
    return "MANUAL REVIEW", "The model returned an unfamiliar class. Check the comment manually."


def explain_prediction(comment, predicted_label, top_n=5):
    """
    Approximate linear-model explanation:
    show present TF-IDF terms that most distinguish the predicted class
    from the runner-up class. This is a model signal, not proof of intent.
    """
    try:
        vectorizer = model.named_steps["tfidf"]
        classifier = model.named_steps["classifier"]
        transformed = vectorizer.transform([str(comment)])
        predicted_index = list(classifier.classes_).index(predicted_label)

        scores = classifier.decision_function(transformed)[0]
        if np.isscalar(scores):
            return []
        runner_up_index = int(np.argsort(scores)[-2])
        difference = classifier.coef_[predicted_index] - classifier.coef_[runner_up_index]

        feature_names = vectorizer.get_feature_names_out()
        row = transformed.tocoo()
        contributions = []
        for feature_index, value in zip(row.col, row.data):
            contribution = float(value * difference[feature_index])
            if contribution > 0:
                contributions.append((feature_names[feature_index], contribution))

        contributions.sort(key=lambda item: item[1], reverse=True)
        return [term for term, _ in contributions[:top_n]]
    except Exception:
        # Keep core prediction available even if an explanation cannot be generated.
        return []


# -------------------- HERO --------------------
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">AI-powered content moderation</div>
    <h1>🛡️ ToxiCheck</h1>
    <p>Detect potentially harmful online comments with machine learning.</p>
</div>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 🛡️ ToxiCheck")
    st.caption("AI Comment Safety Analysis")
    st.divider()

    st.metric(
        "Single comments analyzed",
        len(get_moderation_history())
    )

    if st.session_state.bulk_results is not None:
        st.metric(
            "Comments in latest bulk file",
            len(st.session_state.bulk_results)
        )

    st.markdown("### Classification guide")
    st.markdown("🟢 **Safe** — No strong toxicity signal detected")
    st.markdown("🟠 **Abusive** — Potentially insulting or harmful language")
    st.markdown("🔴 **Toxic** — Strong toxic language signal")

    st.divider()
    st.caption(
        "Automated predictions can be incorrect. Review context before taking moderation action."
    )
# -------------------- TABS --------------------
single_tab, bulk_tab, dashboard_tab, history_tab = st.tabs([
    "✍️ Single Comment",
    "📁 Bulk Analysis",
    "📊 Analytics",
    "🕘 Moderation History"
])

# ============================================================
# TAB 1 — SINGLE COMMENT ANALYSIS
# ============================================================
with single_tab:
    input_col, guide_col = st.columns([1.15, .85], gap="large")

    with input_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Analyze a comment</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted">Enter or paste a comment to evaluate it.</div>', unsafe_allow_html=True)
        single_comment = st.text_area(
            "Comment text",
            placeholder="Type or paste your comment here...",
            height=180,
            label_visibility="collapsed",
            key="single_comment_input"
        )
        analyze_single = st.button("🔍  Analyze Comment", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with guide_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">How it works</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="muted" style="line-height:1.9">
        <b>1.</b> Enter a comment.<br>
        <b>2.</b> The trained ML pipeline processes its text features.<br>
        <b>3.</b> ToxiCheck predicts a class.<br>
        <b>4.</b> Review the class probability distribution.
        </div>
        <br>
        <div style="background:#eef2ff;padding:12px;border-radius:12px;color:#3730a3;font-size:.84rem">
        <b>Privacy:</b> Analysis runs locally using the model file on this computer.
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if analyze_single:
            if not single_comment.strip():
                st.warning("Please enter a comment first.")
                st.session_state.single_result = None

        else:
            clean_comment = single_comment.strip()

            one_result = classify_comments([clean_comment])
            result_data = one_result.iloc[0].to_dict()

            record_id = save_analysis(
                clean_comment,
                result_data["predicted_class"],
                result_data["predicted_probability"]
            )

            result_data["record_id"] = record_id
            st.session_state.single_result = result_data

            st.session_state.history.insert(0, {
                "time": datetime.now().strftime("%H:%M:%S"),
                "comment": clean_comment,
                "prediction": str(result_data["predicted_class"]).upper(),
                "score": float(result_data["predicted_probability"])
            })
    if st.session_state.single_result is not None:
        result = st.session_state.single_result
        label = result["predicted_class"]
        css_class, emoji, display_label = class_style(label)
        probability_columns = [f"probability_{name}" for name in MODEL_CLASSES]

        st.markdown("## Analysis Result")
        result_col, scores_col = st.columns([.85, 1.15], gap="large")
        with result_col:
            st.markdown(f"""
            <div class="{css_class}">
                <div class="result-label">Predicted category</div>
                <div class="result-value">{emoji} {display_label}</div>
                <div style="margin-top:.55rem;font-size:.93rem">
                    Predicted probability: <b>{result['predicted_probability']:.1%}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.caption("Probability is the model's estimate, not a guarantee of correctness.")
        with scores_col:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Class probability distribution</div>', unsafe_allow_html=True)
            for column in probability_columns:
                score = float(result[column])
                label_name = column.replace("probability_", "").upper()
                st.markdown(f"""
                <div class="score-row"><span>{label_name}</span><span>{score:.1%}</span></div>
                <div class="score-track"><div class="score-fill" style="width:{score*100:.2f}%"></div></div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Approximate explanation from the fitted TF-IDF + Logistic Regression model.
        st.markdown("### Why did the model predict this?")
        explanation_terms = explain_prediction(result["comment"], label)
        if explanation_terms:
            st.write("Text features that most influenced this class compared with the runner-up class:")
            st.write(" · ".join(f"`{term}`" for term in explanation_terms))
        else:
            st.caption("No clear individual text signals were available to display for this comment.")
        recommendation, recommendation_detail = moderation_recommendation(label)
        st.info(f"**Suggested moderation action: {recommendation}.** {recommendation_detail}")
        st.caption("Explanations are approximate model-feature signals. They do not establish intent, context, or a definitive reason for a moderation decision.")

# ============================================================
# TAB 2 — BULK ANALYSIS
# ============================================================
with bulk_tab:
    st.markdown("## Bulk Comment Analysis")
    st.markdown(
        "Upload a CSV or Excel file containing comments. ToxiCheck will classify each non-empty row."
    )

    with st.expander("How to prepare your file", expanded=True):
        st.markdown("""
        - Supported formats: **CSV (.csv)** and **Excel (.xlsx)**.
        - Keep one comment per row.
        - Your file can contain other columns too; you will choose which column contains the comments.
        - The original columns are retained in the downloadable report.
        """)

    uploaded_file = st.file_uploader(
        "Upload comments file",
        type=["csv", "xlsx"],
        help="Choose a CSV or Excel workbook."
    )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                try:
                    source_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    source_df = pd.read_csv(uploaded_file, encoding="latin-1")
            else:
                source_df = pd.read_excel(uploaded_file, engine="openpyxl")

            if source_df.empty:
                st.warning("The uploaded file has no data rows.")
            else:
                st.success(f"File loaded: {uploaded_file.name} · {len(source_df):,} rows · {len(source_df.columns)} columns")

                columns = list(source_df.columns)
                preferred = next(
                    (column for column in columns
                     if any(term in str(column).lower() for term in ["comment", "text", "message", "content", "review"])),
                    columns[0]
                )
                default_index = columns.index(preferred)
                comment_column = st.selectbox(
                    "Select the column containing comments",
                    options=columns,
                    index=default_index
                )

                preview_count = min(5, len(source_df))
                with st.expander(f"Preview uploaded data (first {preview_count} rows)"):
                    st.dataframe(source_df.head(preview_count), use_container_width=True)

                run_bulk = st.button(
                    "⚡ Analyze All Comments",
                    type="primary",
                    use_container_width=True,
                    key="run_bulk_analysis"
                )

                if run_bulk:
                    comment_series = source_df[comment_column]
                    valid_mask = comment_series.notna() & comment_series.astype(str).str.strip().ne("")
                    valid_positions = source_df.index[valid_mask].tolist()

                    if not valid_positions:
                        st.error("No non-empty comments were found in the selected column.")
                    else:
                        comments = comment_series.loc[valid_positions].astype(str).tolist()
                        with st.spinner(f"Analyzing {len(comments):,} comments..."):
                            predictions_df = classify_comments(comments)

                        # Preserve original data and add model output columns.
                        final_df = source_df.loc[valid_positions].copy().reset_index(drop=True)
                        final_df["toxicity_prediction"] = predictions_df["predicted_class"].values
                        final_df["predicted_probability"] = predictions_df["predicted_probability"].values
                        final_df["moderation_recommendation"] = [
                            moderation_recommendation(label)[0]
                            for label in predictions_df["predicted_class"].values
                        ]
                        for label_name in MODEL_CLASSES:
                            final_df[f"probability_{label_name}"] = predictions_df[f"probability_{label_name}"].values

                        st.session_state.bulk_results = final_df
                        st.session_state.bulk_filename = Path(uploaded_file.name).stem
                        skipped = len(source_df) - len(valid_positions)
                        st.success(f"Analysis complete: {len(final_df):,} comments analyzed.")
                        if skipped:
                            st.info(f"{skipped:,} empty rows were skipped.")

        except Exception as error:
            st.error(f"Could not read or process this file: {error}")
            st.info("For Excel files, make sure the workbook is a valid .xlsx file. For CSV, check that it contains a header row.")

    # Persisted results remain visible after Streamlit reruns.
    if st.session_state.bulk_results is not None:
        results = st.session_state.bulk_results.copy()
        st.markdown("---")
        st.markdown("### Bulk analysis results")

        counts = results["toxicity_prediction"].value_counts()
        total_count = len(results)
        safe_count = int(counts.get("safe", 0))
        abusive_count = int(counts.get("abusive", 0))
        toxic_count = int(counts.get("toxic", 0))

        metric_cols = st.columns(4)
        metric_cols[0].metric("Total analyzed", f"{total_count:,}")
        metric_cols[1].metric("Safe", f"{safe_count:,}")
        metric_cols[2].metric("Abusive", f"{abusive_count:,}")
        metric_cols[3].metric("Toxic", f"{toxic_count:,}")

        chart_data = counts.rename_axis("Class").reset_index(name="Comments")
        st.bar_chart(chart_data.set_index("Class"), use_container_width=True)

        filter_options = ["All"] + sorted(results["toxicity_prediction"].dropna().unique().tolist())
        selected_filter = st.selectbox("Filter results by predicted class", filter_options)
        if selected_filter == "All":
            filtered_results = results
        else:
            filtered_results = results[
                results["toxicity_prediction"].astype(str) == selected_filter
            ]

        st.caption(f"Showing {len(filtered_results):,} of {total_count:,} analyzed comments.")
        st.dataframe(filtered_results, use_container_width=True, hide_index=True)

        excel_bytes = make_excel_report(results)
        download_col1, download_col2 = st.columns(2)
        with download_col1:
            st.download_button(
                "⬇️ Download Excel Report",
                data=excel_bytes,
                file_name=f"{st.session_state.bulk_filename or 'toxicheck'}_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
        with download_col2:
            csv_bytes = results.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Download CSV Report",
                data=csv_bytes,
                file_name=f"{st.session_state.bulk_filename or 'toxicheck'}_analysis.csv",
                mime="text/csv",
                use_container_width=True
            )

# ============================================================
# TAB 3 — ANALYTICS
# ============================================================
with dashboard_tab:
    st.markdown("## ToxiCheck Analytics")
    st.markdown("A summary of the analyses performed in this app session.")

    if st.session_state.bulk_results is None and not st.session_state.history:
        st.info("Run a single comment analysis or upload a file in Bulk Analysis to see analytics here.")
    else:
        if st.session_state.bulk_results is not None:
            analytics_source = st.session_state.bulk_results["toxicity_prediction"].value_counts()
            analytics_title = "Latest bulk file"
        else:
            analytics_source = pd.Series([item["prediction"].lower() for item in st.session_state.history]).value_counts()
            analytics_title = "Single-comment session history"

        total = int(analytics_source.sum())
        safe_total = int(analytics_source.get("safe", 0))
        abusive_total = int(analytics_source.get("abusive", 0))
        toxic_total = int(analytics_source.get("toxic", 0))

        st.caption(f"Data source: {analytics_title}")
        a, b, c, d = st.columns(4)
        a.metric("Total comments", f"{total:,}")
        b.metric("Safe", f"{safe_total:,}")
        c.metric("Abusive", f"{abusive_total:,}")
        d.metric("Toxic", f"{toxic_total:,}")

        analytics_chart = analytics_source.rename_axis("Class").reset_index(name="Comments")
        st.bar_chart(analytics_chart.set_index("Class"), use_container_width=True)

        if total:
            st.markdown("### Class distribution")
            for class_name, class_count in analytics_source.items():
                percentage = class_count / total
                st.markdown(f"**{str(class_name).upper()} — {class_count:,} ({percentage:.1%})**")
                st.progress(float(percentage))

# ============================================================
# TAB 4 — MODERATION HISTORY
# ============================================================

with history_tab:

    st.markdown("## 🕘 Moderation History")
    st.markdown(
        "Review previously analyzed comments and report incorrect predictions."
    )

    history_df = get_moderation_history()
    reports_df = get_incorrect_reports()

    # -------------------- SUMMARY --------------------

    total_records = len(history_df)
    total_reports = len(reports_df)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Analyses", total_records)
    col2.metric("Incorrect Reports", total_reports)
    col3.metric(
        "Reported Percentage",
        f"{(total_reports / total_records * 100):.1f}%"
        if total_records else "0%"
    )

    st.divider()

    # -------------------- SEARCH AND FILTER --------------------

    st.markdown("### Search Previous Analyses")

    if history_df.empty:

        st.info(
            "No moderation history available yet. "
            "Analyze a comment to create your first record."
        )

    else:

        search_col, filter_col = st.columns([1.5, 1])

        with search_col:
            search_text = st.text_input(
                "Search comments",
                placeholder="Enter a word or phrase..."
            )

        with filter_col:
            filter_class = st.selectbox(
                "Filter by category",
                ["All"] + sorted(history_df["prediction"].unique().tolist())
            )

        filtered_history = history_df.copy()

        if search_text.strip():
            filtered_history = filtered_history[
                filtered_history["comment"].str.contains(
                    search_text,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        if filter_class != "All":
            filtered_history = filtered_history[
                filtered_history["prediction"] == filter_class
            ]

        st.caption(
            f"Showing {len(filtered_history)} of {total_records} records."
        )

        display_history = filtered_history.copy()
        display_history["confidence"] = display_history["confidence"].map(
            lambda value: f"{value:.1%}"
        )

        display_history = display_history.rename(columns={
            "id": "Record ID",
            "analyzed_at": "Date & Time",
            "comment": "Comment",
            "prediction": "Prediction",
            "confidence": "Confidence"
        })

        st.dataframe(
            display_history,
            use_container_width=True,
            hide_index=True
        )

        # -------------------- REPORT INCORRECT PREDICTION --------------------

        st.divider()
        st.markdown("### 🚩 Report an Incorrect Prediction")

        st.write(
            "Select a previous analysis if you believe ToxiCheck "
            "classified it incorrectly."
        )

        record_options = filtered_history["id"].tolist()

        if record_options:

            selected_id = st.selectbox(
                "Select the analysis to report",
                options=record_options,
                format_func=lambda record_id: (
                    f"#{record_id} — "
                    f"{str(history_df.loc[
                        history_df['id'] == record_id, 'prediction'
                    ].iloc[0])}"
                )
            )

            selected_record = history_df[
                history_df["id"] == selected_id
            ].iloc[0]

            st.markdown("**Selected comment:**")
            st.info(selected_record["comment"])

            st.write(
                f"Original prediction: **{selected_record['prediction']}**"
            )

            with st.form("incorrect_prediction_form"):

                expected_class = st.selectbox(
                    "What should the correct classification be?",
                    options=MODEL_CLASSES,
                    format_func=lambda value: str(value).upper()
                )

                report_reason = st.text_area(
                    "Additional feedback (optional)",
                    placeholder=(
                        "Explain why you think this prediction is incorrect..."
                    )
                )

                submit_report = st.form_submit_button(
                    "🚩 Submit Incorrect Prediction Report",
                    type="primary",
                    use_container_width=True
                )

                if submit_report:

                    if str(expected_class).upper() == str(
                        selected_record["prediction"]
                    ).upper():

                        st.warning(
                            "The selected expected category is the same "
                            "as the original prediction. Please choose "
                            "a different category."
                        )

                    else:

                        save_incorrect_report(
                            selected_id,
                            expected_class,
                            report_reason
                        )

                        st.success(
                            "Feedback submitted successfully. "
                            "Thank you for helping improve ToxiCheck!"
                        )

        else:
            st.info(
                "No records available for reporting with the current filters."
            )

    # -------------------- FEEDBACK RECORDS --------------------

    st.divider()
    st.markdown("### 📋 Submitted Feedback")

    reports_df = get_incorrect_reports()

    if reports_df.empty:
        st.caption("No incorrect prediction reports submitted yet.")

    else:
        st.dataframe(
            reports_df.rename(columns={
                "report_id": "Report ID",
                "history_id": "Analysis ID",
                "comment": "Comment",
                "original_prediction": "Original Prediction",
                "expected_prediction": "Expected Prediction",
                "reason": "Feedback",
                "reported_at": "Reported At"
            }),
            use_container_width=True,
            hide_index=True
        )

        report_csv = reports_df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            "⬇️ Download Feedback Records",
            data=report_csv,
            file_name="toxicheck_feedback.csv",
            mime="text/csv"
        )

    # -------------------- DELETE HISTORY --------------------

    st.divider()
    st.markdown("### Manage History")

    if not history_df.empty:

        delete_col, clear_col = st.columns(2)

        with delete_col:

            delete_id = st.number_input(
                "Record ID to delete",
                min_value=1,
                step=1
            )

            if st.button("Delete Selected Record"):

                if delete_id in history_df["id"].tolist():
                    delete_history_record(delete_id)
                    st.success(f"Record #{delete_id} deleted.")
                    st.rerun()
                else:
                    st.error("Record ID not found.")

        with clear_col:

            confirm_clear = st.checkbox(
                "I understand this will permanently delete all history."
            )

            if st.button(
                "🗑️ Clear Complete History",
                disabled=not confirm_clear
            ):
                clear_all_history()
                st.success("All moderation history and feedback deleted.")
                st.rerun()

# -------------------- FOOTER --------------------
st.markdown("""
<div style="text-align:center;color:#94a3b8;padding-top:2rem;font-size:.8rem">
ToxiCheck · Explainable AI-Powered Toxic Comment Detection · Built with Python and Streamlit
</div>
""", unsafe_allow_html=True)
