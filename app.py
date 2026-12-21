"""Streamlit dashboard for the English and Urdu language detection project."""

import json
from html import escape

import pandas as pd
import streamlit as st

from predict import MAX_CHARACTERS, detect_language, load_model
from preprocessing import ROOT, demonstrate, prepare_text, script_counts
from train_model import MODEL_PATH

RESULTS = ROOT / "results"
EXAMPLES = {
    "English": "The children were building a cardboard spaceship in the garage.",
    "Urdu": "بچے بارش رکنے کے بعد میدان میں کھیلنے گئے۔",
}
PAGES = ["Overview", "Language Detector", "NLP Visualizer", "Model Performance"]

st.set_page_config(page_title="English & Urdu Language Lab", page_icon="📝", layout="wide")
st.html(ROOT / "styles.css")


@st.cache_resource
def cached_pipeline(modified_at):
    # Including the file timestamp refreshes the resource after retraining.
    return load_model()


@st.cache_data
def read_metrics(modified_at):
    return json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))


def page_heading(title, description):
    st.html(
        '<section class="lab-page-heading">'
        f"<h1>{escape(title)}</h1><p>{escape(description)}</p></section>"
    )


def show_text(text):
    counts = script_counts(prepare_text(text))
    urdu_only = bool(counts["arabic"] and not (counts["latin"] or counts["other"]))
    language = 'lang="ur" dir="rtl"' if urdu_only else 'dir="auto"'
    st.html(f'<div class="lab-text" {language}>{escape(text)}</div>')


def remember_text():
    st.session_state.draft = st.session_state.detector_text
    st.session_state.pop("model_error", None)
    stored = st.session_state.get("prediction")
    if stored and stored[0] != st.session_state.detector_text:
        st.session_state.pop("prediction", None)
    st.session_state.input_version = st.session_state.get("input_version", 0) + 1


def set_example(text):
    st.session_state.draft = text
    st.session_state.detector_text = text
    st.session_state.pop("prediction", None)
    st.session_state.pop("model_error", None)
    st.session_state.input_version = st.session_state.get("input_version", 0) + 1
    st.session_state.focus_input = not text


def run_detection():
    text = st.session_state.detector_text
    st.session_state.draft = text
    st.session_state.input_version = st.session_state.get("input_version", 0) + 1
    st.session_state.pop("model_error", None)
    try:
        pipeline = cached_pipeline(MODEL_PATH.stat().st_mtime_ns)
        st.session_state.prediction = (text, detect_language(text, pipeline))
    except (OSError, ValueError, ImportError, EOFError):
        st.session_state.pop("prediction", None)
        st.session_state.model_error = True


def prepare_detector_input():
    """Keep bidi direction and focus in the browser, where the caret lives."""
    version = st.session_state.get("input_version", 0)
    focus = "true" if st.session_state.pop("focus_input", False) else "false"
    st.html(f"""
        <script>
        function setupDetectorInput(attempts) {{
            const field = document.querySelector(".st-key-detector_input textarea");
            if (!field) {{
                if (attempts > 0) setTimeout(() => setupDetectorInput(attempts - 1), 25);
                return;
            }}
            field.dir = "auto";
            if (!field.dataset.labVersion) {{
                field.addEventListener("input", () => field.dataset.draftDirty = "");
            }}
            if (field.dataset.labVersion !== "{version}") {{
                delete field.dataset.draftDirty;
                field.dataset.labVersion = "{version}";
            }}
            if ({focus}) field.focus();
        }}
        setupDetectorInput(40);
        </script>
    """, unsafe_allow_javascript=True)


def display_score(value):
    return "≈100%" if f"{value:.1%}" == "100.0%" else f"{value:.1%}"


def home_page():
    with st.container(key="overview_hero"):
        st.html(
            '<div class="lab-cover-copy">'
            '<h1>English and Urdu Language Detection '
            '<span>Using Natural Language Processing</span></h1>'
            "<p>Explore how a classical machine learning model distinguishes English from Urdu.</p></div>"
            '<div class="lab-script-pair" aria-hidden="true">'
            '<span>Aa</span><span lang="ur" dir="rtl">اردو</span></div>'
        )
        if st.button("Open Language Detector", type="primary", key="overview_cta"):
            st.session_state.next_page = "Language Detector"
            st.rerun()
    first, second = st.columns(2, gap="large")
    with first, st.container(border=True, key="overview_nlp"):
        st.subheader("What is NLP?")
        st.write(
            "Natural Language Processing (NLP) is the study of computational methods for working with human language. "
            "Language detection can help route text to an appropriate search, translation or spelling system."
        )
    with second, st.container(border=True, key="overview_objectives"):
        st.subheader("Project objectives")
        st.markdown(
            "- Identify English and standard Urdu from typed text.\n"
            "- Show each preprocessing step and explain the model scores.\n"
            "- Measure classifier performance on a held-out test set."
        )


def detector_page():
    page_heading("Detect the language", "Enter a complete sentence in English or standard Urdu script.")
    with st.container(key="detector_workspace"):
        entry, output = st.columns([1.15, 1], gap="medium")
        with entry, st.container(border=True, key="detector_input"):
            if "detector_text" not in st.session_state:
                st.session_state.detector_text = st.session_state.get("draft", "")
            with st.container(key="detector_examples"):
                english, urdu = st.columns(2)
                english.button("English example", on_click=set_example, args=(EXAMPLES["English"],), width="stretch")
                urdu.button("اردو مثال", on_click=set_example, args=(EXAMPLES["Urdu"],), width="stretch")
            st.text_area(
                "Text to classify", height=145, max_chars=MAX_CHARACTERS, key="detector_text",
                on_change=remember_text, placeholder="Type or paste text here…",
            )
            with st.container(key="detector_actions"):
                detect, clear = st.columns(2)
                detect.button("Detect Language", type="primary", on_click=run_detection, width="stretch")
                clear.button("Clear Text", on_click=set_example, args=("",), width="stretch")
        with output, st.container(border=True, key="detector_output"):
            st.subheader("Prediction")
            with st.container(key="prediction_body"):
                show_prediction()
        prepare_detector_input()
    st.caption("The detector supports English and standard Urdu. It may flag mixed text, Roman Urdu, or other languages.")


def show_prediction():
    stored = st.session_state.get("prediction")
    result = stored[1] if stored and stored[0] == st.session_state.detector_text else None
    if st.session_state.get("model_error"):
        st.error("The model could not be loaded. Run `python train_model.py` and reload the page.")
    elif result is None:
        st.caption("Select Detect Language to see the result.")
    else:
        if result.warning:
            st.warning(result.warning)
        else:
            with st.container(key="prediction_language"):
                st.metric("Detected language", result.language)
            st.caption(f"Model confidence {display_score(result.confidence)}. This score can be wrong.")
            for label, probability in result.probabilities.items():
                st.progress(probability, text=f"{label} · {display_score(probability)}")
        with st.container(key="prediction_counts"):
            words, characters = st.columns(2)
            words.metric("Cleaned words", f"{result.word_count:,}")
            characters.metric("Original characters", f"{result.character_count:,}")


def visualizer_page():
    page_heading("Inspect the text", "See how the same sentence changes across the preprocessing steps.")
    options = {"English example": EXAMPLES["English"], "Urdu example": EXAMPLES["Urdu"]}
    if st.session_state.get("draft"):
        options["Detector text"] = st.session_state.draft
    source = st.selectbox("Text to inspect", [*options, "Enter custom text"])
    text = options.get(source)
    if text is None:
        with st.container(key="visualizer_input"):
            text = st.text_area("Custom text", max_chars=MAX_CHARACTERS)
            st.html("""
                <script>
                function setupVisualizerInput(attempts) {
                    const field = document.querySelector(".st-key-visualizer_input textarea");
                    if (field) field.dir = "auto";
                    else if (attempts > 0) setTimeout(() => setupVisualizerInput(attempts - 1), 25);
                }
                setupVisualizerInput(40);
                </script>
            """, unsafe_allow_javascript=True)
    if not text.strip():
        st.info("Enter text to see its preprocessing stages.")
        return
    result = demonstrate(text)
    if result["missing"]:
        st.warning("Missing NLTK resources. Run `python -m nltk.downloader stopwords wordnet` to enable all English steps.")
    steps = [
        ("original", "Original text", "The input as entered."),
        ("cleaned", "Cleaned text", "Links and HTML tags are removed. Digits, punctuation and decorative symbols become word boundaries."),
        ("normalized", "Normalized text", "Unicode normalization unifies compatible forms and common Urdu keyboard variants. English is lowercased."),
        ("tokens", "Tokenized text", "Whitespace separates normalized text into word tokens."),
        ("filtered", "Stopwords removed", "Common words are removed using NLTK’s English list or the project’s Urdu list."),
        ("stems", "Stemmed text", "PorterStemmer reduces English words to stems. Its suffix rules are specific to English morphology."),
        ("lemmas", "Lemmatized text", "WordNet looks up English noun base forms, for example dogs becomes dog. Urdu needs a separate lexicon and morphology."),
    ]
    st.caption("The classifier uses cleaned and normalized text. Tokenization, filtering, stemming and lemmatization are teaching demonstrations.")
    for key, title, description in steps:
        with st.container(border=True, key=f"stage_{key}"):
            st.markdown(f"**{title}**")
            st.caption(description)
            value = result[key]
            if value is None:
                st.caption("Unavailable for this script or resource setup.")
            elif not value:
                st.caption("No text remains in this step.")
            else:
                show_text("  ·  ".join(value) if isinstance(value, list) else value)


def performance_page():
    page_heading("Model performance", "Results from the saved classifier on the held-out test split.")
    metrics_path = RESULTS / "metrics.json"
    if not metrics_path.is_file():
        st.warning("Generate the dashboard data with `python train_model.py` followed by `python evaluate.py`.")
        return
    metrics = read_metrics(metrics_path.stat().st_mtime_ns)
    st.caption(
        f'**{metrics["testing_count"]:,} held-out synthetic sentences** · '
        f'{metrics["training_count"]:,} training · {metrics["sample_count"]:,} total · '
        f'Stratified split, seed {metrics["seed"]}'
    )
    with st.container(key="performance_metrics"):
        columns = st.columns(4)
        for column, label, key in zip(
            columns,
            ["Accuracy", "Macro precision", "Macro recall", "Macro F1"],
            ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
            strict=True,
        ):
            column.metric(label, f"{metrics[key]:.1%}")
    left, right = st.columns(2)
    for column, chart, alt in [
        (left, "confusion_matrix.png", "Confusion matrix"),
        (right, "dataset_distribution.png", "Distribution by language and split"),
    ]:
        with column, st.container(border=True, key=chart.removesuffix(".png")):
            image_path = RESULTS / chart
            if image_path.is_file():
                st.image(str(image_path), caption=alt, width="stretch")
            else:
                st.warning("Run `python evaluate.py` to regenerate this chart.")
    st.subheader("Classification report")
    labels = [*metrics["labels"], "macro avg", "weighted avg"]
    report = pd.DataFrame.from_dict({label: metrics["classification_report"][label] for label in labels}, orient="index")
    report.index.name = "Class"
    report["support"] = report["support"].astype(int)
    st.dataframe(report, width="stretch", column_config={
        "_index": st.column_config.TextColumn("Class", width=95),
        "precision": st.column_config.NumberColumn("Precision", format="%.3f", width=66),
        "recall": st.column_config.NumberColumn("Recall", format="%.3f", width=55),
        "f1-score": st.column_config.NumberColumn("F1", format="%.3f", width=45),
        "support": st.column_config.NumberColumn("Samples", width=62),
    })
    with st.expander("Independent manual checks"):
        st.caption("These checks exercise the user-facing detector, including its input warnings.")
        cases = pd.DataFrame(metrics["manual_checks"])
        st.dataframe(cases[["text", "expected", "observed", "matched"]], width="stretch", hide_index=True)
    st.caption("The test set shares templates with the training corpus. Evaluate on independently collected text to estimate real-world performance.")


with st.sidebar:
    st.html('<div class="lab-brand"><strong>Language Lab</strong><span>English &amp; Urdu</span></div>')
if "next_page" in st.session_state:
    st.session_state.page = st.session_state.pop("next_page")
page = st.sidebar.radio("Navigate project", PAGES, key="page", label_visibility="collapsed")

{
    "Overview": home_page,
    "Language Detector": detector_page,
    "NLP Visualizer": visualizer_page,
    "Model Performance": performance_page,
}[page]()
