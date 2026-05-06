import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.loaders import load_best_run, load_model_comparison, load_val_predictions_best
from app.pages import eda, executive, explainability, modeling, prediction, stability

ENABLE_CUSTOM_CHROME_CSS = False


def debug_log(message: str):
    print(f"[streamlit-app] {message}", flush=True)


def safe_render(label: str, render_fn, *args, **kwargs):
    try:
        return render_fn(*args, **kwargs)
    except Exception as exc:
        debug_log(f"{label} failed: {exc!r}")
        st.error(f"Falha ao renderizar: {label}.")
        st.exception(exc)
        return None


def render_style(enabled: bool = False):
    base_css = """
    <style>
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(15,23,42,0.88), rgba(2,6,23,0.72));
        border: 1px solid rgba(59,130,246,0.18);
        border-radius: 16px;
        padding: 0.45rem 0.7rem;
    }
    div[data-testid="stMetric"] * {
        color: #F8FAFC !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #CBD5E1 !important;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
        font-weight: 700;
    }
    div[data-testid="stAlert"] {
        border: 1px solid rgba(148,163,184,0.35) !important;
        border-radius: 16px;
    }
    div[data-testid="stExpander"] {
        border: 1px solid rgba(56,189,248,0.18);
        border-radius: 18px;
        background: linear-gradient(180deg, rgba(15,23,42,0.86), rgba(2,6,23,0.72));
        box-shadow: 0 16px 32px rgba(2,6,23,0.22);
        overflow: hidden;
    }
    div[data-testid="stExpander"] details {
        background: transparent;
    }
    div[data-testid="stExpander"] summary {
        padding-top: 0.15rem;
        padding-bottom: 0.15rem;
    }
    div[data-testid="stExpander"] summary p {
        font-weight: 600;
        letter-spacing: 0.01em;
        color: #F8FAFC !important;
    }
    div[data-testid="stExpander"] details[open] {
        border-color: rgba(59,130,246,0.26);
    }
    div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
        padding-top: 0.2rem;
    }
    div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] * {
        color: #E2E8F0 !important;
    }
    div[data-testid="stToolbar"] {
        visibility: hidden;
    }
    @media (max-width: 700px) {
        div[data-testid="stMetric"] {
            padding: 0.55rem 0.65rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.15rem;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 0.35rem;
        }
    }
    </style>
    """

    chrome_css = """
    <style>
    section[data-testid="stSidebar"] {
        display: none !important;
    }
    button[kind="header"][aria-label="Open sidebar"] {
        display: none !important;
    }
    button[kind="header"][aria-label="Close sidebar"] {
        display: none !important;
    }
    </style>
    """

    if not enabled:
        debug_log("custom chrome CSS disabled for debugging")

    st.markdown(base_css + (chrome_css if enabled else ""), unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="Datarisk - Priorização de Inadimplência",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    debug_log("app started")

    render_style(enabled=ENABLE_CUSTOM_CHROME_CSS)
    st.title("Case Datarisk: Priorização de Risco de Inadimplência")

    comparison = None
    best_run = {}
    selected_run_id = None
    selected_row = None
    val_pred: pd.DataFrame | None = None

    try:
        comparison = load_model_comparison()
    except Exception as exc:
        debug_log(f"load_model_comparison failed: {exc!r}")
        st.error("Não foi possível carregar o artefato de comparação de modelos.")
        st.exception(exc)

    try:
        best_run = load_best_run()
    except Exception as exc:
        debug_log(f"load_best_run failed: {exc!r}")
        st.error("Não foi possível carregar o artefato da run oficial.")
        st.exception(exc)

    try:
        val_pred = load_val_predictions_best()
    except Exception as exc:
        debug_log(f"load_val_predictions_best failed: {exc!r}")
        st.error("Não foi possível carregar as predições de validação.")
        st.exception(exc)

    if comparison is None or len(comparison) == 0:
        st.warning(
            "Nenhum artefato público de benchmark foi encontrado. Rode `python -m src.train` "
            "e versione a pasta `artifacts/` gerada."
        )
    else:
        best_run_id = str(best_run.get("run_id", "")).strip()
        if best_run_id and "run_id" in comparison.columns:
            official_row = comparison[comparison["run_id"].astype(str) == best_run_id]
            if not official_row.empty:
                selected_row = official_row.iloc[0].to_dict()

        if selected_row is None:
            selected_row = comparison.iloc[0].to_dict()

    if selected_row is None and best_run:
        selected_row = dict(best_run)

    if selected_row is not None:
        selected_run_id = str(selected_row.get("run_id", best_run.get("run_id", ""))).strip() or None
        valid_run_ids = comparison["run_id"].astype(str).tolist() if comparison is not None and "run_id" in comparison.columns else []
        current_analysis_run = str(st.session_state.get("analysis_run_id", "")).strip()
        if not current_analysis_run or (valid_run_ids and current_analysis_run not in valid_run_ids):
            st.session_state["analysis_run_id"] = selected_run_id

    debug_log(
        "artifacts: "
        f"comparison_loaded={comparison is not None and len(comparison) > 0}, "
        f"best_run_loaded={bool(best_run)}, "
        f"val_pred_loaded={val_pred is not None}"
    )

    safe_render("executive.render_top_summary", executive.render_top_summary, selected_row, val_pred)

    page_labels = {
        "executive": "Visão Executiva",
        "eda": "EDA / Exploração dos Dados",
        "modeling": "Modelagem",
        "stability": "Estabilidade por Segmento",
        "explainability": "Explicabilidade",
        "prediction": "Predição / Simulação",
    }

    if "active_page" not in st.session_state:
        st.session_state.active_page = "executive"

    active_page = st.radio(
        "Seção",
        options=list(page_labels.keys()),
        format_func=lambda key: page_labels[key],
        horizontal=True,
        key="active_page",
        label_visibility="collapsed",
    )

    debug_log(f"active_page={active_page}")

    page_dispatch = {
        "executive": ("executive.render_page", executive.render_page, (selected_row, comparison, val_pred)),
        "eda": ("eda.render_page", eda.render_page, (selected_row, selected_run_id)),
        "modeling": ("modeling.render_page", modeling.render_page, (comparison, selected_row)),
        "stability": ("stability.render_page", stability.render_page, (selected_row,)),
        "explainability": ("explainability.render_page", explainability.render_page, (comparison, selected_row)),
        "prediction": ("prediction.render_page", prediction.render_page, (selected_row,)),
    }

    page_label, page_fn, page_args = page_dispatch[active_page]
    safe_render(page_label, page_fn, *page_args)
