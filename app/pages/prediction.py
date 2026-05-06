import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.charts import AXIS_X, PALETTE
from app.loaders import current_data_settings, load_feature_data, load_public_model, load_public_test_scores
from src.config import BEST_MODEL_ARTIFACT_PATH, TARGET_COL


def _minimal_demo_scores(threshold: float) -> pd.DataFrame:
    demo = pd.DataFrame(
        {
            "ID_CLIENTE": ["DEMO-001", "DEMO-002", "DEMO-003"],
            "SAFRA_REF": ["demo", "demo", "demo"],
            TARGET_COL: [0.82, 0.41, 0.12],
            "VALOR_A_PAGAR": [85000.0, 42000.0, 12000.0],
            "QTDE_ATRASOS_ANT": [4, 1, 0],
        }
    )
    demo["risk_classified"] = (demo[TARGET_COL] >= threshold).astype(int)
    return demo


def _score_with_model() -> tuple[pd.DataFrame | None, str | None]:
    data_source, refresh = current_data_settings()
    _, test_fe = load_feature_data(data_source, refresh)
    if test_fe is None:
        return None, "dados processados indisponíveis"

    try:
        model, model_source_ref = load_public_model()
    except FileNotFoundError:
        return None, f"modelo não encontrado em {BEST_MODEL_ARTIFACT_PATH.as_posix()}"

    drop_cols = [TARGET_COL, "DIAS_ATRASO", "DATA_PAGAMENTO"]
    X_test = test_fe.drop(columns=[c for c in drop_cols if c in test_fe.columns], errors="ignore")

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Found unknown categories in columns .* encoded as all zeros",
            category=UserWarning,
        )
        try:
            test_prob = model.predict_proba(X_test)[:, 1]
        except Exception as exc:
            return None, f"falha ao pontuar com o modelo oficial: {exc}"

    base_pred_cols = [
        c
        for c in [
            "ID_CLIENTE",
            "SAFRA_REF",
            "VALOR_A_PAGAR",
            "VALOR_RELATIVO_RENDA",
            "QTDE_ATRASOS_ANT",
            "TICKET_MEDIO_ANT",
        ]
        if c in test_fe.columns
    ]

    pred_df = test_fe[base_pred_cols].copy()
    if "ID_CLIENTE" not in pred_df.columns:
        pred_df["ID_CLIENTE"] = np.arange(1, len(pred_df) + 1)
    if "SAFRA_REF" not in pred_df.columns:
        pred_df["SAFRA_REF"] = pd.NaT

    pred_df[TARGET_COL] = test_prob
    pred_df["SAFRA_REF"] = pd.to_datetime(pred_df["SAFRA_REF"], errors="coerce").astype(str)
    return pred_df, f"Modelo oficial carregado e usado para pontuar a base (`{model_source_ref}`)."


def render_page(selected_row: dict | None):
    st.subheader("Predição e simulação")
    st.caption("Simule filas operacionais usando score de risco, threshold e ranking de priorização.")

    default_thr = float(selected_row.get("best_threshold", 0.5)) if selected_row else 0.5
    thr = st.slider(
        "Threshold ativo de priorização",
        min_value=0.05,
        max_value=0.95,
        value=float(min(0.95, max(0.05, default_thr))),
        step=0.01,
    )

    pred_df, model_status = _score_with_model()
    if pred_df is not None:
        st.success(model_status)
    else:
        score_df = load_public_test_scores()
        if score_df is not None and not score_df.empty:
            pred_df = score_df.copy()
            st.info(
                "Para manter a demonstração pública estável, esta página está usando scores "
                "pré-computados gerados pelo pipeline oficial."
            )
            with st.expander("Detalhe técnico do fallback"):
                st.caption(model_status or "Modelo oficial não usado nesta execução.")
        else:
            pred_df = _minimal_demo_scores(thr)
            st.warning(
                "Os artefatos de pontuação não estão disponíveis neste ambiente. "
                "Rode o pipeline localmente para regenerá-los. A tabela abaixo é apenas uma demo mínima."
            )
            with st.expander("Detalhe técnico do fallback"):
                st.caption(model_status or "Nenhum artefato de pontuação encontrado.")

    pred_df["risk_classified"] = (pred_df[TARGET_COL] >= thr).astype(int)

    n_rows = len(pred_df)
    above_thr_n = int(pred_df["risk_classified"].sum())
    above_thr_pct = (above_thr_n / n_rows * 100.0) if n_rows else 0.0
    p90 = float(pred_df[TARGET_COL].quantile(0.9))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Linhas pontuadas", f"{n_rows:,}".replace(",", "."))
    c2.metric("Score médio", f"{pred_df[TARGET_COL].mean():.4f}")
    c3.metric("P90", f"{p90:.4f}")
    c4.metric("% acima do threshold", f"{above_thr_pct:.2f}%")

    with st.expander("Política de decisão de negócio"):
        st.markdown(
            """
- Mantenha o threshold recomendado como política inicial.
- Reduza o threshold quando prevenção de risco e cobertura forem prioridade.
- Aumente o threshold quando a capacidade operacional estiver restrita.
- Revise o tamanho da fila conforme SLA, resultados de cobrança e capacidade do time.
"""
        )

    hist_df = pred_df.assign(bin=pd.cut(pred_df[TARGET_COL], bins=np.linspace(0, 1, 21), include_lowest=True))
    hist_df = hist_df["bin"].value_counts().sort_index().reset_index(name="count")
    hist_df["label"] = hist_df["bin"].astype(str)
    hist_df["count_label"] = hist_df["count"].map(lambda value: f"{int(value):,}".replace(",", "."))
    hist_sort = hist_df["label"].tolist()
    hist_base = alt.Chart(hist_df).encode(
        y=alt.Y("label:N", sort=hist_sort, axis=AXIS_X, title="Faixa de score"),
        x=alt.X("count:Q", title="Quantidade"),
        tooltip=[
            alt.Tooltip("label:N", title="Faixa de score"),
            alt.Tooltip("count:Q", title="Quantidade", format=","),
        ],
    )
    hist_bars = hist_base.mark_bar(color=PALETTE["blue"], cornerRadiusEnd=4)
    hist_labels = hist_base.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        color="#E2E8F0",
        fontSize=12,
    ).encode(text="count_label:N")
    st.altair_chart(
        (hist_bars + hist_labels).properties(height=420),
        use_container_width=True,
    )

    st.markdown("**Tabela de priorização**")
    top_n = st.selectbox("Top N casos de maior risco", [20, 50, 100, 200], index=0)
    prio_cols = [
        "ID_CLIENTE",
        "SAFRA_REF",
        TARGET_COL,
        "risk_classified",
        "VALOR_A_PAGAR",
        "VALOR_RELATIVO_RENDA",
        "QTDE_ATRASOS_ANT",
        "TICKET_MEDIO_ANT",
    ]
    prio_cols = [c for c in prio_cols if c in pred_df.columns]

    top_df = pred_df.sort_values(TARGET_COL, ascending=False).head(int(top_n))[prio_cols].copy()
    st.dataframe(top_df, width="stretch", height=420)

    csv_bytes = top_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Baixar top casos priorizados",
        data=csv_bytes,
        file_name="top_prioritized_cases.csv",
        mime="text/csv",
        width="stretch",
    )
