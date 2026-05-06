import pandas as pd
import streamlit as st

from app import loaders


def _format_pct(value: float | int | None) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value) * 100:.1f}%"


def _format_int(value: float | int | None) -> str:
    if pd.isna(value):
        return "-"
    return f"{int(value):,}".replace(",", ".")


def _sort_segment_view(view: pd.DataFrame, segment_name: str) -> pd.DataFrame:
    view = view.copy()
    if segment_name == "Faixa de score":
        order = {f"Q{i}": i for i in range(1, 6)}
        view["_sort_key"] = view["segment_value"].map(order).fillna(999)
        return view.sort_values("_sort_key").drop(columns=["_sort_key"])
    if segment_name == "Safra de validacao":
        return view.sort_values("segment_value", ascending=False)
    if segment_name == "Historico de atraso":
        order = {"sem atraso previo": 0, "1 atraso": 1, "2-3 atrasos": 2, "4+ atrasos": 3}
        view["_sort_key"] = view["segment_value"].map(order).fillna(999)
        return view.sort_values("_sort_key").drop(columns=["_sort_key"])
    return view.sort_values("n_samples", ascending=False)


def _segment_caption(segment_name: str) -> str:
    captions = {
        "Faixa de score": (
            "Mostra se o ranking concentra inadimplência nas maiores faixas de score. "
            "É esperado que faixas baixas tenham recall zero no threshold oficial, porque não entram na fila."
        ),
        "Faixa de valor": "Ajuda a ver se o modelo mantém qualidade em contas de menor e maior valor.",
        "Historico de atraso": "Compara clientes sem atraso prévio, com poucos atrasos e com histórico forte.",
        "Porte": "Mostra se o desempenho muda entre portes de empresa.",
        "Safra de validacao": "Indica estabilidade ao longo dos meses da janela de validação temporal.",
        "Segmento industrial": "Compara setores de atuação e ajuda a priorizar monitoramento por carteira.",
    }
    return captions.get(segment_name, "Recorte operacional usado para monitorar consistência do modelo.")


def _format_metric_table(df: pd.DataFrame) -> pd.DataFrame:
    display = df.copy()
    if "notes" in display.columns:
        display["notes"] = display["notes"].fillna("").replace({"None": "", "nan": ""})
    if "n_samples" in display.columns:
        display["n_samples"] = display["n_samples"].map(_format_int)
    for column in ["target_rate", "precision", "recall", "f1", "pr_auc", "positive_rate"]:
        if column in display.columns:
            display[column] = display[column].map(_format_pct)
    return display


def render_page(selected_row: dict | None):
    st.subheader("Estabilidade por segmento")
    st.caption(
        "Esta leitura verifica se o modelo mantém desempenho razoável em recortes relevantes. "
        "Não é uma análise formal de fairness; é uma checagem inicial de estabilidade operacional."
    )

    segment_df = loaders.load_segment_metrics()
    if segment_df is None or segment_df.empty:
        st.info("Nenhum artefato de segmento foi encontrado. Rode `python -m src.portfolio_metrics`.")
        return

    threshold = float((selected_row or {}).get("best_threshold", 0.30))
    st.info(
        f"Os indicadores usam o threshold oficial {threshold:.2f}. "
        "Diferenças fortes entre segmentos indicam onde monitorar o modelo com mais atenção."
    )

    segment_names = segment_df["segment_name"].dropna().unique().tolist()
    selected_segment = st.selectbox("Segmento", options=segment_names, index=0)
    view = segment_df.loc[segment_df["segment_name"] == selected_segment].copy()
    view = _sort_segment_view(view, selected_segment)
    st.caption(_segment_caption(selected_segment))

    c1, c2, c3 = st.columns(3)
    c1.metric("Recortes avaliados", f"{len(view)}")
    c2.metric("Maior taxa real", _format_pct(view["target_rate"].max()))
    c3.metric("Menor recall", _format_pct(view["recall"].min()))

    main_columns = [
        "segment_value",
        "n_samples",
        "target_rate",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "positive_rate",
        "notes",
    ]
    display = _format_metric_table(view[main_columns]).rename(
        columns={
            "segment_value": "Valor do segmento",
            "n_samples": "Amostras",
            "target_rate": "Taxa real",
            "precision": "Precisão",
            "recall": "Recall",
            "f1": "F1",
            "pr_auc": "PR-AUC",
            "positive_rate": "Taxa acionada",
            "notes": "Notas",
        }
    )
    st.dataframe(display, width="stretch", height=360, hide_index=True)

    low_recall = view.sort_values("recall", ascending=True).head(3)
    high_risk = view.sort_values("target_rate", ascending=False).head(3)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Recortes com menor recall**")
        low_recall_display = _format_metric_table(
            low_recall[["segment_value", "n_samples", "target_rate", "recall", "precision"]]
        ).rename(
            columns={
                "segment_value": "Recorte",
                "n_samples": "Amostras",
                "target_rate": "Taxa real",
                "recall": "Recall",
                "precision": "Precisão",
            }
        )
        st.dataframe(low_recall_display, width="stretch", hide_index=True)
    with col_b:
        st.markdown("**Recortes com maior taxa real**")
        high_risk_display = _format_metric_table(
            high_risk[["segment_value", "n_samples", "target_rate", "recall", "precision"]]
        ).rename(
            columns={
                "segment_value": "Recorte",
                "n_samples": "Amostras",
                "target_rate": "Taxa real",
                "recall": "Recall",
                "precision": "Precisão",
            }
        )
        st.dataframe(high_risk_display, width="stretch", hide_index=True)

    with st.expander("Como interpretar"):
        st.markdown(
            """
- Um bom resultado agregado pode esconder fragilidade em algum segmento.
- Recortes pequenos devem ser lidos como sinal exploratório, não como conclusão.
- Em produção, eu monitoraria performance por safra, faixa de score, valor em aberto e histórico de atraso.
"""
        )
