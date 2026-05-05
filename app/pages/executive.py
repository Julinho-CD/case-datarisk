import pandas as pd
import streamlit as st

from app import loaders
from app.analysis import compute_threshold_table, threshold_row


def render_top_summary(selected_row: dict | None, val_pred: pd.DataFrame | None):
    if not selected_row:
        st.warning("Nenhum modelo de benchmark está disponível.")
        return

    model_name = str(selected_row.get("model_name", "-"))
    pr_auc = float(selected_row.get("pr_auc", 0.0))
    roc_auc = float(selected_row.get("roc_auc", 0.0))
    thr = float(selected_row.get("best_threshold", 0.5))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modelo oficial", model_name)
    c2.metric("PR-AUC", f"{pr_auc:.3f}")
    c3.metric("ROC-AUC", f"{roc_auc:.3f}")
    c4.metric("Threshold recomendado", f"{thr:.2f}")

    if val_pred is not None:
        y_true = val_pred["y_true"].astype(int).values
        y_prob = val_pred["y_prob"].astype(float).values
        mm = threshold_row(compute_threshold_table(y_true, y_prob), thr).iloc[0]
        st.caption(
            f"No threshold {thr:.2f}: precisão={mm['precision']:.3f}, "
            f"recall={mm['recall']:.3f}, taxa positiva={mm['positive_rate']:.3f}."
        )

    else:
        st.info(
            "As predições de validação não estão disponíveis para esta run. "
            "As métricas-resumo continuam visíveis, mas os diagnósticos de threshold foram ocultados."
        )


def render_page(selected_row: dict | None, comparison: pd.DataFrame | None, val_pred: pd.DataFrame | None):
    if selected_row is None:
        st.info("Rode o treino primeiro: `python -m src.train`.")
        return

    st.markdown("### O que este projeto resolve")
    st.markdown(
        """
Empresas que trabalham com cobrança, crédito ou relacionamento precisam priorizar clientes
ou faturas com maior risco de atraso. O projeto transforma dados cadastrais, financeiros e
históricos de pagamento em um score de risco para apoiar essa priorização.

A solução usa um modelo de classificação para estimar o risco de inadimplência de 5 ou mais
dias. Na prática, o score pode alimentar uma fila priorizada de cobrança, revisão de risco ou
acompanhamento preventivo. O score deve ser lido principalmente como uma medida de ranking:
quanto maior o valor, maior a prioridade de análise.
"""
    )

    st.info(
        "O modelo é uma ferramenta de apoio à decisão. Ele não deve ser usado como decisão "
        "automática de crédito, bloqueio ou ação punitiva sem revisão humana e contexto de negócio."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Como usar o score**")
        st.markdown(
            """
- Pontuar faturas ou clientes elegíveis.
- Ordenar do maior para o menor risco.
- Direcionar a capacidade operacional para os casos mais relevantes.
- Revisar periodicamente os resultados da fila e ajustar a política.
"""
        )
    with col_b:
        st.markdown("**Papel do threshold**")
        st.markdown(
            """
- Threshold menor aumenta cobertura e recall, mas gera mais esforço operacional.
- Threshold maior reduz o volume da fila, mas pode deixar casos de risco sem ação.
- O ponto escolhido deve refletir capacidade do time e custo esperado de falso negativo.
"""
        )

    if comparison is not None and len(comparison) > 0:
        best3 = comparison[["model_name", "pr_auc", "roc_auc", "best_threshold"]].head(3).copy()
        best3.columns = ["Modelo", "PR-AUC", "ROC-AUC", "Melhor threshold"]
        st.markdown("**Melhores runs do benchmark**")
        st.dataframe(best3, width="stretch")

    baseline_df = loaders.load_baseline_comparison()
    if baseline_df is not None and len(baseline_df) >= 2:
        model_pr = float(baseline_df["pr_auc"].iloc[0])
        baseline_pr = float(baseline_df["pr_auc"].iloc[1])
        st.markdown("**Modelo vs baseline de negócio**")
        st.caption(
            f"O modelo oficial alcança PR-AUC {model_pr:.3f}, contra {baseline_pr:.3f} do baseline "
            "baseado em histórico de atraso. Isso importa porque PR-AUC avalia melhor a ordenação "
            "dos poucos casos positivos em uma base desbalanceada."
        )

    st.markdown("**Política de decisão sugerida**")
    if val_pred is not None:
        thr = float(selected_row.get("best_threshold", 0.5))
        y_true = val_pred["y_true"].astype(int).values
        y_prob = val_pred["y_prob"].astype(float).values
        mm = threshold_row(compute_threshold_table(y_true, y_prob), thr).iloc[0]
        st.caption(
            f"No threshold oficial {thr:.2f}, a fila de ação cobre {mm['positive_rate']*100:.1f}% "
            f"dos casos, com precisão {mm['precision']:.3f} e recall {mm['recall']:.3f}."
        )
    else:
        st.info(
            "As predições de validação não estão disponíveis para esta run, então a prévia da "
            "política de threshold não pode ser exibida."
        )

    with st.expander("Posicionamento do projeto"):
        st.markdown(
            """
- A submissão original do case técnico foi entregue primeiro.
- Esta versão é uma extensão de portfólio focada em comunicação, reprodutibilidade e suporte à decisão.
- O app foi pensado para recrutadores, avaliadores técnicos e gestores entenderem o valor do projeto rapidamente.
"""
        )
    with st.expander("O que eu faria em produção"):
        st.markdown(
            """
- Monitorar drift de dados e qualidade dos campos de entrada.
- Monitorar performance por safra e por segmento operacional.
- Recalibrar o score periodicamente se ele for usado como probabilidade.
- Revisar o threshold conforme capacidade do time e custo dos erros.
- Registrar decisões, ações tomadas e resultado financeiro/operacional.
- Evitar decisão automática sem revisão humana e contexto de negócio.
"""
        )
