import pandas as pd
import streamlit as st

from app import loaders
from app.analysis import threshold_row
from app.charts import chart_f1, chart_pr, chart_roc


def _model_option_label(row: pd.Series) -> str:
    smote_value = pd.to_numeric(row.get("use_smote", 0), errors="coerce")
    smote_enabled = bool(int(smote_value)) if pd.notna(smote_value) else False
    smote_label = "com SMOTE" if smote_enabled else "sem SMOTE"
    model_name = str(row.get("model_name", "Modelo"))
    pr_auc = float(row.get("pr_auc", 0.0) or 0.0)
    return f"{model_name} | {smote_label} | PR-AUC {pr_auc:.4f}"


def _select_model_row(comparison: pd.DataFrame, selected_row: dict | None) -> dict:
    run_ids = comparison["run_id"].astype(str).tolist()
    label_map = {str(row["run_id"]): _model_option_label(row) for _, row in comparison.iterrows()}

    default_run_id = None
    if selected_row is not None:
        default_run_id = str(selected_row.get("run_id", "")).strip() or None
    if not default_run_id and run_ids:
        default_run_id = run_ids[0]

    current_run_id = st.session_state.get("analysis_run_id", default_run_id)
    if current_run_id not in run_ids:
        current_run_id = default_run_id

    selected_run_id = st.selectbox(
        "Modelo para análise",
        options=run_ids,
        index=run_ids.index(current_run_id) if current_run_id in run_ids else 0,
        format_func=lambda run_id: label_map.get(run_id, run_id),
        key="analysis_run_id",
    )
    return comparison.loc[comparison["run_id"].astype(str) == str(selected_run_id)].iloc[0].to_dict()


def _split_metrics_source(active_row: dict, comparison: pd.DataFrame) -> tuple[dict, bool]:
    candidates = [active_row]
    if not comparison.empty:
        candidates.append(comparison.iloc[0].to_dict())
    candidates.append(loaders.load_best_run())

    for candidate in candidates:
        if not candidate:
            continue
        n_train = pd.to_numeric(candidate.get("n_train"), errors="coerce")
        n_test = pd.to_numeric(candidate.get("n_test"), errors="coerce")
        train_share = pd.to_numeric(candidate.get("train_share"), errors="coerce")
        test_share = pd.to_numeric(candidate.get("test_share"), errors="coerce")
        if pd.notna(n_train) and pd.notna(n_test):
            return {
                "n_train": int(n_train),
                "n_test": int(n_test),
                "train_share": float(train_share) if pd.notna(train_share) else None,
                "test_share": float(test_share) if pd.notna(test_share) else None,
                "split_strategy": str(candidate.get("split_strategy", "")),
                "temporal_train_start": candidate.get("temporal_train_start"),
                "temporal_train_end": candidate.get("temporal_train_end"),
                "temporal_valid_start": candidate.get("temporal_valid_start"),
                "temporal_valid_end": candidate.get("temporal_valid_end"),
            }, candidate is active_row
    return {}, False


def render_page(comparison: pd.DataFrame | None, selected_row: dict | None):
    st.subheader("Modelagem e threshold")

    if comparison is None or len(comparison) == 0:
        st.warning("Nenhum artefato de benchmark foi encontrado. Rode `python -m src.train` e exporte os artefatos públicos.")
        return

    active_row = _select_model_row(comparison, selected_row)
    active_run_id = str(active_row.get("run_id", "")).strip()

    split_metrics, split_from_active = _split_metrics_source(active_row, comparison)
    if split_metrics:
        train_share = split_metrics.get("train_share")
        test_share = split_metrics.get("test_share")
        train_share_pct = float(train_share) * 100 if train_share is not None else 0.0
        test_share_pct = float(test_share) * 100 if test_share is not None else 0.0
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Linhas usadas para treino", f"{int(split_metrics['n_train']):,}".replace(",", "."))
        d2.metric("Linhas usadas para teste", f"{int(split_metrics['n_test']):,}".replace(",", "."))
        d3.metric("% treino", f"{train_share_pct:.1f}%")
        d4.metric("% teste", f"{test_share_pct:.1f}%")
        if split_metrics.get("split_strategy") == "temporal_holdout":
            st.caption(
                "Estratégia de validação: temporal holdout. "
                f"Treino de {split_metrics.get('temporal_train_start')} a {split_metrics.get('temporal_train_end')}; "
                f"validação de {split_metrics.get('temporal_valid_start')} a {split_metrics.get('temporal_valid_end')}. "
                "A validação cruzada é complementar; a métrica oficial vem da janela temporal."
            )
        else:
            st.caption(
                "Estratégia de validação: holdout estratificado na base rotulada de desenvolvimento. "
                "Também há validação cruzada complementar para comparar estabilidade média dos modelos."
            )
        if not split_from_active:
            st.caption("Os cards de split usam os metadados exportados do benchmark.")

    view = comparison.copy()
    view.insert(0, "rank", range(1, len(view) + 1))
    cols = [
        "rank",
        "model_name",
        "use_smote",
        "pr_auc",
        "roc_auc",
        "f1_best_threshold",
        "precision_best_threshold",
        "recall_best_threshold",
        "best_threshold",
    ]
    available = [c for c in cols if c in view.columns]
    view = view[available].copy()
    view = view.rename(
        columns={
            "rank": "Rank",
            "model_name": "Modelo",
            "use_smote": "SMOTE",
            "pr_auc": "PR-AUC",
            "roc_auc": "ROC-AUC",
            "f1_best_threshold": "F1@best",
            "precision_best_threshold": "Precisão@best",
            "recall_best_threshold": "Recall@best",
            "best_threshold": "Melhor threshold",
        }
    )
    st.dataframe(view, width="stretch", height=260)

    st.markdown("**Resumo do modelo selecionado**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("PR-AUC", f"{float(active_row.get('pr_auc', 0.0)):.4f}")
    m2.metric("ROC-AUC", f"{float(active_row.get('roc_auc', 0.0)):.4f}")
    m3.metric("F1@0.5", f"{float(active_row.get('f1_at_05', 0.0)):.4f}")
    m4.metric("F1@best", f"{float(active_row.get('f1_best_threshold', 0.0)):.4f}")
    st.caption(f"Run {active_run_id or '-'} carregada para os diagnósticos interativos abaixo.")

    baseline_df = loaders.load_baseline_comparison()
    if baseline_df is not None and not baseline_df.empty:
        st.markdown("### Modelo vs baseline de negócio")
        baseline_view = baseline_df[
            ["name", "precision", "recall", "f1", "pr_auc", "roc_auc", "positive_rate"]
        ].rename(
            columns={
                "name": "Abordagem",
                "precision": "Precisão",
                "recall": "Recall",
                "f1": "F1",
                "pr_auc": "PR-AUC",
                "roc_auc": "ROC-AUC",
                "positive_rate": "Taxa acionada",
            }
        )
        st.dataframe(baseline_view, width="stretch", hide_index=True)
        if len(baseline_df) >= 2 and float(baseline_df["pr_auc"].iloc[1]) > 0:
            lift = float(baseline_df["pr_auc"].iloc[0]) / float(baseline_df["pr_auc"].iloc[1])
            st.caption(
                f"O modelo oficial entrega PR-AUC {lift:.2f}x maior que o baseline de negócio "
                "baseado em histórico de atraso, mantendo o mesmo tamanho de fila operacional."
            )

    threshold_analysis = loaders.load_threshold_analysis()
    if threshold_analysis is not None and not threshold_analysis.empty:
        st.markdown("### Trade-off operacional do threshold")
        official_threshold = float(active_row.get("best_threshold", 0.5))
        official_row = threshold_row(threshold_analysis, official_threshold).iloc[0]
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Fila estimada", f"{int(official_row['estimated_queue_size']):,}".replace(",", "."))
        q2.metric("Precisão", f"{float(official_row['precision']):.3f}")
        q3.metric("Recall", f"{float(official_row['recall']):.3f}")
        q4.metric("Falsos negativos", f"{int(official_row['false_negative_count']):,}".replace(",", "."))
        st.caption(
            "Threshold menor aciona mais casos e aumenta recall, mas exige mais capacidade operacional. "
            "Threshold maior reduz a fila e aumenta seletividade, mas deixa mais inadimplentes fora da ação."
        )
        st.dataframe(
            threshold_analysis[
                [
                    "threshold",
                    "precision",
                    "recall",
                    "f1",
                    "positive_rate",
                    "estimated_queue_size",
                    "false_positive_count",
                    "false_negative_count",
                ]
            ],
            width="stretch",
            height=260,
        )

    calibration_curve = loaders.load_calibration_curve()
    calibration_metrics = loaders.load_calibration_metrics()
    if calibration_curve is not None and not calibration_curve.empty:
        st.markdown("### Calibração inicial")
        brier = calibration_metrics.get("brier_score") if isinstance(calibration_metrics, dict) else None
        if brier is not None:
            st.metric("Brier Score", f"{float(brier):.4f}")
        st.caption(
            "O score é útil principalmente para ranqueamento e priorização. A leitura como probabilidade "
            "absoluta deve ser feita com cautela, pois exigiria monitoramento e recalibração em produção."
        )
        st.dataframe(
            calibration_curve.rename(
                columns={
                    "calibration_bin": "Faixa de score",
                    "n_samples": "Amostras",
                    "mean_predicted_score": "Score médio previsto",
                    "observed_rate": "Taxa real",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    threshold_loader = getattr(loaders, "load_run_threshold_curve", loaders.load_threshold_curve)
    roc_loader = getattr(loaders, "load_run_roc_curve", loaders.load_roc_curve)
    pr_loader = getattr(loaders, "load_run_pr_curve", loaders.load_pr_curve)

    threshold_curve = threshold_loader(active_run_id) if threshold_loader is not loaders.load_threshold_curve else threshold_loader()
    roc_curve_df = roc_loader(active_run_id) if roc_loader is not loaders.load_roc_curve else roc_loader()
    pr_curve_df = pr_loader(active_run_id) if pr_loader is not loaders.load_pr_curve else pr_loader()
    if threshold_curve is None or threshold_curve.empty:
        st.info("Os diagnósticos de threshold não foram exportados para esta run.")
        return

    default_thr = float(active_row.get("best_threshold", 0.5))
    thr = st.slider(
        "Threshold interativo",
        min_value=0.05,
        max_value=0.95,
        value=float(min(0.95, max(0.05, default_thr))),
        step=0.01,
    )
    marker = threshold_row(threshold_curve, thr)

    g1, g2 = st.columns(2)
    with g1:
        if pr_curve_df is None or pr_curve_df.empty:
            st.info("O artefato da curva PR não está disponível.")
        else:
            pr_marker = marker[["recall", "precision"]].copy()
            st.altair_chart(chart_pr(pr_curve_df, pr_marker), use_container_width=True)
    with g2:
        if roc_curve_df is None or roc_curve_df.empty:
            st.info("O artefato da curva ROC não está disponível.")
        else:
            roc_marker = marker.assign(tpr=marker["recall"])
            st.altair_chart(chart_roc(roc_curve_df, roc_marker[["fpr", "tpr"]]), use_container_width=True)
    st.altair_chart(chart_f1(threshold_curve, marker), use_container_width=True)

    mm = marker.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Precisão", f"{mm['precision']:.3f}")
    k2.metric("Recall", f"{mm['recall']:.3f}")
    k3.metric("F1", f"{mm['f1']:.3f}")
    k4.metric("Taxa positiva", f"{mm['positive_rate']:.3f}")

    cm_df = pd.DataFrame(
        [[int(mm["tn"]), int(mm["fp"])], [int(mm["fn"]), int(mm["tp"])]],
        index=["Real 0", "Real 1"],
        columns=["Pred 0", "Pred 1"],
    )
    st.markdown("**Matriz de confusão no threshold ativo**")
    st.dataframe(cm_df, width="stretch")

    with st.expander("Como escolher o threshold"):
        st.markdown(
            """
- Threshold menor: mais casos sinalizados, maior recall e mais carga operacional.
- Threshold maior: menos casos sinalizados, mais seletividade e geralmente maior precisão.
- Ajuste o threshold conforme a capacidade do time e o custo de falso negativo.
"""
        )
