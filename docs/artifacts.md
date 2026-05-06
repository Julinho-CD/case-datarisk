# Artefatos do Projeto

## Artefatos Versionados

- `artifacts/best_model.joblib`: modelo oficial usado pela página de predição.
- `artifacts/best_run.json`: metadados da run oficial.
- `artifacts/model_comparison.csv`: comparação final de modelos.
- `artifacts/val_predictions_best.csv`: predições da validação temporal oficial.
- `artifacts/public_test_scores.csv`: scores pré-computados pequenos para fallback estável da página de predição.
- `artifacts/threshold_curve.csv`: curva de threshold usada no app.
- `artifacts/threshold_analysis.csv`: leitura operacional do threshold.
- `artifacts/baseline_comparison.csv`: comparação contra baseline de negócio.
- `artifacts/calibration_curve.csv`: calibração inicial por faixas de score.
- `artifacts/calibration_metrics.json`: Brier Score e interpretação.
- `artifacts/segment_metrics.csv`: estabilidade por segmento.
- `artifacts/feature_importance.csv`, `artifacts/feature_importance.png`, `artifacts/roc_curve.csv`, `artifacts/pr_curve.csv`: artefatos de interpretação e avaliação.

Os mesmos diagnósticos principais também ficam em `reports/metrics/` para documentação técnica.

## Artefatos Removidos

- `mlruns/`: histórico completo de MLflow.
- `mlflow.db`: banco local de tracking.
- `artifacts/runs/`: duplicatas por run usadas durante exploração.
- `reports/metrics/runs/` e `reports/figures/runs/`: saídas intermediárias por run.
- `.cache/`: dados baixados/processados localmente.
- `.venv/`: ambiente virtual local.
- Caches Python e pytest.

## Por Que MLflow Completo Não Fica no Git

O histórico de MLflow é útil localmente, mas aumenta muito o repositório e duplica modelos intermediários. Para portfólio, é melhor manter uma história clara:

- tabela final de comparação;
- métricas oficiais;
- modelo final e score pré-computado;
- gráficos principais;
- instruções para reproduzir treino.

## Como Reproduzir

```bash
python -m src.make_dataset
python -m src.train
python -m src.portfolio_metrics
python -m src.evaluate
```

Por padrão, `src.train` recria `mlruns/` localmente, mas esse diretório é ignorado pelo Git. O log de modelos no MLflow fica desativado por padrão (`LOG_MLFLOW_MODELS=0`) para evitar que o diretório local volte a crescer sem necessidade.

## Observação Sobre o Modelo

O modelo oficial versionado tem cerca de 66 MB. Ele foi mantido porque permite que a página de predição funcione de forma autônoma no app público. O arquivo `artifacts/public_test_scores.csv` tem cerca de 1,2 MB e serve como fallback se o modelo não carregar no Streamlit Cloud.
