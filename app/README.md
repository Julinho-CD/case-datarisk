# Guia do App Streamlit

O app é uma demonstração pública em português do Brasil para priorização de risco de inadimplência.

- Entrypoint de deploy: `streamlit_app.py`
- Módulo interno: `app/streamlit_app.py`
- Modelo público: `artifacts/best_model.joblib`
- Run oficial: `bae757aedd63452ca31277c4dcd7bfe3`
- Validação oficial: temporal holdout, com treino de `2018-08` a `2020-12` e validação de `2021-01` a `2021-06`

## Páginas

- Visão Executiva
- EDA / Exploração dos Dados
- Modelagem
- Estabilidade por Segmento
- Explicabilidade
- Predição / Simulação

## Artefatos usados

- `artifacts/best_run.json`
- `artifacts/model_comparison.csv`
- `artifacts/best_model.joblib`
- `artifacts/public_test_scores.csv`
- `artifacts/val_predictions_best.csv`
- `artifacts/threshold_curve.csv`
- `artifacts/threshold_analysis.csv`
- `artifacts/baseline_comparison.csv`
- `artifacts/calibration_curve.csv`
- `artifacts/calibration_metrics.json`
- `artifacts/segment_metrics.csv`
- `artifacts/feature_importance.csv`

## Fluxo de dados

1. Tenta usar CSVs oficiais locais em `data/raw/`.
2. Se eles não existirem, baixa os arquivos do repositório oficial da Datarisk.
3. Salva cache local em `.cache/`, que não é versionado.
4. Gera tabelas processadas em memória para EDA, modelagem e simulação.

## Modo público

O app não depende de MLflow externo para a página de predição. Se `artifacts/best_model.joblib` estiver ausente ou fora de sincronia, a página usa `artifacts/public_test_scores.csv`. Se nem os scores estiverem disponíveis, exibe uma demo mínima com mensagem amigável em vez de quebrar a aplicação.
