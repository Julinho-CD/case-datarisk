# Guia do App Streamlit

O app é uma demonstração pública em português do Brasil para priorização de risco de inadimplência.

- Entrypoint de deploy: `streamlit_app.py`
- Módulo interno: `app/streamlit_app.py`
- Modelo público: `artifacts/best_model.joblib`
- Run oficial: `ae0190fa9fd84203be2f2e9fc02648ad`
- Validação oficial: holdout estratificado 80/20, com limitação temporal documentada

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

O app não depende de MLflow externo para a página de predição. Se `artifacts/best_model.joblib` estiver ausente ou fora de sincronia, a página exibe uma mensagem amigável em vez de quebrar a aplicação.
