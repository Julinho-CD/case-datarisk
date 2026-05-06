# Case Datarisk - Priorização de Risco de Inadimplência

Esta versão PT-BR espelha o README principal do projeto. Para evitar divergência de métricas e narrativa, use `README.md` como documento canônico.

Resumo oficial da V4:

- Modelo oficial: `Random Forest`, sem SMOTE.
- Target: inadimplência/atraso de `5+` dias.
- Validação oficial: temporal holdout, treino de `2018-08` a `2020-12` e validação de `2021-01` a `2021-06`.
- PR-AUC: `0.5546`.
- ROC-AUC: `0.9217`.
- Threshold recomendado: `0.25`.
- Precisão: `0.5467`.
- Recall: `0.6455`.
- Baseline de negócio: histórico de atraso anterior.
- PR-AUC do baseline: `0.2496`.
- Lift de PR-AUC vs baseline: `2.22x`.
- Calibração inicial: Brier Score `0.0397`; score recomendado principalmente para ranking.
- Segmentos avaliados: safra, score, valor, porte, histórico de atraso e segmento industrial.

Documentos principais:

- README canônico: `README.md`
- Model Card: `MODEL_CARD.md`
- Artefatos: `docs/artifacts.md`
- Auditoria de limpeza: `docs/maintenance/cleanup_audit.md`
- Releases: `docs/releases/v2.md`, `docs/releases/v3.md`, `docs/releases/v4_temporal_validation.md`
