# Case Datarisk - Priorização de Risco de Inadimplência

Esta versão PT-BR espelha o README principal do projeto. Para evitar divergência de métricas e narrativa, use `README.md` como documento canônico.

Resumo oficial da V2/V3:

- Modelo oficial: `Random Forest`, sem SMOTE.
- Target: inadimplência/atraso de `5+` dias.
- Validação oficial: holdout estratificado 80/20, com limitação temporal documentada.
- PR-AUC: `0.7333`.
- ROC-AUC: `0.9562`.
- Threshold recomendado: `0.30`.
- Precisão: `0.6469`.
- Recall: `0.7332`.
- Baseline de negócio: histórico de atraso anterior.
- PR-AUC do baseline: `0.3131`.
- Lift de PR-AUC vs baseline: `2.34x`.
- Calibração inicial: Brier Score `0.0329`; score recomendado principalmente para ranking.
- Segmentos avaliados: safra, score, valor, porte, histórico de atraso e segmento industrial.

Documentos principais:

- README canônico: `README.md`
- Model Card: `MODEL_CARD.md`
- Artefatos: `docs/artifacts.md`
- Auditoria de limpeza: `docs/maintenance/cleanup_audit.md`
- Releases: `docs/releases/v2.md`, `docs/releases/v3.md`
