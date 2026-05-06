# Resumo Executivo PT-BR

Este arquivo espelha `docs/executive_summary.md`, que é a versão canônica.

Métricas oficiais:

- Modelo: `Random Forest`, sem SMOTE.
- Validação: temporal holdout, treino de `2018-08` a `2020-12` e validação de `2021-01` a `2021-06`.
- PR-AUC: `0.5546`.
- ROC-AUC: `0.9217`.
- Threshold: `0.25`.
- Precision: `0.5467`.
- Recall: `0.6455`.
- Baseline de negócio PR-AUC: `0.2496`.
- Brier Score: `0.0397`.

Limitação principal: a validação temporal histórica ainda não substitui monitoramento e validação em produção.
