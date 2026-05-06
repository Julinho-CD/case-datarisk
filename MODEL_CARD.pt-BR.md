# Model Card PT-BR

Este arquivo espelha o Model Card principal. Para evitar divergência, use `MODEL_CARD.md` como versão canônica.

Métricas oficiais:

- Modelo: `Random Forest`, sem SMOTE.
- Validação: temporal holdout; treino de `2018-08` a `2020-12` e validação de `2021-01` a `2021-06`.
- PR-AUC: `0.5546`.
- ROC-AUC: `0.9217`.
- Threshold: `0.25`.
- Precisão: `0.5467`.
- Recall: `0.6455`.
- Baseline de negócio: histórico de atraso anterior, PR-AUC `0.2496`.
- Calibração inicial: Brier Score `0.0397`.
- Uso recomendado: ranking e priorização com revisão humana.
- Uso não recomendado: decisão automática de crédito, bloqueio ou punição.

Consulte `MODEL_CARD.md` para usos pretendidos, limitações, riscos, monitoramento e próximos passos.
