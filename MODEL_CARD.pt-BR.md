# Model Card PT-BR

Este arquivo espelha o Model Card principal. Para evitar divergência, use `MODEL_CARD.md` como versão canônica.

Métricas oficiais:

- Modelo: `Random Forest`, sem SMOTE.
- Validação: holdout estratificado 80/20; validação temporal ainda é limitação documentada.
- PR-AUC: `0.7333`.
- ROC-AUC: `0.9562`.
- Threshold: `0.30`.
- Precisão: `0.6469`.
- Recall: `0.7332`.
- Baseline de negócio: histórico de atraso anterior, PR-AUC `0.3131`.
- Calibração inicial: Brier Score `0.0329`.
- Uso recomendado: ranking e priorização com revisão humana.
- Uso não recomendado: decisão automática de crédito, bloqueio ou punição.

Consulte `MODEL_CARD.md` para usos pretendidos, limitações, riscos, monitoramento e próximos passos.
