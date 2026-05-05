# Resumo Executivo

## Problema

Como priorizar clientes ou faturas com maior risco de inadimplência de 5+ dias sem transformar o modelo em uma decisão automática?

## Solução

Um modelo supervisionado estima um score de risco para ordenar casos e formar uma fila priorizada de cobrança, revisão de risco ou acompanhamento preventivo.

## Resultado Oficial

- Modelo: `Random Forest`, sem SMOTE.
- PR-AUC: `0.7333`.
- ROC-AUC: `0.9562`.
- Threshold recomendado: `0.30`.
- Precision: `0.6469`.
- Recall: `0.7332`.
- F1: `0.6874`.
- Taxa acionada: `7.96%`.

## Comparação Com Baseline

O baseline de negócio usa histórico de atraso anterior. Ele alcança PR-AUC `0.3131`, enquanto o modelo oficial alcança `0.7333`, um lift de `2.34x`.

## Interpretação do Threshold

O threshold `0.30` aciona aproximadamente `8%` dos casos de validação. Threshold menor aumenta cobertura e esforço operacional. Threshold maior reduz volume, mas aumenta o risco de deixar inadimplentes fora da fila.

## Calibração

O Brier Score inicial é `0.0329`. O score deve ser usado principalmente como ranking. Para uso como probabilidade absoluta, seria necessário monitoramento e recalibração em produção.

## Estabilidade Por Segmento

Foram avaliados recortes por safra, faixa de score, faixa de valor, histórico de atraso, porte e segmento industrial. A análise é exploratória e serve para orientar monitoramento, não para declarar fairness formal.

## Limitações

- Validação oficial ainda é holdout estratificado, não validação temporal.
- Dados vêm de um desafio técnico público.
- O modelo apoia decisão humana; não deve automatizar bloqueio, punição ou crédito.
- O modelo público versionado tem cerca de `66 MB`.

## Próximos Passos

- Validação temporal oficial por safra.
- Monitoramento de drift.
- Recalibração periódica.
- Revisão de threshold por capacidade operacional.
- Medição de impacto de negócio.
