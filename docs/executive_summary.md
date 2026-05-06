# Resumo Executivo

## Problema

Como priorizar clientes ou faturas com maior risco de inadimplência de 5+ dias sem transformar o modelo em uma decisão automática?

## Solução

Um modelo supervisionado estima um score de risco para ordenar casos e formar uma fila priorizada de cobrança, revisão de risco ou acompanhamento preventivo.

## Resultado Oficial

- Modelo: `Random Forest`, sem SMOTE.
- Validação oficial: temporal, com treino de `2018-08` a `2020-12` e validação de `2021-01` a `2021-06`.
- PR-AUC: `0.5546`.
- ROC-AUC: `0.9217`.
- Threshold recomendado: `0.25`.
- Precision: `0.5467`.
- Recall: `0.6455`.
- F1: `0.5920`.
- Taxa acionada: `7.42%`.

## Comparação Com Baseline

O baseline de negócio usa histórico de atraso anterior. Ele alcança PR-AUC `0.2496`, enquanto o modelo oficial alcança `0.5546`, um lift de `2.22x`.

## Interpretação do Threshold

O threshold `0.25` aciona aproximadamente `7,4%` dos casos de validação temporal. Threshold menor aumenta cobertura e esforço operacional. Threshold maior reduz volume, mas aumenta o risco de deixar inadimplentes fora da fila.

## Calibração

O Brier Score inicial é `0.0397`. O score deve ser usado principalmente como ranking. Para uso como probabilidade absoluta, seria necessário monitoramento e recalibração em produção.

## Estabilidade Por Segmento

Foram avaliados recortes por safra, faixa de score, faixa de valor, histórico de atraso, porte e segmento industrial. A análise é exploratória e serve para orientar monitoramento, não para declarar fairness formal.

## Limitações

- Validação temporal em dados históricos ainda não substitui monitoramento real em produção.
- Dados vêm de um desafio técnico público.
- O modelo apoia decisão humana; não deve automatizar bloqueio, punição ou crédito.
- O modelo público versionado tem cerca de `66 MB`.

## Próximos Passos

- Monitoramento de drift.
- Recalibração periódica.
- Revisão de threshold por capacidade operacional.
- Medição de impacto de negócio.
