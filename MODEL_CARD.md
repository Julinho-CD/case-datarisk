# Model Card - Case Datarisk

## Visão Geral

Modelo de classificação para estimar risco de inadimplência de 5 ou mais dias e apoiar uma fila priorizada de cobrança, revisão de risco ou acompanhamento preventivo.

O modelo é apoio à decisão, não decisão automática.

## Modelo Final

- Algoritmo: `Random Forest`
- Variante: sem SMOTE
- Run oficial: `bae757aedd63452ca31277c4dcd7bfe3`
- Artefato público: `artifacts/best_model.joblib`
- Métrica de seleção: `PR-AUC`

## Target

- Coluna: `PROBABILIDADE_INADIMPLENCIA`
- Classe positiva: pagamento com atraso de `5+` dias.

## Validação

A validação oficial usa `temporal_holdout`: o modelo é treinado em safras antigas e validado nas safras mais recentes para simular uso em períodos futuros.

- Treino: `2018-08` a `2020-12`, com `63.146` linhas.
- Validação: `2021-01` a `2021-06`, com `14.267` linhas.
- Taxa positiva no treino: `7,19%`.
- Taxa positiva na validação: `6,29%`.

A validação cruzada continua existindo apenas como leitura complementar de estabilidade média dos modelos; a métrica oficial é a validação temporal.

## Métricas Oficiais

- PR-AUC: `0.5546`
- ROC-AUC: `0.9217`
- Threshold recomendado: `0.25`
- F1 no threshold: `0.5920`
- Precisão no threshold: `0.5467`
- Recall no threshold: `0.6455`
- Taxa acionada no threshold: `0.0742`

## Baseline

Baseline de negócio: priorizar casos com maior histórico de atraso anterior.

- PR-AUC do baseline: `0.2496`
- Precision no mesmo tamanho de fila: `0.3041`
- Recall no mesmo tamanho de fila: `0.3590`
- Lift de PR-AUC do modelo vs baseline: `2.22x`

Esse baseline é simples, interpretável e plausível para uma operação real. A comparação mostra que o modelo agrega sinal além de uma regra manual de histórico.

## Threshold

O threshold `0.25` é uma referência inicial baseada em F1 na validação temporal. Ele cria uma fila acionável de aproximadamente `7,4%` dos casos avaliados.

- Threshold menor: mais casos acionados, maior recall e maior esforço operacional.
- Threshold maior: menos casos acionados, maior seletividade e maior risco de deixar inadimplentes fora da fila.

Em produção, o threshold deve ser revisado conforme capacidade do time, custo de falso positivo e custo de falso negativo.

## Calibração

- Brier Score: `0.0397`

O score é útil principalmente para ranking e priorização. A leitura como probabilidade absoluta deve ser feita com cautela, pois exigiria monitoramento e recalibração periódica em produção.

## Estabilidade Por Segmento

Foram avaliados recortes por:

- Safra de validação.
- Faixa de score.
- Faixa de valor.
- Histórico de atraso.
- Porte.
- Segmento industrial.

Essa análise não é fairness formal. Ela serve para identificar recortes em que o desempenho pode ser mais frágil e onde o monitoramento deveria ser mais atento.

## Uso Pretendido

- Ordenar clientes/faturas por risco.
- Priorizar filas de cobrança e acompanhamento.
- Apoiar revisão humana de risco.
- Simular impacto operacional de thresholds.
- Comunicar trade-offs entre cobertura e esforço.

## Usos Não Recomendados

- Aprovação, bloqueio ou punição automática.
- Decisão individual sem revisão humana.
- Interpretação do score como probabilidade calibrada sem monitoramento.
- Uso em população diferente sem nova validação.
- Uso como análise formal de fairness.

## Limitações

- A validação temporal foi implementada, mas ainda não substitui validação em produção com acompanhamento de ações e resultados reais.
- Dados vêm de um desafio técnico público, não de produção.
- Modelo pode capturar associações históricas, não causalidade.
- Modelo final versionado tem cerca de 66 MB.
- O histórico completo de MLflow foi removido do repositório para manter o projeto enxuto.

## Monitoramento Necessário

- Drift de dados.
- Performance por safra.
- Performance por segmento.
- Calibração do score.
- Volume acionado por threshold.
- Resultado operacional das ações tomadas.
- Taxa de falsos negativos em recortes críticos.

## Próximos Passos

- Monitorar a validação temporal em novas safras.
- Recalibrar score periodicamente se for usado como probabilidade absoluta.
- Avaliar modelo menor para reduzir o artefato público.
- Criar monitoramento de drift e performance.
- Medir impacto financeiro/operacional da fila priorizada.
