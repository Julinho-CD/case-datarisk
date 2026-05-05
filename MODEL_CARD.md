# Model Card - Case Datarisk

## Visão Geral

Modelo de classificação para estimar risco de inadimplência de 5 ou mais dias e apoiar uma fila priorizada de cobrança, revisão de risco ou acompanhamento preventivo.

O modelo é apoio à decisão, não decisão automática.

## Modelo Final

- Algoritmo: `Random Forest`
- Variante: sem SMOTE
- Run oficial: `ae0190fa9fd84203be2f2e9fc02648ad`
- Artefato público: `artifacts/best_model.joblib`
- Métrica de seleção: `PR-AUC`

## Target

- Coluna: `PROBABILIDADE_INADIMPLENCIA`
- Classe positiva: pagamento com atraso de `5+` dias.

## Validação

A validação oficial atual usa holdout estratificado 80/20 na base rotulada de desenvolvimento, com validação cruzada complementar para estabilidade média dos modelos.

Limitação importante: esta versão ainda não usa validação temporal oficial. O dataset contém `SAFRA_REF`, então um próximo passo natural é treinar em safras anteriores e validar nas safras mais recentes para simular uso futuro.

## Métricas Oficiais

- PR-AUC: `0.7333`
- ROC-AUC: `0.9562`
- Threshold recomendado: `0.30`
- F1 no threshold: `0.6874`
- Precisão no threshold: `0.6469`
- Recall no threshold: `0.7332`
- Taxa acionada no threshold: `0.0796`

## Baseline

Baseline de negócio: priorizar casos com maior histórico de atraso anterior.

- PR-AUC do baseline: `0.3131`
- Precision no mesmo tamanho de fila: `0.3547`
- Recall no mesmo tamanho de fila: `0.4020`
- Lift de PR-AUC do modelo vs baseline: `2.34x`

Esse baseline é simples, interpretável e plausível para uma operação real. A comparação mostra que o modelo agrega sinal além de uma regra manual de histórico.

## Threshold

O threshold `0.30` é uma referência inicial baseada em F1 no holdout. Ele cria uma fila acionável de aproximadamente `8,0%` dos casos avaliados.

- Threshold menor: mais casos acionados, maior recall e maior esforço operacional.
- Threshold maior: menos casos acionados, maior seletividade e maior risco de deixar inadimplentes fora da fila.

Em produção, o threshold deve ser revisado conforme capacidade do time, custo de falso positivo e custo de falso negativo.

## Calibração

- Brier Score: `0.0329`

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

- Validação temporal ainda não é oficial.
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

- Implementar validação temporal oficial.
- Recalibrar score em janela temporal.
- Avaliar modelo menor para reduzir o artefato público.
- Criar monitoramento de drift e performance.
- Medir impacto financeiro/operacional da fila priorizada.
