# Case Datarisk - Priorização de Risco de Inadimplência

App publicado: <https://case-datarisk-jdfxfrycsxjsqij3ghcvva.streamlit.app/>

Projeto end-to-end de Ciência de Dados para priorizar risco de inadimplência de 5+ dias, usando validação temporal, baseline de negócio, análise de threshold, calibração inicial, estabilidade por segmento e app Streamlit.

O objetivo não é automatizar uma decisão de crédito. O modelo apoia uma fila priorizada de cobrança, revisão de risco ou acompanhamento preventivo, com revisão humana e ajuste de threshold conforme capacidade operacional.

![Demo do app](docs/images/app_demo.gif)

**Diferenciais do projeto**

- Validação temporal oficial, simulando treino no passado e avaliação em safras futuras.
- Comparação com baseline de negócio baseado em histórico de atraso.
- Discussão operacional de threshold, fila priorizada e trade-off entre precisão e recall.
- Model Card, documentação de artefatos, CI e app público com fallback de predição.

## Como avaliar este projeto em 2 minutos

1. Acesse o app publicado.
2. Leia a Visão Executiva.
3. Compare o modelo com o baseline de negócio.
4. Veja o trade-off operacional do threshold.
5. Abra a análise de estabilidade por segmento.
6. Consulte o Model Card e as limitações.

## Case Study

### Contexto de negócio

Empresas que operam crédito, cobrança ou relacionamento precisam decidir onde concentrar esforço. Sem priorização por risco, a equipe pode gastar tempo com casos de baixa urgência e deixar faturas de maior risco sem ação.

### Objetivo

Criar uma solução end-to-end para estimar risco de atraso de 5+ dias e ordenar casos por prioridade operacional.

### Abordagem

O projeto cobre ingestão de dados públicos do case, engenharia de features, treinamento supervisionado, comparação de modelos, explicabilidade, análise de threshold, baseline de negócio, calibração inicial, estabilidade por segmento e app Streamlit.

### Resultado

O modelo oficial é uma Random Forest sem SMOTE, selecionada por PR-AUC. Ele supera um baseline simples baseado em histórico de atraso e permite ajustar o volume da fila pelo threshold.

### Decisão operacional

O threshold recomendado é `0.25`. Nesse ponto, a fila cobre cerca de `7,4%` dos casos da validação temporal, com precisão `0.5467` e recall `0.6455`.

### Limitações

A validação oficial é temporal: o modelo foi treinado em safras de `2018-08` a `2020-12` e validado nas safras mais recentes, de `2021-01` a `2021-06`. O score deve ser interpretado principalmente como ranking; leitura como probabilidade absoluta exige monitoramento e recalibração.

### O que eu faria em produção

- Monitorar drift de dados e qualidade dos campos de entrada.
- Monitorar performance por safra e por segmento.
- Recalibrar o score periodicamente se ele for usado como probabilidade.
- Revisar o threshold conforme capacidade operacional e custo dos erros.
- Registrar decisões, ações tomadas e resultado operacional.
- Evitar uso automático sem revisão humana.

## Principais resultados da Versão 4

- Modelo oficial: `Random Forest`, sem SMOTE.
- Target: `PROBABILIDADE_INADIMPLENCIA`, positivo para atraso `>= 5` dias.
- Validação oficial: `temporal_holdout`, treinando em `2018-08` a `2020-12` e validando em `2021-01` a `2021-06`.
- Volume de treino: `63.146` linhas, taxa positiva `7,19%`.
- Volume de validação: `14.267` linhas, taxa positiva `6,29%`.
- Métrica de seleção: `PR-AUC`, mais informativa para classe positiva minoritária.
- PR-AUC: `0.5546`.
- ROC-AUC: `0.9217`.
- Threshold recomendado: `0.25`.
- F1 no threshold: `0.5920`.
- Precisão no threshold: `0.5467`.
- Recall no threshold: `0.6455`.
- Baseline de negócio: histórico de atraso anterior.
- PR-AUC do baseline: `0.2496`.
- Lift de PR-AUC vs baseline: `2.22x`.
- Brier Score: `0.0397`.
- Análise por segmento: safra, faixa de score, faixa de valor, porte, histórico de atraso e segmento industrial.

## Por que PR-AUC

A base é desbalanceada: a classe positiva é minoria. Em cenários assim, ROC-AUC pode parecer muito alta mesmo quando o modelo ainda tem dificuldade para capturar os casos raros. PR-AUC foca a relação entre precisão e recall da classe positiva, por isso conversa melhor com a pergunta de negócio: entre os casos priorizados, quantos realmente atrasam e quantos dos atrasos o modelo consegue cobrir?

Precision indica a qualidade da fila acionada. Recall indica a cobertura dos inadimplentes. O threshold controla o esforço operacional: menor threshold aumenta cobertura e volume; maior threshold reduz a fila, mas deixa mais casos de risco fora da ação.

## O que este projeto demonstra

- Formulação de problema de negócio.
- Engenharia de features com cuidado contra leakage.
- Modelagem supervisionada para dados desbalanceados.
- Comparação com baseline de negócio.
- Avaliação por PR-AUC, precision, recall e F1.
- Escolha e comunicação de threshold operacional.
- Calibração inicial e interpretação responsável do score.
- Análise de estabilidade por segmento.
- Explicabilidade sem confundir associação com causalidade.
- Deploy demonstrativo com Streamlit.
- Limpeza de artefatos e documentação de reprodutibilidade.

## Estrutura

```text
.
+-- app/                  # Streamlit app e páginas
+-- artifacts/            # Artefatos públicos pequenos usados pelo app
+-- data/                 # README de dados; CSVs brutos não são versionados
+-- docs/                 # Documentação, releases e auditoria
+-- notebooks/            # Notebooks exploratórios
+-- reports/              # Métricas e figuras oficiais
+-- src/                  # Pipeline de dados, treino, avaliação e predição
+-- tests/                # Testes automatizados
+-- MODEL_CARD.md
+-- Makefile
+-- requirements.txt
+-- streamlit_app.py
```

## Dados

Este repositório não redistribui os CSVs originais do case. O app e o pipeline tentam usar arquivos locais em `data/raw/`; caso não existam, baixam os arquivos públicos do repositório oficial da Datarisk e usam cache local em `.cache/`.

Fonte oficial do case: <https://github.com/datarisk-io/datarisk-case-ds-junior>

## Como rodar localmente

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m compileall .
pytest -q
python -m src.sanity_check
streamlit run streamlit_app.py
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m compileall .
pytest -q
python -m src.sanity_check
streamlit run streamlit_app.py
```

Atalhos:

```bash
make install
make test
make sanity
make app
make clean
```

## Como reproduzir artefatos

```bash
python -m src.make_dataset
python -m src.train
python -m src.portfolio_metrics
python -m src.evaluate
```

O histórico completo de MLflow não fica versionado. Para portfólio, o repositório mantém apenas métricas oficiais, gráficos principais, comparação final, predições de validação, scores pré-computados pequenos e o modelo público necessário para a demo.

## Screenshots do app

### Visão Executiva

![Visão Executiva](docs/images/app_executive.png)

### Modelagem e threshold

![Modelagem e threshold](docs/images/app_modeling.png)

### Estabilidade por segmento

![Estabilidade por segmento](docs/images/app_stability.png)

### Predição e simulação

![Predição e simulação](docs/images/app_prediction.png)

## Documentos

- Model Card: `MODEL_CARD.md`
- Artefatos: `docs/artifacts.md`
- Resumo executivo: `docs/executive_summary.md`
- Auditoria de limpeza: `docs/maintenance/cleanup_audit.md`
- Release V2: `docs/releases/v2.md`
- Release V3: `docs/releases/v3.md`
- Release V4: `docs/releases/v4_temporal_validation.md`
- Release V5: `docs/releases/v5_final_polish.md`
- Checklist de deploy: `docs/deployment_checklist.md`
