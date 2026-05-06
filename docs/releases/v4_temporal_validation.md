# Release V4 - Validação Temporal

## Objetivo

Elevar o projeto de portfólio para uma versão mais madura, com validação temporal oficial quando tecnicamente viável, fallback robusto para a predição, CI alinhado ao Streamlit Cloud e documentação de deploy.

## Estado Inicial

- Branch de trabalho: `improve-portfolio-9`
- Tamanho inicial aproximado do working tree local: `236.6 MB`
- Maiores diretórios iniciais:
  - `.git/`: `165.2 MB`
  - `artifacts/`: `66.6 MB`
  - `Original Case Submission/`: `3.0 MB`
  - `notebooks/`: `1.0 MB`
- Arquivos grandes iniciais:
  - `.git/objects/...`: `95.1 MB`
  - `.git/objects/...`: `66.0 MB`
  - `artifacts/best_model.joblib`: `66.0 MB`

## Validações Iniciais

- `python -m compileall .`: passou.
- `pytest -q`: passou, `9 passed`.
- `python -m src.sanity_check`: passou.
- `streamlit run streamlit_app.py`: smoke test local HTTP 200 em `localhost:8510`.

## Observações Iniciais

- `runtime.txt` usa `python-3.11`.
- O GitHub Actions estava em Python `3.13` e precisa ser alinhado para `3.11`.
- A validação oficial anterior era `stratified_holdout_80_20`.
- O dataset processado contém `SAFRA_REF`, portanto a validação temporal parece tecnicamente viável.
- O retreino precisa evitar recriar histórico pesado de MLflow no repositório.

## Resultado Final

## Mudanças Implementadas

- GitHub Actions alinhado com `runtime.txt`: Python `3.11`.
- Validação oficial alterada de `stratified_holdout_80_20` para `temporal_holdout`.
- Retreino completo com Logistic Regression, Random Forest e LightGBM, mantendo variantes com SMOTE apenas onde já existiam no projeto.
- MLflow continua disponível localmente, mas o log de modelos fica desativado por padrão para evitar artefatos pesados.
- Artefatos oficiais foram regenerados em `artifacts/` e `reports/metrics/`.
- Criado `artifacts/public_test_scores.csv` para fallback robusto da página de predição.
- Página de Predição / Simulação agora tenta modelo oficial, depois scores pré-computados e, por fim, uma demo mínima.
- README, Model Card, resumo executivo e documentação de artefatos foram atualizados para a validação temporal.
- Criado `docs/deployment_checklist.md`.
- Link público testado automaticamente; o ambiente recebeu redirecionamento de autenticação do Streamlit, então a checagem manual em janela anônima ficou registrada como pendência de deploy.

## Validação Temporal Oficial

- Estratégia: `temporal_holdout`.
- Regra: últimas 6 safras como validação.
- Treino: `2018-08` a `2020-12`.
- Validação: `2021-01` a `2021-06`.
- Linhas de treino: `63.146`.
- Linhas de validação: `14.267`.
- Taxa positiva no treino: `7,19%`.
- Taxa positiva na validação: `6,29%`.

## Modelo Oficial

- Modelo escolhido: `Random Forest`, sem SMOTE.
- Run oficial: `bae757aedd63452ca31277c4dcd7bfe3`.
- Critério de seleção: maior `PR-AUC` na validação temporal.
- PR-AUC: `0.5546`.
- ROC-AUC: `0.9217`.
- Threshold recomendado: `0.25`.
- Precisão no threshold: `0.5467`.
- Recall no threshold: `0.6455`.
- F1 no threshold: `0.5920`.
- Taxa acionada: `7,42%`.
- Brier Score: `0.0397`.

## Baseline

- Baseline de negócio: priorizar maior histórico de atraso anterior.
- PR-AUC do baseline: `0.2496`.
- Precisão no mesmo tamanho de fila: `0.3041`.
- Recall no mesmo tamanho de fila: `0.3590`.
- Lift de PR-AUC do modelo vs baseline: `2.22x`.

## Artefatos

- `artifacts/best_model.joblib`: modelo oficial, cerca de `66 MB`.
- `artifacts/public_test_scores.csv`: scores públicos pré-computados, cerca de `1,2 MB`.
- `artifacts/best_run.json`: metadados da run oficial.
- `artifacts/model_comparison.csv`: comparação temporal dos modelos.
- `artifacts/threshold_analysis.csv`: análise operacional de thresholds.
- `artifacts/calibration_curve.csv` e `artifacts/calibration_metrics.json`: calibração inicial.
- `artifacts/segment_metrics.csv`: estabilidade por segmento na janela temporal.

## Validação Final

- `pip install -r requirements.txt`: passou; dependências já estavam instaladas no ambiente local.
- `python -m compileall .`: passou.
- `pytest -q`: passou, `10 passed`.
- `python -m src.sanity_check`: passou.
- `streamlit run streamlit_app.py`: smoke test local HTTP 200 em `localhost:8512`.
- `du -h --max-depth=2 . | sort -hr | head -50`: não executou no PowerShell porque `du` não está instalado; foi usada medição equivalente em PowerShell.
- Tamanho final aproximado do working tree local: `237,6 MB` incluindo `.git/`, ou `72,5 MB` sem `.git/`.
- Maiores diretórios finais:
  - `.git/`: `165,2 MB`.
  - `artifacts/`: `67,7 MB`.
  - `Original Case Submission/`: `3,0 MB`.
  - `notebooks/`: `1,0 MB`.

## Limitações Restantes

- A validação temporal histórica é mais realista que holdout aleatório, mas ainda não substitui validação em produção.
- O score continua recomendado principalmente como ranking; probabilidade absoluta exigiria monitoramento e recalibração.
- O modelo público tem cerca de `66 MB`; foi mantido para permitir predição real no app, com fallback por scores pré-computados.
- Screenshots reais ainda devem ser capturados manualmente após publicar a versão final no Streamlit Cloud.
- Confirmar no Streamlit Cloud que o app está público e não exige login para usuários anônimos.
