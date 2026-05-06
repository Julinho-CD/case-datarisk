# Auditoria de Limpeza

> Nota: este arquivo registra a limpeza da rodada V2/V3. A validação temporal oficial foi implementada depois, na V4; veja `docs/releases/v4_temporal_validation.md`.

## Estado Inicial

- Branch de trabalho: `portfolio-v2-v3-cleanup`
- Tamanho inicial local: `2.916 GB` (`2985.6 MB`)

## Maiores Diretórios Antes da Limpeza

| Diretório | Tamanho aproximado |
|---|---:|
| `mlruns/` | `2031.3 MB` |
| `.venv/` | `745.9 MB` |
| `.git/` | `98.9 MB` |
| `artifacts/` | `68.9 MB` |
| `.cache/` | `30.8 MB` |
| `reports/` | `4.8 MB` |

## Maiores Arquivos Antes da Limpeza

| Arquivo | Tamanho aproximado | Classificação |
|---|---:|---|
| `mlruns/.../model.pkl` | `738.7 MB` | C - útil localmente, não versionar |
| `mlruns/.../model.pkl` | `598.1 MB` | C - útil localmente, não versionar |
| `mlruns/.../model.pkl` | `379.1 MB` | C - útil localmente, não versionar |
| `mlruns/.../model.pkl` | `304.9 MB` | C - útil localmente, não versionar |
| `.git/objects/...` | `95.1 MB` | histórico Git; não reescrito nesta limpeza |
| `artifacts/best_model.joblib` | `66.0 MB` | A - necessário para o app público |
| `.cache/datarisk_case/...csv` | `10.3 MB` | C - cache local de dados |

## Arquivos Candidatos à Remoção

- `mlruns/`
- `mlflow.db`
- `.cache/`
- `.venv/`
- `artifacts/runs/`
- `reports/metrics/runs/`
- `reports/figures/runs/`
- `__pycache__/`
- `.pytest_cache/`
- `.ipynb_checkpoints/`
- logs temporários de smoke test.

## Arquivos Que Devem Permanecer

- `artifacts/best_model.joblib`
- `artifacts/best_run.json`
- `artifacts/model_comparison.csv`
- `artifacts/val_predictions_best.csv`
- `artifacts/threshold_curve.csv`
- `artifacts/threshold_analysis.csv`
- `artifacts/baseline_comparison.csv`
- `artifacts/calibration_curve.csv`
- `artifacts/calibration_metrics.json`
- `artifacts/segment_metrics.csv`
- `reports/metrics/*.json` e `reports/metrics/*.csv` oficiais
- `src/`, `app/`, `tests/`, `docs/`, `data/README.md`

## Riscos Identificados

- `artifacts/best_model.joblib` ainda tem `66 MB`; foi mantido para preservar a predição no app.
- `.git/objects` contém objeto antigo de `95 MB`; reduzir isso exigiria reescrita de histórico Git, não feita nesta rodada.
- Remover `artifacts/runs/` reduz interação para runs antigas, mas o app mantém a run oficial e a tabela comparativa.
- A validação temporal ainda não é oficial; documentada como limitação.

## Validações Iniciais

- `pip install -r requirements.txt`: passou.
- `python -m compileall .`: passou.
- `pytest -q`: passou, `9 passed`.
- `python -m src.sanity_check`: passou.
- `streamlit run streamlit_app.py`: smoke test HTTP 200.

## Estado Final

- Tamanho final local: `0.166 GB` (`170.3 MB`)

## Maiores Diretórios Depois da Limpeza

| Diretório | Tamanho aproximado |
|---|---:|
| `.git/` | `98.9 MB` |
| `artifacts/` | `66.6 MB` |
| `Original Case Submission/` | `3.0 MB` |
| `notebooks/` | `1.0 MB` |
| `reports/` | `0.6 MB` |

## Principais Remoções

- `mlruns/`: cerca de `2.0 GB`.
- `.venv/`: cerca de `746 MB`.
- `.cache/`: cerca de `31 MB`.
- `artifacts/runs/`: duplicatas por run.
- `reports/metrics/runs/` e `reports/figures/runs/`: saídas intermediárias.
- Caches e logs temporários.

## Comandos Executados

Comandos equivalentes em PowerShell foram usados porque o ambiente local é Windows:

```powershell
git checkout -b portfolio-v2-v3-cleanup
pip install -r requirements.txt
python -m compileall .
pytest -q
python -m src.sanity_check
streamlit run streamlit_app.py
git rm -r artifacts/runs
python -m src.portfolio_metrics
```

Os comandos Linux/macOS equivalentes solicitados estão documentados no README e no Makefile.

## Validações Finais

- `pip install -r requirements.txt`: passou; dependências já estavam instaladas no ambiente de usuário.
- `python -m compileall .`: passou.
- `pytest -q`: passou, `9 passed`.
- `python -m src.sanity_check`: passou.
- `streamlit run streamlit_app.py`: smoke test HTTP 200 em `localhost:8507`.

Observação: `compileall`, `pytest`, `sanity_check` e o smoke test recriam caches locais pequenos (`.cache/`, `.pytest_cache/`, `__pycache__/` e logs). Esses caches foram removidos novamente ao final.
