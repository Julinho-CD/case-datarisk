# Checklist de Deploy Streamlit

Use este checklist sempre que publicar uma nova versão do app.

## Acesso Público

- Abrir o app em uma janela anônima: <https://case-datarisk-jdfxfrycsxjsqij3ghcvva.streamlit.app/>.
- Confirmar que o app não pede login.
- Testar pelo celular ou por outra rede, quando possível.
- Confirmar que o link do README aponta para a versão publicada correta.

Observação da validação automática em `2026-05-05`: a tentativa de abrir o link pelo ambiente do Codex recebeu redirecionamento para `share.streamlit.io/-/auth/app`. Faça a checagem manual em janela anônima após o deploy para garantir que recrutadores acessam sem login.

## Smoke Test Manual

- Visão Executiva carrega sem erro.
- EDA / Exploração dos Dados carrega sem erro.
- Modelagem mostra validação temporal, baseline e threshold.
- Estabilidade por Segmento carrega a tabela e os recortes.
- Explicabilidade carrega importância de variáveis.
- Predição / Simulação carrega sem stack trace visível.
- Se o modelo não carregar, a página de Predição / Simulação usa scores pré-computados ou demo mínima.

## Evidências Visuais

- Capturar `docs/images/app_executive.png`.
- Capturar `docs/images/app_modeling.png`.
- Capturar `docs/images/app_stability.png`.
- Capturar `docs/images/app_prediction.png`.
- Confirmar que as imagens do README correspondem à versão publicada.

## Antes do Deploy

```bash
pip install -r requirements.txt
python -m compileall .
pytest -q
python -m src.sanity_check
streamlit run streamlit_app.py
```

## Depois do Deploy

- Verificar logs do Streamlit Cloud.
- Confirmar que não há download pesado inesperado.
- Confirmar que não há arquivos de MLflow, caches ou datasets grandes versionados.
