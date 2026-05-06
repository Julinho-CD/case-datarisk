# Imagens do app

Arquivos versionados:

- `app_executive.png`: visão executiva com narrativa, métricas oficiais e baseline.
- `app_modeling.png`: comparação de modelos, validação temporal e threshold.
- `app_stability.png`: estabilidade por segmento.
- `app_prediction.png`: simulação de predição e distribuição dos scores.
- `app_demo.gif`: demonstração curta para README e LinkedIn.

## Como atualizar screenshots

1. Rode `streamlit run streamlit_app.py`.
2. Abra o app em tela desktop, preferencialmente com largura entre 1366px e 1440px.
3. Navegue até a página desejada.
4. Capture a imagem sem loading, warning inesperado ou stack trace.
5. Salve em `docs/images/` mantendo os nomes acima.
6. Verifique o README localmente ou no GitHub após o commit.

## Fluxo recomendado do GIF

Visão Executiva -> Modelagem -> Estabilidade por Segmento -> Predição / Simulação.

Recomendações:

- duração entre 10 e 20 segundos;
- largura reduzida para manter o arquivo leve;
- evitar capturar mensagens de erro, telas carregando ou dados cortados;
- usar `docs/images/app_demo.gif` como caminho final.
