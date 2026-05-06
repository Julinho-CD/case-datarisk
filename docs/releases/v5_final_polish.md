# Release V5 - Polimento Final

## Objetivo

Fechar o projeto como versão final de portfólio, com foco em apresentação pública, experiência de avaliação e materiais visuais para GitHub e LinkedIn.

## Screenshots

Screenshots reais do app local foram capturados e versionados em:

- `docs/images/app_executive.png`
- `docs/images/app_modeling.png`
- `docs/images/app_stability.png`
- `docs/images/app_prediction.png`

As imagens aparecem no README principal.

## GIF

Foi criado um GIF curto a partir das telas reais do app:

- `docs/images/app_demo.gif`

O arquivo tem cerca de 167 KB e foi adicionado ao topo do README.

## Ajustes Visuais

- Melhor contraste dos cards de métricas no tema claro.
- Mensagem da página de predição simplificada para não exibir caminho local do modelo.
- Expander escuro ajustado para manter texto legível.
- Tabela curta de benchmark da visão executiva trocada para renderização estática.
- Toolbar superior do Streamlit ocultada para screenshots mais limpos.

## Revisão Desktop e Mobile

- Desktop revisado com screenshots em 1440px de largura.
- Mobile revisado em viewport de 390px: o app permanece utilizável, com cards empilhados e navegação por seções legível.
- Não foram alteradas métricas, modelo, split temporal ou pipeline.

## Validações

Resultados da validação final:

- `python -m compileall .`: passou.
- `pytest -q`: passou, `10 passed`.
- `python -m src.sanity_check`: passou.
- `streamlit run streamlit_app.py`: app local respondeu HTTP 200 em `localhost:8514`.

## Limitações Restantes

- O GIF é uma demonstração curta baseada nas telas principais; para LinkedIn, uma gravação manual com cursor pode ficar mais natural.
- O app é aceitável em mobile, mas a experiência principal continua sendo desktop.
