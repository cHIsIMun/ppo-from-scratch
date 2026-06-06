# Estudo de ablation

Para medir a contribuição de cada componente do PPO, treinamos quatro variantes no
LunarLander-v3 ligando/desligando uma peça por vez:

| Variante | GAE | Clipping | Entropy |
|----------|-----|----------|---------|
| full | ✓ | ✓ | ✓ |
| no-GAE | ✗ | ✓ | ✓ |
| no-clip | ✓ | ✗ | ✓ |
| no-entropy | ✓ | ✓ | ✗ |

As flags vivem em um único `PPO`/`RolloutBuffer` configurável (sem código duplicado).
Reproduzir: `uv run python experiments/run_ablation.py`.

## Resultados

> **Orçamento reduzido:** 150k passos por execução, seeds [0, 1] (viável em CPU). Os
> valores absolutos e a ordem entre variantes próximas devem ser lidos com cautela — 2 seeds
> é pouco para conclusões estatísticas fortes. As tendências fortes, porém, são informativas.

| Variante | Retorno de avaliação (média ± desvio, seeds 0,1) |
|----------|---------------------------------------------------|
| full | −108.4 ± 4.2 |
| no-GAE | **−196.8 ± 16.8** |
| no-clip | −94.2 ± 22.9 |
| no-entropy | −152.1 ± 60.8 |

![Ablation](../results/ablation.png)

## Leitura

- **Remover o GAE é claramente o mais prejudicial** (−196.8, bem abaixo do `full`), e com
  baixa variância — o sinal mais forte e robusto do estudo. Confirma o papel do GAE em
  estabilizar a estimativa de vantagem.
- **no-entropy** ficou pior que `full` na média, mas com variância alta entre seeds
  (±60.8) — sugere que o bônus de entropia ajuda a exploração/estabilidade, mas o efeito é
  ruidoso neste orçamento.
- **no-clip** saiu nominalmente acima do `full`, porém com variância grande (±22.9). Com
  apenas 2 seeds e 150k passos isso está dentro do ruído esperado; não se deve concluir que
  o clipping "atrapalha". Mais seeds/passos provavelmente revelariam a instabilidade típica
  de PPO sem clipping em treinos mais longos.

Tabela bruta: [`../results/ablation_table.md`](../results/ablation_table.md).
