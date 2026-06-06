# GAE (Generalized Advantage Estimation)

## Ideia
Estima a vantagem A_t equilibrando viés e variância através do parâmetro λ, combinando
estimativas TD de múltiplos horizontes.

## Recursão (de trás para frente)
```
δ_t = r_t + γ·V(s_{t+1})·(1−done_t) − V(s_t)
A_t = δ_t + γ·λ·(1−done_t)·A_{t+1}
retorno_t = A_t + V(s_t)
```
λ=0 → TD(0) (baixa variância, mais viés); λ=1 → Monte Carlo (sem viés, alta variância).

## Implementação
`ppo/rollout_buffer.py`. Com `use_gae=False`, a vantagem vira retorno descontado − valor
(Monte Carlo simples) — usado na ablation. As vantagens são normalizadas (média 0, desvio 1)
antes do update. A recursão é coberta por testes numéricos exatos em
`tests/test_rollout_buffer.py`.

## Efeito (ver ablation)
Remover o GAE foi a ablação **mais prejudicial** no LunarLander — ver [ablation.md](ablation.md).
