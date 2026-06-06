# PPO (Proximal Policy Optimization — Clip)

**Família:** policy-gradient on-policy.

## Ideia
Otimiza a política maximizando um objetivo *surrogate* limitado (clipado), evitando
atualizações grandes demais que desestabilizam o treino. Usa um actor-critic: a política
(actor) é melhorada com a vantagem estimada; o crítico (valor) reduz a variância.

## Objetivo clipado
```
r_t(θ) = π_θ(a|s) / π_θ_old(a|s)
L_clip = E[ min( r_t · A_t , clip(r_t, 1−ε, 1+ε) · A_t ) ]
```
Loss total = −L_clip + c_v · MSE(V, retorno) − c_e · entropia.

## Implementação
- `ppo/networks.py` — `ActorCritic` (tronco compartilhado + cabeças de política e valor).
- `ppo/rollout_buffer.py` — rollout on-policy + vantagens (GAE).
- `ppo/ppo.py` — `clipped_surrogate` + classe `PPO` (update em épocas × minibatches).
- `ppo/trainer.py` — `PPOTrainer` (loop coleta-rollout → update).

PyTorch. Política discreta (`Categorical`).

## Resultado
PPO completo atinge ~414 no CartPole-v1 (teto = 500), validando a implementação.

![CartPole](../results/ppo_cartpole.png)
![LunarLander](../results/ppo_lunarlander.png)
