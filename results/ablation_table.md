# PPO Ablation - LunarLander-v3

Reduced budget: 150k steps per run, seeds [0, 1].

| Variant | Eval return (mean +/- std over seeds 0,1) |
|---------|---------------------------------------------|
| full | -108.4 +/- 4.2 |
| no-GAE | -196.8 +/- 16.8 |
| no-clip | -94.2 +/- 22.9 |
| no-entropy | -152.1 +/- 60.8 |
