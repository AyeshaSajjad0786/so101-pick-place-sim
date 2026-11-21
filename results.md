# Results (simulation, seed 4000 unless noted)

| Model | Chunk | Steps | Trials | Result |
|---|---|---|---|---|
| Scripted expert | n/a | n/a | 20 | 20/20 |
| bc_run1 | 1 | 2k | 5 | 0/5 (arm does not move) |
| bc_run2 | 1 | 20k | 5 | 0/5 (arm does not move) |
| bc_run3 | 10 | 20k | 20 | 4/20 |
| act_run1 | 100 | 2k | 20 | 6/20 |
| act_run2 | 100 | 20k | 20 | 11/20 |
| act_run3_80k | 100 | 80k | 20 | 20/20 (seed 4000) |
| act_run3_80k | 100 | 80k | 20 | 20/20 (seed 5000) |

## Wider cube range (RAND=0.04, i.e. +-4 cm), seed 4000

| Model | Cube range | Trials | Result |
|---|---|---|---|
| act_run3_80k | +-4 cm | 20 | 7/20 (35%) |

## Scripted expert at +-4 cm, seed 4000

| Model | Cube range | Trials | Result |
|---|---|---|---|
| Scripted expert | +-4 cm | 50 | 50/50 (100%) |

## Wide-range model (150 demos, +-4 cm, 80k steps), seed 4000

| Model | Cube range | Trials | Result |
|---|---|---|---|
| act_wide150_80k | +-2 cm | 20 | 20/20 (100%) |
| act_wide150_80k | +-4 cm | 20 | 17/20 (85%) |

## Wide-range model (150 demos, +-4 cm, 80k steps)

| Model | Cube range | Seed | Trials | Result |
|---|---|---|---|---|
| act_wide150_80k | +-2 cm | 4000 | 20 | 20/20 (100%) |
| act_wide150_80k | +-3 cm | 4000 | 20 | 18/20 (90%) |
| act_wide150_80k | +-4 cm | 4000 | 20 | 17/20 (85%) |
| act_wide150_80k | +-4 cm | 5000 | 20 | 18/20 (90%) |

## Extra tests

| Model | Cube range | Seed | Trials | Result |
|---|---|---|---|---|
| act_wide150_80k | +-4 cm | 6000 | 50 | 41/50 (82%) |
| act_run3_80k | +-4 cm | 5000 | 20 | 12/20 (60%) |

## Image robustness (act_wide150_80k, +-2 cm, seed 4000, 20 trials)

| Image change | Result |
|---|---|
| none | 20/20 |
| brightness x0.7 | 20/20 |
| brightness x1.3 | 20/20 |
| noise sigma 0.03 | 20/20 |
| shift 5 px (torch.roll) | 0/20 |
