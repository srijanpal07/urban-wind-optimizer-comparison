# Optimizer Selection for Urban Wind Prediction: A Comparison of Six First-Order Methods on a U-Net and a Diffusion Transformer

EE 5239 (Introduction to Nonlinear Optimization) final project, University of Minnesota, Fall 2026.
Author: Srijan Kumar Pal. Full report: [report/report.pdf](report/report.pdf)

A drone can measure the wind only along its own flight path. A flow-matching model with a
14.4M-parameter U-Net reconstructs the full wind field between the buildings from those
measurements. This project keeps the network and the data fixed and asks how much the
**optimization algorithm** changes the accuracy of the trained model. Six methods are compared:
SGD with momentum, RMSProp, Adam, AdamW, Schedule-Free AdamW and Muon. The comparison is then
repeated on a second network, a diffusion transformer (DiT) with 33.7M parameters.

> **The wind model, its trained weights and the simulation data are not in this repository.**
> They belong to unpublished research. See [What is not included](#what-is-not-included).

## Results

Wind error (RMSE, m/s) on a city that was never used for training or tuning. Mean ± standard
deviation over three seeds, 240 test flights. Lower is better.

### U-Net

| Optimizer | Learning rate | City area | Whole domain | Time per step |
| --- | --- | --- | --- | --- |
| **Muon** | 3e-3 | **0.458 ± 0.005** | **0.483 ± 0.013** | 113 ms |
| Schedule-Free AdamW | 1e-3 | 0.482 ± 0.003 | 0.517 ± 0.008 | 98 ms |
| RMSProp | 1e-4 | 0.488 ± 0.005 | 0.517 ± 0.014 | 97 ms |
| AdamW | 1e-4 | 0.492 ± 0.004 | 0.521 ± 0.003 | 97 ms |
| Adam | 1e-4 | 0.494 ± 0.006 | 0.525 ± 0.004 | 97 ms |
| SGD + momentum | 0.1 | 0.505 ± 0.002 | 0.545 ± 0.004 | 96 ms |
| *Existing research model (AdamW, more data and steps, one run)* | 1e-4 | 0.480 | 0.519 | |
| *EnOI, a classical method without a network* | | 0.583 | 0.727 | |

![Training curves](figures/fig1_training_curves.png)

- **Muon has the lowest error**, and its lead in validation loss holds at equal training time.
- **RMSProp, AdamW and Adam are too close to rank.** Their best learning rates and SGD's differ by a factor of 1,000.
- **Ablation on RMSProp (one seed per setting):** a constant step size and L2 weight decay hurt clearly. Warmup and gradient clipping matter little.
- **Three alternative objectives with Muon (one seed each):** none lowered the wind error. Matching the divergence of the simulation cut the squared divergence error by about a third.
- **Training twice as long (16,000 steps, one seed) halves Muon's lead over AdamW but does not remove it.** The city-area gap shrinks from 0.044 to 0.022 m/s (Muon 0.446, AdamW 0.468), so part of Muon's advantage is speed.

### Diffusion transformer

Same data, objective, seeds and test flights, with a new learning-rate search for every method.

| Optimizer | Learning rate | City area | Whole domain | Time per step | U-Net, city area |
| --- | --- | --- | --- | --- | --- |
| **Muon** | 3e-3 | **0.491 ± 0.003** | **0.500 ± 0.007** | 145 ms | 0.458 |
| Schedule-Free AdamW | 3e-3 | 0.517 ± 0.001 | 0.549 ± 0.003 | 124 ms | 0.482 |
| AdamW | 1e-3 | 0.522 ± 0.003 | 0.551 ± 0.003 | 123 ms | 0.492 |
| Adam | 1e-3 | 0.524 ± 0.002 | 0.552 ± 0.002 | 122 ms | 0.494 |
| RMSProp | 9e-4 | 0.541 ± 0.006 | 0.576 ± 0.005 | 121 ms | 0.488 |
| SGD + momentum | 0.1 | 0.582 ± 0.003 | 0.721 ± 0.004 | 119 ms | 0.505 |

![U-Net and DiT](figures/fig6_dit.png)

- **Muon has the lowest error on this network too**, by about the same margin as on the U-Net.
- **SGD falls far behind on the transformer.** It is no better than EnOI, which needs no training.
- **The learning rate has to be tuned again.** The best rates of AdamW, Adam and RMSProp are about ten times higher than on the U-Net.
- **After 8,000 steps, the U-Net has the lower error with every optimizer.** The DiT with Muon matches the U-Net with AdamW.
- **Training twice as long (one seed) helps the DiT more than the U-Net.** Muon reaches 0.457 m/s and AdamW 0.480 m/s in the city area. The U-Net's lead with Muon falls from 0.035 to 0.011 m/s.
- **Ablation on Adam (one seed per setting):** the same two settings matter as on the U-Net. A constant step size (0.575 m/s) and L2 weight decay (0.568 to 0.614 m/s) hurt clearly. Warmup, clipping and batch size matter little.
- **The three alternative objectives (Muon, one seed each) do not lower the city-area error here either.** Matching the divergence cuts the squared divergence error by 45%, at a slightly higher wind error.

The report covers the method, all tables and the limitations.

## What is not included

| Not included | Why |
| --- | --- |
| Wind model code (`code/windfm/`) | Part of an unpublished research project |
| Trained weights | Same reason |
| Wind simulation data and predicted wind fields | Same reason, and the size |

**The training and test runs cannot be reproduced from this repository alone.** The results are the
accuracy of this exact model trained on this exact data, so a stand-in model would give different,
meaningless numbers. **I can provide the model code, the weights and the data on request**, for
example for grading. Please open an issue in this repository or contact me directly.

What can be checked without them:

- the optimizer code, including the Muon implementation for convolution kernels
- the exact settings of every run (`configs/`) and its full training log (`results/runs/`, `results/runs_dit/`)
- the error on every test flight, from which the test results in the report are computed

## Files

| Path | Contents |
| --- | --- |
| `code/optimizers.py` | All six optimizers behind one function, including Muon for convolution kernels |
| `code/train.py` | Training loop: schedule, warmup, clipping, validation *(needs the model and data)* |
| `code/evaluate.py` | Wind error on the unseen test city *(needs the model and data)* |
| `code/val_more.py`, `code/val_div.py` | Extra validation checks *(need the model and data)* |
| `code/split450.py`, `code/make_cache.py` | Data split and data preparation *(needs the data)* |
| `code/run_queue.sh` | Runs a list of jobs in parallel and skips finished ones |
| `configs/`, `configs/dit/` | One line per run: its name and its `train.py` arguments |
| `results/runs/<run>/`, `results/runs_dit/<run>/` | U-Net and DiT runs: `config.json` (settings), `log.jsonl` (training log), `done.json` (final validation scores), `test.json` (error on every test flight) |
| `results/reference/` | Test errors of the existing research model |
| `results/final_tables.json` | Main U-Net results in one file |
| `results/val_div.json`, `results/val_div_dit.json` | Divergence errors of the objective runs, U-Net and DiT |
| `report/`, `figures/` | The report, its source and its figures |

**Run names:** `m_<optimizer>_<learning rate>_s<seed>` are the learning-rate search and the main
comparison, `a_*` the ablation, `l_*` the alternative objectives, `t_*` the timing runs, and `x_*`
the additional checks. Diverged runs are kept and have `"diverged": true`. Runs that were not
part of the test comparison have no `test.json`.

## Running it with the model and data

With the research code placed in `code/windfm/`, the lookup files in `configs/db/`, and the data available locally:

```bash
pip install -r requirements.txt
export WIND_SRC=/path/to/simulations WIND_CACHE=/path/to/cache
python code/make_cache.py                          # prepare the training data
code/run_queue.sh configs/1_learning_rates.txt 3   # 3 runs in parallel
LOGS=logs/runs_dit code/run_queue.sh configs/dit/1_learning_rates.txt 3   # the same search on the DiT
WIND_REF_MODEL=/path/to/model.pth python code/evaluate.py build   # build the test flights once
python code/evaluate.py score m_muon_0.003_s0      # test-city error of one run
python code/evaluate.py score --runs-dir results/runs_dit m_muon_0.003_s0   # the same for a DiT run
```

All runs used one NVIDIA RTX 5000 Ada GPU (32 GB) with Python 3.11 and PyTorch 2.11. An 8,000-step
run alone on the GPU takes about 13 to 15 minutes with the U-Net and 16 to 20 minutes with the DiT.
