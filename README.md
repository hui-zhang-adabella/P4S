# P4S: Privacy-Preserving Personalized Pricing Scheme for Smart Grid

Official code for the paper

> Hui Zhang, Shiliang Zhang, Sabita Maharjan, Yan Zhang. **P4S: Privacy-Preserving Personalized Pricing Scheme for Smart Grid.** In *2024 IEEE International Conference on Communications, Control, and Computing Technologies for Smart Grids (SmartGridComm)*, pp. 21-26, 2024. [DOI: 10.1109/SmartGridComm60555.2024.10738107](https://doi.org/10.1109/SmartGridComm60555.2024.10738107)

## Overview

P4S lets each household choose its own privacy level (the privacy budget ε) in every communication round of federated learning, and receive a matching discount on its electricity bill ("smart price").

- **Federated learning.** 50 households train an LSTM load forecasting model locally and share only model parameters with an aggregator, which averages them (FedAvg).
- **Differential privacy.** Each household perturbs its local data with Gaussian noise of standard deviation 1/ε. A smaller ε means more noise and stronger privacy.
- **Logarithmic discount model.** The discount grows with ε at a diminishing rate

  ```
  d(ε) = 0.1180 · ln(1 + ε) − 0.0914          (Eq. 1)
  B_d  = B · (1 − d(ε))                       (Eq. 2)
  ```

## Repository structure

```
P4S/
├── run_experiment.py        # train and evaluate one experiment from a config
├── plot_results.py          # re-plot a results CSV
├── configs/
│   ├── default.yaml         # shared hyperparameters (TABLE II)
│   ├── fig3_gradient_noise.yaml
│   ├── fig4_data_noise.yaml
│   ├── fig5_user_specific.yaml
│   ├── fig6_dynamic_30rounds.yaml
│   └── fig7_dynamic_300rounds.yaml
├── p4s/
│   ├── data.py              # loading, min-max scaling, daily windows
│   ├── model.py             # LSTM forecaster
│   ├── privacy.py           # Gaussian noise on data or gradients, ε assignment
│   ├── federated.py         # local training, FedAvg, evaluation (Algorithm 1)
│   ├── discount.py          # logarithmic discount model, Eq. (1) and (2)
│   └── plotting.py          # paper-style loss curves
├── scripts/
│   ├── prepare_data.py      # Excel dataset to one CSV per household
│   └── plot_discount.py     # discount curve and discounted bill
├── data/                    # see data/README.md (raw data not included)
├── results/                 # RMSE logs written here
└── figures/
```

## Installation

```bash
git clone https://github.com/hui-zhang-adabella/P4S.git
cd P4S
pip install -r requirements.txt
```

Tested with Python 3.10+ and PyTorch 2.x on CPU. The model runs in float64, which Apple's MPS backend does not support, so training uses the CPU.

## Data

See [data/README.md](data/README.md). In short, download the dataset of Gonçalves et al. (2022), save it as `data/raw/Dataset.xlsx` and run

```bash
python scripts/prepare_data.py
```

## Reproducing the paper

Run every command from the repository root.

| Figure | Setting | Command |
|--------|---------|---------|
| Fig. 3 | Same ε for all households, noise on gradients | `python run_experiment.py --config configs/fig3_gradient_noise.yaml` |
| Fig. 4 | Same ε for all households, noise on local raw data | `python run_experiment.py --config configs/fig4_data_noise.yaml` |
| Fig. 5 | User-specific ε ∈ {5, 7, 10}, fixed for all rounds, shares 80/10/10, 10/80/10, 10/10/80 | `python run_experiment.py --config configs/fig5_user_specific.yaml` |
| Fig. 6 | ε re-drawn by every household in every round, 30 rounds | `python run_experiment.py --config configs/fig6_dynamic_30rounds.yaml` |
| Fig. 7 | Same as Fig. 6, 300 rounds | `python run_experiment.py --config configs/fig7_dynamic_300rounds.yaml` |
| Eq. (1) | Discount model fit and discounted bill | `python scripts/plot_discount.py` |

Each run writes to `results/`

- `<experiment>_<timestamp>_rmse.csv` with columns `Round, Setting, RMSE`
- `<experiment>_<timestamp>_discounts.csv` with the ε and discount of every household in every round, i.e. the record the aggregator keeps for billing
- `<experiment>_<timestamp>_config.yaml`, the exact configuration used
- `<experiment>_<timestamp>.png`, the loss curves

Any config value can be overridden on the command line, for example a quick test run

```bash
python run_experiment.py --config configs/fig5_user_specific.yaml --rounds 5 --num-clients 10 --seed 0
```

### Runtime

On a MacBook with an Apple M3 Pro (CPU), one communication round with 50 households takes about 12 seconds, so one 300-round setting takes about one hour.

| Experiment | Settings × rounds | Approximate time |
|------------|-------------------|------------------|
| Fig. 3 | 5 × 300 | 5 h |
| Fig. 4 | 5 × 300 | 5 h |
| Fig. 5 | 4 × 300 | 4 h |
| Fig. 6 | 4 × 30 | 25 min |
| Fig. 7 | 4 × 300 | 4 h |

## Results

Figures regenerated from the original experiment logs of the paper.

| Fig. 3: noise on gradients | Fig. 4: noise on local raw data |
|---|---|
| ![Fig. 3](assets/fig3.png) | ![Fig. 4](assets/fig4.png) |
| **Fig. 5: user-specific ε** | **Fig. 6: dynamic ε, 30 rounds** |
| ![Fig. 5](assets/fig5.png) | ![Fig. 6](assets/fig6.png) |

**Fig. 7: dynamic ε, 300 rounds**

![Fig. 7](assets/fig7.png)

## Experimental settings

| Parameter | Value |
|-----------|-------|
| Privacy budget ε | 5, 7, 10, 15 |
| Noise | Gaussian, standard deviation 1/ε, added to min-max scaled data (or to gradients in Fig. 3) |
| Batch size | 32 |
| Input / output length | 96 / 96 (one day of 15-minute readings to predict the next day) |
| Model | LSTM, 1 layer, 50 hidden units, linear output layer of size 96 |
| Local optimizer | SGD, learning rate 0.01, 2 local epochs, gradient norm clipped at 1.0 |
| Aggregation | FedAvg (unweighted mean of client parameters) |
| Communication rounds | 300 (30 for Fig. 6) |
| Clients | 50 |
| Train / held-out split | 2019-01-01 to 2019-10-31 / from 2019-11-01 |
| Metric | RMSE |

## Implementation notes

These notes describe how the code behind the published figures works, so that results can be reproduced and interpreted correctly.

1. **Evaluation.** The loss reported per round (`eval_mode: last_client_train`) is the RMSE of the aggregated global model on the training windows of the last household in that round, including that household's noise. Set `eval_mode: all_clients_test` to report the mean RMSE over all households on the held-out period instead.
2. **Fresh noise every round.** Each household re-applies noise to its local data in every round, so the perturbation differs from round to round.
3. **Server learning rate.** TABLE II lists a server learning rate of 0.1. The aggregation step uses plain parameter averaging, so this value has no effect.
4. **Discount constants.** The constants of Eq. (1) come from a least-squares fit on six anchor points (ε = 1, 5, 7, 10, 15, 20 with discounts 0, 10, 15, 20, 24, 27 %). TABLE I lists the first four. See `p4s/discount.py`.

## Citation

```bibtex
@inproceedings{zhang2024p4s,
  author    = {Zhang, Hui and Zhang, Shiliang and Maharjan, Sabita and Zhang, Yan},
  title     = {{P4S}: Privacy-Preserving Personalized Pricing Scheme for Smart Grid},
  booktitle = {2024 IEEE International Conference on Communications, Control, and Computing Technologies for Smart Grids (SmartGridComm)},
  pages     = {21--26},
  year      = {2024},
  doi       = {10.1109/SmartGridComm60555.2024.10738107}
}
```

## Acknowledgment

This work was supported by the project "Privacy preserving Transactive Energy Management (PriTEM)" funded by UiO:Energy Convergence Environments.

## License

[MIT](LICENSE)
