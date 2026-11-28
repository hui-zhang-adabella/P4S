# Dataset

The experiments use the open dataset

> C. Gonçalves, R. Barreto, P. Faria, L. Gomes, Z. Vale. "Dataset of an energy community's generation and consumption with appliance allocation." *Data in Brief*, vol. 45, 108590, 2022. https://doi.org/10.1016/j.dib.2022.108590

It covers 50 residential households in Portugal from 1 January 2019 to 1 January 2020 at 15-minute resolution. The raw data is not redistributed here.

## Preparation

1. Download the Excel file from the article's data repository and save it as `data/raw/Dataset.xlsx`. It has one sheet per household (`Consumer1` ... `Consumer50`).
2. Run

   ```bash
   python scripts/prepare_data.py --excel data/raw/Dataset.xlsx --out data/processed
   ```

This writes `data/processed/Consumer{1..50}.csv`, each with two columns

| Timestamp           | Total Consumption |
|---------------------|-------------------|
| 2019-01-01 00:15:00 | ...               |

Only the household's total consumption is used as model input.
