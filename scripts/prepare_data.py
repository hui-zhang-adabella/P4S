"""Convert the original Excel dataset into one CSV per household.

The dataset of Goncalves et al. (Data in Brief, 2022) ships as an Excel file
with one sheet per consumer (Consumer1 ... Consumer50). This script keeps the
`Total Consumption` column, attaches 15-minute timestamps starting at
2019-01-01 00:15, and writes data/processed/Consumer{i}.csv.

Example
    python scripts/prepare_data.py --excel data/raw/Dataset.xlsx --out data/processed
"""

import argparse
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--excel", default="data/raw/Dataset.xlsx")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--num-clients", type=int, default=50)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    xls = pd.ExcelFile(args.excel)
    for i in range(1, args.num_clients + 1):
        data = pd.read_excel(xls, sheet_name=f"Consumer{i}")
        data["Timestamp"] = pd.date_range(start="2019-01-01 00:15:00", periods=len(data), freq="15min")
        out_path = os.path.join(args.out, f"Consumer{i}.csv")
        data[["Timestamp", "Total Consumption"]].to_csv(out_path, index=False)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
