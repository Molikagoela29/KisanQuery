import argparse

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "Omegaindebt/Kisan_Call_Centre_Transcripts"
STATES = ["PUNJAB", "HARYANA"]
OUTPUT_FILE = "KisanQuery_Raw_Dataset.csv"

RAW_COLUMNS = [
    "StateName", "DistrictName", "BlockName", "Season", "Sector", "Category",
    "Crop", "QueryType", "QueryText", "KccAns", "CreatedOn", "year", "month"
]


def collect(states=STATES, output_file=OUTPUT_FILE):

    print("Downloading:", DATASET_NAME)

    dataset = load_dataset(DATASET_NAME, split="train")
    df = dataset.to_pandas()

    print("Full dataset shape:", df.shape)

    state_clean = df["StateName"].astype(str).str.strip().str.upper()
    df_states = df[state_clean.isin(states)].copy()

    df_states = df_states[[c for c in RAW_COLUMNS if c in df_states.columns]]

    print("Filtered dataset shape:", df_states.shape)
    print(df_states["StateName"].value_counts())

    df_states.to_csv(output_file, index=False)

    print("Raw dataset saved to:", output_file)

    return df_states


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Download and filter Kisan Call Centre queries")
    parser.add_argument("--states", nargs="+", default=STATES)
    parser.add_argument("--output", default=OUTPUT_FILE)
    args = parser.parse_args()

    collect([s.upper() for s in args.states], args.output)
