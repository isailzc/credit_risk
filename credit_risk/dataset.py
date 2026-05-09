from pathlib import Path
import shutil
import os

import pandas as pd
import kagglehub
from dotenv import load_dotenv

# Paths
from credit_risk.config import RAW_DATA_DIR, INTERIM_DATA_DIR
ACCEPTED_LOANS_PATH = (RAW_DATA_DIR / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv")

def download_data():
    # load env variables
    load_dotenv()

    # validate that I have the token
    token = os.getenv("KAGGLE_API_TOKEN")
    if not token:
        raise ValueError("KAGGLE_API_TOKEN not found in .env")

    # Avoid unnecesary downloads
    if ACCEPTED_LOANS_PATH.exists():
        print("Raw dataset already exists. Skipping download.")
    return

    print("Downloading dataset from Kaggle...")

    # Kaggle dataset
    dataset_path = kagglehub.dataset_download("wordsforthewise/lending-club")

    # Create directory if it does not exist
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Copy the downloaded data into the project directory
    shutil.copytree(dataset_path, RAW_DATA_DIR, dirs_exist_ok=True)

    print(f"Data saved to: {RAW_DATA_DIR}")

def create_datasets():

    # Create directory if it does not exist
    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_path = INTERIM_DATA_DIR / "train.parquet"
    test_path = INTERIM_DATA_DIR / "test.parquet"
    monitor_path = INTERIM_DATA_DIR / "monitor.parquet"

    # Avoid unnecessary processing
    if all(
        path.exists()
        for path in [train_path, test_path, monitor_path]):
        print("Interim datasets already exist. Skipping processing.")
        return
  
    print('Reading raw dataset...')

    # Reading csv
    df = pd.read_csv(ACCEPTED_LOANS_PATH, index_col = 0,
                     low_memory=False) # Avoid DtypeWarning)

    print('Processing datasets...')

    # Extracting the year in which the loans where accepted
    df['issue_d'] = pd.to_datetime(df['issue_d'], format = '%b-%Y')
    df['year'] = df['issue_d'].dt.year

    # Remove years with insufficient historical data
    df = df[df["year"] >= 2010].copy()

    # Monitoring dataset
    df_monitor = df[df["year"] >= 2017].copy()

    # Development dataset
    df_dev = df[df["year"] < 2017].copy()

    # Train / test split
    df_train = df_dev[df_dev["year"] <= 2015].copy()

    df_test = df_dev[df_dev["year"] == 2016].copy()

    print("Saving parquet datasets...")

    df_train.to_parquet(train_path, index=False)

    df_test.to_parquet(test_path, index=False)

    df_monitor.to_parquet(monitor_path, index=False)

    print(f"Train dataset saved to: {train_path}")
    print(f"Test dataset saved to: {test_path}")
    print(f"Monitoring dataset saved to: {monitor_path}")

# Run functions only when this script is executed directly
if __name__ == "__main__":
    download_data()
    create_datasets()


