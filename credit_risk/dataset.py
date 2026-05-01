from pathlib import Path
import shutil
import os

from dotenv import load_dotenv
import kagglehub

from credit_risk.config import RAW_DATA_DIR

def download_data():
    # load env variables
    load_dotenv()

    # validate that I have the token
    token = os.getenv("KAGGLE_API_TOKEN")
    if not token:
        raise ValueError("KAGGLE_API_TOKEN not found in .env")

    # Avoid unnecesary downloads
    if RAW_DATA_DIR.exists() and any(p.suffix == ".csv" for p in RAW_DATA_DIR.iterdir()):
        print("Data already exists. Skipping download.")
        return

    print("Downloading dataset from Kaggle...")

    # Kaggle dataset
    dataset_path = kagglehub.dataset_download("wordsforthewise/lending-club")

    # Create directory if it does not exist
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Copy the downloaded data into the project directory
    shutil.copytree(dataset_path, RAW_DATA_DIR, dirs_exist_ok=True)

    print(f"Data saved to: {RAW_DATA_DIR}")

# Run the data download only when this script is executed directly
if __name__ == "__main__":
    download_data()



