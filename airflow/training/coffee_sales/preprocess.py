# preprocess.py

import argparse
import os
from uuid import UUID

import boto3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

parser = argparse.ArgumentParser()
parser.add_argument("--run_id", required=True)
args = parser.parse_args()
RUN_ID = str(UUID(args.run_id))

print(f"Preprocessing for run_id={RUN_ID}")
# -----------------------
# CONFIGURATION
# -----------------------
MINIO_ENDPOINT = os.environ["MINIO_ENDPOINT"]
MINIO_ACCESS_KEY = os.environ["MINIO_ACCESS_KEY"]
MINIO_SECRET_KEY = os.environ["MINIO_SECRET_KEY"]
RAW_DATA_BUCKET = os.environ["RAW_DATA_BUCKET"]
DATASET_BUCKET = os.environ["DATASET_BUCKET"]
DATASET_NAME = os.environ["DATASET_NAME"]
DATASET_FILE = f"{DATASET_NAME}.csv"
LOCAL_TMP_RAW_DATA_DIR = "/tmp/data"
LOCAL_TMP_PROCESSED_DATA_DIR = "/tmp/processed"
LOCAL_DATASET_PATH = f"{LOCAL_TMP_RAW_DATA_DIR}/{DATASET_FILE}"

# -----------------------
# INITIALISE BLOB STORAGE
# -----------------------
s3 = boto3.client(
    "s3",
    endpoint_url=MINIO_ENDPOINT,
    aws_access_key_id=MINIO_ACCESS_KEY,
    aws_secret_access_key=MINIO_SECRET_KEY,
)

# -----------------------
# DOWNLOAD DATA FROM MINIO
# -----------------------
try:
    os.makedirs(LOCAL_TMP_RAW_DATA_DIR, exist_ok=True)
    s3.download_file(RAW_DATA_BUCKET, DATASET_FILE, LOCAL_DATASET_PATH)
    print(
        f"Downloaded {DATASET_FILE} from bucket {RAW_DATA_BUCKET} "
        f"to {LOCAL_DATASET_PATH}"
    )
except Exception as e:
    print(f"Error downloading object from Blob storage: {e}")
    exit(1)

# -----------------------
# LOAD DATA
# -----------------------
df = pd.read_csv(LOCAL_DATASET_PATH)


df["date"] = pd.to_datetime(df["Date"])
df["time_of_day"] = df["Time_of_Day"]
df["dow"] = df["date"].dt.dayofweek

target_col = "money"
x_cols = ["coffee_name", "dow", "time_of_day"]
all_cols = [*x_cols, target_col]


# Scale numerical features

# Combine features
X = df[x_cols]
y = df[target_col]

encoded_parts = []


for col in x_cols:
    encoder = LabelEncoder()
    X[f"{col}_enum"] = encoder.fit_transform(X[col])

# Train/test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)
splits = {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}

# -----------------------
# SAVE PROCESSED DATA LOCALLY
# -----------------------
try:
    os.makedirs(LOCAL_TMP_PROCESSED_DATA_DIR, exist_ok=True)

    for split_name, (X_split, y_split) in splits.items():
        path = f"{LOCAL_TMP_PROCESSED_DATA_DIR}/{split_name}.csv"
        pd.concat([X_split, y_split], axis=1).to_csv(path, index=False)
        s3.upload_file(path, DATASET_BUCKET, f"{DATASET_NAME}/{split_name}.csv")
except Exception as e:
    print(f"Error uploading object to Blob storage: {e}")


print("Preprocessing complete")
