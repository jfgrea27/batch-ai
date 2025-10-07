import argparse
import os
from uuid import UUID

import boto3
import psycopg2
import torch
import torch.nn as nn
from airflow_lib.dataset import CoffeeDataset
from airflow_lib.hyperparameter import (
    LossEnum,
    NNConfig,
    OptimizerEnum,
    get_torch_loss,
    get_torch_optimizer,
)
from torch.utils.data import DataLoader

parser = argparse.ArgumentParser()
parser.add_argument("--run_id", required=True)
parser.add_argument("--params", required=True, type=dict)
args = parser.parse_args()

PARAM_GRID = args.params
RUN_ID = str(UUID(args.run_id))

print(f"Training for run_id={RUN_ID}")

BATCH_SIZE = PARAM_GRID["batch_size"]
EPOCHS = PARAM_GRID["num_epochs"]
LEARNING_RATE = PARAM_GRID["learning_rate"]
LOSS_FUNCTION = LossEnum(PARAM_GRID["loss_function"])
OPTIMIZER = OptimizerEnum(PARAM_GRID["optimizer"])
NN_CONFIG = NNConfig.parse_obj(PARAM_GRID["nn_config"])

# -----------------------
# CONFIGURATION
# -----------------------
MINIO_ENDPOINT = os.environ["MINIO_ENDPOINT"]
MINIO_ACCESS_KEY = os.environ["MINIO_ACCESS_KEY"]
MINIO_SECRET_KEY = os.environ["MINIO_SECRET_KEY"]
DATASET_BUCKET = os.environ["DATASET_BUCKET"]
MODEL_BUCKET = os.environ["MODEL_BUCKET"]
DATASET_NAME = os.environ["DATASET_NAME"]
DATASET_FILE = f"{DATASET_NAME}.csv"
MODEL_FILE = f"{DATASET_NAME}.pt"
LOCAL_TMP_DATA_DIR = "/tmp/data"
LOCAL_TMP_MODEL_DIR = "/tmp/model"
LOCAL_MODEL_PATH = f"{LOCAL_TMP_MODEL_DIR}/{MODEL_FILE}"


PG_HOST = os.environ["POSTGRES_HOST"]
PG_PORT = os.environ["POSTGRES_PORT"]
PG_USER = os.environ["POSTGRES_USER"]
PG_PASS = os.environ["POSTGRES_PASSWORD"]
PG_DB = os.environ["POSTGRES_DB"]

# TRAINING_CONFIG = os.environ["TRAINING_CONFIG"]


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
# DOWNLOAD DATA FROM BLOB STORAGE
# -----------------------
try:
    os.makedirs(LOCAL_TMP_DATA_DIR, exist_ok=True)
    for file in ["train.csv"]:
        s3.download_file(DATASET_BUCKET, f"{DATASET_NAME}/{file}", f"{LOCAL_TMP_DATA_DIR}/{file}")
except Exception as e:
    print(f"Error downloading object from Blob storage: {e}")
    exit(1)

train_dataset = CoffeeDataset(f"{LOCAL_TMP_DATA_DIR}/train.csv")
val_dataset = CoffeeDataset(f"{LOCAL_TMP_DATA_DIR}/train.csv")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)


# Define simple model
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc = NN_CONFIG.build_layers()

    def forward(self, x):
        return self.fc(x)


model = Net()
criterion = get_torch_loss(LOSS_FUNCTION)
optimizer = get_torch_optimizer(OPTIMIZER, model.parameters(), LEARNING_RATE)

for epoch in range(EPOCHS):
    # Train
    model.train()
    train_loss = 0.0
    for X, y in train_loader:
        optimizer.zero_grad()
        outputs = model(X)
        outputs = model(X.float())
        y = y.float().unsqueeze(1)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item()
    val_loss /= len(val_loader)

    print(f"Epoch {epoch + 1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

# -----------------------
# SAVE TRAINED MODEL LOCALLY
# -----------------------
try:
    os.makedirs(LOCAL_TMP_MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), LOCAL_MODEL_PATH)
    s3.upload_file(LOCAL_MODEL_PATH, MODEL_BUCKET, MODEL_FILE)

except Exception as e:
    print(f"Error downloading object from Blob storage: {e}")
    exit(1)


# -----------------------
# UPLOAD METRIC TO DATABASE
# -----------------------
conn = psycopg2.connect(host=PG_HOST, port=PG_PORT, user=PG_USER, password=PG_PASS, dbname=PG_DB)
cur = conn.cursor()
cur.execute(
    "INSERT INTO training_runs (run_id, loss, epochs) VALUES (%s, %s, %s)",
    (RUN_ID, train_loss / len(train_loader), EPOCHS),
)
conn.commit()
cur.close()
conn.close()

print("✅ Training complete, model saved to Blob storage and metrics logged to database.")
