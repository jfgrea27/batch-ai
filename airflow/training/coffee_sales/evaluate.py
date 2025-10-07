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
)
from torch.utils.data import DataLoader

parser = argparse.ArgumentParser()
parser.add_argument("--run_id", required=True)
parser.add_argument("--params", required=True, type=dict)
args = parser.parse_args()

RUN_ID = str(UUID(args.run_id))
PARAM_GRID = args.params

print(f"Evaluating for run_id={RUN_ID}")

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
LOCAL_DATASET_PATH = f"{LOCAL_TMP_DATA_DIR}/{DATASET_FILE}"
LOCAL_MODEL_PATH = f"{LOCAL_TMP_MODEL_DIR}/{MODEL_FILE}"

PG_HOST = os.environ["POSTGRES_HOST"]
PG_PORT = os.environ["POSTGRES_PORT"]
PG_USER = os.environ["POSTGRES_USER"]
PG_PASS = os.environ["POSTGRES_PASSWORD"]
PG_DB = os.environ["POSTGRES_DB"]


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
# DOWNLOAD TEST DATA FROM BLOB STORAGE
# -----------------------
try:
    os.makedirs(LOCAL_TMP_DATA_DIR, exist_ok=True)
    for file in ["test.csv"]:
        s3.download_file(DATASET_BUCKET, f"{DATASET_NAME}/{file}", f"{LOCAL_TMP_DATA_DIR}/{file}")
except Exception as e:
    print(f"Error downloading object from Blob storage: {e}")
    exit(1)


# -----------------------
# DOWNLOAD MODEL FROM BLOB STORAGE
# -----------------------
try:
    os.makedirs(LOCAL_TMP_MODEL_DIR, exist_ok=True)
    s3.download_file(MODEL_BUCKET, MODEL_FILE, LOCAL_MODEL_PATH)
except Exception as e:
    print(f"Error downloading object from Blob storage: {e}")
    exit(1)

test_dataset = CoffeeDataset(f"{LOCAL_TMP_DATA_DIR}/test.csv")
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


# Model
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc = NN_CONFIG.build_layers()

    def forward(self, x):
        return self.fc(x)


model = Net()
model.load_state_dict(torch.load(LOCAL_MODEL_PATH))
model.eval()
criterion = get_torch_loss(LOSS_FUNCTION)
total_loss = 0
num_batches = 0

with torch.no_grad():
    for x, y in test_loader:
        outputs = model(x.float())
        y = y.float().view(-1, 1)
        loss = criterion(outputs, y)
        total_loss += loss.item()
        num_batches += 1

avg_loss = total_loss / num_batches
print(f"✅ Test MSE Loss: {avg_loss:.4f}")

# Log to Postgres
conn = psycopg2.connect(host=PG_HOST, user=PG_USER, password=PG_PASS, dbname=PG_DB)
cur = conn.cursor()

cur.execute("INSERT INTO evaluation_runs (run_id, avg_loss) VALUES (%s, %s)", (RUN_ID, avg_loss))
conn.commit()
cur.close()
conn.close()
