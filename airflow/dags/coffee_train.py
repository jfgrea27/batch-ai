import os
from datetime import datetime
from itertools import product
from uuid import uuid4

from airflow.operators.bash import BashOperator
from airflow_lib.dataset import COFFEE_X_COLS
from airflow_lib.hyperparameter import (
    LayerConfig,
    LossEnum,
    NNConfig,
    OptimizerEnum,
)

from airflow import DAG

default_args = {
    "owner": "airflow",
    "start_date": datetime(2024, 1, 1),
    "retries": 1,
}

AIRFLOW_HOME = os.environ["AIRFLOW_HOME"]
DATASET_NAME = os.environ["DATASET_NAME"]

RUN_ID = str(uuid4())

LEARNING_RATES = [0.001, 0.01]
BATCH_SIZES = [32, 64]
EPOCHS = [10, 20]

LOSS_FUNCTIONS = [LossEnum.MSE]
OPTIMIZERS = [OptimizerEnum.ADAM]

NEURAL_NETWORK_CONFIGS = [
    NNConfig(
        layers=[
            LayerConfig(input_dim=len(COFFEE_X_COLS), output_dim=16, activation="relu"),
            LayerConfig(input_dim=16, output_dim=8, activation="relu"),
            LayerConfig(input_dim=8, output_dim=1),
        ],
        task_type="regression",
    ),
    NNConfig(
        layers=[
            LayerConfig(input_dim=len(COFFEE_X_COLS), output_dim=8, activation="relu"),
            LayerConfig(input_dim=8, output_dim=1),
        ],
        task_type="regression",
    ),
]

ALL_HYPERPARAMETERS_DICT = {
    "learning_rate": LEARNING_RATES,
    "batch_size": BATCH_SIZES,
    "num_epochs": EPOCHS,
    "loss_function": LOSS_FUNCTIONS,
    "optimizer": OPTIMIZERS,
    "nn_config": NEURAL_NETWORK_CONFIGS,
}

PARAM_COMBINATIONS = list(product(*ALL_HYPERPARAMETERS_DICT.items()))
param_runs = [
    {
        "learning_rate": lr,
        "batch_size": bs,
        "num_epochs": ne,
        "loss_function": lf,
        "optimizer": opt,
        "nn_config": nn.json(),
    }
    for lr, bs, ne, lf, opt, nn in product(
        LEARNING_RATES,
        BATCH_SIZES,
        EPOCHS,
        LOSS_FUNCTIONS,
        OPTIMIZERS,
        NEURAL_NETWORK_CONFIGS,
    )
]


with DAG("coffee_train", default_args=default_args, catchup=False) as dag:
    preprocess = BashOperator(
        task_id="preprocess",
        bash_command=f"python {AIRFLOW_HOME}/training/{DATASET_NAME}/preprocess.py "
        f"--run_id={RUN_ID}",
    )

    for params in param_runs:
        train = BashOperator(
            task_id="train_model",
            bash_command=f"python {AIRFLOW_HOME}/training/{DATASET_NAME}/train.py "
            f"--run_id={RUN_ID}"
            f" --params='{params}'",
        )

    for params in param_runs:
        evaluate = BashOperator(
            task_id="evaluate_model",
            bash_command=f"python {AIRFLOW_HOME}/training/{DATASET_NAME}/evaluate.py "
            f"--run_id={RUN_ID}"
            f" --params='{params}'",
        )

    preprocess >> train >> evaluate
