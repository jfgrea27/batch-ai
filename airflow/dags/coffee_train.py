import os
from datetime import datetime
from uuid import uuid4

from airflow.operators.bash import BashOperator

from airflow import DAG

default_args = {
    "owner": "airflow",
    "start_date": datetime(2024, 1, 1),
    "retries": 1,
}

AIRFLOW_HOME = os.environ["AIRFLOW_HOME"]
DATASET_NAME = os.environ["DATASET_NAME"]

RUN_ID = str(uuid4())

with DAG("coffee_train", default_args=default_args, catchup=False) as dag:
    preprocess = BashOperator(
        task_id="preprocess",
        bash_command=f"python {AIRFLOW_HOME}/training/{DATASET_NAME}/preprocess.py "
        f"--run_id={RUN_ID}",
    )

    train = BashOperator(
        task_id="train_model",
        bash_command=f"python {AIRFLOW_HOME}/training/{DATASET_NAME}/train.py "
        f"--run_id={RUN_ID}",
    )

    evaluate = BashOperator(
        task_id="evaluate_model",
        bash_command=f"python {AIRFLOW_HOME}/training/{DATASET_NAME}/evaluate.py "
        f"--run_id={RUN_ID}",
    )

    preprocess >> train >> evaluate
