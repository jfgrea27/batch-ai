
setup-dev:
    pip install -r requirements.txt
    pre-commit install --config .dev/.pre-commit-config.yml

setup:
    just setup-dev
    pip install "apache-airflow[celery]==3.0.0" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.0.0/constraints-3.10.txt"
    pip install -r airflow/requirements.txt

build:
    (cd airflow && docker build -t batch-ai-airflow .)


dev-up: 
    docker compose up minio minio-init postgres --detach


airflow: 
    (cd airflow && airflow standalone)

dev-down:
    docker compose down -v
