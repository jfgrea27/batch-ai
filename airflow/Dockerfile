# Dockerfile
FROM apache/airflow:2.9.1

ENV AIRFLOW_HOME=/home/airflow

WORKDIR ${AIRFLOW_HOME}

# Install extra Python packages
RUN pip install "apache-airflow[celery]==3.0.0" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.0.0/constraints-3.10.txt"


COPY requirements.txt requirements.txt
COPY airflow.cfg airflow.cfg

RUN pip install -r requirements.txt

