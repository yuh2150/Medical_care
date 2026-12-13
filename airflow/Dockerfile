FROM apache/airflow:2.11.2-python3.12@sha256:6e9b7079f0b2d9d4a3f08f0dcd418d9ec2eb1abcf429089f78f7874f558d1eeb

# Keep the scheduler dependency set independent from torch/MLflow/the AI server.
# Application ML code is loaded only in a separately approved training runtime.
ENV PYTHONPATH=/opt/medicalcare:/opt/medicalcare/src \
    MEDICALCARE_TRAINING_ENABLED=false \
    MEDICALCARE_RAG_INGESTION_ENABLED=false \
    AIRFLOW__CORE__LOAD_EXAMPLES=false \
    AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=true \
    AIRFLOW__SCHEDULER__CATCHUP_BY_DEFAULT=false
COPY --chown=airflow:root src/airflow_tasks /opt/medicalcare/src/airflow_tasks
COPY --chown=airflow:root src/medical_ai/orchestration /opt/medicalcare/src/medical_ai/orchestration
COPY --chown=airflow:root src/medical_ai/rag/orchestration /opt/medicalcare/src/medical_ai/rag/orchestration
COPY --chown=airflow:root configs/airflow /opt/medicalcare/configs/airflow
COPY --chown=airflow:root airflow/dags /opt/airflow/dags
COPY --chown=airflow:root airflow/verify_runtime.py /opt/medicalcare/verify_runtime.py
COPY --chown=airflow:root airflow/requirements.txt /opt/medicalcare/airflow-requirements.txt
RUN python -m pip install --no-cache-dir --no-deps --require-hashes -r /opt/medicalcare/airflow-requirements.txt
RUN python -c "import sys, airflow; assert sys.version_info[:2] == (3, 12); assert airflow.__version__ == '2.11.2'" \
    && python -m pip check
