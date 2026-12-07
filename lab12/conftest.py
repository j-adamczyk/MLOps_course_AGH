import os
import tempfile

# Tests must not depend on (or modify) any real Airflow installation,
# this has to be set before Airflow is imported
os.environ["AIRFLOW_HOME"] = tempfile.mkdtemp(prefix="airflow-tests-")
os.environ["AIRFLOW__CORE__LOAD_EXAMPLES"] = "false"
