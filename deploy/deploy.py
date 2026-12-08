"""Step 1.5 — Create the Prefect deployment that runs the churn flow on Prefect Managed infrastructure.

Run once from the project folder (while logged in to Prefect Cloud):
    python deploy/deploy.py
Re-running updates the same deployment instead of creating a new one.
"""
from prefect import flow

# Public repo: the cloud worker clones it on every run, so no access token is needed.
REPO_URL = "https://github.com/jyotirathore92/telecom-churn-pipeline.git"
ENTRYPOINT = "flows/churn_flow.py:churn_pipeline"  # file path : flow function name
WORK_POOL = "churn-managed-pool"                   # created in step 5c-1 (Prefect Managed)
DEPLOYMENT_NAME = "churn-every-2-min"

JOB_VARIABLES = {
    # Installs our package from GitHub; pip also installs the 7 libraries declared in pyproject.toml.
    "pip_packages": [f"git+{REPO_URL}"],
    # Forward our package's log lines (standard logging) to the Prefect dashboard.
    "env": {"PREFECT_LOGGING_EXTRA_LOGGERS": "churn_pipeline"},
}

# Light settings for scheduled runs (step 1.4c/4d): 10k-row sample, 100 trees, no charts.
PARAMETERS = {"sample_size": 10_000, "n_estimators": 100, "make_charts_flag": False}


def main() -> None:
    remote_flow = flow.from_source(source=REPO_URL, entrypoint=ENTRYPOINT)
    deployment_id = remote_flow.deploy(
        name=DEPLOYMENT_NAME,
        work_pool_name=WORK_POOL,
        job_variables=JOB_VARIABLES,
        parameters=PARAMETERS,
        description="Automated pre-processing (1.3) and EDA (1.4) of the Cell2Cell churn data.",
        tags=["churn", "assignment-1"],
        # 1.5: run every 2 minutes. A run takes about 1 minute end to end (step 5c-3), and the
        # work pool's concurrency limit of 1 stops runs from overlapping.
        # Pause the schedule after the demo to save free-plan minutes (step 5e).
        interval=120,
    )
    print(f"Deployment ready: churn-pipeline/{DEPLOYMENT_NAME} (id {deployment_id})")


if __name__ == "__main__":
    main()
