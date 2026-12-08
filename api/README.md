# Sub-Objective 2 — Prefect Cloud REST API in Postman

The pipeline's runtime details live in Prefect Cloud. Its REST API exposes them; this Postman
collection retrieves six application details and checks two error cases.

## Files
- `churn-prefect.postman_collection.json`: 8 requests, each with Postman tests (status code + key fields).

The Postman **environment** is not in the repo (it identifies a workspace). Create one with these variables:

| Variable | Value |
|---|---|
| `account_id` | your Prefect Cloud account ID (from the dashboard URL `.../account/<id>/workspace/<id>/...`) |
| `workspace_id` | your workspace ID (same URL) |
| `base_url` | `https://api.prefect.cloud/api/accounts/{{account_id}}/workspaces/{{workspace_id}}` |
| `api_key` | your Prefect API key, type *secret*, in **Current value** only |

## Authentication
Every request sends `Authorization: Bearer {{api_key}}` (set once on the collection).
Create a key in Prefect Cloud (profile icon → **API keys** → **Create**) and paste it only into the
environment's **Current value** (type *secret*). Never commit or share it.

## Requests
Base URL: `https://api.prefect.cloud/api/accounts/{account_id}/workspaces/{workspace_id}`

| # | Method and path | Application detail | Expected |
|---|---|---|---|
| 1 | `GET /deployments/name/churn-pipeline/churn-every-2-min` | Deployment: work pool, entrypoint, code source, parameters | 200 |
| 2 | `GET /deployments/{deployment_id}/schedules` | Schedule: every 120 s, paused | 200 |
| 3 | `POST /flow_runs/filter` | The 10 latest runs: name, state, start/end, run time | 200 |
| 4 | `POST /logs/filter` | All log lines of the latest run | 200 |
| 5 | `GET /work_pools/churn-managed-pool` | Work pool: type `prefect:managed`, status, concurrency | 200 |
| 6 | `POST /artifacts/filter` | Artifacts of the latest run (summary statistics, missing values, run summary) | 200 |
| 7 | Request 1 without an API key | Authentication is enforced | 401 |
| 8 | `GET /deployments/name/churn-pipeline/does-not-exist` | Unknown resource handling | 404 |

**Why some reads are POST:** list endpoints take filters, sorting and a limit as a JSON body
(`.../filter`), which is more flexible than query strings. They only read data.

**Chaining:** request 1 saves `deployment_id` and request 3 saves `flow_run_id` as collection
variables, so run the requests in order (or use *Run collection*).
