# Task 17: one live CortexHR API (built and tested locally; hosting decision is the owner's)

Status: the service is finished and tested on this machine. It has **not** been deployed: choosing the host, creating the service and setting the secret are the owner's steps (section 8).

## 1. What runs
One service, versioned under `/v1`, started by `python serve.py` (or the `Dockerfile`): the API, plus the mock HR service the chatbot calls. The mock HR service runs inside the same container and listens on 127.0.0.1 only; nothing outside the container can reach it. One worker, on purpose: the chatbot keeps each conversation's memory inside the process.

| Endpoint | Model (task) | Key needed |
|---|---|---|
| `GET /v1/health` | all seven model versions, `auth` on/off, `mock_hr` up/down | no |
| `GET /v1/forecast`, `GET /v1/forecast/exits`, `POST /v1/forecast/scenario` | headcount-flow-v1 (16) | no (company-level, no personal data) |
| `GET /` | demo page: pick company or department, see the 6-month forecast and its 80% range | no |
| `GET /v1/attrition/risk/{employee_id}` | attrition-v2 + reasons (13, 14) | yes |
| `POST /v1/anomaly/attendance`, `/payroll` and `/batch` | detectors (5, 6, 7, 8) | yes |
| `POST /v1/chat` | intent, FAQ, slots, memory, roles, mock HR service (9, 10) | yes |
| `POST /v1/resumes/rank` | resume-rank-v1 (11) | yes |
| `POST /v1/pay/recommend`, `/batch` | payband-v1 (15) | yes |

"Key needed" means the header `X-API-Key` must equal the environment variable `CORTEXHR_API_KEY` of the server (compared in constant time, never logged or echoed). With the variable unset the service runs open (development and tests only) and `/v1/health` shows `"auth": "disabled"`. In the container `CORTEXHR_REQUIRE_KEY=1` makes `serve.py` refuse to start without a key.

Rules every endpoint follows: input that cannot be real is a 422 and is never echoed back; extra fields are rejected (so a `gender`, `age` or `college_tier` field is a 422); every model file is checked against its sha256 and the library versions it was saved with before it is read, once, at start-up; every output that could affect a person says it is for human review.

## 2. Run it locally
```
pip install -r requirements-api.txt            # the service only (exact pins; Python 3.12 tested)
export CORTEXHR_API_KEY=any-long-random-string   # Windows PowerShell:  $env:CORTEXHR_API_KEY="any-long-random-string"
python serve.py                                  # API on http://127.0.0.1:8000, mock HR service on 127.0.0.1:9000
python smoke_test.py http://127.0.0.1:8000       # in a second terminal, same key set
```
Open http://127.0.0.1:8000 for the demo page and http://127.0.0.1:8000/docs for the interactive API docs (use the "Authorize" style by adding the `X-API-Key` header in the request). Example calls (replace the key):
```
curl http://127.0.0.1:8000/v1/health
curl "http://127.0.0.1:8000/v1/forecast?metric=headcount_end&department_id=ALL"
curl -H "X-API-Key: $CORTEXHR_API_KEY" http://127.0.0.1:8000/v1/attrition/risk/EMP-0002
curl -H "X-API-Key: $CORTEXHR_API_KEY" -H "Content-Type: application/json" -d '{"band_mid_2026":500000,"market_index":0.4676,"prior_experience_years":0,"job_level":1}' http://127.0.0.1:8000/v1/pay/recommend
curl -H "X-API-Key: $CORTEXHR_API_KEY" -H "Content-Type: application/json" -d '{"message":"what is my leave balance","session_id":"demo-1","employee_id":"EMP-0188","user_role":"EMPLOYEE"}' http://127.0.0.1:8000/v1/chat
```
Docker (not built on this machine, see section 7): `docker build -t cortexhr .` then `docker run -p 8000:8000 -e CORTEXHR_API_KEY=... cortexhr`.

## 3. Environment variables
| Variable | Needed | Meaning |
|---|---|---|
| `CORTEXHR_API_KEY` | yes in production | the shared API key; set as a **secret** on the host, never in the repository or the image |
| `CORTEXHR_REQUIRE_KEY` | set to `1` in the Dockerfile | `serve.py` refuses to start without a key |
| `PORT` | many hosts set it | API port (default 8000) |
| `HOST` | no | API bind address (default 0.0.0.0) |
| `MOCK_HR_PORT` | no | inner port of the mock HR service (default 9000, loopback only) |
| `CORTEXHR_MOCK_URL` | no | set by `serve.py`; only change it to point the chatbot at another HR service |
| `CORTEXHR_MODELS_DIR`, `CORTEXHR_DATA_DIR` | no | Phase 2 model folder and data folder overrides |

## 4. What the image contains
Only what the service reads (`.dockerignore` is an allow-list): the API package, the Task 5 to 16 modules the models need, `models/`, `05_Starter/mock_services`, `cortexhr_helpers.py`, and two data files: `attrition_scoring_2026.csv` (the 430 employees the risk endpoint serves) and `chatbot_responses.csv`. Not in the image: tests, notebooks, reports, docs, the validation vault, resumes, salary data, the attrition training data. The saved resume ranker holds no resume text (a test checks this). Because `attrition_scoring_2026.csv` is employee-level data, the employee-level endpoints need the key and the repository should stay private.

## 5. Tests
`tests/test_api_v1.py`: 86 tests, all passing. In-process: every endpoint's answer equals what the Task 11 to 16 code returns; bad input is a 422; the key is enforced on each protected route and not on the open ones; names, e-mails and ids are never echoed; each model file is read once; a changed model file, a changed data file and a different library version are each refused. Then a **real service** is started from a copy of exactly the Docker file set (API + mock HR service) and `smoke_test.py` runs against it: 11 of 11 checks pass; chat gets real answers from the mock HR service and still refuses someone else's salary; the mock HR port is closed to every non-loopback address; 30 parallel callers all get 200; the service refuses to start without a key; if the mock HR process dies the whole service stops (so a host restarts it); SIGTERM stops both processes. Saved output of a clean-venv run: `reports/task17_smoke_test_local.txt`.

## 6. Measured on this machine (1 vCPU, Xeon 2.1 GHz, Python 3.12.3, runtime packages only; `tools/measure_footprint.py`)
Memory (resident): **282 MB idle** (API 191 MB + mock HR service 91 MB), **357 MB after 2,000 mixed requests and a 100-request heavy burst** (API 266 MB). Time to healthy: 2.9 s (first run) and 14.7 s (second run, colder disk cache). Load test (`tools/load_test.py`, `reports/task17_load_test.csv`; mix of the seven kinds of calls, one connection per request):

| Concurrent callers | Requests | Errors | Requests per second | Median ms | 95th percentile ms |
|---|---|---|---|---|---|
| 1 | 20 | 0 | 41.1 | 27 | 100 |
| 10 | 200 | 0 | 68.3 | 93 | 456 |
| 50 | 1,000 | 0 | 56.1 | 803 | 1,560 |
| 100 | 2,000 | 0 | 54.1 | 1,779 | 2,659 |
| 100 at once, heavy (100-resume ranking or 200-row payroll batch) | 100 | 0 | 3.6 | 23,724 | 27,491 |

**Think for yourself: what breaks first if 100 people call at once?** Guess, written before the test: the heavy calls (many resumes, big batches) saturate the one CPU first, light calls stay fine, memory stays flat. Result: right about the CPU, partly wrong about the rest. Throughput stops growing at about 10 callers (about 55 to 68 requests per second), so latency grows in line with the number of callers (median 93 ms at 10, 1.8 s at 100): callers queue, nothing fails. Light calls do not stay fast under a heavy burst (they share the CPU). Memory was not flat: the API grew by about 75 MB (191 to 266 MB). Nothing returned an error in any round. Not tested: more than 100 callers, a slower CPU, several instances.

## 7. What was and was not verified
Verified here: all of section 5 and 6; a clean virtual environment with only `requirements-api.txt` (nine packages, no statsmodels, shap or matplotlib) starts the service from the allow-listed file set and passes the smoke test. **Not verified:** `docker build` (no Docker on this machine), anything on a real host (cold start, memory limits, CPU share, TLS), the live URL, a run from a phone.

## 8. Hosting: facts for the decision (decision: pending, owner)
What the service needs, from section 6: a container host or a Python 3.12 host that can build `requirements-api.txt` (lightgbm needs the OpenMP library `libgomp1`, installed by the Dockerfile); about 360 MB of memory under load, so 512 MB works with little headroom and 1 GB is comfortable; one instance and one worker; health path `/v1/health`; start command `python serve.py`; the secret `CORTEXHR_API_KEY`.

Platform facts found by web search on 17 Nov 2026 (pages move, check each before deciding; prices not re-verified on the provider pages):

| Platform | Reported memory / CPU | Sleep behaviour | Cost reported | Source |
|---|---|---|---|---|
| Render, free web service | 512 MB, 0.1 CPU | spins down after 15 minutes idle; slow wake | free | https://render.com/docs/llms-full.txt (Render docs); https://temps.sh/blog/render-pricing-2026 |
| Render, Starter | 512 MB, 0.5 CPU | always on | about $7 a month | https://temps.sh/blog/render-pricing-2026 (third-party summary) |
| Railway, Free plan / Hobby | Free: about 0.5 GB per service; Hobby: much higher limits | no sleep, usage-based billing | Free: small monthly credit after a trial; Hobby: $5 a month including $5 of usage | https://docs.railway.com/pricing/plans |
| Hugging Face Spaces (Docker) | CPU basic: 2 vCPU, 16 GB | free hardware sleeps when idle | Docker Spaces require a paid plan (PRO) according to the docs | https://huggingface.co/docs/hub/en/spaces-overview |
| Google Cloud Run | you choose CPU and memory | scales to zero (cold starts) unless a minimum instance is set | free monthly quota, then per use; billing account needed | https://cloud.google.com/run |

Things the measurements and design make relevant: (a) a host that sleeps adds a cold start (this machine needed 3 to 15 s at one full CPU; a 0.1 CPU share would take far longer: an estimate, not measured), the smoke test waits up to 90 s (`SMOKE_WAIT_SECONDS`) and the chatbot's conversation memory is lost on every sleep; (b) 0.1 or 0.5 CPU hosts will be slower than the table in section 6; (c) any host that runs more than one instance splits chat memory between instances, so set the maximum to one; (d) the demo video should be recorded when the host is awake.

## 9. Pending steps that need the hosting decision
1. Choose the host and plan (free and sleeping, or paid and always on) and write the reason in the Phase 4 report.
2. Push this folder to the private GitHub repository (without `.env` files); create the service from the repository (Docker or `python serve.py` after `pip install -r requirements-api.txt`).
3. Set the secret `CORTEXHR_API_KEY` on the host (generate a long random value); set the port and health check path `/v1/health` if the host asks.
4. Limit to one instance.
5. Run `CORTEXHR_API_KEY=... python smoke_test.py https://YOUR-LIVE-ADDRESS` and keep the output; open the live address on a phone and use the demo page; save both as evidence.
6. Put the live link in the Phase 4 report.
Task 18 (monitoring endpoint `GET /v1/monitoring`) and Task 19 (console) are not part of this work.
