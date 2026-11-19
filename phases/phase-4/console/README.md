# CortexHR Insights Console (Task 19)

One web page, five tabs, on top of the live CortexHR API: **Risk** (who may leave, with three reasons), **Anomalies** (one payslip or attendance month, with a plain reason and money at risk),
**Assistant** (the HR chatbot with demo roles and permissions; the Employee/HR/Admin choice is a demo, not real sign-in), **Resumes** (rank resumes for a job), **Forecast** (6-month headcount, exits and attrition with 80% ranges, plus a what-if).
A sidebar shows whether the service is online and the latest model checks of Task 18 (OK / WATCH / ALERT).

Every AI output carries the label **"AI-generated, for human review"**. Every failure is one friendly sentence (no traceback, no raw server text, no key, no submitted values).
The console stores nothing: results live in the browser session only.

## Settings (environment variables, never in the repository)
| Variable | Needed | What |
|---|---|---|
| `CORTEXHR_API_URL` | yes | Address of the live API, e.g. `https://your-api.onrender.com` (no path). Without it the console shows a setup message and nothing else. |
| `CORTEXHR_API_KEY` | if the API has a key | The same value as `CORTEXHR_API_KEY` on the API service. Sent only in the `X-API-Key` header, never shown. |
| `CONSOLE_ACCESS_CODE` | **required in production** | The console asks for this code first. In production (`CONSOLE_ENV=production`, or any host that sets `RENDER`) a missing or empty code keeps the console closed and shows a setup message. Outside production, without it anyone with the link can use the API key through the console (the sidebar says so to the administrator). |
| `CONSOLE_ENV` | on a real deployment | Set to `production`. In production `CORTEXHR_API_URL` must be `https://`; plain `http://` is allowed only for `localhost` and loopback addresses. |

## Run it on your machine
```
cd console
pip install -r requirements.txt
set CORTEXHR_API_URL=http://127.0.0.1:8000            (Windows)     export CORTEXHR_API_URL=http://127.0.0.1:8000     (macOS/Linux)
set CORTEXHR_API_KEY=the-same-key-as-the-api          (only if the API runs with a key)
streamlit run app.py
```
Start the API first (`python serve.py` in the project folder). The first request to a sleeping free host can take about a minute; the console says so instead of failing.

## Deploy (your step, not done here): Render, Web Service from this folder's repository
- Root directory `console` (if the console lives inside the project repository) or the repository root (if it has its own repository).
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Environment: `CORTEXHR_API_URL` (https), `CORTEXHR_API_KEY` (secret), `CONSOLE_ACCESS_CODE` (secret, required), `CONSOLE_ENV=production`.
- Python 3.12 (the version it was tested with).

## Files
`app.py` (the page) · `cortex_client.py` (the API client and the friendly errors) · `console_logic.py` (small pure helpers) · `demo_samples.py` (example choices, each checked in the tests) · `style.css` (looks only) · `requirements.txt` · `.streamlit/config.toml`.
The tests are in `../tests/test_console.py`.
