# Task 19: the Insights Console

Status: built and tested locally. **Not deployed.** Deployment, the phone test and the stranger test are yours (section 8).

## 1. What it is
`console/`: one Streamlit page with five tabs on top of the live API, so a non-technical person can use it without the API docs.

| Tab | Uses | What a person sees |
|---|---|---|
| Risk | `GET /v1/attrition/risk/{id}` | employee ID (or one of 3 examples: High, Medium, Low) -> chance of leaving in 12 months, risk band, three plain reasons, what the score is and is not |
| Anomalies | `POST /v1/anomaly/payroll`, `/attendance` | one payslip or attendance month (normal and odd example to start from) -> flagged or not, reason in words, score, money at risk in rupees |
| Assistant | `POST /v1/chat` | chat with 3 demo identities (Employee, HR, Admin), suggestion buttons, 500-character limit, a new conversation on identity change |
| Resumes | `POST /v1/resumes/rank` | job + pasted or uploaded text resumes -> ranked table, skills found, why-this-score text |
| Forecast | `GET /v1/forecast`, `/forecast/exits`, `POST /v1/forecast/scenario` | chart with the 80% band, table, three views (headcount by department, attrition rate, exits), a hiring freeze / drive what-if |

Sidebar: is the service online (`/v1/health`) and the Task 18 model checks (`/v1/monitoring`: OK / WATCH / ALERT, age, top reasons, a warning when the report is stale).

Nothing from Tasks 1 to 18 changed except one line added to `requirements.txt` (`-r console/requirements.txt`, for people who run the tests). `Dockerfile`, `.dockerignore`, `requirements-api.txt`, `serve.py`, `smoke_test.py` and `api/` are untouched; the console is not in the API image (a test checks).

## 2. How the task's checks are met
- **Calls the live API; address from an environment variable:** `CORTEXHR_API_URL` (no default; without it the page shows a setup message and nothing else). `CORTEXHR_API_KEY` is sent only as the `X-API-Key` header and never shown (tests scan the whole page).
- **Label on every AI output:** "AI-generated, for human review" in a visible box under the risk result, the anomaly result, the resume ranking, the forecast and the what-if, under every assistant reply, and in the page header. The static test checks each result function calls the label; mutation check: removing it from the anomaly result makes 3 tests fail.
- **Friendly errors, not crashes:** `cortex_client.py` turns every failure into one sentence (service asleep or down, key refused, not found, bad input with field names only, busy). No traceback, no raw server text, no key, no submitted value (payslips and resumes are personal data). Tests cover each status code, timeouts, a dead service across all tabs, and a bad form.
- **Console and API both live:** your step, section 8.

## 3. Decisions I made (change them if you disagree)
1. **Streamlit, not Gradio.** One page with tabs and forms, runs on Render as a plain web service, and ships a headless test runner (AppTest) so the whole page is tested without a browser.
2. **The console is a second door to employee-level data.** The API protects `/v1/attrition/risk/{id}` with a key, but the console holds that key, so a public console would open it. So: optional `CONSOLE_ACCESS_CODE` (when set, the page asks for it first; compared in constant time). When it is NOT set the console runs open and the sidebar tells the administrator so. **Recommendation: set it on Render** and give the code to your tester. All data is synthetic, but the habit is the point.
3. **Demo identity in the assistant.** The assistant's role comes from a selector (Employee / HR / Admin, the three demo users of the mock HR service), labelled as a demo: in a real company it would come from the sign-in. Asking for someone else's salary is refused whichever identity is picked (tested).
4. **Example choices are checked against the data.** The three example employees, the 10 jobs, the departments, the demo users, the sample resumes and the normal / odd presets are each asserted in the tests (for example the odd payslip must be flagged and the normal one not), so the page cannot show an example that does not work.
5. **API text is shown as plain text** (Markdown and LaTeX characters escaped), so a reply or reason cannot reformat the page.
6. **Status and forecast calls are kept for 60 seconds, failures never.** Streamlit reruns the whole page on every click; without this each click would call the API again.
7. **Not built:** batch upload for anomalies, the pay-band recommender and a monitoring history. The task named five features; these are easy additions on the same client.

## 4. Think for yourself: which tab would a real HR manager use first? (my answer; write yours)
Risk, so it is the first tab, with a one-line purpose, an ID box and three one-click examples; the answer is the chance, the band and three reasons, with a plain sentence that it starts a conversation and decides nothing. Anomalies is second: payroll clerks check a payslip before payment. The assistant and the screener are for employees and recruiters. The forecast is for planning meetings.

## 5. Tests
`tests/test_console.py`, 48 tests: the client against a fake server (status codes, timeouts, header, id validation, 422 without values), the helpers, the demo choices against the data and the real models, and the page with Streamlit's headless runner against the real API in this repository (access code, each tab, each error path, label on every output, key never on the page, service unreachable). The page was also driven end to end over real HTTP: a real API service started from exactly the Docker file set, then the console with the access code, risk example, odd payslip, two assistant questions, sample resumes and a what-if (all worked; `streamlit run` served the page and its health check). One early run of that walkthrough showed no risk result; I could not reproduce it in six later runs, so I cannot name a cause.

## 6. What the page shows today that you should know about
The sidebar shows the Task 18 status **ALERT** (months_since_last_raise PSI 3.83, the training data mixing two populations). It is honest, so I left it visible; the sidebar explains that WATCH or ALERT is a reason to look, not proof of harm.

## 7. Limits
- Not tested in a real browser or on a phone (no browser here). Streamlit lays out for narrow screens by itself and the forms are single-column, but the phone test is yours.
- Free hosting sleeps: the first click after a pause can take about a minute; the console says "waking up" instead of failing. The API and the console are two services, so both may sleep.
- A single resume or payslip goes through the API as sent; the console stores nothing, but the API's own logs are outside its control.
- Demo identity, not real sign-in (decision 3). The what-if is a rough company-level comparison, not the official forecast.

## 8. Your steps (nothing here was done for you)
1. Deploy the API first (Task 17 notes) and open `/v1/health` to be sure it answers.
2. **Render, new Web Service for the console:** root directory `console` (or its own repository), build `pip install -r requirements.txt`, start `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`, Python 3.12. Environment: `CORTEXHR_API_URL` (the API address, https, no path), `CORTEXHR_API_KEY` (secret, same value as the API's), `CONSOLE_ACCESS_CODE` (secret).
3. Test on your phone and ask a stranger to use it without help (give them the access code); write down where they got stuck.
4. Phase 4 report evidence: the console link, screenshots of three tabs, and what the stranger said.
