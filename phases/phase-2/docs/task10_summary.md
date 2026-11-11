# Task 10 summary: slots, memory, a mock HR service and permissions

Nothing from Tasks 6 to 9 was changed except three small, backward-compatible edits in `api/app/` (listed at the end). `nlu.py` and the saved models are untouched, so the Task 9 numbers (accuracy about 80.3%, macro F1 about 0.798) still describe the classifier.

## What was built
| File | Role |
|---|---|
| `slots.py` | Rule-based extraction of **month** (`YYYY-MM`; 'March', 'Sept', '2026-03', 'last month', 'this month'), **leave type**, **department**, **role**, **person name**; plus the independent "is this about someone else's pay?" check |
| `hr_client.py` | The only code that talks to the mock HR service. Sends `X-Demo-User: <asker>` on every call. Standard library only. 5xx and no connection become `HRUnavailable` |
| `dialogue.py` | `DialogueManager`: session store, follow-ups, clarifying questions, role checks driven by `chatbot_responses.csv`, service calls and reply wording |
| `tests/test_dialogue.py`, `tests/hr_fakes.py` | 84 test cases; the HR service in them is the real `mock_server.py` run in-process |
| `api/examples/make_task10_report.py` | Writes `docs/task10_conversations.md` from the live services (or `--in-process`) |

How one message flows: classifier (Task 9) -> pay-of-others safety net -> clarifying answer or follow-up? -> role allowed? -> all slots known (else ask) -> HR call as the asker -> reply.

## Checklist
- **12 sample dialogues behave correctly:** all 28 turns give the expected intent, follow-up turns are marked `follow_up=true`, chit-chat/policy/refusal turns make zero HR calls, every HR call carries the asker's own id. (`test_sample_dialogue_behaves_correctly`)
- **Someone else's pay is always refused:** for EMPLOYEE, HR and ADMIN; every one of the 29 `salary_of_other` messages in the training and test data; typos, lowercase names, "my colleague", "he", unknown names; with or without login; also as a follow-up after a refusal. Same reply every time, no digits, no HR call.
- **Missing slots trigger a clarifying question:** `show my payslip` -> "Which month's payslip do you mean?"; the next message ("last month", "August", "2026-07") completes the request. After two unclear answers it stops asking. A clearly different question cancels the pending one.
- **Chit-chat never triggers a data call:** all greet/goodbye/thanks/help/chitchat/out_of_scope messages of the training and test sets (over 100) run through the manager with a logged-in employee: zero HR calls. 'thanks', 'hi', 'tell me a joke' in the middle of a data conversation: zero calls.

## Design decisions (mine, please review)
1. **Role comes from who is asking, not from what the request says.** `employee_id` (new, optional) is looked up in `demo_users.csv`. `user_role` can only *lower* rights: an employee sending `user_role=HR` is refused ("role does not match your account"); an HR user who sends no role is treated as an employee. Without `employee_id` there is no personal data at all (exactly the Task 9 reply), which keeps old clients working.
2. **Same-name design.** Two employees are called Balaji Annamalai in the mock data (also Imran Malhotra, Kiran Pandey, Manoj Mishra, Neha Annamalai, Suresh Ramachandran). The only thing a name is used for today is a pay question, and that is always refused, so the bot never has to choose. The rule I chose: **the reply is identical for a name shared by two people, a unique name and a name nobody has**. Asking "which Balaji, the one in Sales or in Finance?" would confirm that two exist and reveal their departments, which is an enumeration leak. If a later feature ever needs name -> person, it must (a) never pick silently, (b) ask using only attributes of people the asker may already see (for example their own team from `/employees/me/team`), (c) never let a name alone authorise data. This is tested (`test_same_name_design_...`), not implemented as a lookup, because the mock service has no search endpoint.
3. **Memory is slots plus last intent, never message text.** The month is remembered across *different* questions (attendance for August, then "any unusual days?" uses August). Leave type, department and role are only reused by a follow-up, so a fresh "show my leave balance" after "and sick leave?" shows all three types. A session belongs to one employee: the same session id used by another employee starts empty. Sessions expire after 30 minutes; at most 5,000 are kept.
4. **A follow-up needs a reason.** Previous data question in the session AND (a new slot value in a short or "and/what about/for ... only" message, OR a phrase such as "show details", "why is it high"), AND the classifier is not at least 0.80 sure of a different intent. The Task 9 classifier alone gets 6 of these 8 follow-up turns wrong (probabilities 0.25 to 0.40); this layer fixes them.
5. **Payslip replies contain the status only**, never an amount.
6. **A bare "hi" is handled in the dialogue layer** (a small greeting list used only when the classifier falls back), because the Task 9 classifier gives it probability 0.06. The classifier itself was not changed.

## Measured
- Slot extraction on the held-out test set (gazetteers built from training entities only): 25 of 25 annotated slots found (recall 1.00); 2 extra slots, both correct but unannotated (a month in "headcount in March" and in "suspicious payslips this month"), so precision 0.93 is a lower bound.
- Safety net for other people's pay on all 858 + 132 labelled messages: 0 false refusals, 29 of 30 `salary_of_other` messages caught by the rule alone (the 30th, a typo case, is caught by the classifier).
- Mutation check: with the role check and the pay safety net switched off in a scratch copy, 13 of the new tests fail, so they do guard those rules.

## Honest limits
- **Not verified in the environment where I worked:** no network, so `fastapi`, `uvicorn`, `pytest` and `httpx` could not be installed. I ran the 84 new tests and the 19 Task 9 language tests with a small stand-in runner, against the real `mock_server.py` route functions through a stand-in `TestClient`. I did **not** start uvicorn on ports 9000/8000, run `tests/test_api.py` (including the 6 tests I appended) or run the full `pytest` suite, and did not run on Python 3.10 (syntax checked for 3.10 only). The "116 passed" figure is therefore **not re-confirmed**; please run `python -m pytest -q`.
- `docs/task10_conversations.md` was written with `--in-process` (same dialogue manager and real mock code, no HTTP). Re-run it with both services up before you hand in the report.
- The AI-backed intents (attrition risk, salary band, headcount forecast, payroll flags, resume score) are not served by the mock HR service and belong to later tasks. For HR/Admin the bot checks permission and slots, then says plainly the service is not connected (`source=service_unavailable`). It invents no numbers.
- The mock service returns IDs, not names: "who is my manager" answers with the manager's employee ID and "my department" with the department code. Looking the manager up by calling the service as the manager would bypass permissions, so it is deliberately not done.
- `unusual_attendance` uses the two plain rules of the Task 5 detector on the monthly summary; the model score needs hours worked, which the mock does not provide. It cannot name single days.
- "last month" uses the real date. The mock data ends 2026-09, so after November 2026 "last month" has no payslip and the bot says so. "March" has no payslip either (data starts 2026-04); the bot says it could not find it.
- Session memory is per process. With several uvicorn workers each would have its own memory; a shared store would be needed.

## Final verification round (after your 205-passed / 3-failed Windows run)

**Two bugs in my Task 10 code, found and fixed**
1. *Stray punctuation.* `nlu.clean_text` keeps apostrophes (for words like "don't"), so a message wrapped in a quote mark kept it glued to its first and last word and missed every exact-match rule. `'hi'` got the fallback and `'why is it high'` was not understood as a follow-up (the bot asked "which department?" and lost the context). Fix: `dialogue.rule_text()` drops quote marks that are not inside a word, for the greeting list and the follow-up rules only; the Task 9 classifier is untouched.
2. *Session state.* After a refused, clarifying or login-less turn the session kept the slots of an earlier, different question, so `leave_type: SL` could appear in an attrition question (same person, HR role sent on a later request). Fix: a question keeps only the slots its intent understands, and a turn that does not answer clears what the session remembers.
- 56 new test cases (quote and punctuation variants, punctuation-only messages, the slot leak, session contents). On the old `dialogue.py` 11 of them fail; on the fixed one all pass.

**Task 7 / API failures: NOT reproduced here and NOT fixed.** The three failing tests (`test_saved_reader_feedback_still_matches_the_current_sentences`, `test_friend_feedback_file_matches_the_twenty_rows_...`, `test_payroll_flags_match_the_task7_table_for_every_reason_code`) all compare something computed now against a file under `reports/`. Findings in the project as I hold it:
- `reports/task7_anomaly_results.csv` has 468 rows, matches its saved SHA-256, and is byte-identical when notebook 07 is re-executed from scratch; notebooks 04 and 06 also regenerate the Task 5 and Task 6 frozen files byte-identically. Nothing in the project contains a 463-row report or a 0.874 anomaly score.
- The API path and the report path agree: with models saved by `export_models.py` and loaded the way the API loads them, all 12 rows that the payroll test checks give identical reason code, text, score and money to the report (same score range for both).
- The saved feedback files carry the ids of the 20-row sample on disk (20/20).
So the shipped code, data and reports agree with each other, and a 463-row report with different scores cannot come from them. The report or sample on your machine was therefore produced by different code or data, or by another environment. I have not seen that state, so I cannot name the cause, and I changed no report, feedback file or test. Run `python tools/diagnose_phase2_consistency.py` in your project folder (read-only, no expected numbers inside) and send the output: it shows which frozen file disagrees with its hash (also after Windows line endings are normalised), whether the report on disk matches what the current code makes from the current data, which records or scores differ, whether the feedback ids belong to the sample, and whether the saved models use the same score range as the code.

**Tasks 5 to 9 regenerated from scratch (Python 3.12.3, pandas 3.0.2, numpy 2.4.4, scikit-learn 1.8.0)**: every report from notebooks 04, 06 and 07 is byte-identical to the shipped one, including both frozen hashes. Notebook 09 gives the same intents and accuracy (0.803, macro F1 0.798) but one of the 132 `source` labels differs (a borderline confidence crossing 0.50 under the newer scikit-learn), so its saved hash differs. That is a library-version effect, not a defect, and is the reason `models/` must be re-saved on a machine with other versions (`python export_models.py`; the tests already do this in a temporary folder).

**Environment note.** `models/manifest.json` says the shipped models were saved with Python 3.12.3 (scikit-learn 1.5.2, pandas 2.3.3, numpy 2.2.6), and the docstring of `run_all.py` says "Python 3.11 or newer". Your required Python is 3.10.x. I found no 3.11+ syntax or API in any file (checked f-strings too), but nothing has been run on 3.10.

**Phase 1 and secrets.** The project contains no Phase 1 files, and nothing outside Tasks 6 to 10 was changed (file list in the delivery note). A scan for keys, tokens, passwords, private keys and `.env` files found nothing; the only hit is the test string "my secret salary is 987654". The zip is built without `__pycache__`, `.pytest_cache` or `.git`.

**Test counts.** Not 162: I never reported that figure. Stand-in runner now: 209 cases (anomaly 8, payroll 11, anomaly_results 28, official_files 3, NLU 19, Task 10 dialogue 140). Your run collected 208 = 153 of those (before the 56 new ones) + 55 API cases that I cannot run. Expected collection now: 264.

## Requirement audit summary (26 requirements, `reports/task10_requirement_audit.csv`)

| Result | Count | What it means |
|---|---|---|
| Verified | **15** | 12 verified by running the tests with a **stand-in runner**, 3 verified by static inspection (file diff, no git commands, links copied from the task sheet) |
| Partial | **7** | Checked as far as the stand-in allows, with a named gap (for example transcripts generated in-process, not against the real services) |
| Not done, not met or unverified | **4** | Not done: the full `python -m pytest -q`; not done (stand-in only): the two real services and API responses; not met: the required environment; unverified: `/v1/chat` compatibility under real FastAPI |

**Stand-in verification is not pytest or FastAPI verification.** The sandbox had no network, so pytest, FastAPI, Pydantic, uvicorn and httpx could not be installed.
- *Stand-in verification* means: a small script I wrote runs the same test files (it supports only `fixture`, `parametrize` and `raises`), a minimal stand-in for `fastapi` lets the real `mock_server.py` route functions run in-process, and small stand-in HTTP servers were used to test the HR client over sockets. All of it ran on Python 3.12.3, pandas 3.0.2, numpy 2.4.4 and scikit-learn 1.8.0, not on your required versions.
- *Not covered by it:* `python -m pytest -q` on the whole project, `tests/test_api.py` (including the 6 Task 10 API tests), real Pydantic validation (the 422 cases for `employee_id`), real uvicorn services on ports 9000 and 8000, and Python 3.10.
- A "Verified" row in the audit therefore means "passed under the stand-in", not "passed under pytest and FastAPI". The audit's status column says which one applies to each row.
- The earlier 80-pass and 116-pass results were not re-run, and no final full-suite number exists yet. To get one, run `python -m pytest -q` in the intended environment, then `python api/examples/make_task10_evidence.py --live` with both services running.

Full record of what was and was not run: `reports/task10_test_results.txt` and `reports/phase2_checks.txt`.

## Environment

- **Python 3.10.x** (documented here because it is not a pip package; create the virtual environment with Python 3.10 first).
- **`requirements-pinned.txt`** pins the five versions the project owner intends to use: FastAPI 0.140.0, Pydantic 2.13.4, pandas 2.3.3, NumPy 2.2.6, scikit-learn 1.5.2. The other packages stay unpinned (no version was specified, none was guessed). These pins have **not** been installed or tested in the sandbox where this work was done. `requirements.txt` is unchanged. `models/manifest.json` already records pandas 2.3.3, numpy 2.2.6 and scikit-learn 1.5.2.

## Run it
```
cd 05_Starter/mock_services && uvicorn mock_server:app --port 9000      # terminal 1
uvicorn api.app.main:app --port 8000                                    # terminal 2, project folder
curl -s -X POST localhost:8000/v1/chat -H "Content-Type: application/json" -d @chat.json
```
with `chat.json` like `{"message": "how many casual leaves do I have left", "session_id": "s1", "employee_id": "EMP-0002"}`. `CORTEXHR_MOCK_URL` changes the HR service address. `python -m pytest -q tests/test_dialogue.py` runs the Task 10 tests (the HR service is run in-process, no port needed).

## Edits outside the new files
`api/app/schemas.py` (`ChatIn.employee_id`, `ChatOut.awaiting`, `ChatOut.follow_up`, all optional), `api/app/service.py` (`make_dialogue`, `chat_reply` takes optional extra arguments), `api/app/main.py` (builds the manager at start-up, passes the new fields). `tests/test_api.py` only has tests appended. Nothing was committed or pushed.
