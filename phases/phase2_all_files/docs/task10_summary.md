# Final local verification update: 2026-10-31

**This update supersedes earlier sandbox limitations and unverified-result
statements elsewhere in this document.** Those statements describe the
earlier Claude sandbox, not the final local Windows verification.

## Final test results

| Verification | Result |
|---|---:|
| Complete project pytest suite | 208 passed, 1 warning |
| Dedicated API tests | 55 passed |
| Live dialogue evidence | 28/28 turns passed |
| Live permission matrix | 57/57 rows passed |
| Same-name reply consistency | Identical |
| Live refusal responses without digits | 30/30 passed |

The 55 API tests are included in the 208-test full-suite total.

## Verified local environment

- Python 3.10.11
- pandas 2.3.3
- NumPy 2.2.6
- scikit-learn 1.5.2
- FastAPI 0.140.0
- Pydantic 2.13.4

## Live service verification

Both local services were running during live verification:
- Mock HR service on port 9000.
- CortexHR FastAPI service on port 8000.

Live requests to `POST /v1/chat` verified employee leave balance,
payslip clarification and follow-up, and refusal to disclose another
employee's salary.

The live evidence generator completed with `ALL CHECKS PASS`.

Generated evidence files:
- `reports/task10_dialogue_results.csv`
- `reports/task10_permission_matrix.csv`
- `reports/task10_conversation_transcripts.md`

## Evidence interpretation and limitations

The live HTTP evidence checks the responses returned by the API. It
cannot independently inspect internal HR-service call counts. No-HR-call
behaviour is covered separately by automated tests.

The existing `docs/task10_conversations.md` transcript is an earlier
in-process run with 20/20 refusal examples. It is retained as historical
evidence and is not represented as a live HTTP transcript. The separate
live evidence generator checked 30/30 refusal responses without digits.

Earlier 80-pass, 116-pass and stand-in-runner results are historical.
The final complete local pytest result is 208 passed, 1 warning.

---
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

## Final verification results

The final local verification supersedes the earlier sandbox-only results.

| Check | Final result |
|---|---|
| Complete project test suite | 208 passed, 1 warning |
| Dedicated API tests | 55 passed |
| Live dialogue evidence | 28/28 turns passed |
| Live permission matrix | 57/57 rows passed |
| Same-name reply consistency | Identical |
| Live refusal responses without digits | 30/30 passed |

The 55 API tests are included in the 208-test full-suite result.

## Requirement audit summary

The requirement audit contains 26 rows, all marked VERIFIED. The evidence
type differs by requirement: some are supported by automated tests, some
by live HTTP checks, and some by static project or documentation checks.
The audit notes identify the evidence used for each row. VERIFIED does
not mean that every requirement was independently exercised through live
HTTP requests.

## Known functional limits and evidence boundaries

- The mock HR dataset covers April to September 2026. Requests outside
  the available data period may not return records.
- The mock service returns identifiers in some responses rather than
  employee display names.
- Some AI-backed intents, including attrition-risk analysis, are not
  implemented by the mock HR service and may return a service-unavailable
  response.
- Unusual-attendance requests depend on the classifier's intent and
  confidence threshold. The canonical tested wording is
  "flag unusual attendance last month".
- Conversation memory is maintained per application process. It is not
  persistent across process restarts.
- The live HTTP evidence generator verifies API responses. It cannot
  independently inspect internal HR-service call counts. No-HR-call
  behaviour is covered separately by automated tests.
- The existing `docs/task10_conversations.md` contains an explicitly
  labelled historical in-process transcript with 20/20 refusal examples.
  The separate live evidence run is recorded in the `reports` directory
  and includes 30/30 refusal responses without digits.
- No commit or push was performed as part of this verification.
- Existing project links were checked as static documentation entries;
  they were not independently opened during this verification.

## Verified local environment

The final tests were run with:

| Component | Local version |
|---|---:|
| Python | 3.10.11 |
| pandas | 2.3.3 |
| NumPy | 2.2.6 |
| scikit-learn | 1.5.2 |
| FastAPI | 0.140.0 |
| Pydantic | 2.13.4 |

## Test and evidence records

- `reports/task10_test_results.txt` records the final test results and
  distinguishes them from historical sandbox results.
- `reports/phase2_checks.txt` records earlier results separately from
  the final local run.
- `reports/task10_requirement_audit.csv` contains the 26 requirement
  statuses and their supporting evidence.
- `reports/task10_dialogue_results.csv` contains the live dialogue
  evidence.
- `reports/task10_permission_matrix.csv` contains the live permission
  evidence.
- `reports/task10_conversation_transcripts.md` contains the live HTTP
  transcript evidence.

Earlier 80-pass, 116-pass and stand-in-runner results are historical.
The final complete local pytest result is 208 passed, 1 warning.

---
## Run it
```
cd 05_Starter/mock_services && uvicorn mock_server:app --port 9000      # terminal 1
uvicorn api.app.main:app --port 8000                                    # terminal 2, project folder
curl -s -X POST localhost:8000/v1/chat -H "Content-Type: application/json" -d @chat.json
```
with `chat.json` like `{"message": "how many casual leaves do I have left", "session_id": "s1", "employee_id": "EMP-0002"}`. `CORTEXHR_MOCK_URL` changes the HR service address. `python -m pytest -q tests/test_dialogue.py` runs the Task 10 tests (the HR service is run in-process, no port needed).

## Edits outside the new files
`api/app/schemas.py` (`ChatIn.employee_id`, `ChatOut.awaiting`, `ChatOut.follow_up`, all optional), `api/app/service.py` (`make_dialogue`, `chat_reply` takes optional extra arguments), `api/app/main.py` (builds the manager at start-up, passes the new fields). `tests/test_api.py` only has tests appended. Nothing was committed or pushed.
