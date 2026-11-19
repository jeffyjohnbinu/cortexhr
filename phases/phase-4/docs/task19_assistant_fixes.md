# Task 19 - remaining HR Assistant fixes

| # | Requirement | Where |
|---|---|---|
| 1 | "What's my salary?" no longer triggers `payslip_date` | `nlu.own_pay_rule`, applied in `IntentBot.reply` (rules, no retraining, official data untouched) |
| 2 | Salary enquiry (`salary_query`) and salary-credit-date enquiry (`payslip_date`) are separate intents | `nlu.py`, `dialogue.py` (`salary_query` reuses the `payslip_status` row of the reply table: same rights, login rule, call) |
| 3 | Own salary / payslip details are shown in the chat, no download screen | `DialogueManager._payslip_text`; figures come only from the HR service response, missing fields are left out |
| 4 | HR/ADMIN may read another employee's payslip details | verified role from the directory (never the request) + exactly one employee id + HR service re-check (403) |
| 5 | Nobody else sees another employee's pay | employees, role spoofers, unknown ids, names, "my colleague", several people, salary-band wording: refused, no HR call |
| 6 | Tests | `tests/test_nlu.py`, `tests/test_dialogue.py`, one assertion in `tests/test_api.py` |

Behaviour change: the earlier Task 19 rule "status only, never amounts" is reversed on purpose (requirements 3 and 4). The tests that asserted it were rewritten, not deleted.
