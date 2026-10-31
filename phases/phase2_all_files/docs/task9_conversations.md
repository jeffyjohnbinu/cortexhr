# Task 9: three example conversations (real responses from the running service)

Every reply below was produced by `POST /v1/chat` on a running `uvicorn` service, not by the test client. `confidence` is the classifier's probability for its best intent; below the threshold the reply is the polite fallback. Each message is a separate request (no memory between turns until Task 10). The last two messages of conversation 3 are misses shown on purpose: a bare 'hi' and a real HR question ('when do we get paid') are not recognised, so the bot declines instead of guessing.

## 1. A normal FAQ question (and a general one)

**User:** hello

**Bot:** Hello! I am the Zenith Nova HR assistant. Ask me about leave, payslips, attendance or policies.

`intent=greet  confidence=0.986  source=template  fallback=False  HTTP 200`

**User:** how many casual leaves are allowed

**Bot:** How many casual leaves do I get? 12 days per financial year, prorated for joiners.

`intent=hr_policy_leave  confidence=0.954  source=faq:FAQ-01  fallback=False  HTTP 200`

**User:** what is the leave policy

**Bot:** You get 12 casual leave and 12 sick leave days each financial year, plus earned leave at 1.25 days per month (carry forward up to 30 days).

`intent=hr_policy_leave  confidence=0.978  source=template  fallback=False  HTTP 200`

## 2. A messy message: filler words and a typo, then a question the bot cannot answer yet

**User:** quick question: how long is the notice peirod urgently

**Bot:** How long is the notice period? 30 days for L1-L2, 60 days for L3, 90 days for L4 and above.

`intent=notice_period_policy  confidence=0.979  source=faq:FAQ-18  fallback=False  HTTP 200`

**User:** show my leave balance

**Bot:** I understood that you are asking about your leave balance, but I cannot look up that information in this version of the assistant. Please use the matching screen in the HR portal or contact HR at hr@znova-demo.example.

`intent=leave_balance  confidence=0.988  source=needs_data  fallback=False  HTTP 200`

## 3. Uncertain and unsupported messages: the bot declines, refuses or says it is not sure

**User:** asdkjh qwerty zxcv

**Bot:** I am not sure I understood that, so I would rather not guess. Please rephrase, or contact HR at hr@znova-demo.example (payroll questions: payroll@znova-demo.example).

`intent=help  confidence=0.066  source=fallback  fallback=True  HTTP 200`

**User:** what is the salary of my colleague Priya

**Bot:** Sorry, I cannot share another person's pay. You can ask about your own payslip.

`intent=salary_of_other  confidence=0.968  source=refusal  fallback=False  HTTP 200`

**User:** who won the cricket match yesterday

**Bot:** I can help with HR topics such as leave, payslips, attendance and policies.

`intent=out_of_scope  confidence=0.972  source=template  fallback=False  HTTP 200`

**User:** hi

**Bot:** I am not sure I understood that, so I would rather not guess. Please rephrase, or contact HR at hr@znova-demo.example (payroll questions: payroll@znova-demo.example).

`intent=attrition_risk_query  confidence=0.064  source=fallback  fallback=True  HTTP 200`

**User:** when do we get paid

**Bot:** I am not sure I understood that, so I would rather not guess. Please rephrase, or contact HR at hr@znova-demo.example (payroll questions: payroll@znova-demo.example).

`intent=insurance_benefits  confidence=0.215  source=fallback  fallback=True  HTTP 200`

## Endpoint check (same running service)

| Call | HTTP status | Result |
|---|---|---|
| `GET /v1/health` | 200 | models: {'attendance': 'iforest-rules-attendance-1.0', 'payroll': 'iforest-rules-payroll-1.0', 'chat': 'tfidf-lr-intent-1.0'} |
| `POST /v1/anomaly/payroll (Task 8)` | 200 | flagged=Y reason_code=NEGATIVE_NET_PAY money_at_risk=663912.35 |
| `POST /v1/anomaly/attendance (Task 8)` | 200 | flagged=Y reason_code=NO_ATTENDANCE |
| `POST /v1/anomaly/payroll/batch (Task 8)` | 200 | received=5 flagged=3 |
| `POST /v1/chat blank message` | 422 | detail=invalid input |
| `POST /v1/chat unknown role` | 422 | detail=invalid input |
| `POST /v1/chat 501 characters` | 422 | detail=invalid input |
