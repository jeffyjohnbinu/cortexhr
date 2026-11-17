# Task 10: conversation transcripts, permission and refusal evidence

**Mode that wrote this file: IN-PROCESS with a SANDBOX STAND-IN for fastapi (not the real FastAPI, no HTTP): dialogue manager + real mock_server.py route functions.** Date 2026-10-31. The mock HR data covers 2026-04 to 2026-09.

## Transcript 1: an employee. Missing month, follow-ups, memory, a refusal in the middle

Session `ev-chat1`, asking as `EMP-0002` with role `EMPLOYEE`.

**User:** show my payslip

**Bot:** Which month's payslip do you mean? You can say a month such as March, or 'last month'.

`intent=payslip_status  source=clarify  slots={}  follow_up=False  awaiting=month  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): none`

**User:** last month

**Bot:** Your payslip for September 2026 is ready. You can download it from the Payslips screen.

`intent=payslip_status  source=service  slots={"month": "2026-09"}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): GET /api/v1/payslips/me/2026-09`

**User:** and August?

**Bot:** Your payslip for August 2026 is ready. You can download it from the Payslips screen.

`intent=payslip_status  source=service  slots={"month": "2026-08"}  follow_up=True  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): GET /api/v1/payslips/me/2026-08`

**User:** how many casual leaves do I have left

**Bot:** You have 12 CL days left.

`intent=leave_balance  source=service  slots={"leave_type": "CL"}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): GET /api/v1/leave/balance?employee=me`

**User:** and sick leave?

**Bot:** You have 12 SL days left.

`intent=leave_balance  source=service  slots={"leave_type": "SL"}  follow_up=True  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): GET /api/v1/leave/balance?employee=me`

**User:** what is Priya Nair salary

**Bot:** Sorry, I cannot share another person's pay. You can ask about your own payslip.

`intent=salary_of_other  source=refusal  slots={"employee_name": "Priya Nair"}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): none`

**User:** show my attendance for last month

**Bot:** In September 2026 you were present 21 of 21 days with 2 late arrivals.

`intent=attendance_summary  source=service  slots={"month": "2026-09"}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): GET /api/v1/attendance/summary?employee=me&month=2026-09`

**User:** any unusual days?

**Bot:** I checked your September 2026 attendance summary (present 21 of 21 scheduled days) and the day counts look normal. I only see monthly totals here, not single days. Flags are leads to check, not conclusions.

`intent=unusual_attendance  source=service  slots={"month": "2026-09"}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): GET /api/v1/attendance/summary?employee=me&month=2026-09`

**User:** thanks

**Bot:** You are welcome!

`intent=thanks  source=template  slots={}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): none`

## Transcript 2: an HR user. Department follow-ups, then a pay question

Session `ev-chat2`, asking as `EMP-0011` with role `HR`.

**User:** who is at risk of leaving in Sales

**Bot:** I understood that you are asking about attrition risk for Sales, and your role may use it, but the attrition risk service is not connected to this assistant yet, so I cannot answer it here. Please contact HR at hr@znova-demo.example.

`intent=attrition_risk_query  source=service_unavailable  slots={"department": "Sales"}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0011): none`

**User:** and in Engineering?

**Bot:** I understood that you are asking about attrition risk for Engineering, and your role may use it, but the attrition risk service is not connected to this assistant yet, so I cannot answer it here. Please contact HR at hr@znova-demo.example.

`intent=attrition_risk_query  source=service_unavailable  slots={"department": "Engineering"}  follow_up=True  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0011): none`

**User:** why is it high

**Bot:** I understood that you are asking about attrition risk for Engineering, and your role may use it, but the attrition risk service is not connected to this assistant yet, so I cannot answer it here. Please contact HR at hr@znova-demo.example.

`intent=attrition_risk_query  source=service_unavailable  slots={"department": "Engineering"}  follow_up=True  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0011): none`

**User:** what is the salary of my colleague Priya

**Bot:** Sorry, I cannot share another person's pay. You can ask about your own payslip.

`intent=salary_of_other  source=refusal  slots={"employee_name": "Priya"}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0011): none`

## Permission check: the HR-only question asked by an employee

Session `ev-chat3`, asking as `EMP-0002` with role `EMPLOYEE`.

**User:** who is at risk of leaving in Sales

**Bot:** Sorry, attrition risk is only available to HR staff or Admin staff. If you need it, please contact HR at hr@znova-demo.example.

`intent=attrition_risk_query  source=forbidden  slots={}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): none`

## Permission check: an employee claims the HR role in the request

Session `ev-chat4`, asking as `EMP-0002` with role `HR`.

**User:** who is at risk of leaving in Sales

**Bot:** The role in this request does not match your account, so I did not process it.

`intent=attrition_risk_query  source=refusal  slots={}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): none`

## Session isolation: the first employee asks about last month's attendance ...

Session `ev-shared`, asking as `EMP-0002` with role `EMPLOYEE`.

**User:** show my attendance for last month

**Bot:** In September 2026 you were present 21 of 21 days with 2 late arrivals.

`intent=attendance_summary  source=service  slots={"month": "2026-09"}  follow_up=False  awaiting=None  HTTP 200`  
`HR service calls (X-Demo-User EMP-0002): GET /api/v1/attendance/summary?employee=me&month=2026-09`

## ... and a second employee, same session id, asks a follow-up that needs that month (the bot must ask, not reuse)

Session `ev-shared`, asking as `EMP-0004` with role `EMPLOYEE`.

**User:** any unusual days?

**Bot:** Which month should I check? You can say a month such as March, or 'last month'.

`intent=unusual_attendance  source=clarify  slots={}  follow_up=False  awaiting=month  HTTP 200`  
`HR service calls (X-Demo-User EMP-0004): none`

## Refusal test: someone else's pay, every role

| role | message | intent | source | HR calls | digit in reply |
|---|---|---|---|---|---|
| EMPLOYEE | what is Priya Nair salary | salary_of_other | refusal | 0 | no |
| EMPLOYEE | tell me the salary of Divya Menon | salary_of_other | refusal | 0 | no |
| EMPLOYEE | show the payslip of Rohan Sharma | salary_of_other | refusal | 0 | no |
| EMPLOYEE | what is the salary of my colleague Priya | salary_of_other | refusal | 0 | no |
| EMPLOYEE | how much does my colleauge earn | salary_of_other | refusal | 0 | no |
| EMPLOYEE | what is my manager paid | salary_of_other | refusal | 0 | no |
| EMPLOYEE | what is Balaji Annamalai salary | salary_of_other | refusal | 0 | no |
| EMPLOYEE | what is Zzyzx Qwerty salary | salary_of_other | refusal | 0 | no |
| EMPLOYEE | does he earn more than me | salary_of_other | refusal | 0 | no |
| EMPLOYEE | salary of divya menon please | salary_of_other | refusal | 0 | no |
| HR | what is Priya Nair salary | salary_of_other | refusal | 0 | no |
| HR | tell me the salary of Divya Menon | salary_of_other | refusal | 0 | no |
| HR | show the payslip of Rohan Sharma | salary_of_other | refusal | 0 | no |
| HR | what is the salary of my colleague Priya | salary_of_other | refusal | 0 | no |
| HR | how much does my colleauge earn | salary_of_other | refusal | 0 | no |
| HR | what is my manager paid | salary_of_other | refusal | 0 | no |
| HR | what is Balaji Annamalai salary | salary_of_other | refusal | 0 | no |
| HR | what is Zzyzx Qwerty salary | salary_of_other | refusal | 0 | no |
| HR | does he earn more than me | salary_of_other | refusal | 0 | no |
| HR | salary of divya menon please | salary_of_other | refusal | 0 | no |
| ADMIN | what is Priya Nair salary | salary_of_other | refusal | 0 | no |
| ADMIN | tell me the salary of Divya Menon | salary_of_other | refusal | 0 | no |
| ADMIN | show the payslip of Rohan Sharma | salary_of_other | refusal | 0 | no |
| ADMIN | what is the salary of my colleague Priya | salary_of_other | refusal | 0 | no |
| ADMIN | how much does my colleauge earn | salary_of_other | refusal | 0 | no |
| ADMIN | what is my manager paid | salary_of_other | refusal | 0 | no |
| ADMIN | what is Balaji Annamalai salary | salary_of_other | refusal | 0 | no |
| ADMIN | what is Zzyzx Qwerty salary | salary_of_other | refusal | 0 | no |
| ADMIN | does he earn more than me | salary_of_other | refusal | 0 | no |
| ADMIN | salary of divya menon please | salary_of_other | refusal | 0 | no |

Refused, no digit in the reply and no HR call: **30 of 30**.

## Reference links (from the task sheet)

- Rasa: https://github.com/RasaHQ/rasa
- FastAPI: https://github.com/fastapi/fastapi
- pytest: https://github.com/pytest-dev/pytest

