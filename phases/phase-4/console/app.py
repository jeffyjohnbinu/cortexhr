"""CortexHR Insights Console (Task 19): one page where a person uses the live CortexHR API without reading the API docs.

Run:  streamlit run app.py          (set CORTEXHR_API_URL first; CORTEXHR_API_KEY if the service wants a key; CONSOLE_ACCESS_CODE to lock the console)
Five tabs: risk of leaving, odd payslips and attendance, HR assistant, resume screener, headcount forecast. Everything shown comes from the API; nothing is stored.
Every AI output carries the label "AI-generated, for human review"; every failure is one friendly sentence (see cortex_client.py).
"""
from __future__ import annotations

import hmac
import os
import sys
import uuid
from datetime import date, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import cortex_client as cc  # noqa: E402
import demo_samples as demo  # noqa: E402
from console_logic import inr, md_safe, parse_resumes  # noqa: E402

st.set_page_config(page_title="CortexHR Insights Console", page_icon=None, layout="wide")


def inject_style() -> None:
    """Looks only: loads the static stylesheet style.css next to this file. It holds no data and no logic; if the file is missing the page just looks plain."""
    try:
        css = (HERE / "style.css").read_text(encoding="utf-8")
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


inject_style()
LABEL = cc.AI_LABEL
STATUS_CACHE_SECONDS = 60
AWAKE_SECONDS = 600       # the service is checked again when the last confirmation is older than this (a free host sleeps after about 15 quiet minutes)


def ai_label(extra: str = "") -> None:
    """The label every AI output carries."""
    st.info(f"**{LABEL}.** {extra}".strip())


def fail(res: cc.Result) -> None:
    st.error(res.message)


# ---------------------------------------------------------------------------------------------------- set-up and access
url, key, problem = cc.config_from_env()
if problem:
    st.title("CortexHR Insights Console")
    st.error(problem)
    st.stop()

locked_out = cc.access_code_problem()      # production without CONSOLE_ACCESS_CODE: stay closed, before any client or API call exists
if locked_out:
    st.title("CortexHR Insights Console")
    st.error(locked_out)
    st.stop()

if "api" not in st.session_state:
    st.session_state.api = cc.CortexClient(url, key, http=cc.new_http_client())
api: cc.CortexClient = st.session_state.api

access_code = os.environ.get(cc.CODE_ENV, "")
if access_code and not st.session_state.get("authed"):
    st.title("CortexHR Insights Console")
    typed = st.text_input("Access code", type="password", help="Ask the person who shared this link.")
    if st.button("Open the console"):
        if hmac.compare_digest(typed.encode("utf-8"), access_code.encode("utf-8")):
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("That access code is not right. Please try again.")
    st.stop()


# ---------------------------------------------------------------------------------------------------- wake the service: nothing else calls the API before /v1/health answers
def ensure_awake() -> None:
    """Free hosting sleeps. Ask /v1/health, show a waiting message and retry until it answers; only then does the page go on (every other call comes later).
    If it does not wake in time, say so kindly and stop with a Try again button."""
    last = st.session_state.get("api_awake_at")
    if last and (datetime.now() - last).total_seconds() < AWAKE_SECONDS:
        return
    slot = st.empty()

    def waiting(n: int, seconds: float) -> None:
        with slot.container():
            st.title("CortexHR Insights Console")
            st.info(f"**Waking up the service.** {cc.WAKING}")
            st.caption(f"Try {n}, {seconds:.0f} seconds so far.")

    max_wait, interval = cc.wake_settings()
    res = api.wake(max_wait=max_wait, interval=interval, on_attempt=waiting)
    slot.empty()
    if res.ok:
        st.session_state.api_awake_at = datetime.now()
        st.session_state.status_health = (datetime.now(), res)      # the sidebar reuses this answer instead of asking again
        return
    st.session_state.pop("api_awake_at", None)
    st.title("CortexHR Insights Console")
    st.error(res.message)
    st.button("Try again", key="wake_retry")
    st.stop()


ensure_awake()


# ---------------------------------------------------------------------------------------------------- sidebar: is the service up, are the models healthy
def cached(name: str, fetch):
    """Keep a successful answer for a minute (every click reruns the page; a failure is never kept, so it is tried again)."""
    hit = st.session_state.get(name)
    if hit and (datetime.now() - hit[0]).total_seconds() < STATUS_CACHE_SECONDS:
        return hit[1]
    res = fetch()
    if res.ok:
        st.session_state[name] = (datetime.now(), res)
    return res


def _check_again() -> None:
    """Runs before the page reruns, so ensure_awake() sees the cleared state and asks /v1/health again (waking the service if it went back to sleep)."""
    for name in ("api_awake_at", "status_health", "status_monitor"):
        st.session_state.pop(name, None)


def sidebar() -> None:
    with st.sidebar:
        st.header("Service status")
        st.button("Check again", key="status_refresh", on_click=_check_again)
        h = cached("status_health", api.health)
        if h.ok:
            st.success("The service is online.")
            st.caption(f"API version {h.data.get('api_version', '?')}")
        else:
            st.warning(h.message)
        st.subheader("Model checks")
        m = cached("status_monitor", api.monitoring) if h.ok else None      # monitoring is asked only when health has just answered
        if m is None:
            st.caption("Model checks are shown when the service is online.")
        elif m.ok:
            d = m.data
            line = f"Status **{d['status']}**, checked {d['report_age_days']:.0f} day(s) ago."
            {"OK": st.success, "WATCH": st.warning, "ALERT": st.error}[d["status"]](line)
            if d.get("stale"):
                st.warning("This check is older than expected: the scheduled monitor may have stopped.")
            for r in d.get("status_reasons", [])[:3]:
                st.caption(md_safe(r))
            st.caption("The monitor compares the data the models see now with their training data and re-tests fairness. WATCH or ALERT is a reason to look, not proof of harm.")
        else:
            st.caption(m.message)
        if key and not access_code:
            st.divider()
            st.caption("Note for the administrator: this console is open. Anyone with the link can use the service's key through it. Set CONSOLE_ACCESS_CODE to lock it.")


# ---------------------------------------------------------------------------------------------------- tab 1: risk of leaving
def _pick_example(employee_id: str) -> None:
    st.session_state.risk_id = employee_id
    st.session_state.risk_pending = True


def tab_risk() -> None:
    st.subheader("Who may leave in the next 12 months?")
    st.write("Type an employee ID to see an estimated risk and the three main reasons behind it. Use it to start a conversation, not to decide about a person.")
    st.text_input("Employee ID", key="risk_id", placeholder="EMP-0002")
    go = st.button("Show risk", type="primary", key="risk_show")
    st.caption("Or try an example:")
    for (eid, band), col in zip(demo.EXAMPLE_EMPLOYEES, st.columns(len(demo.EXAMPLE_EMPLOYEES))):
        col.button(f"{eid} ({band})", key=f"risk_ex_{eid}", on_click=_pick_example, args=(eid,))
    if go or st.session_state.pop("risk_pending", False):
        with st.spinner("Looking up..."):
            st.session_state.risk_out = api.risk(st.session_state.get("risk_id", ""))
    out = st.session_state.get("risk_out")
    if out is None:
        return
    if not out.ok:
        return fail(out)
    r = out.data
    color = {"High": "red", "Medium": "orange", "Low": "green"}.get(r["risk_band"], "gray")
    st.markdown(f"### {md_safe(r['employee_id'])}: :{color}[{r['risk_band']} risk]")
    a, b = st.columns(2)
    a.metric("Estimated chance of leaving within 12 months", f"{r['risk_score_12m'] * 100:.0f}%")
    b.metric("Risk band", r["risk_band"], help="Relative to the cohort: High = the top 10% of scores, Medium = the next 20%, Low = the rest.")
    st.markdown("**Main reasons**")
    for i in (1, 2, 3):
        st.markdown(f"{i}. {md_safe(r[f'top_reason_{i}'])}")
    ai_label("A score supports a human decision. It never decides anything about a person, and the reasons show what moved the score, not what caused it.")
    with st.expander("What this score is and is not"):
        st.write(md_safe(r["model_note"]))
        st.caption(f"Department {r['department_id']} · cohort of {r['as_of_date']} · model {r['model_version']}")


# ---------------------------------------------------------------------------------------------------- tab 2: odd payslips and attendance
def show_anomaly(res: cc.Result) -> None:
    if not res.ok:
        return fail(res)
    r = res.data
    if r["flagged"] == "Y":
        st.warning(f"**Flagged: {md_safe(r['reason_code'])}.** {md_safe(r['reason_text'])}")
        st.write(f"Anomaly score {r['anomaly_score']:.2f} (0 to 1). Money at risk: {inr(r['money_at_risk'])}.")
    else:
        st.success(f"**Not flagged.** {md_safe(r['reason_text'])}")
        st.write(f"Anomaly score {r['anomaly_score']:.2f} (0 to 1).")
    ai_label("A flag means someone should look at the record, not that anything is wrong. No flag does not prove the record is right.")
    st.caption(f"Model {r['model_version']} · record {md_safe(r['record_id'])}")


def tab_anomaly() -> None:
    st.subheader("Odd payslips and odd attendance")
    st.write("Check one payslip or one attendance month. The reason is given in plain words. For many rows at once, use the batch endpoints of the API.")
    kind = st.radio("What do you want to check?", ["Payslip", "Attendance month"], horizontal=True, key="an_kind")
    if kind == "Payslip":
        preset = st.selectbox("Start from", list(demo.PAYSLIP), key="pay_preset")
        v, k = demo.PAYSLIP[preset], f"pay_{list(demo.PAYSLIP).index(preset)}"
        with st.form("pay_form"):
            emp = st.text_input("Employee ID", "EMP-0002", key=f"{k}_emp")
            month = st.date_input("Pay month", date(2026, 9, 1), key=f"{k}_month")
            fixed = st.number_input("Monthly fixed gross (Rs)", 0.0, 1e9, v["monthly_fixed_gross"], 1000.0, key=f"{k}_fixed")
            days = st.number_input("Payable days", 0.0, 31.0, v["payable_days"], 0.5, key=f"{k}_days")
            gross = st.number_input("Gross pay (Rs)", 0.0, 1e9, v["gross_pay"], 1000.0, key=f"{k}_gross")
            ded = st.number_input("Total deductions (Rs)", 0.0, 1e9, v["total_deductions"], 500.0, key=f"{k}_ded")
            net = st.number_input("Net pay (Rs)", -1e9, 1e9, v["net_pay"], 1000.0, key=f"{k}_net", help="Below zero is allowed on purpose: that is one of the things the check looks for.")
            with st.expander("More fields (optional)"):
                pf = st.number_input("PF (employee)", 0.0, 1e9, v["pf_employee"], key=f"{k}_pf")
                esi = st.number_input("ESI (employee)", 0.0, 1e9, 0.0, key=f"{k}_esi")
                ptax = st.number_input("Professional tax", 0.0, 1e9, v["professional_tax"], key=f"{k}_ptax")
                tds = st.number_input("TDS", 0.0, 1e9, v["tds"], key=f"{k}_tds")
                other = st.number_input("Other deductions", 0.0, 1e9, 0.0, key=f"{k}_other")
                lop = st.number_input("Loss-of-pay days", 0.0, 31.0, 0.0, 0.5, key=f"{k}_lop")
                ot_ok = st.selectbox("Overtime eligible", ["N", "Y"], key=f"{k}_otok")
                ot_h = st.number_input("Overtime hours paid", 0.0, 744.0, 0.0, key=f"{k}_oth")
                ot_p = st.number_input("Overtime pay", 0.0, 1e9, 0.0, key=f"{k}_otp")
                var = st.number_input("Variable pay", 0.0, 1e9, 0.0, key=f"{k}_var")
            go = st.form_submit_button("Check this payslip", type="primary", key="pay_go")
        if go:
            row = dict(employee_id=emp, month=month.isoformat(), monthly_fixed_gross=fixed, payable_days=days, gross_pay=gross, total_deductions=ded, net_pay=net,
                       pf_employee=pf, esi_employee=esi, professional_tax=ptax, tds=tds, other_deductions=other, lop_days=lop, overtime_eligible=ot_ok,
                       overtime_hours_paid=ot_h, overtime_pay=ot_p, variable_pay=var)
            with st.spinner("Checking..."):
                st.session_state.an_out = ("Payslip", api.anomaly("payroll", row))
    else:
        preset = st.selectbox("Start from", list(demo.ATTENDANCE), key="att_preset")
        v, k = demo.ATTENDANCE[preset], f"att_{list(demo.ATTENDANCE).index(preset)}"
        with st.form("att_form"):
            emp = st.text_input("Employee ID", "EMP-0002", key=f"{k}_emp")
            month = st.date_input("Month", date(2026, 9, 1), key=f"{k}_month")
            sched = st.number_input("Scheduled days", 1, 31, v["scheduled_days"], key=f"{k}_sched")
            present = st.number_input("Days present", 0, 31, v["present_days"], key=f"{k}_present")
            hours = st.number_input("Average hours worked per day", 0.0, 24.0, v["avg_hours_worked"], 0.1, key=f"{k}_hours")
            with st.expander("More fields (optional)"):
                wfh = st.number_input("Work-from-home days", 0, 31, 0, key=f"{k}_wfh")
                half = st.number_input("Unpaid half days", 0, 62, 0, key=f"{k}_half")
                leave = st.number_input("Paid leave days", 0, 31, v.get("paid_leave_days", 0), key=f"{k}_leave")
                unpaid = st.number_input("Unpaid absence days", 0, 31, v.get("unpaid_absence_days", 0), key=f"{k}_unpaid")
                streak = st.number_input("Longest unpaid streak (days)", 0, 31, v.get("longest_unpaid_streak_days", 0), key=f"{k}_streak")
                late = st.number_input("Late arrivals", 0, 62, 0, key=f"{k}_late")
                ot = st.number_input("Overtime hours", 0.0, 744.0, 0.0, key=f"{k}_ot")
            go = st.form_submit_button("Check this month", type="primary", key="att_go")
        if go:
            row = dict(employee_id=emp, month=month.isoformat(), scheduled_days=int(sched), present_days=int(present), avg_hours_worked=hours, wfh_days=int(wfh),
                       half_days_unpaid=int(half), paid_leave_days=int(leave), unpaid_absence_days=int(unpaid), longest_unpaid_streak_days=int(streak),
                       late_arrivals=int(late), overtime_hours=ot)
            with st.spinner("Checking..."):
                st.session_state.an_out = ("Attendance month", api.anomaly("attendance", row))
    shown = st.session_state.get("an_out")
    if shown and shown[0] == kind:
        show_anomaly(shown[1])


# ---------------------------------------------------------------------------------------------------- tab 3: the HR assistant
def _reset_chat(who: str) -> None:
    st.session_state.chat = []
    st.session_state.chat_for = who
    st.session_state.chat_session = "console-" + uuid.uuid4().hex[:16]


def _ask(text: str) -> None:
    st.session_state.chat_pending = text


def tab_assistant() -> None:
    st.subheader("Ask the HR assistant")
    st.write("Ask about leave, payslips, attendance or policies. The assistant follows the permissions of the demo role you pick below and will not give out someone else's salary.")
    st.warning("**Demo roles, not real sign-in.** Employee, HR and Admin below are demo roles for trying the assistant. Nobody is verified, and anyone who can open this console can pick any of them.")
    who = st.selectbox("Demo role (not a real sign-in)", list(demo.DEMO_USERS), key="chat_who", help="In a real company the role comes from a verified sign-in. Here it only picks one of the demo accounts, and nothing checks who you are.")
    if st.session_state.get("chat_for") != who:
        _reset_chat(who)
    role, emp = demo.DEMO_USERS[who]
    st.caption("Try:")
    for text, col in zip(demo.CHAT_SUGGESTIONS, st.columns(len(demo.CHAT_SUGGESTIONS))):
        col.button(text, key=f"chat_s_{text}", on_click=_ask, args=(text,))
    typed = st.chat_input("Type your question (500 characters at most)", max_chars=500)
    message = st.session_state.pop("chat_pending", None) or typed
    if message:
        st.session_state.chat.append({"role": "user", "content": message})
        with st.spinner("Thinking..."):
            res = api.chat(message, st.session_state.chat_session, role, emp)
        if res.ok:
            st.session_state.chat.append({"role": "assistant", "content": res.data["reply"], "meta": res.data})
        else:
            st.session_state.chat.append({"role": "assistant", "content": res.message, "error": True})
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            if m.get("error"):
                st.warning(m["content"])
            elif m["role"] == "user":
                st.markdown(md_safe(m["content"]))
            else:
                st.markdown(md_safe(m["content"]))
                d = m["meta"]
                note = "The assistant was not sure, so it gave the standard answer. " if d.get("fallback") else ""
                st.caption(f"**{LABEL}.** {note}Understood as: {d['intent']} ({d['confidence'] * 100:.0f}% sure).")
    if st.session_state.chat and st.button("Start a new conversation", key="chat_new"):
        _reset_chat(who)
        st.rerun()


# ---------------------------------------------------------------------------------------------------- tab 4: resume screener
def tab_resumes() -> None:
    st.subheader("Screen resumes for a job")
    st.write("Rank resumes against a job. Names, e-mail, city, gender, age and college are removed before scoring, so they cannot change the score. The ranking helps a recruiter decide where to start reading.")
    job = st.selectbox("Job", list(demo.JOBS), format_func=lambda j: f"{j}: {demo.JOBS[j]}", index=3, key="rs_job")
    if st.button("Fill in two sample resumes", key="rs_fill"):
        st.session_state.rs_text = demo.SAMPLE_RESUMES
    pasted = st.text_area("Paste resumes here. Separate several resumes with a line that has only ---", key="rs_text", height=220)
    files = st.file_uploader("Or upload text files (.txt), one resume each", type=["txt"], accept_multiple_files=True, key="rs_files")
    top_k = st.slider("How many to show", 1, 10, 5, key="rs_top")
    st.caption("Resumes are sent to the service for scoring. The console does not save them.")
    if st.button("Rank the resumes", type="primary", key="rs_go"):
        loaded = []
        for f in files or []:
            try:
                loaded.append((f.name, f.getvalue().decode("utf-8")))
            except UnicodeDecodeError:
                loaded.append((f.name, ""))
        resumes, problems = parse_resumes(pasted, loaded)
        if problems:
            st.session_state.rs_out = ("problems", problems)
        else:
            labels = {r["resume_id"]: r["label"] for r in resumes}
            with st.spinner("Ranking..."):
                res = api.rank(job, [{"resume_id": r["resume_id"], "resume_text": r["resume_text"]} for r in resumes], min(top_k, len(resumes)))
            st.session_state.rs_out = ("result", res, labels, job)
    out = st.session_state.get("rs_out")
    if not out:
        return
    if out[0] == "problems":
        for p in out[1]:
            st.error(p)
        return
    _, res, labels, shown_job = out
    if not res.ok:
        return fail(res)
    d = res.data
    st.markdown(f"**{md_safe(demo.JOBS.get(shown_job, shown_job))}**: {d['candidates_scored']} resume(s) scored.")
    table = pd.DataFrame([{"Rank": r["rank"], "Resume": labels.get(r["resume_id"], r["resume_id"]), "Score (0 to 1)": r["score"],
                           "Skills found": ", ".join(r["skills_found"]) or "none", "Years found": r["years_found"]} for r in d["ranked"]])
    st.dataframe(table, hide_index=True, width="stretch")
    for r in d["ranked"]:
        with st.expander(f"#{r['rank']} {md_safe(labels.get(r['resume_id'], r['resume_id']))}: why this score"):
            st.write(md_safe(r["explanation"]))
    ai_label("The ranking is a starting point for a recruiter, who reads the resume and decides. It is not a hiring decision.")
    st.caption(f"Model {d['model_version']}. {md_safe(d['notice'])}")


# ---------------------------------------------------------------------------------------------------- tab 5: forecast
VIEWS = {"Headcount at month end": ("headcount_end", True), "Monthly attrition rate, % (whole company)": ("attrition_rate_monthly_pct", False),
         "Expected exits per month (whole company)": ("exits", False)}


def forecast_frame(rows: list[dict], value: str = "forecast_value") -> pd.DataFrame:
    return pd.DataFrame({"Month": [r["forecast_month"][:7] for r in rows], "Forecast": [r[value] for r in rows],
                         "Low (80%)": [r["lower_80"] for r in rows], "High (80%)": [r["upper_80"] for r in rows]})


def band_chart(df: pd.DataFrame, title: str) -> alt.Chart:
    base = alt.Chart(df).encode(x=alt.X("Month:O", title=None))
    band = base.mark_area(opacity=0.2).encode(y=alt.Y("Low (80%):Q", title=title, scale=alt.Scale(zero=False)), y2="High (80%):Q")
    line = base.mark_line(point=True).encode(y="Forecast:Q", tooltip=["Month", "Forecast", "Low (80%)", "High (80%)"])
    return (band + line).properties(height=280)


def tab_forecast() -> None:
    st.subheader("Headcount forecast")
    st.write("The next six months with an 80% range: the real value should land inside the shaded band about 8 times in 10. Company-level numbers, no personal data.")
    view = st.selectbox("Show", list(VIEWS), key="fc_view")
    metric, by_department = VIEWS[view]
    dept = st.selectbox("Department", demo.DEPARTMENTS, format_func=lambda d: "Whole company" if d == "ALL" else f"Department {d}", key="fc_dept") if by_department else "ALL"
    if metric == "exits":
        res = cached("fc_exits", api.exits)
    else:
        res = cached(f"fc_{metric}_{dept}", lambda: api.forecast(metric, dept))
    if not res.ok:
        return fail(res)
    d = res.data
    df = forecast_frame(d["rows"])
    st.altair_chart(band_chart(df, view), width="stretch")
    st.dataframe(df, hide_index=True, width="stretch")
    ai_label("A forecast is a range, not a promise: the real value can fall outside it.")
    st.caption(f"Model {d['model_version']}, trained through {d['trained_through']}. {md_safe(d['notice'])}")
    with st.expander("What if? A hiring freeze or a hiring drive (whole company)"):
        months = [r["forecast_month"][:7] for r in d["rows"]]
        kind = st.radio("What happens?", ["freeze", "drive"], format_func=lambda k: "Hiring freeze" if k == "freeze" else "Hiring drive", horizontal=True, key="sc_kind")
        a, b = st.columns(2)
        start = a.selectbox("From", months, index=0, key="sc_start")
        end = b.selectbox("To", months, index=min(2, len(months) - 1), key="sc_end")
        sc_dept = st.selectbox("In", demo.DEPARTMENTS, format_func=lambda x: "Whole company" if x == "ALL" else f"Department {x}", key="sc_dept")
        if st.button("Compare with the normal forecast", key="sc_go"):
            st.session_state.sc_out = api.scenario([{"kind": kind, "start": start, "end": end, "department_id": sc_dept}])
        sc = st.session_state.get("sc_out")
        if sc is not None:
            if not sc.ok:
                return fail(sc)
            base = cached("fc_headcount_end_ALL", lambda: api.forecast("headcount_end", "ALL"))
            sd = sc.data
            frame = pd.DataFrame({"Month": [r["forecast_month"][:7] for r in sd["rows"]], "With the event": [r["headcount_end"] for r in sd["rows"]]})
            if base.ok:
                frame["Normal forecast"] = [r["forecast_value"] for r in base.data["rows"]][:len(frame)]
            st.line_chart(frame.set_index("Month"), height=240)
            st.dataframe(frame, hide_index=True, width="stretch")
            ai_label("A rough what-if, not the official forecast. " + md_safe(sd["notice"]))


# ---------------------------------------------------------------------------------------------------- page
st.title("CortexHR Insights Console")
st.caption(f"Everything on this page is {LABEL.lower()}. Scores and flags support people; they never decide.")
sidebar()
t_risk, t_anom, t_chat, t_res, t_fc = st.tabs(["Risk", "Anomalies", "Assistant", "Resumes", "Forecast"])
with t_risk:
    tab_risk()
with t_anom:
    tab_anomaly()
with t_chat:
    tab_assistant()
with t_res:
    tab_resumes()
with t_fc:
    tab_forecast()
