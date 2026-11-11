"""CortexHR Task 7: explain every flag (reason code, plain sentence, money at risk) in the official format.

Reasons first, models second. Every flag gets
  * reason_code : short machine code from the catalogue REASONS below
  * reason_text : one plain sentence a payroll or HR clerk understands, with the real numbers of that row
  * money_at_risk : Rs estimate for payroll rows (blank for attendance rows, as in the official sample)
and the table has exactly the 12 columns of the sample sheet `sample_anomaly_results`.

No labels are read here. Use:
    att_det = AttendanceDetector().fit(att);  pay_det = PayrollDetector().fit(pay)
    results = build_anomaly_results(att, pay, att_det, pay_det)
Task 8 serves the same functions behind the API.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import anomaly as A
import payroll_anomaly as P

OFFICIAL_COLUMNS = [
    "result_id", "source_dataset", "record_id", "employee_id", "period", "anomaly_score", "flagged",
    "reason_code", "reason_text", "money_at_risk", "model_version", "scored_at",
]
ATT_SOURCE, PAY_SOURCE = "attendance_monthly_features", "payroll_monthly_features"
ATT_MODEL, PAY_MODEL = "iforest-rules-attendance-1.0", "iforest-rules-payroll-1.0"
RULE_CERTAIN_SCORE = 0.90      # a broken rule is a certain finding, so its score is at least this
WEAK_FLAG_RELATIVE_GAP = 0.25   # a model-only flag within a quarter of the usual value is called a weak flag
LONG_STREAK_DAYS = 7           # a full working week or more of unpaid absence in a row
TYPICAL_LATE_P95 = 4           # 95% of employee-months have this many late arrivals or fewer (tested against the data)
TYPICAL_STREAK_P99 = 2         # 99% of employee-months have this many unpaid days in a row or fewer (tested against the data)
MANY_LATE = 10                 # above the 99.5th percentile (7) of late arrivals per month

# code -> (dataset, what it means, where it comes from, how money_at_risk is worked out)
REASONS = {
    # attendance
    "NO_ATTENDANCE": ("attendance", "no day at work in the month and approved leave does not explain it", "rule R1", "blank (no payroll amount)"),
    "IMPOSSIBLE_RECORD": ("attendance", "days do not add up (more work-from-home than present days, or days unaccounted for)", "rule R2", "blank"),
    "FULL_MONTH_LEAVE": ("attendance", "no day at work, but paid leave covers the scheduled days (usually fine, check the leave was approved)", "model, hours signal", "blank"),
    "LONG_UNPAID_ABSENCE": ("attendance", "7 or more unpaid absence days in a row", "model, streak signal", "blank"),
    "FREQUENT_LATE": ("attendance", "10 or more late arrivals in the month", "model, late signal", "blank"),
    "PATTERN_SHIFT": ("attendance", "attendance pattern far from the usual one in another way", "model, any other signal", "blank"),
    # payroll: confirmed by a rule
    "DUPLICATE_PAYMENT": ("payroll", "same person and month paid more than once", "rule R1", "net pay of the repeated payslip (cash paid twice)"),
    "ZERO_PAY": ("payroll", "gross pay is zero although the person was due pay", "rule R2 + R3", "pay that was due (days worked + overtime + bonus)"),
    "NEGATIVE_NET_PAY": ("payroll", "deductions are more than gross pay", "rule R2", "deductions minus the usual share of gross pay (the over-deduction)"),
    "GROSS_ABOVE_EXPECTED": ("payroll", "gross pay is higher than days + overtime + bonus add up to", "rule R3", "gross minus what it should be (overpaid)"),
    "GROSS_BELOW_EXPECTED": ("payroll", "gross pay is lower than days + overtime + bonus add up to", "rule R3", "what it should be minus gross (underpaid)"),
    "DEDUCTION_MISMATCH": ("payroll", "total deductions differ from the sum of the separate deductions", "rule R4", "size of the difference"),
    "NET_MISMATCH": ("payroll", "net pay differs from gross minus deductions", "rule R5", "size of the difference"),
    "OVERTIME_ABOVE_CAP": ("payroll", "more than 50 paid overtime hours", "rule R6", "overtime pay minus what policy allows (2x hourly rate, up to 50 hours); a lower bound"),
    "OVERTIME_NOT_ELIGIBLE": ("payroll", "overtime paid to a role that is not overtime eligible", "rule R6", "the overtime pay"),
    # payroll: unusual by the model only (nothing adds up wrongly, but it looks unlike other payslips)
    "DEDUCTIONS_UNUSUAL": ("payroll", "deductions are an unusual share of gross pay", "model, deduction ratio", "deductions minus the usual share of gross (estimate)"),
    "TAKE_HOME_UNUSUAL": ("payroll", "take-home is an unusual share of gross pay", "model, net ratio", "take-home minus the usual share of gross (estimate)"),
    "PAY_LEVEL_UNUSUAL": ("payroll", "gross pay is unusual for the days worked", "model, gross or days signal", "gross minus fixed pay for the days worked (estimate)"),
    "STATISTICAL_OUTLIER": ("payroll", "payslip looks unlike the others overall", "model, any other signal", "gross minus fixed pay for the days worked (estimate)"),
    # payroll: post-hoc rules (only if include_posthoc=True)
    "OVERTIME_RATE_ABOVE_POLICY": ("payroll", "overtime paid at more than 2x the hourly rate", "post-hoc rule R7", "overtime pay minus 2x hourly rate x hours"),
    "PF_NOT_DEDUCTED": ("payroll", "provident fund missing although normally deducted", "post-hoc rule R8", "the usual PF amount of this person"),
}


ACTIONS = {   # what a clerk should do next; not added to weak flags ("low priority" already says move on) or full-month leave (its sentence has it)
    "NO_ATTENDANCE": "Check the record with the manager.", "IMPOSSIBLE_RECORD": "Correct the attendance record.",
    "LONG_UNPAID_ABSENCE": "Check the absence is recorded correctly.", "FREQUENT_LATE": "Check the late marks.", "PATTERN_SHIFT": "Check the attendance record.",
    "DUPLICATE_PAYMENT": "Stop or recover the second payment.", "ZERO_PAY": "Check why pay is zero.", "NEGATIVE_NET_PAY": "Check the deductions before paying.",
    "GROSS_ABOVE_EXPECTED": "Check before paying.", "GROSS_BELOW_EXPECTED": "Check why pay is lower.", "DEDUCTION_MISMATCH": "Check the deduction lines.",
    "NET_MISMATCH": "Check how net pay was worked out.", "OVERTIME_ABOVE_CAP": "Check the overtime approval.", "OVERTIME_NOT_ELIGIBLE": "Check the overtime approval.",
    "OVERTIME_RATE_ABOVE_POLICY": "Check the overtime rate.", "PF_NOT_DEDUCTED": "Check the PF deduction.", "DEDUCTIONS_UNUSUAL": "Check the payslip.",
    "TAKE_HOME_UNUSUAL": "Check the payslip.", "PAY_LEVEL_UNUSUAL": "Check the payslip.", "STATISTICAL_OUTLIER": "Check the payslip.",
}


def _with_action(code: str, text: str) -> str:
    tail = ACTIONS.get(code)
    return text if not tail or text.startswith("Weak flag") else f"{text}. {tail}"


def inr(x: float) -> str:
    """Rs 1,23,456 in Indian digit grouping."""
    n = int(round(abs(float(x))))
    s = str(n)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return ("-" if float(x) < 0 else "") + "Rs " + s


def _num(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _period(month) -> str:
    return pd.to_datetime(month).strftime("%Y-%m-%d")


def scale_scores(model_score: pd.Series, lo: float, hi: float) -> pd.Series:
    """Model score to 0..1 (higher = more unusual) using the reference range of the scored population."""
    return ((model_score - lo) / (hi - lo)).clip(0, 1)


def reference_range(scores: pd.DataFrame) -> tuple[float, float]:
    return float(scores["model_score"].min()), float(scores["model_score"].max())


# ---------------------------------------------------------------- attendance
ATT_PLAIN = {
    "attendance_rate": "attendance rate", "present_share": "share of days present", "unpaid_share": "share of unpaid absence",
    "paid_leave_share": "share of paid leave", "half_days_unpaid": "unpaid half days", "longest_unpaid_streak_days": "longest unpaid absence in a row",
    "late_rate": "late arrivals per day present", "avg_hours_worked": "average hours worked per day", "overtime_hours": "overtime hours",
    "wfh_share": "share of work-from-home days", "accounting_gap": "unaccounted days",
}


def explain_attendance(df: pd.DataFrame, det, ref: tuple[float, float] | None = None) -> pd.DataFrame:
    """Reason code, sentence and score for every flagged attendance month (rows without a flag are dropped)."""
    sc = det.score(df)
    lo, hi = ref if ref is not None else reference_range(sc)
    keep = sc["flagged"].to_numpy()
    d, sc = df.loc[keep], sc.loc[keep]
    sig = det.signals(d)
    rows = []
    for i in sc.index:
        r, s, g = d.loc[i], sc.loc[i], sig.loc[i]
        gap = r["scheduled_days"] - (r["present_days"] + r["paid_leave_days"] + r["unpaid_absence_days"] + 0.5 * r["half_days_unpaid"])
        if s["R1_zero_attendance_month"]:
            code, text = "NO_ATTENDANCE", "No day at work recorded for the whole month and approved leave does not explain it"
        elif s["R2_impossible_record"]:
            code = "IMPOSSIBLE_RECORD"
            if r["wfh_days"] > r["present_days"]:
                text = (f"{_num(r['wfh_days'])} work-from-home days recorded but only {_num(r['present_days'])} days present; "
                        "work-from-home days count as days present, so they cannot be more")
            else:
                text = (f"{_num(r['scheduled_days'])} days were scheduled but days present, leave and absence add up to "
                        f"{_num(r['scheduled_days'] - gap)}")
            if r["longest_unpaid_streak_days"] >= LONG_STREAK_DAYS:
                text += f"; also: {_num(r['longest_unpaid_streak_days'])} consecutive unpaid absence days"
        elif r["present_days"] == 0 and r["paid_leave_days"] > 0:
            code = "FULL_MONTH_LEAVE"
            text = (f"No day at work this month: {_num(r['paid_leave_days'])} of {_num(r['scheduled_days'])} scheduled days were paid leave "
                    "(usually fine; check the leave was approved)")
        elif r["longest_unpaid_streak_days"] >= LONG_STREAK_DAYS:
            code = "LONG_UNPAID_ABSENCE"
            text = (f"{_num(r['longest_unpaid_streak_days'])} consecutive unpaid absence days "
                    f"(flagged from {LONG_STREAK_DAYS}; 99% of months have {TYPICAL_STREAK_P99} or fewer)")
        elif r["late_arrivals"] >= MANY_LATE:
            code = "FREQUENT_LATE"
            text = f"{_num(r['late_arrivals'])} late arrivals this month (flagged from {MANY_LATE}; 95% of months have {TYPICAL_LATE_P95} or fewer)"
        else:
            code = "PATTERN_SHIFT"
            name = ATT_PLAIN.get(g["top_feature"], g["top_feature"])
            text = f"Possible issue, not confirmed: {name} is {g['top_value']:.2g} where most employees show {g['usual_value']:.2g}"
        score = float(scale_scores(pd.Series([s["model_score"]]), lo, hi).iloc[0])
        if s["rule_flag"]:
            score = max(score, RULE_CERTAIN_SCORE)
        rows.append({"source_dataset": ATT_SOURCE, "record_id": r[A.KEY], "employee_id": r["employee_id"],
                     "period": _period(r["month"]), "anomaly_score": round(score, 3), "reason_code": code,
                     "reason_text": _with_action(code, text), "money_at_risk": np.nan, "model_version": ATT_MODEL,
                     "_confirmed": bool(s["rule_flag"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- payroll
def _payroll_money_and_reason(r, s, g, expected, parts, usual_pf, first_id, det, include_posthoc, extra):
    """Pick the main reason for one payslip (priority order) and work out the Rs amount at risk.

    Sentence rules (version 3): say what to compare, put the money in the sentence, and word a model-only guess as
    "Possible issue, not confirmed" (or "Weak flag, low priority" when it barely differs from the usual).
    """
    gross, net, ded, fixed = r["gross_pay"], r["net_pay"], r["total_deductions"], r["monthly_fixed_gross"]
    dim = pd.to_datetime(r["month"]).days_in_month
    earned = fixed * r["payable_days"] / dim
    fired = {k for k in P.RULE_NAMES if s[k]}
    if include_posthoc:
        fired |= {k for k in extra if extra[k]}
    plain = {"R1_duplicate_payment": "paid twice", "R2_net_pay_not_positive": "take-home is not above zero",
             "R3_gross_does_not_add_up": "gross pay does not match days worked, overtime and bonus",
             "R4_deductions_do_not_add_up": "total deductions are not the sum of the separate deductions",
             "R5_net_does_not_add_up": "net pay is not gross pay minus deductions",
             "R6_overtime_breaks_policy": "overtime breaks policy", "R7_overtime_rate_not_2x": "overtime is not paid at 2x the hourly rate",
             "R8_pf_missing_vs_own_history": "provident fund is missing"}

    def done(code, text, money, main, skip=()):
        extra_rules = [plain[k] for k in sorted(fired) if k != main and k not in skip]
        if extra_rules:
            text += "; also: " + ", ".join(extra_rules)
        return code, text, float(round(max(money, 0.0), 2))

    if s["R1_duplicate_payment"]:
        return done("DUPLICATE_PAYMENT", f"Paid twice for the same month: this payslip repeats payslip {first_id}, so {inr(net)} went out a second time", net, "R1_duplicate_payment")
    if gross <= 0 and expected > 0:
        return done("ZERO_PAY", f"Gross pay is zero but the employee was due {inr(expected)} for {_num(r['payable_days'])} payable days, so that amount was not paid", expected, "R2_net_pay_not_positive", skip=("R3_gross_does_not_add_up",))
    if net <= 0 and s["R2_net_pay_not_positive"]:
        money = ded - det.fill_["ded_ratio"] * gross
        return done("NEGATIVE_NET_PAY", f"Deductions ({inr(ded)}) are more than gross pay ({inr(gross)}), so take-home is {inr(net)}; about {inr(max(money, 0))} of the deductions look too high", money, "R2_net_pay_not_positive")
    if s["R3_gross_does_not_add_up"]:
        diff = gross - expected
        has_extra = r["overtime_pay"] > 0 or r["variable_pay"] > 0         # show the sum only when there is more than one part
        parts_txt = ("pay for the days worked" + (f" ({inr(earned)})" if has_extra else "") + (f" + overtime ({inr(r['overtime_pay'])})" if r["overtime_pay"] > 0 else "")
                     + (f" + bonus ({inr(r['variable_pay'])})" if r["variable_pay"] > 0 else ""))
        if diff > 0:
            return done("GROSS_ABOVE_EXPECTED", f"Gross pay is {inr(gross)} but {parts_txt} comes to {inr(expected)}: {inr(diff)} too much", diff, "R3_gross_does_not_add_up")
        return done("GROSS_BELOW_EXPECTED", f"Gross pay is {inr(gross)} but {parts_txt} comes to {inr(expected)}: {inr(-diff)} too little", -diff, "R3_gross_does_not_add_up")
    if s["R4_deductions_do_not_add_up"]:
        diff = abs(ded - parts)
        return done("DEDUCTION_MISMATCH", f"Total deductions are {inr(ded)} but the separate deductions add up to {inr(parts)}: {inr(diff)} difference", diff, "R4_deductions_do_not_add_up")
    if s["R5_net_does_not_add_up"]:
        want = gross - ded
        return done("NET_MISMATCH", f"Net pay is {inr(net)} but gross pay minus deductions is {inr(want)}: {inr(abs(net - want))} difference", abs(net - want), "R5_net_does_not_add_up")
    if s["R6_overtime_breaks_policy"]:
        hrs = r["overtime_hours_paid"]
        if hrs > 50:
            money = r["overtime_pay"] - 2 * (fixed / (26 * 8)) * min(hrs, 50)
            return done("OVERTIME_ABOVE_CAP", f"{_num(hrs)} paid overtime hours in the month is above the 50-hour monthly limit; about {inr(max(money, 0))} of the overtime pay is above what policy allows", money, "R6_overtime_breaks_policy")
        return done("OVERTIME_NOT_ELIGIBLE", f"Overtime of {inr(r['overtime_pay'])} was paid to an employee whose role is not overtime eligible", r["overtime_pay"], "R6_overtime_breaks_policy")
    if include_posthoc and extra["R7_overtime_rate_not_2x"]:
        hrs = r["overtime_hours_paid"]
        hourly = fixed / (26 * 8)
        money = r["overtime_pay"] - 2 * hourly * hrs
        return done("OVERTIME_RATE_ABOVE_POLICY", f"Overtime is paid at {_num(r['overtime_pay'] / (hrs * hourly))}x the hourly rate but policy is 2x: {inr(max(money, 0))} too much", money, "R7_overtime_rate_not_2x")
    if include_posthoc and extra["R8_pf_missing_vs_own_history"]:
        return done("PF_NOT_DEDUCTED", f"Provident fund is missing although it is normally deducted for this employee (usually {inr(usual_pf)}), so {inr(usual_pf)} was not deducted", usual_pf, "R8_pf_missing_vs_own_history")
    # model only: nothing adds up wrongly, the payslip just looks unlike the others. Say it is a guess.
    f, val, usual = g["top_feature"], g["top_value"], g["usual_value"]
    weak = abs(val - usual) / max(abs(usual), 1e-9) < WEAK_FLAG_RELATIVE_GAP
    lead = "Weak flag, low priority: " if weak else "Possible issue, not confirmed: "
    if f == "ded_ratio":
        money = abs(ded - usual * gross)
        more = "more" if ded > usual * gross else "less"
        return done("DEDUCTIONS_UNUSUAL", f"{lead}deductions are {val * 100:.0f}% of gross pay but most payslips show {usual * 100:.0f}%; about {inr(money)} {more} than usual (estimate)", money, "")
    if f == "net_ratio":
        money = abs(net - usual * gross)
        more = "more" if net > usual * gross else "less"
        return done("TAKE_HOME_UNUSUAL", f"{lead}take-home is {val * 100:.0f}% of gross pay but most payslips show {usual * 100:.0f}%; about {inr(money)} {more} than usual (estimate)", money, "")
    money = abs(gross - earned)
    if f in ("gross_vs_fixed", "payable_share", "variable_share", "overtime_hours_paid", "overtime_rate"):
        return done("PAY_LEVEL_UNUSUAL", f"{lead}gross pay is {inr(gross)} where pay for the {_num(r['payable_days'])} days worked would be {inr(earned)}; about {inr(money)} difference (estimate)", money, "")
    return done("STATISTICAL_OUTLIER", f"{lead}payslip looks unlike the others overall; gross pay is {inr(gross)} against {inr(earned)} for the days worked (estimate {inr(money)})", money, "")


def explain_payroll(df: pd.DataFrame, det, ref: tuple[float, float] | None = None, include_posthoc: bool = False) -> pd.DataFrame:
    """Reason code, sentence, score and money at risk for every flagged payslip."""
    sc = det.score(df)
    extra_all = P.apply_extra_rules(df)
    if include_posthoc:
        sc["flagged"] = sc["flagged"] | extra_all.any(axis=1)
        sc["rule_flag"] = sc["rule_flag"] | extra_all.any(axis=1)
    lo, hi = ref if ref is not None else reference_range(sc)
    keep = sc["flagged"].to_numpy()
    d, sc, extra = df.loc[keep], sc.loc[keep], extra_all.loc[keep]
    sig = det.signals(d)
    exp = P.expected_gross(d)
    parts = d["pf_employee"] + d["esi_employee"] + d["professional_tax"] + d["tds"] + d["other_deductions"]
    usual_pf = df.groupby("employee_id")["pf_employee"].transform("median").loc[keep]
    first_id = df.groupby(["employee_id", "month"])[P.KEY].transform("first").loc[keep]
    rows = []
    for i in d.index:
        code, text, money = _payroll_money_and_reason(d.loc[i], sc.loc[i], sig.loc[i], exp[i], parts[i], usual_pf[i], first_id[i], det, include_posthoc, extra.loc[i])
        score = float(scale_scores(pd.Series([sc.at[i, "model_score"]]), lo, hi).iloc[0])
        if sc.at[i, "rule_flag"]:
            score = max(score, RULE_CERTAIN_SCORE)
        rows.append({"source_dataset": PAY_SOURCE, "record_id": d.at[i, P.KEY], "employee_id": d.at[i, "employee_id"],
                     "period": _period(d.at[i, "month"]), "anomaly_score": round(score, 3), "reason_code": code,
                     "reason_text": _with_action(code, text), "money_at_risk": money, "model_version": PAY_MODEL,
                     "_confirmed": bool(sc.at[i, "rule_flag"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- combine
def rank_and_format(parts: list[pd.DataFrame], scored_at: str, tiered: bool = True) -> pd.DataFrame:
    """Official 12 columns, ranked so the most valuable flag to check is first.

    tiered=True (default): tier 1 = confirmed by a rule (the arithmetic is provably wrong), tier 2 = found by the
    model only. Inside a tier the biggest money at risk comes first. Measured on Task 6: model-only flags are right
    about 2 times in 100, so a guessed Rs 1.5 lakh must not outrank a proven Rs 90,000 error.
    tiered=False: one flat list by money at risk.

    Ties (same money, or no money): higher anomaly score, then older period (it has waited longest), then record id,
    so the order never changes between runs. Attendance rows have no payroll amount, so inside a tier they follow the
    payroll rows, ordered by anomaly score.
    """
    t = pd.concat(parts, ignore_index=True)
    keys = (["_confirmed"] if tiered else []) + ["money_at_risk"] + ([] if tiered else ["_confirmed"]) + ["anomaly_score", "period", "record_id"]
    asc = [k in ("period", "record_id") for k in keys]
    t = t.sort_values(keys, ascending=asc, na_position="last", kind="mergesort").reset_index(drop=True)
    t["result_id"] = [f"AN-{i:04d}" for i in range(1, len(t) + 1)]
    t["flagged"] = "Y"
    t["scored_at"] = scored_at
    return t[OFFICIAL_COLUMNS]


def build_anomaly_results(att_df: pd.DataFrame, pay_df: pd.DataFrame, att_det, pay_det,
                          scored_at: str | None = None, include_posthoc: bool = False, tiered: bool = True) -> pd.DataFrame:
    """All flagged attendance months and payslips in the official format, ranked (see rank_and_format)."""
    scored_at = scored_at or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    att = explain_attendance(att_df, att_det)
    pay = explain_payroll(pay_df, pay_det, include_posthoc=include_posthoc)
    return rank_and_format([pay, att], scored_at, tiered=tiered)


# ---------------------------------------------------------- readability check
JARGON = ["ratio", "isolation", "forest", "model", "z-score", "zscore", "percentile", "outlier score", "feature",
          "contamination", "mad", "decision_function", "iforest"]


def readability_problems(text: str, max_words: int = 40) -> list[str]:
    """Automatic first check that a clerk can read the sentence. A human still needs to read it too."""
    problems = []
    low = text.lower()
    problems += [f"jargon word '{w}'" for w in JARGON if f" {w}" in f" {low}"]
    if "_" in text:
        problems.append("raw column name (underscore)")
    if len(text.split()) > max_words:
        problems.append(f"longer than {max_words} words")
    if len(text.strip()) < 15:
        problems.append("too short to explain anything")
    if "nan" in low.split() or "inf" in low.split():
        problems.append("nan or inf in the sentence")
    return problems


def twenty_row_sample(results: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """20 flags to show a friend: the top-ranked flag of every reason code, then the next top-ranked flags up to 20.

    Columns for the friend: what the flag says, plus two blank columns to fill in by hand.
    """
    firsts = results.groupby("reason_code", sort=False).head(1)
    rest = results[~results.result_id.isin(firsts.result_id)].head(max(n - len(firsts), 0))
    s = pd.concat([firsts, rest]).sort_values("result_id").head(n)
    s = s[["result_id", "reason_code", "reason_text", "money_at_risk"]].copy()
    s["friend_understood_it_without_help (Y/N)"] = ""
    s["friend_comment"] = ""
    return s.reset_index(drop=True)
