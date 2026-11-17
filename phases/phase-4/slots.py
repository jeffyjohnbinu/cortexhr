"""CortexHR Task 10: pull slots (month, leave type, department, role, person name) out of a chat message.

Plain rules, no model: a slot is a small fact the bot needs to answer ("which month?"). Rules are used on purpose:
they are predictable, they can be tested one by one, and a permission decision never depends on a probability.

Gazetteers (the lists of known departments, roles, leave types) come from the TRAINING messages' entity column only.
The held-out test set is used by tests/test_dialogue.py to MEASURE the extractor, never to build it.

Months are always returned as "YYYY-MM" (the format the mock HR service expects). "last month" is turned into an
absolute month at once, so what the session remembers never changes meaning when the calendar moves on.
"""
from __future__ import annotations

import re
from datetime import date

MONTH_NUMBERS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
    "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9, "october": 10, "oct": 10,
    "november": 11, "nov": 11, "december": 12, "dec": 12,
}
MONTH_LABELS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

LEAVE_TYPES = {                      # normalised code -> words that mean it (longest phrases first when matching)
    "CL": ["casual leaves", "casual leave", "casual", "cl"],
    "SL": ["sick leaves", "sick leave", "sick", "sl"],
    "EL": ["privilege leaves", "privilege leave", "earned leaves", "earned leave", "earned", "privilege", "el", "pl"],
}
DEPARTMENTS = {                      # normalised name -> spellings
    "Customer Support": ["customer support", "customer service", "support"],
    "Data & AI": ["data & ai", "data and ai", "data ai"],
    "Engineering": ["engineering"],
    "Finance": ["finance"],
    "Marketing": ["marketing"],
    "Operations": ["operations"],
    "Sales": ["sales"],
}
ROLES = {
    "Account Executive": ["account executive"], "Accountant": ["accountant"], "Data Analyst": ["data analyst"],
    "HR Executive": ["hr executive"], "Product Manager": ["product manager"], "Software Engineer": ["software engineer"],
    "Support Executive": ["support executive"],
}

# words that start with a capital letter in a normal sentence and are not names
NOT_NAMES = set("""i a an the my me we our you your what whats who how when where why which is are do does can could would will should may
please pls hi hey hello thanks thank ok okay and or also show tell give get check need want any is it this that there
monday tuesday wednesday thursday friday saturday sunday hr it pf tds ctc cl sl el pl lop ai
leave leaves payslip payslips salary attendance policy policies manager team department holiday holidays payroll resume
casual sick earned privilege data software product account support customer finance sales marketing operations engineering
day holi diwali pongal eid christmas republic independence good new year gandhi labour""".split()) | set(MONTH_NUMBERS)

PAY_WORDS = r"(salary|salaries|payslips?|pay slips?|paid|ctc|compensation|wages?|earn|earns|earning|earnings|bonus|increment|take[- ]home|net pay|gross pay|package)"
OTHER_PERSON_WORDS = r"(colle\w*|co-?workers?|team ?mates?|team members?|teams?|manager|boss|supervisor|reportees?|direct reports?|subordinates?|someone|somebody|everyone|employees?|staff|he|she|him|his|her|hers|their|them)"


def _words(text: str) -> str:
    t = re.sub(r"[^a-z0-9&'\- /]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", t).strip()


def _find_phrase(table: dict, text_lc: str):
    """Longest known spelling that appears as whole words. Returns (normalised, spelling) or None."""
    hits = []
    for norm, spellings in table.items():
        for s in spellings:
            m = re.search(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])", text_lc)
            if m:
                hits.append((len(s), -m.start(), norm, s))
    if not hits:
        return None
    hits.sort(reverse=True)
    return hits[0][2], hits[0][3]


def _shift(year: int, month: int, delta: int) -> str:
    n = year * 12 + (month - 1) + delta
    return f"{n // 12:04d}-{n % 12 + 1:02d}"


def extract_month(text: str, today: date) -> str | None:
    """'YYYY-MM' or None. Understands: 2026-03, 03/2026, 'March', 'Sept', 'March 2026', 'last/previous/prior month',
    'this/current month', 'next month'. 'may' counts as a month only where it cannot be the verb ('in May', 'May payslip')."""
    t = _words(text)
    m = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", t)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    m = re.search(r"\b(0?[1-9]|1[0-2])/(20\d{2})\b", t)
    if m:
        return f"{m.group(2)}-{int(m.group(1)):02d}"
    if re.search(r"\b(last|previous|prior|past) month\b", t):
        return _shift(today.year, today.month, -1)
    if re.search(r"\b(this|current) month\b", t):
        return _shift(today.year, today.month, 0)
    if re.search(r"\bnext month\b", t):
        return _shift(today.year, today.month, 1)
    for m in re.finditer(r"\b(" + "|".join(sorted(MONTH_NUMBERS, key=len, reverse=True)) + r")\b(?: (20\d{2}))?", t):
        name = m.group(1)
        if name == "may" and not (re.search(r"\b(in|for|of|during|from|until|till|since) may\b", t) or re.search(r"\bmay (payslip|salary|attendance|payroll|leave)\b", t) or t == "may"):
            continue
        month = MONTH_NUMBERS[name]
        year = int(m.group(2)) if m.group(2) else (today.year if month <= today.month else today.year - 1)   # most recent such month, not in the future
        return f"{year:04d}-{month:02d}"
    return None


def extract_leave_type(text: str) -> str | None:
    hit = _find_phrase(LEAVE_TYPES, _words(text))
    return hit[0] if hit else None


def _blank(text_lc: str, spelling: str) -> str:
    return re.sub(r"(?<![a-z0-9])" + re.escape(spelling) + r"(?![a-z0-9])", " ", text_lc, count=1)


def extract_role_and_department(text: str) -> tuple[str | None, str | None]:
    """Roles first ('Support Executive' must not become the department 'Customer Support'), then departments in what is left."""
    t = _words(text)
    role = _find_phrase(ROLES, t)
    if role:
        t = _blank(t, role[1])
    dept = _find_phrase(DEPARTMENTS, t)
    return (role[0] if role else None), (dept[0] if dept else None)


def extract_person_name(text: str) -> str | None:
    """A person name = a run of Capitalised words that is not a month, department, role or ordinary sentence word, or a single
    Capitalised word that is not the first word and follows 'of', 'for', 'about', 'colleague', 'manager', ... ('my colleague Priya').
    Good enough to spot who is being asked about; it is NOT used to look anyone up (see dialogue.py: names never open data)."""
    role, dept = extract_role_and_department(text)
    known = {w for v in (role, dept) if v for w in re.findall(r"[a-z]+", v.lower())}
    tokens = re.findall(r"[A-Za-z][A-Za-z'\-]*", str(text))
    runs, cur = [], []
    for i, tok in enumerate(tokens):
        ok = tok[0].isupper() and not tok.isupper() or (tok.isupper() and len(tok) > 3)     # 'Priya', not 'HR', 'CL', 'I'
        if ok and tok.lower() not in NOT_NAMES and tok.lower() not in known:
            cur.append((i, tok))
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    for run in runs:
        if len(run) >= 2:
            return " ".join(t for _, t in run[:3])
    for run in runs:
        i, tok = run[0]
        if i > 0 and tokens[i - 1].lower() in {"of", "for", "about", "colleague", "coworker", "manager", "teammate", "to"}:
            return tok
    return None


def extract_slots(text: str, today: date) -> dict:
    """All slots found in one message: month ('YYYY-MM'), leave_type (CL/SL/EL), department, role, employee_name."""
    role, dept = extract_role_and_department(text)
    found = {"month": extract_month(text, today), "leave_type": extract_leave_type(text), "department": dept, "role": role,
             "employee_name": extract_person_name(text)}
    return {k: v for k, v in found.items() if v}


def entities_for_evaluation(text: str, today: date) -> list[tuple[str, str]]:
    """The same slots in the (entity, normalised value) form of the chatbot_test_set 'expected_entities' column, for measuring.
    month: MONTH_06 / PREVIOUS_MONTH / CURRENT_MONTH, to match the annotation style."""
    t = _words(text)
    out = []
    mo = extract_month(text, today)
    if mo:
        if re.search(r"\b(last|previous|prior|past) month\b", t):
            out.append(("month", "PREVIOUS_MONTH"))
        elif re.search(r"\b(this|current) month\b", t):
            out.append(("month", "CURRENT_MONTH"))
        else:
            out.append(("month", f"MONTH_{mo[5:7]}"))
    for k, v in extract_slots(text, today).items():
        if k == "leave_type":
            out.append(("leave_type", v))
        elif k == "department":
            out.append(("department", v))
        elif k == "role":
            out.append(("role", v))
        elif k == "employee_name":
            out.append(("person_name", v))
    return out


def month_label(month: str) -> str:
    """'2026-03' -> 'March 2026'"""
    return f"{MONTH_LABELS[int(month[5:7]) - 1]} {month[:4]}"


def asks_about_other_persons_pay(text: str) -> bool:
    """Independent safety net for 'never leak someone else's pay': True when the message talks about pay AND about a person
    who is not the asker (a name, 'my colleague', 'my manager', 'he', 'everyone' ...). Works even when the classifier is unsure
    or picks another intent (for example 'show the payslip of Rohan Sharma' can look like a payslip request). Roles and
    departments are removed first, so 'salary band for a Product Manager' is not mistaken for a request about a manager.
    Errs on the side of refusing: a wrongly refused question costs a rephrase, a wrongly answered one is an incident."""
    t = _words(text)
    if not re.search(r"\b" + PAY_WORDS + r"\b", t):
        return False
    t = re.sub(r"\b(please|pls|plz|urgently|thanks|thank you|asap)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    role, dept = extract_role_and_department(text)
    for spelling in sum([ROLES[role]] if role else [], []) + (DEPARTMENTS[dept] if dept else []):
        t = _blank(t, spelling)
    if extract_person_name(text):
        return True
    skip = r"my|me|mine|the|a|an|this|that|last|previous|prior|current|next|all|any|each|every|month|year|quarter|week|you|us|our|20\d\d|" + "|".join(MONTH_NUMBERS)
    if re.search(r"\b(?:of|for) (?!(?:" + skip + r")\b)[a-z]+(?: [a-z]+)?\s*$", t) or re.search(r"\b(?:of|for) (?!(?:" + skip + r")\b)[a-z]+ (?:salary|pay|payslip|ctc)", t):
        return True                                  # lowercase name: 'salary of divya menon'
    return bool(re.search(r"\b" + OTHER_PERSON_WORDS + r"\b", t))
