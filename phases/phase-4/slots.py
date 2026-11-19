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

# Job titles outside the seven-role gazetteer ("Data Scientist", "ML Engineer"). The words are the ones that occur in the company's own job titles
# (03_Data/csv/job_descriptions.csv) and in the titles on the sample resumes (resumes.csv.current_title); tests/test_dialogue.py checks every one of those
# titles against this rule. A title is 2 to 4 of these words ending in a head word, and is never "my manager" or "team manager": the words before it must
# not be a possessive or a person word, and 'team', 'colleague' ... are not title words.
TITLE_HEADS = {"scientist", "engineer", "analyst", "manager", "executive", "developer", "accountant", "associate", "coordinator", "writer", "trainee", "agent",
               "representative", "assistant"}
TITLE_MODS = TITLE_HEADS | {"senior", "junior", "data", "software", "ml", "product", "sales", "marketing", "digital", "customer", "support", "hr", "business", "backend",
                            "full-stack", "account", "accounts", "billing", "inside", "development", "reporting", "mis", "chat", "care", "content", "seo", "social",
                            "media", "technical", "talent", "acquisition", "project"}
NOT_BEFORE_TITLE = {"my", "our", "your", "his", "her", "their", "its", "whose", "this", "that", "these", "those", "another", "other"}
ACRONYMS = {"hr", "ml", "seo", "mis", "ai"}

# words that start with a capital letter in a normal sentence and are not names
NOT_NAMES = set("""i a an the my me we our you your what whats who how when where why which is are do does can could would will should may
please pls hi hey hello thanks thank ok okay and or also show tell give get check need want any is it this that there
monday tuesday wednesday thursday friday saturday sunday hr it pf tds ctc cl sl el pl lop ai
leave leaves payslip payslips salary attendance policy policies manager team department holiday holidays payroll resume
casual sick earned privilege data software product account support customer finance sales marketing operations engineering
day holi diwali pongal eid christmas republic independence good new year gandhi labour""".split()) | set(MONTH_NUMBERS)

PAY_WORDS = r"(salary|salaries|payslips?|pay slips?|paid|ctc|compensation|wages?|earn|earns|earning|earnings|bonus|increment|take[- ]home|net pay|gross pay|package)"
OTHER_PERSON_WORDS = r"(colle\w*|co-?workers?|team ?mates?|team members?|teams?|manager|boss|supervisor|reportees?|direct reports?|subordinates?|someone|somebody|everyone|employees?|staff|he|she|him|his|her|hers|their|them)"


EMPLOYEE_ID_RE = re.compile(r"(?<![A-Za-z0-9])EMP-\d{4}(?![A-Za-z0-9])", re.I)
BAND_REQUEST = re.compile(r"\b(?:(?:salary|pay|compensation|wage)s? (?:band|range|bracket|scale|grade)s?|what (?:should|do|can|would) we (?:pay|offer)|fair (?:pay|salary))\b")
NOT_A_ROLE_QUESTION = re.compile(r"\b(?:my|mine|our)\b|\bfor me\b")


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


def _title_phrase(text_lc: str) -> tuple[str, str] | None:
    """A job title made of known title words (see TITLE_MODS): (normalised 'Data Scientist', lower-case spelling found in the text) or None.
    The longest run wins; the run is cut after its last head word; a possessive just before it ('my', 'his') means a person, not a role."""
    tokens = [w.strip("'") for w in text_lc.split()]                 # "'data scientist'" (quote marks around an answer) is still the title
    best, i = None, 0
    while i < len(tokens):
        if tokens[i] not in TITLE_MODS:
            i += 1
            continue
        j = i
        while j < len(tokens) and tokens[j] in TITLE_MODS:
            j += 1
        run = tokens[i:j]
        while run and run[-1] not in TITLE_HEADS:
            run.pop()
        before = tokens[i - 1] if i > 0 else ""
        if len(run) >= 2 and before not in NOT_BEFORE_TITLE and (best is None or len(run) > len(best)):
            best = run
        i = j
    if not best:
        return None
    return " ".join(w.upper() if w in ACRONYMS else "-".join(p.capitalize() for p in w.split("-")) for w in best), " ".join(best)


def extract_employee_ids(text: str) -> list[str]:
    """Employee ids written as EMP-0002 in the message, upper-cased, in order, without repeats."""
    return list(dict.fromkeys(m.upper() for m in EMPLOYEE_ID_RE.findall(str(text))))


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
    """Roles first ('Support Executive' must not become the department 'Customer Support'), then departments in what is left.
    A role is one of the seven known roles or, failing that, a job title built from known title words ('Data Scientist')."""
    t = _words(text)
    role = _find_phrase(ROLES, t)
    if role is None:
        role = _title_phrase(t)
    if role:
        t = _blank(t, role[1])
    dept = _find_phrase(DEPARTMENTS, t)
    return (role[0] if role else None), (dept[0] if dept else None)


def extract_person_name(text: str) -> str | None:
    """A person name = a run of Capitalised words that is not a month, department, role or ordinary sentence word, or a single
    Capitalised word that is not the first word and follows 'of', 'for', 'about', 'colleague', 'manager', ... ('my colleague Priya').
    Good enough to spot who is being asked about; it is NOT used to look anyone up (see dialogue.py: names never open data)."""
    text = EMPLOYEE_ID_RE.sub(" ", str(text))                       # 'EMP-0002' is an id, not a name (dialogue.py decides what an id may open)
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


def extract_pay_inputs(text: str) -> dict | None:
    """The four job-related inputs of the pay-band model (api/app/schemas_v1.PayIn) when ALL four are written in the message with their labels:
    'band mid-point 1500000, market index 0.9, 5 years experience, level 3'. None otherwise: a role name is never turned into numbers."""
    t = re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("\u20b9", " "))
    num = r"(\d+(?:\.\d+)?)"
    pats = {"band_mid_2026": r"\bband[ -]?mid(?:[ -]?point)?\D{0,12}?" + num, "market_index": r"\bmarket[ -]?index\D{0,8}?" + num,
            "prior_experience_years": r"\b" + num + r" ?(?:years?|yrs?)\b|\bexperience\D{0,8}?" + num, "job_level": r"\b(?:job )?level\D{0,4}?(\d{1,2})\b"}
    out = {}
    for k, p in pats.items():
        m = re.search(p, t)
        if not m:
            return None
        v = next(g for g in m.groups() if g is not None)
        out[k] = int(v) if k == "job_level" else float(v)
    return out


def extract_slots(text: str, today: date) -> dict:
    """All slots found in one message: month ('YYYY-MM'), leave_type (CL/SL/EL), department, role, employee_name, employee_id (exactly one EMP-0000 in the
    message), pay_inputs (all four pay-band numbers)."""
    role, dept = extract_role_and_department(text)
    ids = extract_employee_ids(text)
    found = {"month": extract_month(text, today), "leave_type": extract_leave_type(text), "department": dept, "role": role,
             "employee_name": extract_person_name(text), "employee_id": ids[0] if len(ids) == 1 else None, "pay_inputs": extract_pay_inputs(text)}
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


def is_salary_band_request(text: str) -> bool:
    """'Show me the salary band for Data Scientist': a question about what a ROLE is paid, not about a person. True only when the message uses a
    pay-band phrase and the pay guard below finds nobody in it ('my', 'colleague', a name, an employee id). Used so such a question is not refused as
    'someone else's pay' and is not dropped because the classifier is a little unsure."""
    t = _words(text)
    return bool(BAND_REQUEST.search(t)) and not NOT_A_ROLE_QUESTION.search(t) and not asks_about_other_persons_pay(text)


def asks_about_other_persons_pay(text: str) -> bool:
    """Independent safety net for 'never leak someone else's pay': True when the message talks about pay AND about a person
    who is not the asker (a name, 'my colleague', 'my manager', 'he', 'everyone', an employee id ...). Works even when the classifier is unsure
    or picks another intent (for example 'show the payslip of Rohan Sharma' can look like a payslip request). Roles and
    departments are removed first, so 'salary band for a Product Manager' is not mistaken for a request about a manager; a job title built from known
    title words ('Data Scientist') is removed the same way, but only in a pay-band question and never after 'my', 'his' ...
    Errs on the side of refusing: a wrongly refused question costs a rephrase, a wrongly answered one is an incident."""
    t = _words(text)
    if not re.search(r"\b" + PAY_WORDS + r"\b", t):
        return False
    if EMPLOYEE_ID_RE.search(str(text)):
        return True                                  # pay words and an employee id: another person (dialogue.py lets HR check a payslip's status only)
    t = re.sub(r"\b(please|pls|plz|urgently|thanks|thank you|asap)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if re.search(r"\b(?:my|his|her|their) (?:[a-z&'-]+ ){0,3}?(?:" + "|".join(sorted(TITLE_HEADS)) + r")\b", t):
        return True                                  # 'my data scientist', 'his team's analyst': a person who holds a title, not the title
    role, dept = extract_role_and_department(text)
    for spelling in ROLES.get(role, []) + (DEPARTMENTS[dept] if dept else []):
        t = _blank(t, spelling)
    if role and role not in ROLES and BAND_REQUEST.search(t):
        title = _title_phrase(t)
        if title:
            t = _blank(t, title[1])
    if extract_person_name(text):
        return True
    skip = r"my|me|mine|the|a|an|this|that|last|previous|prior|current|next|all|any|each|every|month|year|quarter|week|you|us|our|20\d\d|" + "|".join(MONTH_NUMBERS)
    if re.search(r"\b(?:of|for) (?!(?:" + skip + r")\b)[a-z]+(?: [a-z]+)?\s*$", t) or re.search(r"\b(?:of|for) (?!(?:" + skip + r")\b)[a-z]+ (?:salary|pay|payslip|ctc)", t):
        return True                                  # lowercase name: 'salary of divya menon'
    return bool(re.search(r"\b" + OTHER_PERSON_WORDS + r"\b", t))
