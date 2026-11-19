"""Small pure helpers of the Insights Console (no Streamlit, so they can be tested alone)."""
from __future__ import annotations

import re

MIN_RESUME_CHARS, MAX_RESUME_CHARS, MAX_RESUMES = 50, 20_000, 200      # the limits of POST /v1/resumes/rank


def md_safe(text: object) -> str:
    """Text from the service shown as plain text: stops Markdown or LaTeX tricks ($...$, *...*, links) in a reply or a reason."""
    return re.sub(r"([\\`*_{}\[\]()#+!$<>|~])", r"\\\1", str(text))


def inr(value: float | None) -> str:
    """Rupees with Indian digit grouping: 125229 -> 'Rs 1,25,229'."""
    if value is None:
        return "not estimated"
    n = int(round(abs(value)))
    s = str(n)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
        s = head + "," + tail
    return ("-" if value < 0 else "") + "Rs " + s


def resume_id_from(name: str, taken: set[str], position: int) -> str:
    """A resume id the API accepts (letters, digits, _ - .; at most 40), unique inside the batch."""
    base = re.sub(r"[^A-Za-z0-9_.\-]+", "_", name.rsplit(".", 1)[0] if "." in name else name).strip("_.-")[:34] or f"resume_{position}"
    rid, k = base, 2
    while rid in taken:
        rid, k = f"{base}_{k}", k + 1
    return rid


def parse_resumes(pasted: str, files: list[tuple[str, str]] | None = None) -> tuple[list[dict], list[str]]:
    """(resumes, problems). Pasted text may hold several resumes separated by a line with only `---`; each uploaded text file is one resume.
    Problems are friendly sentences; when there is any, the caller should not send anything."""
    items: list[tuple[str, str]] = []
    for part in re.split(r"(?m)^\s*---+\s*$", pasted or ""):
        if part.strip():
            items.append((f"Pasted resume {len(items) + 1}", part.strip()))
    for name, text in files or []:
        if text.strip():
            items.append((name, text.strip()))
    problems, out, taken = [], [], set()
    if not items:
        return [], ["Paste at least one resume (or upload a text file) first."]
    if len(items) > MAX_RESUMES:
        return [], [f"Too many resumes at once: the limit is {MAX_RESUMES}."]
    for i, (name, text) in enumerate(items, 1):
        if len(text) < MIN_RESUME_CHARS:
            problems.append(f"{name} is too short to score (under {MIN_RESUME_CHARS} characters).")
        elif len(text) > MAX_RESUME_CHARS:
            problems.append(f"{name} is too long (over {MAX_RESUME_CHARS:,} characters).")
        else:
            rid = resume_id_from(name, taken, i)
            taken.add(rid)
            out.append({"resume_id": rid, "resume_text": text, "label": name})
    return ([] if problems else out), problems
