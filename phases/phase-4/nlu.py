"""CortexHR Task 9: understand HR questions (intent classifier) and answer them safely.

Pipeline for one message:   clean  ->  fix typos  ->  TF-IDF  ->  logistic regression  ->  confidence check  ->  reply
  * clean     lowercase, remove extra spaces, strip pleasantries' punctuation, keep words and numbers
  * typos     a word that is not in the known vocabulary but is ONE edit away from a known word is replaced by it
              (known vocabulary = words seen at least twice in the training messages, plus every word of the FAQ and the
              reply templates; the test set is never used)
  * TF-IDF    turns the message into numbers: each word (and word pair) gets a weight that is high when the word is
              frequent in this message and rare across all messages, so "payslip" counts for more than "please"
  * LR        one linear score per intent, turned into probabilities
  * check     if the best probability is below the threshold the bot does NOT guess: it says it is not sure and gives
              the HR contact. A wrong confident answer is worse than "I am not sure".

No label of the test set is read anywhere in this file. Labels are used by the notebook to MEASURE.
"""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

MODEL_VERSION = "tfidf-lr-intent-1.0"
USE_CHAR_NGRAMS = True           # chosen by grouped cross-validation on the training messages (compare_configs / choose_config)
STRIP_FILLER = True              # chosen by grouped cross-validation on the training messages (it won once the typo vocabulary was fixed)
LR_C = 30.0                       # chosen by grouped cross-validation on the training messages (choose_config)
CONFIDENCE_THRESHOLD = 0.60      # lowest threshold whose answers are at least 95% right in the grouped cross-validated training predictions (choose_threshold)
FAQ_MATCH_MIN = 0.50             # a specific FAQ answer only when the message nearly repeats the FAQ question (chosen by eye on training messages); otherwise the intent overview
MAX_MESSAGE_CHARS = 500
TYPO_RARE_BELOW = 5               # a word seen fewer times than this is treated as a typo if ...
TYPO_RATIO = 5                    # ... one of its neighbour-swaps is known and at least this many times more frequent ("paylsip" seen twice, "payslip" far more)
TYPO_MODE = "swap"                # "swap" = repair only adjacent-letter swaps (87 of the 89 typos in training); "edit1" = any one edit (v2, kept to reproduce it)
HR_CONTACT = "hr@znova-demo.example"
FALLBACK_REPLY = ("I am not sure I understood that, so I would rather not guess. "
                  f"Please rephrase, or contact HR at {HR_CONTACT} (payroll questions: payroll@znova-demo.example).")

STOP = set("a an the is are was be do does did can could i my me we our you your to of for in on at and or how what when who which where why get have has it this that there with from about".split())


def _norm(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


# FAQ intents are the ones whose backend call in chatbot_responses.csv starts with "faq:" (plus holiday_list, whose exact
# dates need a service that arrives in Task 10). Which hr_faq entries can answer which intent:
FAQ_MAP = {
    "hr_policy_leave": ["FAQ-01", "FAQ-02", "FAQ-03", "FAQ-04", "FAQ-05"],
    "working_hours": ["FAQ-06", "FAQ-07"],
    "holiday_list": ["FAQ-30"],
    "payslip_date": ["FAQ-09"],
    "reimbursement_policy": ["FAQ-22", "FAQ-23"],
    "who_to_contact": ["FAQ-28"],
    "wfh_policy": ["FAQ-21"],
    "notice_period_policy": ["FAQ-18", "FAQ-19"],
    "probation_policy": ["FAQ-20"],
    "insurance_benefits": ["FAQ-24", "FAQ-25"],
    "pf_info": ["FAQ-13", "FAQ-14"],
    "tax_declaration": ["FAQ-15", "FAQ-16", "FAQ-17"],
}
STATIC_INTENTS = ["greet", "goodbye", "thanks", "help", "chitchat", "out_of_scope", "salary_of_other", "apply_leave_howto"]
# every other intent needs a person's own data (leave balance, payslip, team ...): that lookup is Task 10
DATA_REPLY = ("I understood that you are asking about {topic}, but I cannot look up that information in this version of the assistant. "
              f"Please use the matching screen in the HR portal or contact HR at {HR_CONTACT}.")
TOPIC = {
    "leave_balance": "your leave balance", "leave_request_status": "the status of your leave request", "payslip_status": "your payslip", "salary_query": "your salary",
    "my_manager": "who your manager is", "my_department": "your department", "team_members": "your team", "attendance_summary": "your attendance",
    "unusual_attendance": "unusual attendance", "salary_band_query": "a salary band", "attrition_risk_query": "attrition risk",
    "headcount_forecast": "the headcount forecast", "payroll_flags": "payroll flags", "resume_score_request": "resume scoring",
}


# ------------------------------------------------------------------ cleaning
def clean_text(text: str) -> str:
    """Lowercase, keep letters, digits and apostrophes, turn everything else into one space, collapse spaces."""
    t = str(text).lower()
    t = re.sub(r"[^a-z0-9']+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _edits1(word: str) -> set[str]:
    """All strings one edit away: delete, swap two neighbouring letters, replace, insert."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {a + b[1:] for a, b in splits if b}
    swaps = {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    replaces = {a + c + b[1:] for a, b in splits if b for c in letters}
    inserts = {a + c + b for a, b in splits for c in letters}
    return deletes | swaps | replaces | inserts


def build_vocabulary(training_texts, extra_texts=()) -> collections.Counter:
    """Known words: seen at least twice in the training messages, plus every word in the FAQ and reply texts (weight 50)."""
    counts = collections.Counter(w for t in training_texts for w in clean_text(t).split())
    vocab = collections.Counter({w: c for w, c in counts.items() if c >= 2})
    for t in extra_texts:
        for w in clean_text(t).split():
            vocab[w] += 50
    return vocab


def _swaps(word: str) -> set[str]:
    """Strings made by swapping two neighbouring letters (the typo kind that dominates the training messages)."""
    return {word[:i] + word[i + 1] + word[i] + word[i + 2:] for i in range(len(word) - 1)} - {word}


def fix_typos(text: str, vocab: collections.Counter, mode: str = TYPO_MODE) -> str:
    """Repair a word that is not in the known vocabulary when swapping two neighbouring letters (mode="swap") or making any
    single edit (mode="edit1") turns it into a known word; take the most frequent such word. Short words and numbers are left alone.

    Why "swap" only: the vocabulary is small (about 860 messages), so an ordinary English word that happens not to be in it
    ("come", "back", "later") is one edit from some known word ("core", "bank", "match") and mode="edit1" wrongly rewrites it.
    Adjacent swaps almost never turn a real word into another real word, and they are 87 of the 89 repairs found in training."""
    out = []
    for w in clean_text(text).split():
        if len(w) < 4 or w.isdigit():
            out.append(w)
            continue
        near = [v for v in (_swaps(w) if mode == "swap" else _edits1(w)) if v in vocab]
        if w in vocab and not (mode == "swap" and vocab[w] < TYPO_RARE_BELOW and any(vocab[v] >= TYPO_RATIO * vocab[w] for v in near)):
            out.append(w)                                    # a known word, unless it is rare and a swapped neighbour is far more frequent
            continue
        out.append(max(near, key=lambda v: vocab[v]) if near else w)
    return " ".join(out)


def learn_carriers(texts, intents, vocab=None, min_intents: int = 10, min_count: int = 20, max_words: int = 4):
    """Filler phrases that start or end many messages under MANY different intents ("quick question", "i want to know",
    "pls", "urgently"). They say nothing about the intent, so they are removed before TF-IDF. Learned from training only.
    Returns (leading phrases, trailing phrases), longest first, keeping only the longest of nested phrases."""
    lead, trail = collections.defaultdict(set), collections.defaultdict(set)
    count_l, count_t = collections.Counter(), collections.Counter()
    for t, i in zip(texts, intents):
        w = (fix_typos(t, vocab) if vocab is not None else clean_text(t)).split()
        for n in range(1, max_words + 1):
            if len(w) > n:
                lead[" ".join(w[:n])].add(i); count_l[" ".join(w[:n])] += 1
                trail[" ".join(w[-n:])].add(i); count_t[" ".join(w[-n:])] += 1

    def keep(table, counts, is_lead):
        found = sorted((k for k, v in table.items() if len(v) >= min_intents and counts[k] >= min_count), key=lambda k: -len(k.split()))
        out = []
        for k in found:
            nested = any((o.startswith(k + " ") if is_lead else o.endswith(" " + k)) for o in out)
            if not nested:
                out.append(k)
        return out

    return keep(lead, count_l, True), keep(trail, count_t, False)


def strip_carriers(text: str, carriers, min_core_words: int = 2) -> str:
    """Remove leading and trailing filler phrases, but never down to fewer than min_core_words words ("hey there" stays)."""
    lead, trail = carriers
    words = text.split()
    changed = True
    while changed:
        changed = False
        for phrase in lead:
            p = phrase.split()
            if words[:len(p)] == p and len(words) - len(p) >= min_core_words:
                words = words[len(p):]; changed = True
        for phrase in trail:
            p = phrase.split()
            if words[-len(p):] == p and len(words) - len(p) >= min_core_words:
                words = words[:-len(p)]; changed = True
    return " ".join(words)


# ------------------------------------------------------------------ own-pay rules (Task 19)
# The classifier has no "what is my salary" intent: it was trained on salary-CREDIT-DATE questions ("when is salary credited" -> payslip_date) and
# on payslip questions, so "What's my salary?" used to land on payslip_date and get the credit-date FAQ. A small rule layer separates the two:
#   payslip_date  = WHEN is the salary credited (a policy answer, no login, no data)
#   salary_query  = HOW MUCH is MY pay (personal data: dialogue.py shows the asker's own payslip details, after the permission checks)
# Rules fire only for a message about the ASKER's own pay: an own-pay word, a first-person word, nobody else in it (slots.asks_about_other_persons_pay),
# and none of the topics the classifier already owns (payslip wording, tax, bands, advances ...). Everything else is left to the classifier.
PAY_WORD = re.compile(r"\b(salary|salaries|pay|paid|ctc|earn\w*|take home|net pay|gross pay|net salary|gross salary|wages?|compensation)\b")
OWN_WORD = re.compile(r"\b(my|mine|me|i|i'm|ive|i've)\b")
DATE_WORD = re.compile(r"\b(when|date|dates|credit|credits|credited|crediting|payday|which day|what day|what time|how soon|how early)\b")
LEAVE_TO_CLASSIFIER = re.compile(r"\b(pay ?slips?|slips?|tax|tds|form ?16|declaration|advance|certificate|increment|hike|raise|revision|appraisal|band|bands|range|bracket|"
                                 r"scale|grade|deductions?|insurance|reimburs\w*|pf|provident|loan|processed|ready|status|download|leave|leaves|bonus|policy|structure|we|our|us|fair)\b")


def own_pay_rule(message: str, vocab=None) -> str | None:
    """'payslip_date' | 'salary_query' | None. See the comment above. Typo-repaired when a vocabulary is given ('slaary')."""
    import slots as _slots                                            # slots.py has no import of this module; imported here to keep nlu importable alone
    text = fix_typos(message, vocab) if vocab is not None else clean_text(message)
    text = re.sub(r"(?<![a-z0-9])'+|'+(?![a-z0-9])", " ", text)
    if not PAY_WORD.search(text) or not OWN_WORD.search(text) or LEAVE_TO_CLASSIFIER.search(text):
        return None
    if _slots.asks_about_other_persons_pay(message) or _slots.asks_about_other_persons_pay(text):
        return None
    return "payslip_date" if DATE_WORD.search(text) else "salary_query"


# ------------------------------------------------------------------ model
def make_pipeline(c: float = LR_C, char: bool = False) -> Pipeline:
    """Word (and word-pair) TF-IDF + logistic regression. char=True adds character 2-5-grams, which survive typos."""
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    features = FeatureUnion([("word", word), ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))]) if char else word
    return Pipeline([("tfidf", features), ("lr", LogisticRegression(C=c, max_iter=3000, random_state=42))])


def prepare(texts, vocab: collections.Counter | None, carriers=None, typo_mode: str = TYPO_MODE) -> list[str]:
    out = [fix_typos(t, vocab, typo_mode) if vocab is not None else clean_text(t) for t in texts]
    return [strip_carriers(t, carriers) for t in out] if carriers else out


COMPLEXITY = {(False, False): 0, (False, True): 1, (True, False): 2, (True, True): 3}      # (char, strip) -> simpler first


def cv_predictions(train: pd.DataFrame, vocab, carriers, c: float, char: bool, strip: bool, grouped: bool = True, seed: int = 42):
    """Cross-validated probabilities on the TRAINING messages.
    grouped=True keeps every message with the same core phrase in the same fold (what the model will meet at test time:
    a phrasing it has not seen). grouped=False is plain stratified CV, which scores near-copies and is over-optimistic."""
    X = np.array(prepare(train["text"], vocab, carriers if strip else None))
    y = train["intent"].to_numpy()
    classes = np.array(sorted(set(y)))
    if grouped:
        core = np.array(prepare(train["text"], vocab, carriers))
        groups = pd.factorize(core)[0]
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))
    else:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    proba = cross_val_predict(make_pipeline(c, char), X, y, cv=folds, method="predict_proba")
    return classes[proba.argmax(1)], proba.max(1), y


def compare_configs(train: pd.DataFrame, vocab, carriers, grid=(1, 3, 10, 30), seed: int = 42) -> pd.DataFrame:
    """Every combination of char n-grams, carrier stripping and C: grouped and plain cross-validation accuracy."""
    rows = []
    for char in (False, True):
        for strip in (False, True):
            for c in grid:
                pg, cg, y = cv_predictions(train, vocab, carriers, c, char, strip, True, seed)
                pp, cp, _ = cv_predictions(train, vocab, carriers, c, char, strip, False, seed)
                rows.append({"char_ngrams": char, "strip_filler": strip, "C": c, "grouped_cv_accuracy": float((pg == y).mean()),
                             "plain_cv_accuracy": float((pp == y).mean()), "mean_top_probability_grouped": float(cg.mean())})
    return pd.DataFrame(rows)


def choose_config(table: pd.DataFrame, tolerance: float = 0.005) -> dict:
    """Best grouped-CV accuracy; anything within `tolerance` of it counts as tied, and ties go to the simplest features, then the smallest C."""
    best = table["grouped_cv_accuracy"].max()
    tied = table[table["grouped_cv_accuracy"] >= best - tolerance].copy()
    tied["complexity"] = [COMPLEXITY[(r.char_ngrams, r.strip_filler)] for r in tied.itertuples()]
    row = tied.sort_values(["complexity", "C"]).iloc[0]
    return {"char": bool(row.char_ngrams), "strip": bool(row.strip_filler), "C": float(row.C)}


def threshold_table(pred, conf, y) -> pd.DataFrame:
    """For each threshold: share of messages answered and accuracy of those answers (cross-validated predictions)."""
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        ok = conf >= t
        rows.append({"threshold": float(t), "answered_share": float(ok.mean()),
                     "accuracy_when_answered": float((pred[ok] == y[ok]).mean()) if ok.any() else np.nan,
                     "wrong_but_answered": int(((pred != y) & ok).sum())})
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame, target_accuracy: float = 0.95) -> float:
    """Lowest threshold (= most messages answered) whose answers are still at least target_accuracy right."""
    ok = table[table["accuracy_when_answered"] >= target_accuracy]
    return float(ok["threshold"].min()) if len(ok) else float(table["threshold"].max())


@dataclass
class Reply:
    intent: str                 # predicted intent (the best guess even when the bot declines to answer)
    confidence: float
    reply: str
    source: str                 # "fallback" | "template" | "faq:FAQ-xx" | "refusal" | "needs_data"
    fallback: bool = False
    candidates: list = field(default_factory=list)       # top 3 (intent, probability), for the logs and the notebook


class IntentBot:
    """Fitted classifier + the reply tables. Everything the chat endpoint needs, in one picklable object."""

    def __init__(self, threshold: float = CONFIDENCE_THRESHOLD, c: float = LR_C, faq_match_min: float = FAQ_MATCH_MIN,
                 char: bool = USE_CHAR_NGRAMS, strip: bool = STRIP_FILLER, typo_mode: str = TYPO_MODE):
        self.threshold, self.c, self.faq_match_min, self.char, self.strip, self.typo_mode = threshold, c, faq_match_min, char, strip, typo_mode

    def fit(self, train: pd.DataFrame, faq: pd.DataFrame, responses: pd.DataFrame) -> "IntentBot":
        extra = list(faq["question"]) + list(faq["answer"]) + list(responses["response_template"].dropna())
        self.vocab_ = build_vocabulary(train["text"], extra)
        self.carriers_ = learn_carriers(train["text"], train["intent"], self.vocab_) if self.strip else None
        self.model_ = make_pipeline(self.c, self.char).fit(prepare(train["text"], self.vocab_, self.carriers_, self.typo_mode), train["intent"])
        self.faq_ = {r.faq_id: {"question": r.question, "answer": r.answer} for r in faq.itertuples()}      # plain dicts: no pandas inside the saved model
        self.templates_ = {r.intent: r.response_template for r in responses.itertuples() if isinstance(r.response_template, str)}
        self.faq_vectorizer_ = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(
            [clean_text(q) for q in faq["question"]] + prepare(train["text"], self.vocab_, None, self.typo_mode))
        self.faq_q_matrix_ = self.faq_vectorizer_.transform([clean_text(q) for q in faq["question"]])
        self.faq_ids_ = list(faq["faq_id"])
        idf = dict(zip(self.faq_vectorizer_.get_feature_names_out(), self.faq_vectorizer_.idf_))
        content = {i: {_norm(w) for w in clean_text(q).split() if w not in STOP} for i, q in zip(faq["faq_id"], faq["question"])}
        self.faq_key_ = {}          # the word that tells FAQs of the same intent apart ("maternity", "casual"); a specific FAQ answer needs it
        for ids in FAQ_MAP.values():
            for i in ids:
                distinct = content[i] - set().union(*[content[j] for j in ids if j != i]) if len(ids) > 1 else set()
                self.faq_key_[i] = max(distinct, key=lambda w: idf.get(w, 0.0)) if distinct else None
        self.train_rows_ = len(train)
        return self

    # -- prediction
    def predict_proba(self, message: str) -> tuple[list[str], np.ndarray]:
        x = prepare([message], self.vocab_, self.carriers_, self.typo_mode)
        return [str(c) for c in self.model_.classes_], self.model_.predict_proba(x)[0]

    def _faq_answer(self, intent: str, message: str):
        ids = FAQ_MAP.get(intent, [])
        if not ids:
            return None
        prepared = prepare([message], self.vocab_, None, self.typo_mode)
        q = self.faq_vectorizer_.transform(prepared)
        sims = cosine_similarity(q, self.faq_q_matrix_[[self.faq_ids_.index(i) for i in ids]])[0]
        best = int(sims.argmax())
        key = self.faq_key_.get(ids[best])
        if sims[best] >= self.faq_match_min and (key is None or key in {_norm(w) for w in prepared[0].split()}):
            row = self.faq_[ids[best]]
            return ids[best], f"{row['question'].rstrip('?')}? {row['answer']}"
        return None

    def reply(self, message: str) -> Reply:
        classes, p = self.predict_proba(message)
        order = np.argsort(p)[::-1]
        top = [(classes[i], round(float(p[i]), 3)) for i in order[:3]]
        intent, conf = classes[order[0]], float(p[order[0]])
        ruled = own_pay_rule(message, getattr(self, "vocab_", None))
        if ruled and not (ruled == intent and conf >= self.threshold):      # an own-pay message: the rule decides between 'when' (payslip_date) and 'how much' (salary_query)
            intent, conf = ruled, max(conf if ruled == intent else 0.0, 0.90)
            top = [(intent, round(conf, 3))] + [t for t in top if t[0] != intent][:2]
        if conf < self.threshold:
            return Reply(intent, round(conf, 3), FALLBACK_REPLY, "fallback", True, top)
        if intent in FAQ_MAP:
            hit = self._faq_answer(intent, message)
            if hit:
                return Reply(intent, round(conf, 3), hit[1], f"faq:{hit[0]}", False, top)
            overview = self.templates_.get(intent)
            if overview and "{" not in overview:                 # a template with a {placeholder} needs a data service (Task 10)
                return Reply(intent, round(conf, 3), overview, "template", False, top)
            row = self.faq_[FAQ_MAP[intent][0]]
            return Reply(intent, round(conf, 3), f"{row['question'].rstrip('?')}? {row['answer']}", f"faq:{FAQ_MAP[intent][0]}", False, top)
        if intent in STATIC_INTENTS:
            src = "refusal" if intent == "salary_of_other" else "template"
            return Reply(intent, round(conf, 3), self.templates_[intent], src, False, top)
        topic = TOPIC.get(intent, "that")
        return Reply(intent, round(conf, 3), DATA_REPLY.format(topic=topic), "needs_data", False, top)
