"""Task 9 checks (language module). Run:  pytest -v tests/test_nlu.py"""
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nlu  # noqa: E402

D = ROOT / "03_Data" / "csv"


@pytest.fixture(scope="module")
def data():
    return {k: pd.read_csv(D / f) for k, f in [("train", "chatbot_nlu_training.csv"), ("test", "chatbot_test_set.csv"),
                                               ("faq", "hr_faq.csv"), ("resp", "chatbot_responses.csv")]}


@pytest.fixture(scope="module")
def bot(data):
    return nlu.IntentBot().fit(data["train"], data["faq"], data["resp"])


@pytest.fixture(scope="module")
def vocab(data):
    return nlu.build_vocabulary(data["train"].text, list(data["faq"].question) + list(data["faq"].answer) + list(data["resp"].response_template.dropna()))


# ---------------------------------------------------------------- cleaning
def test_clean_text_lowercases_collapses_spaces_and_keeps_words_numbers_apostrophes():
    assert nlu.clean_text("  QUICK   Question:  Show my PAYSLIP!!  ") == "quick question show my payslip"
    assert nlu.clean_text("What's my leave balance for 2026?") == "what's my leave balance for 2026"
    assert nlu.clean_text("???") == "" and nlu.clean_text("") == "" and nlu.clean_text("\U0001f600") == ""


def test_the_typo_fixer_repairs_swapped_letters_but_leaves_real_words_alone(vocab):
    assert nlu.fix_typos("show my paylsip", vocab) == "show my payslip"
    assert nlu.fix_typos("how many casual levaes", vocab) == "how many casual leaves"
    for real in ["come", "back", "later", "leading", "line", "rate", "call"]:          # ordinary words that are not in the small vocabulary
        assert nlu.fix_typos(f"{real} and more", vocab).split()[0] == real, real
    assert nlu.fix_typos("form 16 pf uan 2026", vocab) == "form 16 pf uan 2026"          # short words and numbers are never touched


def test_the_old_any_edit_fixer_is_kept_only_to_show_the_bug(vocab):
    assert "core" in vocab and "come" not in vocab
    assert nlu.fix_typos("salary come", vocab, mode="edit1") == "salary core"            # the bug: a real word rewritten into another
    assert nlu.fix_typos("salary come", vocab, mode="swap") == "salary come"


def test_vocabulary_has_training_words_seen_twice_and_every_faq_word(data, vocab):
    assert "payslip" in vocab and "attendance" in vocab and "encashed" in vocab or "encashment" in vocab or "earned" in vocab
    rare = [w for w, c in collections.Counter(w for t in data["train"].text for w in nlu.clean_text(t).split()).items() if c == 1][:5]
    assert all(w not in vocab or vocab[w] >= 50 for w in rare)


def test_filler_phrases_are_found_and_never_stripped_down_to_one_word(data, vocab):
    lead, trail = nlu.learn_carriers(data["train"].text, data["train"].intent, vocab)
    assert any(c.startswith("quick question") for c in lead) and "pls" in trail and "urgently" in trail
    stripped = nlu.strip_carriers("quick question how do i resign pls", (lead, trail))
    assert "quick question" not in stripped and "pls" not in stripped and len(stripped.split()) >= 2
    # note: the detector also learns question words such as "how" as filler (crude, but grouped cross-validation still prefers stripping)
    assert nlu.strip_carriers("hey there", (lead, trail)) == "hey there"
    assert nlu.strip_carriers("payslip pls", (lead, trail)) == "payslip pls"


# ---------------------------------------------------------------- replies
def test_a_strong_faq_match_gets_the_specific_answer(bot):
    r = bot.reply("how long is the notice period")
    assert r.intent == "notice_period_policy" and r.source == "faq:FAQ-18" and "30 days for L1-L2" in r.reply and not r.fallback


def test_a_specific_faq_needs_its_distinguishing_word(bot):
    assert bot.faq_key_["FAQ-05"] == "maternity" and bot.faq_key_["FAQ-01"] == "casual" and bot.faq_key_["FAQ-21"] is None
    assert bot.reply("what is the maternity leave policy").source == "faq:FAQ-05"
    assert bot.reply("what is the leave policy").source == "template"          # same words, no "maternity": overview, not the maternity FAQ


def test_the_typo_fixer_repairs_a_typo_that_occurs_twice_in_training(vocab):
    assert vocab["paylsip"] < nlu.TYPO_RARE_BELOW <= vocab["payslip"] and vocab["payslip"] >= nlu.TYPO_RATIO * vocab["paylsip"]
    assert nlu.fix_typos("show my paylsip", vocab) == "show my payslip"


def test_a_general_question_gets_the_overview_not_a_wrong_specific_faq(bot):
    r = bot.reply("what is the leave policy")
    assert r.intent == "hr_policy_leave" and r.source == "template" and "12 casual leave" in r.reply          # not the maternity FAQ


def test_a_holiday_question_is_answered_from_the_faq_because_its_template_needs_a_service(bot):
    r = bot.reply("public holidays this year")
    assert r.intent == "holiday_list" and r.source == "faq:FAQ-30" and "{" not in r.reply


def test_low_confidence_gives_the_polite_fallback_with_the_hr_contact(bot):
    r = bot.reply("asdkjh qwerty zxcv")
    assert r.fallback and r.source == "fallback" and r.reply == nlu.FALLBACK_REPLY and nlu.HR_CONTACT in r.reply and r.confidence < nlu.CONFIDENCE_THRESHOLD
    assert "not sure" in r.reply and "rephrase" in r.reply


def test_the_threshold_decides_between_answering_and_declining(data, bot):
    strict = nlu.IntentBot(threshold=1.01).fit(data["train"], data["faq"], data["resp"])
    loose = nlu.IntentBot(threshold=0.0).fit(data["train"], data["faq"], data["resp"])
    msgs = ["how many casual leaves are allowed", "when do we get paid", "asdkjh qwerty zxcv"]
    assert all(strict.reply(m).fallback for m in msgs) and not any(loose.reply(m).fallback for m in msgs)


def test_someone_elses_pay_is_refused_and_personal_data_is_not_looked_up(bot):
    r = bot.reply("what is the salary of my colleague Priya")
    assert r.source == "refusal" and "cannot share" in r.reply
    r = bot.reply("show my leave balance")
    assert r.source == "needs_data" and r.intent == "leave_balance" and "cannot look up" in r.reply


def test_empty_and_symbol_only_messages_do_not_crash_and_are_declined(bot):
    for m in ["", "   ", "???", "\U0001f600\U0001f600", "x" * 500]:
        r = bot.reply(m)
        assert r.reply and r.intent, m
    assert bot.reply("???").fallback


def test_every_intent_has_a_way_to_reply_and_every_faq_id_exists(data):
    intents = set(data["train"].intent)
    assert intents <= set(nlu.FAQ_MAP) | set(nlu.STATIC_INTENTS) | set(nlu.TOPIC), intents - (set(nlu.FAQ_MAP) | set(nlu.STATIC_INTENTS) | set(nlu.TOPIC))
    assert {i for ids in nlu.FAQ_MAP.values() for i in ids} <= set(data["faq"].faq_id)
    templates = data["resp"].set_index("intent").response_template
    assert all(isinstance(templates[i], str) for i in nlu.STATIC_INTENTS)


def test_the_saved_bot_holds_no_pandas_objects(bot):
    for name, value in vars(bot).items():
        assert not isinstance(value, (pd.DataFrame, pd.Series)), name


# ---------------------------------------------------------------- the frozen settings and the measured result
def test_the_frozen_settings_are_what_the_training_data_selects(data, vocab):
    table = pd.read_csv(ROOT / "reports" / "task9_cv_comparison.csv")                     # written by the notebook, in the environment that froze the settings
    best = nlu.choose_config(table)
    assert (best["char"], best["strip"], best["C"]) == (nlu.USE_CHAR_NGRAMS, nlu.STRIP_FILLER, nlu.LR_C)
    carriers = nlu.learn_carriers(data["train"].text, data["train"].intent, vocab)
    pred, conf, y = nlu.cv_predictions(data["train"], vocab, carriers, nlu.LR_C, nlu.USE_CHAR_NGRAMS, nlu.STRIP_FILLER, grouped=True)
    thr = nlu.threshold_table(pred, conf, y)
    # The exact threshold at the 95% boundary moves a little between scikit-learn versions (0.50 on 1.8.0, 0.60 on 1.5.2), so check it is sensible, not identical:
    assert abs(nlu.choose_threshold(thr) - nlu.CONFIDENCE_THRESHOLD) <= 0.15
    at = thr[np.isclose(thr.threshold, nlu.CONFIDENCE_THRESHOLD)].iloc[0]
    assert at.accuracy_when_answered >= 0.93 and at.answered_share >= 0.70


def test_grouped_cross_validation_is_the_honest_one(data):
    table = pd.read_csv(ROOT / "reports" / "task9_cv_comparison.csv")
    assert (table.plain_cv_accuracy - table.grouped_cv_accuracy).min() > 0.10          # plain CV is inflated by 10+ points in every configuration


def test_test_set_predictions_are_reproducible_and_clear_the_floors(data, bot):
    te = data["test"]
    res = [bot.reply(m) for m in te.text]
    pred, fb = np.array([r.intent for r in res]), np.array([r.fallback for r in res])
    y = te.expected_intent.to_numpy()
    saved = pd.read_csv(ROOT / "reports" / "task9_test_predictions.csv")
    assert list(saved.pred) == list(pred) and list(saved.fallback) == list(fb)           # same answers as the frozen file
    assert (pred == y).mean() >= 0.70 and (pred[~fb] == y[~fb]).mean() >= 0.90 and ((~fb) & (pred != y)).sum() <= 10


# ---------------------------------------------------------------- Task 19: "what is my salary" is not the salary-credit-date question
OWN_SALARY = ["What's my salary?", "what is my salary", "how much is my salary", "show my salary", "tell me my salary for last month", "what's my salary for August",
              "what is my net pay", "how much do I earn", "what's my take home", "my ctc", "what is my slaary", "how much do I get paid"]
CREDIT_DATE = ["when is my salary credited", "when will salary be credited", "what date do I get paid", "when is salary credited", "what is the salary credit date", "when is payday"]


@pytest.mark.parametrize("text", OWN_SALARY)
def test_my_salary_is_a_salary_question_and_never_the_credit_date_intent(bot, text):
    r = bot.reply(text)
    assert r.intent == "salary_query" and r.intent != "payslip_date" and r.fallback is False and r.source == "needs_data", (text, r.intent, r.source)
    assert "credited" not in r.reply.lower()


@pytest.mark.parametrize("text", CREDIT_DATE)
def test_salary_credit_date_questions_stay_payslip_date(bot, text):
    r = bot.reply(text)
    assert r.intent == "payslip_date" and r.fallback is False and "first working day" in r.reply.lower(), (text, r.intent)


@pytest.mark.parametrize("text", ["what is Priya Nair salary", "what is the salary of my colleague", "tell me the salary of Divya Menon", "how much does my colleague earn",
                                  "show the payslip of EMP-0002 for August", "salary band for Product Manager", "what should we pay a Data Analyst", "show my payslip", "is my August payslip ready",
                                  "has my Aug salary been processed", "how much tds on my salary"])
def test_the_own_pay_rule_does_not_touch_other_people_bands_payslips_or_tax(bot, vocab, text):
    assert nlu.own_pay_rule(text, vocab) is None, text
    assert bot.reply(text).intent not in ("salary_query",), text


def test_the_own_pay_rule_never_disagrees_with_a_labelled_message_and_the_two_pay_intents_are_in_the_topic_table(data, bot):
    for df, col in [(data["train"], "intent"), (data["test"], "expected_intent")]:
        for text, label in zip(df.text, df[col]):
            ruled = nlu.own_pay_rule(text, bot.vocab_)
            assert ruled is None or ruled == label, (text, label, ruled)
    assert nlu.TOPIC["salary_query"] == "your salary" and "salary_query" not in nlu.FAQ_MAP and "salary_query" not in nlu.STATIC_INTENTS

