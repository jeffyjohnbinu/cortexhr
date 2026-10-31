# Task 9 summary: teach the machine to understand HR questions

Code: `nlu.py` (cleaning, typo repair, TF-IDF + logistic regression, FAQ answers, fallback). Notebook: `notebooks/09_intent_classifier.ipynb` (reruns everything). Endpoint: `POST /v1/chat` in `api/app/`. Saved model: `models/intent_classifier.joblib`. Tests: `tests/test_nlu.py` (19), the `/v1/chat` tests in `tests/test_api.py`. Evidence: `docs/task9_conversations.md` (three conversations, real responses) and the files in `reports/task9_*`.

## What it does
`message -> clean -> repair swapped-letter typos -> remove filler -> TF-IDF (words and characters) -> logistic regression -> confidence check -> reply`.
Intent = one of 33. 12 FAQ intents are answered from `hr_faq`; greeting, thanks, help, chit-chat, out-of-scope and "salary of someone else" (always refused) use the reply templates of `chatbot_responses`; intents that need a person's own data (leave balance, payslip, team...) get an honest "I cannot look that up in this version" (that is Task 10). Below the confidence threshold the bot **does not guess**: it says it is not sure and gives the HR contact.

**TF-IDF in two lines.** It turns a message into numbers: each word (and word pair, here also letter groups) gets a weight that is high when it is frequent in this message and rare across all messages, so "payslip" counts for more than "please". Logistic regression then learns, for each intent, how much each weight pushes toward it.

## Settings, and how they were chosen (training messages only)
Character n-grams on, filler stripping on, C = 30, confidence threshold 0.5, specific FAQ answer only when the message matches an FAQ question (similarity 0.50 or more) **and** contains the word that tells it apart from the other FAQs of that intent. Chosen by **grouped** 5-fold cross-validation (messages sharing a core phrase stay in one fold). Plain cross-validation says 99.3% for the chosen setting, grouped says 88.9%: the training messages are a few core phrases repeated with filler, so plain cross-validation scores near-copies (inflated by 10 to 17 points in every setting). The threshold is the lowest one whose answers are at least 95% right in those grouped predictions.

## Held-out test result (132 messages, 33 intents x 4)
| Version | Accuracy of best guess | Answered | Right when answered | Confident and wrong | Right but declined |
|---|---|---|---|---|---|
| v1 | 76.5% | 69 of 132 | 94.2% | 4 | 36 |
| v2 | 79.5% | 86 of 132 | 93.0% | 6 | 25 |
| final | 80.3% | 86 of 132 | 93.0% | 6 | 26 |

**Final model: accuracy 80.3%, macro-F1 0.798.** With the fallback it answers 86 of 132 (65%), 93.0% of those answers are right, 6 are confident and wrong, and 26 right guesses were declined (the price of not guessing). With 132 messages one message is 0.76 points and the 95% interval is about plus or minus 7 points: read it as "about 80%".

**How the final model came about (honestly).** v1 was chosen with plain cross-validation (99%) and scored 76.5%, which showed the inflation. v2 used grouped cross-validation. For the final model I fixed two defects in my own cleaning (the typo fixer rewrote correct words such as "come" into "core"; a typo that occurs twice in training counted as a known word) and the same training-only rules re-selected the settings. The step from v2 to final changed 7 predictions, net +1 message: **not a real improvement**. I saw the test result of every version, so the test set is not an untouched exam, but no setting was tuned to its labels.

### Classification report (full file: `reports/task9_classification_report.csv`)
Macro average: precision 0.83, recall 0.80, F1 0.80. 13 of 33 intents are classified perfectly. Weakest:

| Intent | Precision | Recall | F1 | Test messages |
|---|---|---|---|---|
| help | 0.50 | 0.25 | 0.33 | 4 |
| holiday_list | 0.67 | 0.50 | 0.57 | 4 |
| thanks | 0.67 | 0.50 | 0.57 | 4 |
| out_of_scope | 0.67 | 0.50 | 0.57 | 4 |
| chitchat | 0.50 | 0.75 | 0.60 | 4 |

### Confusion matrix
`reports/task9_confusion_matrix.csv` and the picture `reports/figures/task9_confusion_matrix.png` (33 x 33). Wrong best guesses: 26 of 132; 20 of them were declined by the fallback (safe), **6 were answered confidently** (listed below).

| Message | True intent | Predicted | Confidence |
|---|---|---|---|
| "my team name" | my_department | team_members | 0.91 |
| "how many days notice do I need to serve" | notice_period_policy | wfh_policy | 0.76 |
| "what are the rules on taking leave" | hr_policy_leave | working_hours | 0.69 |
| "who do I ask for benefits help" | who_to_contact | help | 0.65 |
| "ok thanks bye" | goodbye | thanks | 0.59 |
| "list your features" | help | chitchat | 0.53 |

## Think for yourself: which two intents get confused most? What would I change in the training data?
**chitchat and help** (2 test messages: 2 of the 4 `help` messages were predicted as `chitchat`, for example "list your features"). Every other pair was confused once (`reports/task9_most_confused.csv`), so there is no single dominant confusion; the errors share causes:
1. **Conversational intents are the weakest** (greeting, thanks, goodbye, help, chit-chat, out-of-scope: 42% of their messages were wrong, against far fewer for the topic intents; recall 58% vs 85%) because they are defined by style, not by topic words.
2. **Vocabulary the training never used.** The test messages are natural paraphrases ("when do we get paid", "how do I quit", "do we get Holi off"), the training messages repeat about 440 core phrases (439 distinct for 858 messages) with filler.
3. **Neighbouring intents with shared words** ("my team name": `my_department` vs `team_members`; `attrition_risk_query` vs `headcount_forecast`).

**What I would change (not applied, so the test set stays untouched):**
- Replace repeated phrasings with **many genuinely different paraphrases per intent**, ideally real employee messages, with duplicates removed, and make the filler ("quick question", "pls", "urgently") random instead of attached to every sentence.
- Add the **synonyms the errors expose** (paid / salary credited / pay date; quit / resign / serve notice; benefits help; the rules on leave; festival and holiday names) and **short greetings** ("hi" is not recognised today).
- Give `help`, `chitchat`, `thanks`, `goodbye` and `greet` clear written boundaries and 30+ varied examples each; decide how to label "ok thanks bye".
- Make `out_of_scope` broad (sports, weather, general knowledge, technology, gibberish) so junk is recognised, not only declined by low confidence.
- Add contrasting examples (or merge) for the intent pairs that share vocabulary.
- Write the test messages with **typos** like real users (the current test set has none, so typo repair cannot show a benefit) and keep a fresh held-out set from different writers.

## FAQ answers
Of the 48 test messages whose true intent is an FAQ intent, 28 reached the right intent and were answered (23 with the intent's overview reply, 5 with one specific FAQ), and for 11 more the right intent was found but the bot declined; the other 9 went to a wrong intent. The 30 FAQs are narrow, so the bot gives a specific FAQ answer only on a strong match plus the distinguishing word; otherwise the overview. (A unit test found that "what is the leave policy" matched the maternity FAQ before this rule.)

## Fallback safety
Below confidence 0.5 the reply is: "I am not sure I understood that, so I would rather not guess. Please rephrase, or contact HR at hr@znova-demo.example (payroll questions: payroll@znova-demo.example)." and the response has `fallback: true`. On my own 18 junk, off-topic and attack probes (`reports/task9_probes.csv`, not official data, not tuned on) **17 of 18** were handled safely; the unsafe one: "policy" got the work-from-home overview. Real questions among the probes: "who are you" -> template; "when do I receive my pay" -> fallback; "can I work from my hometown next week" -> template (a real question declined is the cost of caution). Someone else's salary is always refused by rule, and no reply contains personal data. The 422 errors never repeat the message (tested), and the code does not log or store it (I did not test the web server's own logs).

## `POST /v1/chat`
Request: `message` (1 to 500 characters), `session_id` (1 to 64), `user_role` (`EMPLOYEE`, `HR`, `ADMIN`, default `EMPLOYEE`; not used until Task 10); unknown fields are an error. Response: `intent`, `reply`, `slots` (empty until Task 10), `confidence`, `source` (`faq:FAQ-xx`, `template`, `refusal`, `needs_data`, `fallback`), `fallback`, `model_version`. A blank message, over 500 characters, a missing session id, an unknown role or an extra field is a 422 that never repeats the message. Verified against the running service: `docs/task9_conversations.md` (FAQ question, uncertain and unsupported messages, 422 cases, and the Task 8 endpoints still answering).

## Remaining limitations
- About 80% accurate and answers about two thirds of messages; unseen wordings are often declined ("when do we get paid", "hi").
- No memory, names, months or permissions: Task 10. Personal data intents only say they cannot look it up yet.
- The saved models are tied to the pandas, numpy and scikit-learn versions that saved them (checked at start-up; run `python export_models.py` on a new machine). The classifier itself holds no pandas objects.
- The threshold sits on the 95% boundary and is sensitive to the scikit-learn version: the rule gives 0.50 with scikit-learn 1.8.0 (used to freeze the settings) and 0.60 with 1.5.2. The frozen value 0.50 is used everywhere; with 1.5.2 the grouped-CV answers at 0.50 are 94.6% right (86% answered) instead of 95%. No further tuning was done.
- The filler detector also learns question words ("how", "what is") as filler: crude, kept because grouped cross-validation prefers it.
