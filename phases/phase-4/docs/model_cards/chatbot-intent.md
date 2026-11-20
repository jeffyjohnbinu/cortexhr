# Model Card: HR chatbot `tfidf-lr-intent-1.0`   (CX-20)
**Purpose** Understand an employee's HR message (33 intents), answer policy questions from the HR FAQ, fetch the asker's own data from the HR service, and say "I am not sure" when unsure. **Not for** legal, medical or disciplinary advice; **never** for showing one person's pay or data to another (a request for someone else's salary is always refused).

**Data** `chatbot_nlu_training` (858 templated English messages, 33 intents), `hr_faq`, `chatbot_responses` (role and service call per intent). Test: `chatbot_test_set` (132 messages, never used to choose settings).

**Method** Clean text, one-edit typo repair, filler stripping, word TF-IDF, logistic regression (C chosen by grouped cross-validation). Confidence threshold 0.60: below it, a polite fallback with the HR contact. Task 10 adds slot filling (month, employee), session memory for follow-ups ("and sick leave?"), a call to the mock HR service with the asker's identity, and a role check from `chatbot_responses`.

**Metrics** (re-run 2026-11-20 on the saved model, 132 test messages)

| Accuracy of best guess | Answers given | Precision of answers | Confident wrong | Right but declined |
|---|---|---|---|---|
| 80.3% | 77 (58%) | 94.8% | 4 | 33 |

Cross-validation on the training messages shows about 99%, which only reflects near-copies of each other; the test set is the honest number. The 12 sample dialogues, the refusal of `salary_of_other` for every role and the rule that chit-chat never triggers a data call are tested (`tests/test_dialogue.py`).

**Explanations** Each reply carries the intent, the confidence, the top 3 candidates and the source (`faq:FAQ-01`, `template`, `refusal`, `needs_data`, `fallback`). Example: "How many casual leaves do I get?" gives intent `hr_policy_leave`, confidence 0.955, answer "12 days per financial year, prorated for joiners."

**Fairness** Uses only message text; no protected attribute and no person data in training. Not tested for dialect, language or spelling groups: messages are templated English, so users who write differently will be declined more often. That is a known gap.

**Limits & risks** 33 intents, 858 templated messages: unseen phrasing is often missed (42% of test messages get the fallback). Answers HR policy only. Role comes from the caller in the demo (a header `X-Demo-User`); real sign-in is needed in production. Watch: share of fallbacks, repeated unanswered questions, any refusal bypass.

**Version & owner** `tfidf-lr-intent-1.0`, exported 2026-11-01, card dated 2026-11-20. Owner: Jeffy John Binu
