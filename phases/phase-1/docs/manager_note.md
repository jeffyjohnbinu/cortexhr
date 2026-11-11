# Attrition risk score: how to read it

**What the score is.** For every employee the model gives a chance of leaving within the next 12 months and sorts
everyone into three bands. It learned from past patterns in tenure, pay, raises, promotions, engagement and attendance
(never from exit information, and never from gender, age or other protected attributes).

**How good is it?** Clearly better than guessing, far from certain. People in the **High** band left 37% of the
time, against 15% for an average employee: about 2.5 times as often. The overall quality score is
ROC-AUC 0.71 (0.50 = coin flip, 1.00 = perfect). On the smaller set of real employees it is about 0.70.

| Band | Who | People (of 2,383) | Left within 12 months | Share of all leavers in the band |
|---|---|---|---|---|
| High | top 10% of scores | 238 | 37% | 25% |
| Medium | next 20% | 477 | 23% | 31% |
| Low | the other 70% | 1668 | 9% | 44% |

**What it is NOT.**
- It is not a verdict on a person. In the High band about 63% of people did *not* leave.
- It does not find most leavers: the High band holds only about 25% of them, and 44% of leavers
  sit in the Low band. Do not read "Low" as "safe".
- It does not say *why* someone may leave.

**How to use it.** A score supports a human decision and never replaces one. Use the High band as a short list for a
conversation with the manager (career path, pay review, workload), look at each case yourself, and never take an
action about an individual because of the score alone. Review the list monthly, not once.

**Known limits.** Built mostly on simulated history (2,000 of 2,383 rows); real-employee results are noisier.
The percentages are calibrated to this data, so re-check them on live data before quoting them outside HR.
Fairness across groups has not been tested yet: gender and age were not given to the model, but other columns can act as proxies.
