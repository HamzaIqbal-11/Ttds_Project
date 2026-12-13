# System / Model Card — Superstore Margin Risk

**What it is.** A binary classifier that estimates, at the moment an order line
is placed, the probability that the line will settle at a loss (`Profit < 0`).
It exists to triage which lines a human margin analyst should look at.

**Version.** `hist_gradient_boosting`, scikit-learn 1.9.1, seed 42, operating
point **0.59**. Trained on 4,095 order lines dated up to 2015-12-31. Input
fingerprint `527d0efd4edfe7e1…`.



---

## Intended use and users

| | |
|---|---|
| **Primary use** | Rank and flag order lines for human margin review, so a finite analyst budget is spent on the lines most likely to lose money. |
| **Users** | A margin/pricing analyst inside the retailer, reviewing flagged lines in a queue. |
| **Decision supported** | "Which of this week's lines deserve a second look before or shortly after acceptance?" |
| **Human in the loop** | Required. The output is a queue position, never a verdict. |

### Explicitly out of scope — one refused use case

**This model must not be used to auto-reject or auto-reprice customer orders.**

It was never validated for that, and it would fail in a specific, predictable
way. Its strongest signal is discount depth, which is a *policy* variable the
business sets, not a property of the customer. Wiring it to rejection would
create a loop in which the model's own employer's discounting policy causes
orders to be refused, with the cost falling on whichever customer segments
happen to receive deep discounts — and `Accessories` lines, where the model
catches only 29% of real losses, would be waved through while well-covered
`Binders` lines get blocked. A triage tool with uneven recall is not a decision
engine. Also out of scope: pricing automation, ranking or appraising sales
staff, and any use on non-US or non-retail data.

---

## Data coverage and known biases

- **Coverage.** US retail only, 2014–2017, 9,994 order lines, 793 customers,
  1,894 products, 49 states. Furniture / Office Supplies / Technology.
- **Not customer data.** A public sample extract with fictitious names; no
  personal data and no re-identification risk. See `DATA_CONTRACT.md` §1.
- **Volume grows across the window** (1,993 lines in 2014 → 3,312 in 2017), so
  the training window is the thinnest part of the data and the test window the
  richest.
- **Geographic concentration.** `West` and `East` dominate; several states carry
  a handful of lines. State is one-hot encoded, so thin states contribute almost
  nothing and are effectively scored on their other attributes.
- **Discount is a policy artefact, not a customer trait.** The dominant feature
  reflects what the retailer chose to discount. If discounting policy changes,
  the model's main signal changes meaning — this is the primary drift risk
  below.
- **No cost or supplier fields.** Margin is modelled from price, discount and
  product mix alone; the real driver (unit cost) is absent from the source.

---

## Validation protocol

**Chronological holdout**, cut by order date — never a random split. The grain
is time-ordered, and a random cut would let the model see December while
predicting January of the same year.

| Split | Window | Rows | Loss rate | Role |
|---|---|---|---|---|
| train | 2014-01-03 → 2015-12-31 | 4,095 | 18.90% | fitting |
| val | 2016-01-02 → 2016-12-31 | 2,587 | 18.44% | model choice + threshold |
| test | 2017-01-01 → 2017-12-30 | 3,312 | 18.72% | scored **once**, after freezing |

All preprocessing (median imputation, scaling, one-hot encoding) is fitted
**inside** the pipeline on training rows only. Five columns are withheld from
the model as leakage — `Profit`, `ProfitMargin`, `ShipDate`, `ShippingDays`,
`OrderYear` — each with a stated reason and three independent enforcement
points (`DATA_CONTRACT.md` §7). The decision threshold was tuned on validation
by F1 and reused unchanged on test.

### Frozen results (test = 2017, scored once)

| Model | Kind | Test PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| `prior_rate_baseline` | naive | 0.1872 | 0.000 | 0.000 | 0.000 | **0.813** |
| `discount_rule_baseline` | one fitted discount cut-off | 0.7520 | 0.976 | 0.716 | 0.826 | 0.944 |
| `logistic_regression` | linear | 0.9459 | 0.893 | 0.784 | 0.835 | 0.942 |
| **`hist_gradient_boosting`** | **selected** | **0.9563** | **0.875** | **0.858** | **0.866** | 0.951 |

**Read PR-AUC, not accuracy.** Only 18.7% of lines lose money, so the naive
baseline that flags nothing scores 81.3% accuracy while catching zero losses.
The honest comparator is `discount_rule_baseline` — a single fitted discount
threshold, the policy an analyst would write by hand. The selected model beats
it by **+0.2043 PR-AUC**, mostly by catching losses the rule misses: 532 of 620
real losses caught versus 444, at the cost of 76 false flags versus 11.

Validation (0.9511) and test (0.9563) agree closely, which argues against a
holdout won by luck.

---

## Subgroup failure modes

Recall on the test split, for groups with ≥25 lines and ≥5 actual losses.
Overall recall is 0.858; these are where it is not.

| Subgroup | Recall | Missed | Of | Lines |
|---|---|---|---|---|
| `SubCategory = Accessories` | **0.286** | 20 | 28 | 275 |
| `SubCategory = Supplies` | **0.444** | 5 | 9 | 59 |
| `DiscountBand = 1-20%` | **0.511** | 86 | 176 | 1,267 |
| `Category = Technology` | 0.607 | 35 | 89 | 624 |
| `Region = West` | 0.679 | 34 | 106 | 1,095 |
| `SubCategory = Phones` | 0.700 | 15 | 50 | 294 |
| `SubCategory = Binders` | 1.000 | 0 | — | 500 |

**The pattern is coherent, and it is the model's real weakness.** Losses that
are *not* explained by a deep discount are the ones it misses. In the `1-20%`
band — 1,267 test lines, the largest single failure surface — it catches barely
half the losses, because at shallow discounts a loss comes from unit cost, which
is not in the data at all. `Accessories` and `Technology` are the same story by
another name: thin-margin goods that can lose money at a modest discount.

Operationally: **a line that passes is weak evidence of profitability in the
shallow-discount, low-margin corner.** An analyst should not read "pass" on an
`Accessories` line at 10% discount as a clean bill of health. A reviewer
inheriting this system should treat adding unit-cost or supplier data as the
single highest-value next step — far above tuning the model.

---

## Drift and monitoring triggers

The model's main signal is discount depth, so it breaks when discounting policy
changes rather than when customers do. Monitored monthly on scored volume:

| Watch | Trigger | Why it matters |
|---|---|---|
| **Base rate** | observed loss rate moves outside 15–23% (training 18.9% ± ~4pp) | The threshold was tuned at 18.4% prevalence; precision moves with prevalence even if the model is unchanged. |
| **Discount mix** | share of lines in `>40%` or `1-20%` shifts by >5pp from the training mix | The dominant feature's distribution has moved; retrain. |
| **Flag rate** | lines flagged per month moves outside 15–22% | The cheapest early warning — it needs no labels and so is available immediately. |
| **Score distribution** | mean predicted probability drifts >0.05, or PSI vs training > 0.2 | Input drift, detectable before outcomes settle. |
| **Realised precision** | precision on reviewed lines falls below 0.75 (frozen 0.875) | The only check against ground truth; lags by the settlement period. |
| **Unseen categories** | any new `SubCategory`, or >2% of lines with an unseen `State` | One-hot encoding silently scores these as unknown. The dashboard warns per row; in production this needs an alert. |
| **Schema** | any `prepare.py` contract check fails | Hard stop: the pipeline exits non-zero and writes no feature table. |

Scheduled retrain: annually on a rolling chronological window, or immediately on
any discount-mix or base-rate trigger. **Every retrain re-runs the full contract
and leakage suite before the bundle is replaced** — a retrained model that
silently acquired a leaky feature is worse than a stale one.

---

## Ethical risks

- **Automation bias.** A ranked queue reads as authoritative. The uneven recall
  above means "pass" does not mean "fine", and the dashboard says so at the
  point of use.
- **Feedback loop.** If reviewed lines get repriced and the model is retrained on
  the result, it learns from its own interventions. Retraining must record which
  lines were reviewed.
- **Displaced cost.** Used for rejection or repricing (explicitly out of scope),
  the burden lands on customers who happen to sit in deeply-discounted segments
  — a business policy wearing a model's authority.
- **Staff appraisal.** These scores partly reflect what head office chose to
  discount. Using them to rank sales staff would attribute a policy decision to
  individuals.
- **Low personal-data risk.** No personal data; customer identity is not a
  feature, only `Segment`.

---

## Limitations

1. **This dataset flatters the model.** In this public extract, margin is close
   to a deterministic function of sub-category and discount — which is why a
   one-variable rule already reaches 0.75 PR-AUC. Test PR-AUC of 0.956 is a
   statement about this file, **not a forecast of production performance** on
   real margin data with genuine cost noise. Expect materially lower.
2. **Unit cost is absent**, which is exactly why the shallow-discount failure
   mode above exists. The ceiling here is the data's, not the model's.
3. **Four years, one country, one retailer.** No evidence of transfer to other
   geographies, channels, or periods.
4. **Probabilities are not calibrated.** `class_weight="balanced"` deliberately
   distorts scores away from the base rate; 0.59 is the frozen operating point,
   and the scores are for ranking, not for reading as likelihoods. Brier on test
   is 0.040. Calibrate before using the numbers as probabilities.
5. **Scope of the holdout.** 2017 is one year. Performance across a policy
   regime change is untested, and a discount-policy change is the specific thing
   expected to break it.
