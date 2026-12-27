# Model Drift Monitor

A drift monitor, and an argument about drift monitors.

The argument is that most of them are wrong in two specific ways: they use
thresholds nobody measured, and they treat input drift as a proxy for model
health. This repository demonstrates both failures on data where the ground
truth is known by construction, then fixes them.

**Status:** 107 tests. The headline claims below are pinned as assertions, so
the README cannot go stale while the code changes underneath it.

---

## The result

Six production scenarios, one model, one frozen reference. The monitor's
verdict on the left, what actually happened to the model on the right.

| scenario | input drift | prediction drift | ΔAUC | Δaccuracy | verdict |
|---|---|---|---|---|---|
| `stable` | none | none | +0.017 | +0.005 | correctly quiet |
| `harmless_covariate_drift` | **high** | none/low | +0.017 | +0.005 | **FALSE ALARM** |
| `harmful_covariate_drift` | high | high | −0.005 | −0.094 | correct alarm |
| `concept_drift` | **none** | none | **−0.403** | −0.141 | **MISSED IT** |
| `new_category` | high | none | −0.017 | −0.023 | correct alarm |
| `gradual` | high | medium | +0.001 | −0.055 | correct alarm |

<sub>Numbers from one run on scikit-learn 1.4 / numpy 1.26. The
prediction-drift column moves by a level between library versions - see
"Prediction drift" below. The tests pin the *comparative* claims, which hold
across versions, rather than these exact cells.</sub>

Two rows matter.

**`harmless_covariate_drift`** — a three-sigma shift in a feature the model
barely uses. Every distance measure screams. Accuracy does not move at all,
because that feature does not appear in P(y|x). This is what a drift alert looks
like when it is technically correct and operationally worthless.

**`concept_drift`** — the inputs are *byte-for-byte the same distribution*. Only
the relationship between `debt_ratio` and default reverses, the way it does in a
recession or after a policy change. The monitor is completely silent while AUC
falls from 0.73 to **0.33** — worse than random. No input-distribution measure
can see this, and no label-free method can either.

> **Input drift monitoring is a leading indicator of one failure mode. It is not
> a proxy for model health.** Anyone selling it as one is selling you the row
> above.

**[Live dashboard](https://kanishqtanwar35-hub.github.io/model-drift-monitor/)**
— regenerated from the code on every push, so it cannot go stale. Click any
scenario for the full per-feature report.

Reproduce locally: `python -m monitor.cli experiment`.

---

## Quickstart

```bash
git clone https://github.com/kanishqtanwar35-hub/model-drift-monitor
cd model-drift-monitor
pip install -r requirements.txt
export PYTHONPATH=src

pytest -q                        # 107 tests
python -m monitor.cli demo       # train, capture, check, write HTML reports
python -m monitor.cli experiment # the two tables above
python -m monitor.cli calibrate  # what "no drift" actually looks like
```

On your own data:

```bash
python -m monitor.cli capture --data training.csv --out artifacts/reference.json
python -m monitor.cli check   --data yesterday.csv --reference artifacts/reference.json \
                              --html report.html --json report.json
echo $?     # 0 clean, 1 investigate, 2 act
```

Exit codes rather than webhooks. Cron and CI both understand them, which is a
lower-friction integration than anything that needs a URL and a secret.

---

## The three things this does differently

### 1. The PSI thresholds everyone uses are not constants

0.10 "moderate", 0.25 "significant". Quoted in every drift article as if they
were physics. They are rules of thumb from credit-risk scorecards, and PSI is a
**sample statistic** — it has a sampling distribution, and that distribution
depends on bin count and batch size.

`python -m monitor.cli calibrate` measures it. Splitting the *same* distribution
and computing PSI between the halves:

| batch size | PSI median | PSI p99 | fraction of no-drift batches that trip 0.10 |
|---|---|---|---|
| 200 | 0.045 | 0.114 | **3%** |
| 500 | 0.016 | 0.039 | 0% |
| 1000 | 0.008 | 0.022 | 0% |
| 5000 | 0.0017 | 0.0042 | 0% |

The p99 moves by **27×** across that range. A fixed threshold of 0.10 is
therefore a *different test* at every batch size: on 200-row batches it fires on
3% of data that did not move, and on 5000-row batches nothing short of
catastrophe reaches it.

The fix is boring. Resample the reference against itself a few hundred times at
the batch size you actually score at, and put the threshold at a percentile of
the result. Then "above threshold" means "larger than 99% of what pure sampling
noise produces here". The long version, with the arithmetic behind why PSI
scales as bins-over-batch-size, is in [docs/CALIBRATION.md](docs/CALIBRATION.md).

**And then a second threshold on top of it.** Calibrating alone produced a
monitor that was statistically correct and useless: with a 5,000-row reference
the measured 99.9th percentile of PSI is about **0.015**, so every real shift —
however trivial — cleared it and the whole severity ladder collapsed to "high".
The threshold is `max(measured percentile, practical floor)`. The measured half
answers *is this more than noise*; the floor answers *do I care*. An alert needs
both, and conflating the two is why so many monitors get muted.

### 2. Testing 30 features at α=0.05 gives you 1.5 false alarms per run

By construction, with no drift at all. A daily monitor on 30 features raises
roughly ten false alarms a fortnight, someone mutes the channel, and the monitor
is now **worse than nothing** — it provides the feeling of coverage with none of
it.

`benjamini_hochberg()` controls the false discovery rate: the expected
*proportion* of false positives among the features flagged, rather than the
chance of any false positive at all. Bonferroni would control the latter but is
so conservative across 30 features that real drift goes unreported.

A feature with a large effect size that fails correction is **downgraded, not
dropped**. Dropping it hides slow drift that has not yet reached significance;
keeping it at full severity pages someone about noise.

There is a test for the step-up procedure specifically, because the classic
misimplementation — rejecting only the p-values that individually clear their own
rank threshold — under-rejects and looks correct.

### 3. The reference is frozen, not sliding

Comparing today against last week is the natural design and it **cannot detect
gradual drift**. If a feature moves 1% a day, every daily comparison is clean,
and after a quarter the model is scoring a population it has never seen while
the dashboard has been green throughout.

60 simulated days, the same slow shift, two monitors side by side:

| | alerts raised | first alert |
|---|---|---|
| frozen reference (training distribution) | **55 / 60** | day 6 |
| sliding reference (yesterday) | 4 / 59 | day 14 |

Over that period the model's accuracy falls from **+0.015 to −0.085** against its
held-out baseline. The sliding window spends 55 of 59 days reporting `low` or
`none`.

The honest version of the claim: a sliding reference does not fail to detect
drift, it fails to detect drift **that arrives more slowly than its window**.
Halve the number of days in the simulation and each daily step doubles, and it
starts firing. Since you cannot know in advance how fast drift will arrive, that
is not a property to rely on.

The frozen reference has a real cost — seasonality reads as permanent drift, and
it must be deliberately re-captured on retrain. That is the right trade. A
monitor that complains September looks unlike March is annoying; a monitor that
cannot see a quarter of decay is useless.

---

## What the reference profile is

A small JSON file: bin edges, bin fractions, quantiles, category frequencies,
and a capped sample per numeric feature. **Not the training data** — which
matters when the training data is customer records, and which makes it small
enough to commit next to the model.

```
artifacts/reference.json    8 features, 8,000 rows
```

Committing it is the point. A reference profile that is not versioned with the
model it describes drifts out of step with it, and nobody notices.

Details that are decisions:

- **Quantile bins, not equal-width.** Equal-width bins on a skewed feature —
  income, transaction value, latency — put 95% of the reference mass in one bin,
  and nothing happening inside it is visible.
- **The outer edges are open.** Values beyond anything in the reference still
  land in a bin. Clipping them into the end bins hides the most important drift
  there is: inputs the model has never seen.
- **Small-integer columns are treated as categorical.** A 0/1/2 status column is
  a code, not a measurement, and quantile-binning it produces degenerate bins.
- **High-cardinality columns are truncated.** Chi-square over 10,000 user IDs
  produces a statistic with no meaning.
- **A reference needs 100+ rows** or capture refuses. Alerts computed against a
  handful of rows look authoritative and are sampling noise.

---

## Five measures, because they disagree usefully

| measure | what it is good for | what it hides |
|---|---|---|
| **PSI** | industry familiarity | not comparable across features; no p-value; thresholds are folklore |
| **KS** | a real p-value, so FDR control applies | on large samples flags differences too small to matter |
| **Chi-square** | the categorical counterpart | unreliable below expected count 5; pooled here |
| **Jensen-Shannon** | bounded in [0,1] and symmetric — the one to *rank* features by | no natural threshold of its own |
| **Wasserstein** | in the feature's own units; a domain expert can read it | scale-dependent, so not comparable across features |

A bug the tests caught: the Jensen-Shannon implementation used natural log and
PSI's zero-epsilon guard, which capped the distance at **0.83** rather than 1.0
while the docstring claimed `[0, 1]`. Every threshold derived from that bound
would have been 20% off. JS needs base-2 logs and needs no epsilon at all —
`0·log(0/q)` is zero by convention and the mixture in the denominator is never
zero where it matters.

---

## Prediction drift is the cheapest signal you have

It needs **no labels**. It is available the moment the model serves traffic
rather than weeks later when ground truth arrives — and in many systems ground
truth never arrives at all.

It is also the most direct evidence that input drift *matters*. Look at the
prediction-drift column in the headline table: it barely responds to
`harmless_covariate_drift` and reaches `high` for `harmful_covariate_drift`,
even though input drift is `high` for both. If the output distribution has not
moved, the model's behaviour has not changed whatever the inputs did.

**A better filter, not a perfect one, and CI proved the point.** The first
version of that test asserted `harmless == none`. It held locally on
scikit-learn 1.4 and failed on the runner's 1.7 with `medium`. Both runs are
right: the model puts about 2% of its importance on `noise`, so a three-sigma
shift in it does perturb the output a little, and how much depends on the
fitted trees. The test now asserts the ordering - stable ≤ harmless < harmful -
which is the claim that is actually true rather than a property of one library
version.

It cannot see concept drift either. Same inputs → same predictions → nothing to
detect, while the labels have changed underneath. Nothing label-free can catch
that, and being clear about it is part of the argument.

---

## Beyond distances

- **Schema drift outranks distribution drift.** A missing column is `high`
  immediately: a feature that has *disappeared* is not a feature that moved.
- **Out-of-range values get their own signal.** The binned measures see them
  only as mass in an end bin, which understates them — the model has genuinely
  never seen that input, and trees clamp it while linear models extrapolate.
- **New categories escalate, above a mass threshold.** Found the hard way: a
  Poisson count column infers as categorical, and a *single* observation of a
  value the training set happened not to contain raised a critical alert on day
  one of a 60-day study. One row in two thousand is a tail draw, not a schema
  break.
- **Feature importance escalates severity.** Permutation importance, not
  split-gain — gain-based importance is biased toward continuous and
  high-cardinality features, and it would rank `noise` above `region` for
  structural reasons. The whole "drift in an unimportant feature does not
  matter" argument rests on the ranking being trustworthy.
- **Severity is the maximum over features, not the average.** One critical
  feature drifting is a critical situation regardless of how calm the other
  twenty-nine are.

---

## AUC held and accuracy fell nine points

Worth its own section, because it nearly caused a wrong conclusion here.

Under `harmful_covariate_drift`, ROC-AUC moves by **0.005** and accuracy falls by
**0.094**. Both numbers are correct:

- **AUC measures ranking.** A correct model under pure covariate shift still
  ranks risky applicants above safe ones, so AUC barely moves.
- **Accuracy measures the deployed decision** at a fixed threshold. When the
  population shifts, the base rate shifts with it, and a threshold tuned on the
  old base rate is now the wrong threshold.

The first version of the evaluation judged harm on AUC alone and scored that
correct alarm as a **false** one. Tuning a monitor against an evaluation that
measures the wrong thing is how you tune it into uselessness.

The Brier score is reported for the same reason: a model can hold its accuracy
while its probabilities become badly calibrated, and every downstream threshold
tuned against the old calibration is then wrong.

---

## Why the data is synthetic

To show that drift and decay are different things, you have to change the input
distribution while holding P(y|x) fixed, and change P(y|x) while holding the
inputs fixed. **No real dataset lets you do that** — you cannot know which of
the two happened, which is exactly why the problem is hard in production.

Here the ground truth is known by construction, so the monitor's verdict can be
*scored* rather than admired. The `truth` column in the headline table comes
from the data generator, not from the monitor being evaluated.

---

## Deployment

**GitHub Pages**, published by `.github/workflows/pages.yml` on every push to
main. Free on public repositories, no server, nothing to keep running.

The dashboard is *generated* rather than checked in. A hand-committed HTML file
goes stale the first time the detector changes and nobody notices, because it
still renders perfectly.

## Running it on a schedule

`.github/workflows/scheduled-drift-check.yml` — daily cron, free on public
repos, no infrastructure.

**Currently switched off.** The data here is synthetic and seeded, so every daily
run reported the same drift. It last ran by hand on 27 December 2026. To run it
yourself in a fork, with Actions and Issues turned on:

```bash
gh workflow enable scheduled-drift-check.yml    # also turns the daily run back on
gh workflow run scheduled-drift-check.yml
gh workflow disable scheduled-drift-check.yml   # once the run has finished
```

Each run:

- Writes an HTML report and a JSON record as build artefacts.
- Puts the markdown summary in the job summary, so the verdict is visible from
  the Actions tab without downloading anything.
- Opens a GitHub issue on `medium` or `high`, and **comments on the open
  issue of the same severity** rather than opening a second one — a monitor that opens an issue per
  run buries the first, which is the one with the earliest evidence in it.
- `low` opens nothing. By construction `low` is about one feature in twenty
  tripping on noise.

---

## Limitations, stated plainly

- **The data is synthetic.** Deliberately, and argued for above — but it means
  the numbers here characterise the *method*, not any real population.
- **Concept drift is undetectable without labels.** Not a gap in this
  implementation; a property of the problem. The mitigations are proxy labels,
  delayed-label backfill, or a human review sample, and none are implemented.
- **Thresholds are global, not per-feature.** The maximum across features at
  each percentile. Per-feature thresholds would be more precise; a config file
  with 30 different PSI thresholds is one nobody reads.
- **No multivariate drift detection.** Every feature is tested independently, so
  a change in the *correlation* between two features with unchanged marginals is
  invisible. A domain classifier — train a model to distinguish reference from
  current, and read its AUC — is the standard answer and is not here.
- **No temporal model.** Each batch is judged against the reference in
  isolation. Real monitoring wants a trend: three consecutive `medium` days mean
  something different from one.
- **The retraining trigger is an exit code**, not a pipeline. Wiring it to an
  actual retrain needs the orchestration layer, which lives in a different
  repository.
- **`joblib.load` is `pickle.load`.** It executes arbitrary code. It is called
  here only on files this project wrote itself. Loading a model artefact from an
  untrusted source is remote code execution, not a deserialisation convenience.
- **Calibration costs a few seconds** per reference and is recomputed rather
  than cached.

## Roadmap

1. A domain classifier for multivariate drift — the one real gap in coverage.
2. Per-feature thresholds, with the config generated by `calibrate` rather than
   hand-written.
3. Temporal aggregation: alert on *sustained* drift rather than on a single
   batch.
4. Delayed-label backfill so performance decay can be joined to the drift report
   that preceded it, which is the only way to learn which drift actually
   mattered.
5. A drift history view built from the committed JSON records — `git log`
   already contains the time series.

## Licence

MIT.
