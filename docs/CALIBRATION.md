# Why the PSI thresholds you were given are wrong

A short piece on one number, because that number appears in almost every drift
monitor and almost nobody has checked it.

---

## The claim you have read

> PSI < 0.10 — no significant change
> 0.10 ≤ PSI < 0.25 — moderate change, investigate
> PSI ≥ 0.25 — significant change, act

These come from credit-risk scorecard practice, where they were reasonable rules
of thumb for a particular kind of model scored on a particular volume of
applications. They have since been copied into blog posts, into libraries, and
into production monitors, and along the way they acquired the status of
constants.

They are not constants. PSI is a **sample statistic**, and every sample statistic
has a sampling distribution.

---

## What that means concretely

Take one distribution. Split it. Compute PSI between the two halves. Nothing has
drifted — by construction, both halves came from the same population — so a
"drift measure" should return roughly zero.

It does not.

```
$ python -m monitor.cli calibrate

 batch_size  psi_median  psi_p95  psi_p99  psi_max   js_p99  folklore_0_10_fires  folklore_0_25_fires
        200    0.045012 0.090936 0.114306 0.137090 0.118642                 0.03                  0.0
        500    0.016447 0.034170 0.039019 0.051283 0.069718                 0.00                  0.0
       1000    0.007951 0.017307 0.022162 0.028576 0.052591                 0.00                  0.0
       5000    0.001651 0.003209 0.004241 0.005052 0.023021                 0.00                  0.0
```

Read the `psi_p99` column top to bottom. It falls from **0.114 to 0.0042** — a
factor of 27 — and the only thing that changed is how many rows are in the batch.

`folklore_0_10_fires` is the fraction of these no-drift batches that a fixed
threshold of 0.10 would have flagged. At a 200-row batch it is **3%**. Every one
of those is a false alarm on data that did not move.

---

## Why it happens

PSI sums `(current − reference) × ln(current / reference)` across bins. The
difference in each bin has a sampling error that scales roughly as `1/√n`, and
because the sum is of a squared-ish quantity, the expected PSI under the null
scales roughly as `k / n` — bins over batch size.

Two consequences follow directly, and both are testable:

- **Smaller batches give larger PSI**, with nothing drifting.
  (`test_smaller_batches_produce_larger_psi_under_the_null`)
- **More bins give larger PSI**, with nothing drifting.
  (`test_more_bins_produce_larger_psi_under_the_null`)

So "PSI > 0.10" is not one test. It is a *different* test at every batch size and
every bin count — strict on large batches, hair-trigger on small ones — and
nothing about the threshold tells you which you have.

---

## The fix, part one: measure the null

Resample the reference against itself, several hundred times, **at the batch size
you actually score at**. That gives the distribution of PSI when nothing has
happened. Put the threshold at a percentile of it.

```python
null = null_distribution(values, edges, batch_size=2000, iterations=200)
threshold = null.percentile("psi", 99)
```

Now "above threshold" means *"larger than 99% of what pure sampling noise
produces here"*, which is a statement about drift rather than about tradition.

Sampling is **with replacement**, because the batch you score in production is a
fresh draw from the population, not a partition of your reference. Sampling
without replacement understates the variance and gives you a threshold that is
too tight.

---

## The fix, part two: and then a floor

Calibration alone produced a monitor that was correct and useless.

With a 5,000-row reference and 2,000-row batches, the measured 99.9th percentile
of PSI is about **0.015**. Every real shift, however trivial, clears that. The
severity ladder collapsed: everything was `high`, so `high` meant nothing.

The problem is that the calibrated threshold answers one question —

> *is this larger than noise?*

— and an operator needs the answer to two:

> *is this larger than noise, **and do I care**?*

Statistical significance is not practical significance. On a large enough
reference, statistical significance is nearly free.

So the threshold is:

```python
threshold = max(measured_percentile, practical_floor)
```

with the floors declared in `config/config.yaml` and the cost of each written
next to it. Both halves are required, and conflating them is a large part of why
monitors get muted.

---

## Do this on top of it, not instead of it

Calibration fixes the threshold for **one** feature. It does nothing about the
fact that you are testing thirty of them.

At α = 0.05 across 30 features, about 1.5 will be "significant" per run with no
drift at all. Daily, that is ten false alarms a fortnight. Benjamini-Hochberg
false-discovery control handles that, and it is a separate mechanism from
anything on this page — see `benjamini_hochberg` in `monitor/stats/tests.py`.

---

## What to take away

1. **Never use a distance threshold you have not measured on your own data at
   your own batch size.** Not PSI, not KL, not Jensen-Shannon.
2. **A threshold has two jobs.** Above the noise floor, and above the level you
   would act on. They are different numbers and both are needed.
3. **Report the batch size next to any drift number.** "PSI 0.12" is not
   interpretable without it, and a monitor whose batch size varies day to day is
   silently changing its own sensitivity.
4. **The same argument applies to any statistic** with a sampling distribution,
   which is all of them. PSI is just the one with the most confident folklore
   attached.
