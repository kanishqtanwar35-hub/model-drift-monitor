"""Command line entry point.

    python -m monitor.cli demo                 train, capture, check every scenario
    python -m monitor.cli experiment           drift vs decay, and the boiling frog
    python -m monitor.cli calibrate            what "no drift" actually looks like
    python -m monitor.cli capture   --data ... freeze a reference profile
    python -m monitor.cli check     --data ... score a batch against it

`check` exits 0 / 1 / 2 by severity, so it drops straight into a cron job or a
CI gate without a wrapper script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ARTEFACTS = Path("artifacts")


def _stdout_utf8() -> None:
    # The Windows console defaults to cp1252 and mangles the arrows and dashes
    # in these reports. One line here beats stripping punctuation everywhere.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------

def cmd_demo(args) -> int:
    from monitor.data import SCENARIOS, production_batch, training_set
    from monitor.detect.calibrate import calibrate
    from monitor.detect.detector import DriftDetector
    from monitor.experiments import _verdict
    from monitor.model import evaluate, save, train
    from monitor.report.index import write_index
    from monitor.report.render import to_html, to_json
    from monitor.stats.reference import capture

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("training the model being monitored...")
    frame = training_set(n=args.train_rows)
    model = train(frame)
    save(model, out / "model.joblib")
    print("  importance: " + ", ".join(
        f"{k}={v:.2f}" for k, v in
        sorted(model.importance.items(), key=lambda kv: -kv[1])
    ))

    print("capturing the reference profile...")
    reference = capture(frame.drop(columns=["default"]),
                        metadata={"rows": len(frame), "source": "training_set"})
    reference.save(out / "reference.json")
    reference_predictions = pd.Series(model.predict_proba(frame))
    print(f"  {len(reference)} features, {reference.rows:,} rows -> "
          f"{out / 'reference.json'}")

    print(f"calibrating thresholds at a batch size of {args.batch_rows}...")
    thresholds = calibrate(reference, batch_size=args.batch_rows, iterations=150)
    for measure, levels in thresholds.items():
        print("  " + measure + ": " + ", ".join(
            f"{level}={value:.4f}" for level, value in levels.items()))

    detector = DriftDetector(reference, importance=model.importance,
                             psi_thresholds=thresholds["psi"],
                             js_thresholds=thresholds["jensen_shannon"])

    holdout = production_batch("stable", n=2000, seed=99991)
    baseline = evaluate(model, holdout)
    print(f"\nheld-out baseline: roc_auc {baseline['roc_auc']:.3f}  "
          f"accuracy {baseline['accuracy']:.3f}\n")

    print(f"{'scenario':<26} {'drift':<8} {'pred':<8} "
          f"{'auc':>7} {'d_auc':>7} {'d_acc':>7}")
    print("-" * 68)

    worst = 0
    entries = []
    for scenario in SCENARIOS:
        batch = production_batch(scenario.name, n=args.batch_rows)
        performance = evaluate(model, batch)
        report = detector.detect(
            batch.drop(columns=["default"]),
            predictions=pd.Series(model.predict_proba(batch)),
            reference_predictions=reference_predictions,
            performance=performance,
        )
        worst = max(worst, report.exit_code)

        to_html(report, out / f"report_{scenario.name}.html",
                title=f"Drift report — {scenario.name}",
                subtitle=scenario.description)
        to_json(report, out / f"report_{scenario.name}.json")

        prediction = (report.prediction_drift.severity
                      if report.prediction_drift else "n/a")
        entries.append({
            "scenario": scenario.name,
            "input_drift": report.severity,
            "prediction_drift": prediction,
            "auc_delta": f"{performance['roc_auc'] - baseline['roc_auc']:+.3f}",
            "accuracy_delta": f"{performance['accuracy'] - baseline['accuracy']:+.3f}",
            # The same scoring the experiment uses, so the dashboard and the
            # README cannot disagree about whether an alarm was correct.
            "monitor_was": _verdict(
                report.severity,
                performance["roc_auc"] - baseline["roc_auc"],
                performance["accuracy"] - baseline["accuracy"],
            ),
        })
        print(f"{scenario.name:<26} {report.severity:<8} {prediction:<8} "
              f"{performance['roc_auc']:>7.3f} "
              f"{performance['roc_auc'] - baseline['roc_auc']:>+7.3f} "
              f"{performance['accuracy'] - baseline['accuracy']:>+7.3f}")

    write_index(entries, out / "index.html", extra_links=[
        ("The drift-vs-decay experiment in full",
         "https://github.com/kanishqtanwar35-hub/model-drift-monitor#the-result"),
        ("Why the PSI thresholds everyone uses are wrong",
         "https://github.com/kanishqtanwar35-hub/model-drift-monitor/blob/main/docs/CALIBRATION.md"),
        ("Source", "https://github.com/kanishqtanwar35-hub/model-drift-monitor"),
    ])

    print(f"\nHTML reports and index.html written to {out}/")
    print("The two rows worth reading are harmless_covariate_drift "
          "(alarm, no harm) and concept_drift (harm, no alarm).")
    return 0


# ---------------------------------------------------------------------------
# experiment
# ---------------------------------------------------------------------------

def cmd_experiment(args) -> int:
    from monitor.experiments import (
        boiling_frog,
        drift_vs_decay,
        format_table,
        markdown_table,
    )

    print("=" * 78)
    print("EXPERIMENT 1 — drift is not decay")
    print("=" * 78)
    decay = drift_vs_decay(batch_rows=args.batch_rows)
    print(format_table(decay))
    print()
    print("  FALSE ALARM: severe input drift, no effect on the model.")
    print("  MISSED IT  : no input drift at all, and the model fell over.")
    print("  Input drift monitoring is a leading indicator of one failure mode,")
    print("  not a proxy for model health.")

    print()
    print("=" * 78)
    print("EXPERIMENT 2 — a sliding reference cannot see gradual drift")
    print("=" * 78)
    frog = boiling_frog(days=args.days, batch_rows=args.batch_rows)
    print(format_table(frog.iloc[::max(1, args.days // 10)]))

    alerted = frog[frog.frozen_reference.isin(["medium", "high"])]
    sliding_alerted = frog[frog.sliding_reference.isin(["medium", "high"])]
    print()
    print(f"  frozen reference : first alert on day "
          f"{int(alerted.day.min()) if len(alerted) else 'never'}")
    print(f"  sliding reference: first alert on day "
          f"{int(sliding_alerted.day.min()) if len(sliding_alerted) else 'never'}")
    print(f"  accuracy over the period: "
          f"{frog.accuracy_delta.iloc[0]:+.3f} -> {frog.accuracy_delta.iloc[-1]:+.3f}")

    if args.markdown:
        Path(args.markdown).write_text(
            "## Experiment 1 — drift is not decay\n\n"
            + markdown_table(decay)
            + "\n\n## Experiment 2 — the boiling frog\n\n"
            + markdown_table(frog) + "\n",
            encoding="utf-8", newline="\n",
        )
        print(f"\nwrote {args.markdown}")
    return 0


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------

def cmd_calibrate(args) -> int:
    from monitor.data import training_set
    from monitor.detect.calibrate import calibrate, sensitivity_table
    from monitor.stats.reference import ReferenceProfile, capture

    if args.reference:
        reference = ReferenceProfile.load(args.reference)
    else:
        reference = capture(training_set(n=args.train_rows).drop(columns=["default"]))

    print("PSI under the null hypothesis — two samples from the SAME "
          "distribution.\n")
    table = sensitivity_table(reference, iterations=args.iterations)
    print(table.to_string(index=False))
    print()
    print("Read the psi_p99 column. If a fixed threshold of 0.10 were a fixed")
    print("test, it would be constant. It is not, so 'PSI > 0.10' means")
    print("something different at every batch size.")
    print()
    print("The folklore_* columns are the fraction of NO-DRIFT batches that a")
    print("fixed threshold would have flagged. Every one of those is a false")
    print("alarm on data that did not move.")
    print()

    thresholds = calibrate(reference, batch_size=args.batch_rows,
                           iterations=args.iterations)
    print(f"Calibrated thresholds at a batch size of {args.batch_rows}:")
    for measure, levels in thresholds.items():
        print("  " + measure + ": " + ", ".join(
            f"{level}={value:.4f}" for level, value in levels.items()))
    print()
    print("These are max(measured percentile, practical floor). The measured")
    print("half answers 'is this more than noise'; the floor answers 'do I")
    print("care'. An alert needs both.")
    return 0


# ---------------------------------------------------------------------------
# capture / check
# ---------------------------------------------------------------------------

def cmd_capture(args) -> int:
    from monitor.settings import load as load_settings
    from monitor.stats.reference import capture

    settings = load_settings(args.config)
    frame = pd.read_csv(args.data)
    if args.label and args.label in frame.columns:
        frame = frame.drop(columns=[args.label])

    bins = args.bins if args.bins is not None else settings["reference"]["bins"]
    reference = capture(frame, bins=bins,
                        sample_size=settings["reference"]["sample_size"],
                        metadata={"source": str(args.data), "rows": len(frame)})
    reference.save(args.out)
    print(f"captured {len(reference)} features from {len(frame):,} rows "
          f"-> {args.out}")
    print("Commit this next to the model. A reference profile that is not "
          "versioned with the model it describes will drift out of step with "
          "it, and nobody will notice.")
    return 0


def cmd_check(args) -> int:
    from monitor.detect.detector import DriftDetector
    from monitor.report.render import to_html, to_json, to_markdown
    from monitor.settings import load as load_settings
    from monitor.stats.reference import ReferenceProfile

    settings = load_settings(args.config)
    reference = ReferenceProfile.load(args.reference)
    frame = pd.read_csv(args.data)
    if args.label and args.label in frame.columns:
        frame = frame.drop(columns=[args.label])

    detector = DriftDetector(
        reference,
        psi_thresholds=settings["thresholds"]["psi"],
        js_thresholds=settings["thresholds"]["jensen_shannon"],
        # An explicit --alpha wins over the config file, which wins over the
        # default. Any other precedence order makes a command-line flag that
        # silently does nothing.
        alpha=args.alpha if args.alpha is not None
        else settings["detection"]["alpha"],
        min_rows=settings["detection"]["min_rows"],
        new_category_mass=settings["detection"]["new_category_mass"],
    )
    report = detector.detect(frame)

    print(to_markdown(report))
    if args.html:
        to_html(report, args.html, subtitle=str(args.data))
        print(f"\nwrote {args.html}")
    if args.json:
        to_json(report, args.json)
        print(f"wrote {args.json}")

    # 0 clean, 1 investigate, 2 act. Cron and CI both understand exit codes,
    # which is a lower-friction integration than any webhook.
    return report.exit_code


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    _stdout_utf8()

    parser = argparse.ArgumentParser(prog="monitor",
                                     description="model drift monitor")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="train, capture, and check every scenario")
    demo.add_argument("--out", default=str(ARTEFACTS))
    demo.add_argument("--train-rows", type=int, default=8000)
    demo.add_argument("--batch-rows", type=int, default=2000)
    demo.set_defaults(func=cmd_demo)

    experiment = sub.add_parser("experiment",
                                help="drift vs decay, and the boiling frog")
    experiment.add_argument("--batch-rows", type=int, default=2000)
    experiment.add_argument("--days", type=int, default=60)
    experiment.add_argument("--markdown", default=None,
                            help="also write the tables to this file")
    experiment.set_defaults(func=cmd_experiment)

    cal = sub.add_parser("calibrate", help="measure what no-drift looks like")
    cal.add_argument("--reference", default=None)
    cal.add_argument("--train-rows", type=int, default=8000)
    cal.add_argument("--batch-rows", type=int, default=2000)
    cal.add_argument("--iterations", type=int, default=200)
    cal.set_defaults(func=cmd_calibrate)

    cap = sub.add_parser("capture", help="freeze a reference profile from a CSV")
    cap.add_argument("--data", required=True)
    cap.add_argument("--out", default="artifacts/reference.json")
    cap.add_argument("--label", default="default")
    cap.add_argument("--bins", type=int, default=None)
    cap.add_argument("--config", default=None,
                     help="defaults to config/config.yaml when present")
    cap.set_defaults(func=cmd_capture)

    check = sub.add_parser("check", help="score a CSV against a reference")
    check.add_argument("--data", required=True)
    check.add_argument("--reference", default="artifacts/reference.json")
    check.add_argument("--label", default="default")
    check.add_argument("--alpha", type=float, default=None)
    check.add_argument("--config", default=None,
                       help="defaults to config/config.yaml when present")
    check.add_argument("--html", default=None)
    check.add_argument("--json", default=None)
    check.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
