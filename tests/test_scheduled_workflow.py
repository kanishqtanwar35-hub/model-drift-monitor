"""The scheduled check must not open a new issue for drift already reported.

Runs the script inside the workflow file itself, against a pretend GitHub.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).parents[1] / ".github/workflows/scheduled-drift-check.yml"

PRETEND_GITHUB = """
const RealDate = Date;
const issues = [], comments = [];
const github = { rest: { issues: {
  listForRepo: async ({ state, labels }) => ({ data: issues.filter(i =>
    i.state === state && labels.split(',').every(l => i.labels.includes(l))) }),
  create: async ({ title, labels }) => {
    issues.push({ number: issues.length + 1, title, labels, state: 'open' }); },
  createComment: async ({ issue_number }) => { comments.push(issue_number); },
} } };
const context = { repo: { owner: 'o', repo: 'r' } };
const require = () => ({ readFileSync: () => 'report' });
const run = async (day, severity, script) => {
  globalThis.Date = class extends RealDate { constructor() { super(day); } };
  const body = script.replaceAll('${{ steps.check.outputs.severity }}', severity);
  await new (async () => {}).constructor('github', 'context', 'require', body)(github, context, require);
};
(async () => {
  const { script, runs } = JSON.parse(process.argv[1]);
  for (const [day, severity, closeFirst] of runs) {
    if (closeFirst) issues.forEach(i => { i.state = 'closed'; });
    await run(day, severity, script);
  }
  console.log(JSON.stringify({ opened: issues.length, comments }));
})();
"""


def run_alerts(*runs):
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["check"]["steps"]
    script = next(s for s in steps if "github-script" in s.get("uses", ""))["with"]["script"]
    result = subprocess.run(
        ["node", "-e", PRETEND_GITHUB, json.dumps({"script": script, "runs": runs})],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def test_next_day_comments_on_the_open_issue():
    result = run_alerts(["2026-10-19", "high"], ["2026-10-20", "high"])
    assert result == {"opened": 1, "comments": [1]}


def test_worse_drift_opens_its_own_issue():
    result = run_alerts(["2026-10-19", "medium"], ["2026-10-20", "high"])
    assert result == {"opened": 2, "comments": []}


def test_drift_after_the_issue_was_closed_opens_a_new_one():
    result = run_alerts(["2026-10-19", "high"], ["2026-10-20", "high", True])
    assert result == {"opened": 2, "comments": []}
