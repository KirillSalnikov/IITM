"""One paired measurement on a real intermediate host-backed chart packet."""
import filecmp
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from run import write


class PipelineTrial:
    def __init__(self, output, exe, order, sector, first, state):
        self.output = output
        self.report = output / "chart-pipeline.json"
        self.state = state
        self.first = first
        self.binary = hashlib.sha256(exe.read_bytes()).hexdigest()
        self.details = dict(binary=self.binary, order=order, sector=sector, start=first)
        self.enabled = False
        self.pending = True
        if self.report.exists():
            previous = json.loads(self.report.read_text())
            if previous.get("binary") == self.binary:
                self.enabled = previous.get("enabled") is True
                self.pending = False

    def can_measure(self, plan, n, end):
        # Only the first packet of an order still has an independent immutable
        # input in the previous directory. Never benchmark a final projection.
        free = shutil.disk_usage(self.output).free
        reserve = plan.get("disk_reserve_gib", 0) * 2**30
        return (self.pending and not self.state.exists() and self.first > 0
                and self.first + 8 <= end and self.first + 8 < plan["nr"]
                and free > reserve + 16*n*n + 2**21)

    def disable(self, reason):
        write(self.report, dict(self.details, enabled=False, reason=reason))

    def measure(self, command, env, reference_log, seconds):
        # The synchronous packet is already valid and remains authoritative.
        # A failed candidate cannot replace the production checkpoint.
        if env.get("IITM_BULLET_FACTORED") != "1":
            self.disable("dense fallback")
            return
        with tempfile.TemporaryDirectory(prefix="pipeline-", dir=self.output) as tmp:
            candidate = command.copy()
            candidate[-3] = Path(tmp)
            start = time.monotonic()
            result = subprocess.run(candidate, env=dict(env, IITM_CHART_PIPELINE="1"),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            elapsed = time.monotonic() - start
            (self.output / "chart-pipeline.log").write_bytes(result.stdout)
            self.details.update(fixed_seconds=seconds, pipeline_seconds=elapsed, exit_code=result.returncode)
            if result.returncode or b"pipeline=1" not in result.stdout:
                self.disable("pipeline failed or unavailable")
                return
            other = Path(tmp) / self.state.name
            if not other.is_file() or not filecmp.cmp(self.state, other, shallow=False):
                self.disable("different checkpoint")
                return
            def interior(text):
                layers = re.findall(rb"layer (\d+)/\d+ seconds (\S+)", text)
                if [int(i) for i, t in layers] != list(range(self.first + 1, self.first + 9)):
                    return None
                return sum(float(t) for i, t in layers[1:-1])

            old, new = interior(reference_log), interior(result.stdout)
            if not old or not new:
                self.disable("missing layer timings")
                return
            # Include startup and serialization, and reject a favorable disk
            # cache effect if the inner six layers have not improved.
            enabled = elapsed < seconds and new < .97 * old
            write(self.report, dict(self.details, identical=True, enabled=enabled,
                                    fixed_inner_seconds=old, pipeline_inner_seconds=new))
