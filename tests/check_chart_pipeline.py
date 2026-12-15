"""Check trial decisions without CUDA and optionally replay an actual GPU chart."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "experiments/radial_order"))
sys.path.insert(0,str(ROOT / "scripts"))
from chart_pipeline import PipelineTrial


def test_decisions():
    def timings(t):
        return "".join(f"s1p0 layer {i}/2100 seconds {t}\n" for i in range(1251,1259)).encode()

    for mode in ("good", "mismatch", "failed", "slow", "unavailable", "startup"):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            state = folder / "s1p0.state"
            trial = PipelineTrial(folder, Path(__file__), 460, 1, 1250, state)
            assert trial.can_measure({"nr": 2100}, 100, 1258)
            state.write_bytes(b"reference")
            assert not trial.can_measure({"nr": 2100}, 100, 1258)

            def candidate(cmd, env, **kwargs):
                assert env["IITM_CHART_PIPELINE"] == "1"
                target = Path(cmd[-3]) / state.name
                assert target != state
                target.write_bytes(b"altered" if mode == "mismatch" else b"reference")
                log = b"" if mode == "unavailable" else b"pipeline=1\n"
                return subprocess.CompletedProcess(cmd, int(mode == "failed"),
                                                   log + timings(2.1 if mode == "slow" else 1.5))

            with patch.object(subprocess,"run",side_effect=candidate):
                trial.measure(["solver",folder,"1258","midpoint"], {"IITM_BULLET_FACTORED":"1"},
                              timings(2.), 0. if mode == "startup" else 16.)
            resumed = PipelineTrial(folder,Path(__file__),460,1,1258,state)
            assert not resumed.pending and resumed.enabled == (mode == "good")
            if resumed.enabled:
                assert json.loads(trial.report.read_text())["identical"]
                resumed.disable("runtime failure")
                assert not PipelineTrial(folder,Path(__file__),460,1,1258,state).enabled
            assert state.read_bytes() == b"reference"
    print("Transfer selection, failure handling and restart passed.")


def test_cuda():
    exe = Path(os.environ.get("IITM_TEST_BIN", ROOT / "build")) / "iitm_hex_cuda"
    env = dict(os.environ, IITM_HEX_SHAPE="bullet", IITM_FAST_LAYERS="1",
               IITM_BULLET_MMAX="40", IITM_CUDA_CHART="1", IITM_CHART_PROJECT="44",
               IITM_CHART_TILE="4096", IITM_CHECKPOINT_EVERY="384", IITM_CHART_SAVE_EVERY="0",
               IITM_CHART_FINISH="fp32", IITM_CHART_LOG="1", IITM_BULLET_FACTORED="1",
               IITM_CHART_HOST_FROM="1", IITM_CHART_ORTHO="16", IITM_BULLET_ORTHO="16")
    env.pop("IITM_CHART_FROM", None)
    with tempfile.TemporaryDirectory() as work:
        paths = [Path(work)/name for name in ("sync","async")]
        for stop in (53,384):
            for flag, folder in enumerate(paths):
                cmd = [exe,"20","1.3116","2.0210779381872377","74","384","256",
                       "2","0","cuda",folder,str(stop),"midpoint"]
                result = subprocess.run(cmd, env=dict(env,IITM_CHART_PIPELINE=str(flag)),
                                        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                if result.returncode or f"host=1 pipeline={flag}" not in result.stdout:
                    raise RuntimeError(result.stdout[-1500:])
            name = "s2p0.state" if stop < 384 else "s2p0.bin"
            assert (paths[0]/name).read_bytes() == (paths[1]/name).read_bytes()
            print(f"Identical GPU outputs at layer {stop} ({name})")


if __name__ == "__main__":
    test_decisions()
    if "--cuda" in sys.argv:
        test_cuda()
