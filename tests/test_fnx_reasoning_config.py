"""Opt-in --reasoning-config for farm boxes (10-29): fnx_boot.fnx_server_argv(reasoning_config=True) adds the Kaggle
s56 / r64 stacks' forced stop sentence, fnx_acc turns it on with FNX_ACC_REASONING_CONFIG=1, and every server argv
built without it is unchanged."""
import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "flashnext_vllm/jobs"
sys.path.insert(0, str(JOBS / "fnx_s48_kaggle"))
import s56k_config  # noqa: E402

# the server_start argv of Son's r64 bundle build log (r64_overlay_build_run.log lines 40/42/49/50), as one JSON string
R64_LOG = ('{"reasoning_parser": "qwen3", "reasoning_start_str": "<think>", "reasoning_end_str": '
           '"\\n\\nI must stop thinking now and give my final answer.\\n</think>"}')
EXTRA = ["--mamba-ssm-cache-dtype", "float32", "--max-logprobs", "64"]


@pytest.fixture(scope="module")
def fb(tmp_path_factory):
    """fnx_boot as a box imports it: its siblings on JOB_DIR, and its working dirs (made at import) under tmp."""
    tmp = tmp_path_factory.mktemp("fnx_boot")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JOB_DIR", str(ROOT / "flashnext_vllm/arc2vllm"))
        mp.setenv("OUT_DIR", str(tmp / "out"))
        mp.setenv("TMP_DIR", str(tmp / "tmp"))
        mp.syspath_prepend(str(JOBS / "fnx_boot"))
        sys.modules.pop("fnx_boot", None)
        yield importlib.import_module("fnx_boot")
    sys.modules.pop("fnx_boot", None)


def farm_argv(fb, **kw):
    """fnx_acc's call on a farm box (TP1: dp=1, 48 lanes, 98k context, fp8 KV) with an arm's extra flags."""
    return [str(x) for x in fb.fnx_server_argv("/m", 8043, 48, 8192, 0.92, [1, 2, 4, 8], "fp8_e4m3",
                                               extra_args=EXTRA, dp=1, max_len=98304, **kw)]


def test_default_argv_is_unchanged(fb):
    off = farm_argv(fb)
    assert off == farm_argv(fb, reasoning_config=False)
    assert "--reasoning-config" not in off and off.count("--reasoning-parser") == 1
    assert off[-len(EXTRA):] == EXTRA


def test_opt_in_adds_the_kaggle_config_before_the_arm_flags(fb):
    off, on = farm_argv(fb), farm_argv(fb, reasoning_config=True)
    assert on == off[:-len(EXTRA)] + ["--reasoning-config", R64_LOG] + EXTRA
    assert json.loads(R64_LOG) == fb.REASONING_CONFIG == s56k_config.REASONING_CONFIG


def test_fnx_acc_switch_and_bundle():
    src = (JOBS / "fnx_acc/fnx_acc.py").read_text()
    assert 'reasoning = os.environ.get("FNX_ACC_REASONING_CONFIG") == "1"' in src
    assert "reasoning_config=reasoning)" in src
    assert '"--reasoning-config" in arm_extra + server_args' in src, "refuses a second config via FNX_ACC_SERVER_ARGS"
    sys.path.insert(0, str(JOBS / "fnx_acc"))
    import make_job  # noqa: E402
    assert make_job.FILES["fnx_boot.py"] == JOBS / "fnx_boot/fnx_boot.py", "the box bundle ships this fnx_boot"
