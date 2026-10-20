"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: Laptop test of bench4_cell.py with fake_vllm.py standing in for vLLM (no GPU, no Kaggle time): two
    settings run in order with two lane stages each, one that fails to start is recorded and skipped, a later
    one with the same failed KV format falls back to fp8, a setting's NCCL variables (fixed or picked by the
    setup cell) reach the server and an unset pick skips the setting, the
    results file is valid, and the decode rate read from /metrics matches the fake's known rate. Port 8000 must
    be free. Run: python3 test_bench4.py
SRP/DRY check: Pass - test only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = os.environ.get("ACC_DATA", "/Volumes/Samsung 9100 SSD/kaggle/arc2")


def main() -> int:
    src = (HERE / "bench4_cell.py").read_text()
    configs = [{"name": "A-fp8kv", "kv": "fp8", "stages": [(4, 3000), (8, 3000)], "min_left_s": 30},
               {"name": "X-broken", "kv": "broken", "stages": [(4, 3000)], "min_left_s": 30},
               {"name": "B-int4kv", "kv": "int4_per_token_head", "stages": [(4, 3000), (8, 3000)], "min_left_s": 30,
                "fresh_stages": True},
               {"name": "C-broken", "kv": "broken", "stages": [(4, 3000)], "min_left_s": 30, "fallback_kv": "fp8"},
               {"name": "Z-dies", "kv": "dies", "stages": [(4, 3000), (8, 3000)], "min_left_s": 30},
               {"name": "N-nccl", "kv": "fp8", "stages": [(4, 3000)], "min_left_s": 30, "env_var": "NCCL_BEST"},
               {"name": "M-unset", "kv": "fp8", "stages": [(4, 3000)], "min_left_s": 30, "env_var": "NO_SUCH_BEST"}]
    src = src.replace("__CAP_MIN__", "12").replace("__CONFIGS__", repr(configs)).replace("__WINDOW_S__", "6")
    with tempfile.TemporaryDirectory() as d:
        os.environ["BENCH4_WORK"] = d
        os.environ["BENCH4_FAKE_SERVER_CMD"] = f"{sys.executable} {HERE / 'fake_vllm.py'}"
        g = {"__name__": "nb", "RUN_START_TS": time.time(), "ARC_DATA": DATA, "MODEL_DIR": "/nonexistent",
             "NCCL_BEST": {"NCCL_SHM_USE_CUDA_MEMCPY": "1"}}
        t0 = time.time()
        exec(compile(src, "bench4_cell.py", "exec"), g)
        res = json.loads((Path(d) / "bench4.json").read_text())
        names = [c["name"] for c in res["configs"]]
        assert names == ["A-fp8kv", "X-broken", "B-int4kv", "C-broken-fallback-fp8", "Z-dies", "N-nccl",
                         "M-unset"], names
        a, x, b, c, z, n, m = res["configs"]
        # a setting's NCCL variables reach the server; an unset NCCL_BEST skips the setting instead of running it
        assert n["env"] == {"NCCL_SHM_USE_CUDA_MEMCPY": "1"} and n["stages"][0].get("decode_tok_s"), n
        assert "ENV NCCL_SHM_USE_CUDA_MEMCPY=1" in (Path(d) / "vllm_N-nccl.log").read_text()
        assert "ENV NCCL_SHM_USE_CUDA_MEMCPY=None" in (Path(d) / "vllm_A-fp8kv.log").read_text()
        assert "not set" in m.get("skipped", "") and not m["stages"], m
        assert len(z["stages"]) == 1 and z["stages"][0].get("skipped") == "server died", z
        assert c["kv"] == "fp8" and c["stages"] and c["stages"][0].get("decode_tok_s"), c
        assert x.get("error") == "server did not come up" and any("fake failure" in l for l in x["log_tail"]), x
        for c, pool in ((a, 1_000_000), (b, 2_000_000)):
            assert c["kv_cache_size_tokens"] == pool, c
            assert [s["lanes"] for s in c["stages"]] == [4, 8], c["stages"]
            for s in c["stages"]:
                # fake: 5 steps/s per open stream, 4 tokens per step, so 20 tok/s per lane
                assert abs(s["decode_tok_s_per_lane"] - 20) < 3, s
                assert abs(s["mtp_accept_len"] - 4.0) < 0.05 and abs(s["ms_per_step"] - 200) < 20, s
        print(json.dumps(res, indent=1)[:1500])
        print(f"PASS test_bench4 ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
