#!/bin/bash
# Author: Claude Opus 5.5 (Dr. Opus), 13-October-2026.
# PURPOSE: Correctness smoke test of the trimmed MTP draft head (draft_vocab_trim.py) on Jethro, TP=1. It serves the
#   official FP8 27B with MTP k=6 and use_local_argmax_reduction twice, once with the full draft head (A) and once
#   with the 16k-row head (B). The same greedy prompts go to each. Greedy speculative decoding must reproduce the
#   target's own greedy output, so A and B should match token for token; B's acceptance should be about A's.
#   A correctness check, not a speed test (the Boss, 12-Oct: Jethro does accuracy checks).
# Output: ~/arc2/opus-acc/runs/trim-smoke/{A,B}.json and server logs. Stop: docker rm -f opus-trim-smoke
set -u
H=$HOME/arc2/opus-acc
OUT=$H/runs/trim-smoke
mkdir -p "$OUT" "$H/trim"
echo "import draft_vocab_trim; draft_vocab_trim.install()" > "$H/trim/arc2_draft_trim.pth"
SNAP=$(ls -d $HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/* | head -1)
SNAP=${SNAP#$HOME/.cache/huggingface/}
SP=/usr/local/lib/python3.12/dist-packages
SPEC='{"method":"qwen3_5_mtp","num_speculative_tokens":6,"attention_backend":"TRITON_ATTN","use_local_argmax_reduction":true}'

serve() {  # $1 = A|B
  docker rm -f opus-trim-smoke >/dev/null 2>&1
  local extra=()
  if [ "$1" = "B" ]; then
    extra=(-v "$H/code/draft_vocab_trim.py:$SP/draft_vocab_trim.py:ro"
           -v "$H/trim/arc2_draft_trim.pth:$SP/arc2_draft_trim.pth:ro"
           -v "$H/draft_vocab_16k.json:/trim/draft_vocab_16k.json:ro"
           -e ARC2_DRAFT_VOCAB=/trim/draft_vocab_16k.json)
  fi
  docker run -d --name opus-trim-smoke --gpus all --ipc=host "${extra[@]}" \
    -v $HOME/.cache/huggingface:/hfc:ro -p 127.0.0.1:8014:8000 \
    --entrypoint vllm vllm/vllm-openai:qwen38-flash-next-pinned \
    serve /hfc/$SNAP --served-model-name qwen3.8-27b --port 8000 --max-model-len 16384 --max-num-seqs 8 \
    --gpu-memory-utilization 0.55 --seed 0 --limit-mm-per-prompt '{"image":0,"video":0}' --kv-cache-dtype fp8 \
    --attention-backend TRITON_ATTN --no-enable-prefix-caching --speculative-config "$SPEC" >/dev/null
  for i in $(seq 1 90); do curl -sf http://127.0.0.1:8014/v1/models >/dev/null && return 0; sleep 10;
    docker inspect -f '{{.State.Running}}' opus-trim-smoke 2>/dev/null | grep -q true || break; done
  echo "server $1 failed"; docker logs --tail 60 opus-trim-smoke > "$OUT/server_$1_fail.log" 2>&1; return 1
}

run() {  # $1 = A|B
  python3 - "$1" "$OUT" <<'EOF'
import json, sys, time, urllib.request
tag, out = sys.argv[1], sys.argv[2]
B = "http://127.0.0.1:8014"
prompts = [
    "Explain step by step how to find the largest connected region of one colour in a 10x10 grid of digits 0-9.",
    "Grid A:\n0 0 1\n0 1 0\n1 0 0\nGrid B is grid A mirrored left to right. Write grid B, then say what changed.",
    "Write a Python function transform(grid) that rotates a list-of-lists grid 90 degrees clockwise, with a test.",
    "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Think it through, then answer.",
    "List the colours of a rainbow in order and give one fact about each.",
    "In ARC puzzles, what does it mean for a rule to be 'object-centric'? Give two examples with small grids.",
]
def metrics():
    t = urllib.request.urlopen(B + "/metrics", timeout=10).read().decode()
    m = {}
    for line in t.splitlines():
        if line.startswith("#"): continue
        name = line.split("{")[0].split(" ")[0]
        if "spec_decode" in name and name.endswith("_total"):
            m[name] = m.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return m
m0 = metrics(); res = []; t0 = time.time()
for p in prompts:
    body = json.dumps({"model": "qwen3.8-27b", "prompt": p, "max_tokens": 400, "temperature": 0, "seed": 0}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(B + "/v1/completions", data=body,
                  headers={"Content-Type": "application/json"}), timeout=1800))
    res.append(r["choices"][0]["text"])
m1 = metrics()
d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
drafts = next((v for k, v in d.items() if k.endswith("num_drafts_total")), 0)
acc = next((v for k, v in d.items() if k.endswith("num_accepted_tokens_total")), 0)
json.dump({"tag": tag, "wall_s": time.time() - t0, "outputs": res, "spec": d,
           "accept_len": (1 + acc / drafts) if drafts else None}, open(f"{out}/{tag}.json", "w"), indent=1)
print(tag, "wall", round(time.time() - t0, 1), "accept_len", (1 + acc / drafts) if drafts else None)
EOF
}

for tag in A B; do
  serve $tag || exit 1
  docker logs opus-trim-smoke 2>&1 | grep -E "draft_vocab_trim|Using local argmax" > "$OUT/server_${tag}_trim_lines.log"
  run $tag
  docker logs opus-trim-smoke > "$OUT/server_$tag.log" 2>&1
done
docker rm -f opus-trim-smoke >/dev/null 2>&1
python3 - "$OUT" <<'EOF'
import json, sys
o = sys.argv[1]
a, b = (json.load(open(f"{o}/{t}.json")) for t in "AB")
same = [x == y for x, y in zip(a["outputs"], b["outputs"])]
print("identical outputs:", sum(same), "of", len(same), "| accept_len A", a["accept_len"], "B", b["accept_len"],
      "| wall A", round(a["wall_s"]), "B", round(b["wall_s"]))
EOF
echo SMOKE_DONE
