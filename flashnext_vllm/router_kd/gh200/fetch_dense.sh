#!/bin/bash
# CPU + network only, no claim: copy Intel's non-expert tensors (incl. the ~102 GB PLE n-gram table) into $A/intel-dense, then re-run the
# pre-flight (tests + check_dense against the new source).  bash /home/ubuntu/arc3-staged/router-kd/scripts/router_kd/gh200/fetch_dense.sh
source "$(dirname "$0")/common.sh"
OUT=$A/preflight; mkdir -p $OUT $A/intel-dense
NET=host dock fetch_dense $OUT scripts.router_kd.fetch_intel_dense --intel-index $A/meta/model.safetensors.index.json --out $A/intel-dense \
  || { echo "fetch failed: $OUT/fetch_dense.log"; exit 23; }
bash "$(dirname "$0")/preflight.sh" > $OUT/preflight.out 2>&1; tail -3 $OUT/preflight.out
