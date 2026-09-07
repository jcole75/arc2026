#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/architects_llada_airv4_vs8_task82_100_local3090_20260901
dest=/media/jcole75/8T/arc2026-runs/architects_llada_airv4_vs8_task82_100_local3090_20260901
partial=${dest}.partial

[[ -f "$root/COMPLETE" ]]
[[ -f "$root/INDEPENDENT_AUDIT.json" ]]
[[ ! -e "$dest" && ! -e "$partial" ]]
mkdir -p "$partial/source" "$partial/run"
cp --reflink=auto -a "$root/." "$partial/run/"
install -m 0444 \
  "$repo/scripts/prepare_architects_llada_airv4_vs8_local3090_20260901.py" \
  "$repo/scripts/audit_architects_llada_airv4_vs8_local3090_20260901.py" \
  "$repo/scripts/launch_local3090_architects_llada_airv4_vs8_20260901.sh" \
  "$repo/scripts/archive_local3090_architects_llada_airv4_vs8_20260901.sh" \
  "$partial/source/"
python3 - "$partial" <<'PY'
import hashlib
from pathlib import Path
import sys
root=Path(sys.argv[1]).resolve()
rows=[]
for path in sorted(root.rglob("*")):
    if path.is_file() and not path.is_symlink() and path.name != "SHA256SUMS":
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
(root/"SHA256SUMS").write_text("\n".join(rows)+"\n")
PY
(cd "$partial" && sha256sum -c --quiet SHA256SUMS)
touch "$partial/AUDIT_COMPLETE"
mv "$partial" "$dest"
chmod -R a-w "$dest"
