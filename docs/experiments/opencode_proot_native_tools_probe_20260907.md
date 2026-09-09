# Frozen OpenCode PRoot native-tool probe

This receipt records a model-free reproduction of the PRoot path issue and the
corresponding mutation contract. Run it from the repository root with:

```bash
PYTHONPATH=. python3 scripts/probe_opencode_proot_native_tools.py \
  --output eval_out/opencode_proot_native_tools_probe_20260907.json
```

The script starts only a local fake OpenAI-compatible SSE endpoint. It does not
load a model, use ARC labels, contact a remote host, or mutate a GPU job. It
seeds an existing `solver.py` containing `stub solver before native write`, then
drives the frozen OpenCode binary through PRoot with two tool calls: `bash` runs
`cat solver.py`, followed by native `write` to `/workspace/solver.py`.

The actual run passed with the tool sequence `bash -> write`. Bash returned the
existing file content; native write returned `exists=true`; and the host file
changed to the expected replacement. No native `read` or `edit` call occurred,
so this also verifies that native write does not require a preceding native read.
The production permission snapshot has `read=deny` and `edit=allow`: OpenCode
1.18.21 exposes native write under the edit permission. The prompt therefore
routes reads through bash and asks the model to avoid native edit.

The baseline v23 frozen trace contains eight native read errors, each reporting
the existing `/workspace/...` file as missing while suggesting that same path.
The exact hashes, versions, command, permissions, stdout, and before/after file
hashes are in the JSON receipt alongside this document.
