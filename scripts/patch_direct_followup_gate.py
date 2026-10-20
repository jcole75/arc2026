#!/usr/bin/env python3
"""Gate the 27B same-conversation follow-up on NVARC's answers (2026-10-20, research loop "dead follow-ups").

The direct_first merge publishes [27B first, NVARC top, 27B follow-up, NVARC second] (distinct grids, first two kept),
where NVARC top = the first valid non-placeholder grid of NVARC's (attempt_1, attempt_2). When NVARC top exists and
differs from the 27B's first answer, both published slots are already full, so the follow-up's grid is discarded:
skipping it cannot lose a solve. GH200 q58 (10-19): follow-ups used 13-22% of 27B request time and added 7 solves in
169, which count only where NVARC's top is empty. With --nvarc-submission the patched client skips those follow-ups
(one "followup_skipped" record each); without it the script behaves exactly like the original.
Usage: patch_direct_followup_gate.py IN.py OUT.py
"""
import sys

HELPER = '''

def nvarc_top_grids(path):
    """(task, test_index) -> NVARC's top grid, as the direct_first merge picks it (first valid non-[[0]] attempt)."""
    def valid(g):
        return (isinstance(g, list) and g and g != [[0]] and all(isinstance(r, list) and r for r in g)
                and all(isinstance(v, int) for r in g for v in r))
    top = {}
    for t, rows in json.load(open(path)).items():
        for j, row in enumerate(rows if isinstance(rows, list) else []):
            grids = [row.get(k) for k in ("attempt_1", "attempt_2")] if isinstance(row, dict) else []
            grids = [g for g in grids if valid(g)]
            if grids:
                top[(t, j)] = grids[0]
    return top


def main():'''

ARGS = '    ap.add_argument("--second-guess-max-tokens", type=int, default=16384)\n'
NEW_ARGS = ARGS + ('    ap.add_argument("--nvarc-submission", default=None,\n'
                   '                    help="NVARC submission.json: skip follow-ups whose grid the direct_first merge would discard")\n')

DEF = '''    def second_guess(t, j, a, history, first, hist_tokens):
        """Same-conversation follow-up asking for a different interpretation; its grid fills attempt_{a + 2}."""
'''
NEW_DEF = DEF + '''        top = NVARC_TOP.get((t, j))
        if top is not None and top != FIRST:
            rec = {"task": t, "test_index": j, "attempt": a + 2, "second_guess": True,
                   "followup_skipped": "nvarc_top_differs"META}
            with lock:
RESUME                with open(out / "records.jsonl", "a") as fh:
                    fh.write(json.dumps(rec) + "\\n")
                print(json.dumps(rec), flush=True)
            return
'''

T0 = '    lock = threading.Lock()\n    t0 = time.time()\n'
NEW_T0 = ('    NVARC_TOP = {}\n'
          '    if args.nvarc_submission:\n'
          '        if Path(args.nvarc_submission).is_file():\n'
          '            NVARC_TOP = nvarc_top_grids(args.nvarc_submission)\n'
          '        print(json.dumps({"followup_gate": args.nvarc_submission, "nvarc_top_outputs": len(NVARC_TOP)}), flush=True)\n'
          + T0)


def patch(text: str) -> str:
    def once(t, old, new):
        if t.count(old) != 1:
            raise SystemExit(f"anchor must occur once: {old[:60]!r} ({t.count(old)})")
        return t.replace(old, new)
    text = once(text, "\n\ndef main():", HELPER)
    text = once(text, ARGS, NEW_ARGS)
    text = once(text, T0, NEW_T0)
    framed = "frame = GridFrame(" in text  # the frozen 10-09 notebook copy predates augmentation frames
    new_def = NEW_DEF.replace("FIRST", "frame.inverse(first)" if framed else "first")
    new_def = new_def.replace("META", ", **frame.metadata()" if framed else "")
    resume = ('                if args.resume:\n                    completed[f"{t}:{j}"]["second_done"] = True\n'
              '                    publish()\n') if '"--resume"' in text else ""  # the frozen copy has no --resume
    return once(text, DEF, new_def.replace("RESUME", resume))


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    open(dst, "w").write(patch(open(src).read()))
