#!/usr/bin/env python3
"""Score a replay_second_guess.py run: new solves from the second answer and their token cost.
usage: score_second_guess.py RECORDS_JSONL"""
import json, sys
sol = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
R = [json.loads(l) for l in open(sys.argv[1])]
asked = [r for r in R if 'skipped' not in r]
ok = [r for r in asked if 'error' not in r]
gold = lambda r: sol[r['task']][r['test_index']]
first_ok = sum(r['first'] == gold(r) for r in R if r.get('first') is not None)
new = [r for r in ok if r['first'] != gold(r) and r.get('second') == gold(r)]
lost_wrong = [r for r in ok if r['first'] != gold(r)]
tok = sum((r.get('usage') or {}).get('completion_tokens', 0) for r in ok)
print(f"traces {len(R)}, asked {len(asked)} (errors {len(asked) - len(ok)}), first right {first_ok}")
print(f"second answer: parsed {sum(r.get('second') is not None for r in ok)}, same as first {sum(bool(r.get('same_as_first')) for r in ok)}, "
      f"hit cap {sum(r.get('finish') == 'length' for r in ok)}")
print(f"NEW solves (first wrong, second right): {len(new)} of {len(lost_wrong)} wrong-with-answer -> {[(r['task'], r['test_index']) for r in new]}")
print(f"follow-up tokens {tok/1e6:.2f}M total, {tok/max(len(ok),1)/1e3:.1f}k per follow-up, {tok/max(len(new),1)/1e3:.0f}k per new solve")
