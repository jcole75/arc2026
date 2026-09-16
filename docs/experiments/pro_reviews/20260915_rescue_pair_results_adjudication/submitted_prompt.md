Continue the source-first rescue/repair audit in this conversation. The source-first response was completed before these outcomes were disclosed. Adjudicate the package result and decide whether the already-prepared rescue-enabled/repair-disabled arm is now the highest-value next experiment. Do not promote a single exposed-panel seed.

Sealed startup-through-cleanup public30 development result:
- Rescue OFF: 3/43 top-2 correct outputs; 3.000/30 official-equivalent top-2 points; 30/30 tasks complete; 1717.867 charged seconds; 3784087 recorded total tokens.
- Rescue ON package: 15/43 top-2 correct outputs; 10.500/30 official-equivalent top-2 points; 16/30 tasks complete; 3604.097 charged seconds; 12690017 recorded total tokens.
- OFF minus ON: -12 correct outputs; -7.500 official-equivalent points; +14 completed tasks; -8.696 correct outputs per charged hour.

Both arms used the same exposed 30-task/43-query panel, task order, seed, Qwen3.8-27B NVFP4/vLLM serving, c15 continuous admission, default compaction, prompts/tools, and one-hour external budget. The only generated command difference was rescue timeout 0 versus infinity. Query labels stayed in the host-only retrospective scorer. Unfinished tasks remain zero in the full denominator. The result is one paired seed and does not estimate seed uncertainty.

Attached sealed_evidence.json contains every task contribution, score-time curves, stage counts and task-slot seconds, plus the preregistered trace manifest. The attached trace cases contain selected chronological persisted stage content and code/verifier lineage without score fields or query labels. Treat missing or censored cases as gaps; do not substitute them.

Please return:
1. accepted, rejected or qualified source-first findings after outcomes;
2. whether full ON versus identical rescue with repair disabled is warranted now, and what result would falsify the occupancy-displacement hypothesis;
3. whether a finite repair allowance should wait for the clean isolation;
4. which selected trace observations materially affect that decision, with exact case/field references and denominators;
5. the replication decision after this single seed.

For each consequential claim separate fact from mechanism hypothesis, alternatives, smallest intervention, falsifier, and charged-time implication. Do not infer quality from training pass alone and do not calculate an oracle selector from query outcomes.
