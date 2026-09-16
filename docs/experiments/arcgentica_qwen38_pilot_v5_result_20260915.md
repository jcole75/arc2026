# Arcgentica Qwen3.8 v5 cap diagnostic

| Run | Caps (invocation/round) | Charged sec | Recorded tokens | Valid outputs | Correct outputs |
|---|---:|---:|---:|---:|---:|
| v4 | 32,768 / 16,384 | 490 | 87,587 | 0 | 0/7 |
| v5 | 65,536 / 32,768 | 764 | 348,773 | 0 | 0/7 |

Doubling both token caps produced zero valid FinalSolution outputs again. Three roots hit the 32768 per-round cap, one hit the eight-round cap, and two exhausted their remaining invocation token budgets. The treatment used 3.98x the recorded tokens and 1.56x charged time without reaching fresh-source validation.

Decision: `reject_further_blind_cap_increases_trace_terminal_provider_round_and_agent_loop`.

The next useful Arcgentica work is a captured single-task terminal-round diagnostic. This is not an efficacy panel and query labels remain host-only.
