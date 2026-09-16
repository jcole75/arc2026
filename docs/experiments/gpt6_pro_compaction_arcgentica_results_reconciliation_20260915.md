# Primary reconciliation of GPT-6 Pro results adjudication

Conversation: https://chatgpt.com/c/6aa8b7a4-8d08-83e9-8b41-e49451c9db1a  
Displayed model: `6 Pro`; displayed results-review work time: `10m 41s`.  
Saved response SHA-256: `7122922ed03b7193463d31053e71ff8ecff1abd115f28d4c241765190a699d6b`.

## Decisions retained

- Reject the tested nonthinking compaction policy and retain default compaction as the baseline. Default produced 13/43 correct outputs and 12.99 correct outputs/hour; matched produced 9/43 and 8.99/hour. A later stage-aware audit invalidated the earlier claim that the compactor option leaked into resumed-root decoding.
- Do not replicate the losing compactor policy. Deterministic native overflow fixtures show that OpenCode restores both implicit and explicit root policies after the nonthinking compactor call.
- Do not promote Arcgentica v4. It executed REPL inspection but produced no serialized candidates and failed all six roots at the 16,384-token boundary.

## New evidence after the Pro packet

- V5 doubled per-invocation and per-round token ceilings while holding the panel and other solver settings fixed. It again returned zero valid outputs, consumed 348,773 recorded tokens in 764 charged seconds, and terminated all six roots on token or round limits. Blind cap increases are rejected.
- V6 captured the exact provider boundary for the Pro-nominated `80a900e0` terminal continuation. The second call received `max_completion_tokens=16384`, returned `finish_reason=length` after exactly 16,384 completion tokens, contained 32,064 characters in `message.reasoning`, and contained no executable content. Agentica's error was correct; Qwen stayed in thinking for the whole round.
- V7 changed only the effective chat-template setting to `enable_thinking=false` on that post-hoc diagnostic task. It completed eight short executable rounds in 27.0 solving seconds using 3,474 completion tokens. The eighth round defined `transform`, then received a repairable training-check API error at the hard round boundary. This is a positive interface result, not efficacy evidence.
- V8 was the preregistered immediate diagnostic successor: same post-hoc task and nonthinking route, with only the measured round allowance raised from 8 to 12. It made 12 compact executable turns in 52.1 solver seconds, but never wrote a final program or returned `FinalSolution`; it produced zero valid outputs after 120,030 recorded tokens. The Arcgentica GPU branch is rejected for this harness/model rather than raising the round cap again.

## Corrected continuation decision

An older random15 exact native-continuation pair was descriptively positive: 7.5 to 9.0 official points with unequal endpoints, about +10.35% official points/hour. A newer target-matched public30/43 one-hour pair contradicted it: control produced 10 correct outputs in 3,606.910 seconds; treatment produced 9 in 3,603.261 seconds, or -9.9% correct outputs/hour. Exact continuation reduced requests and recorded tokens but did not improve the primary endpoint. GPT-6 Pro's corrected adjudication rejects replication of that wording branch and nominates a distinct role-isolation experiment: keep the compactor nonthinking while preserving the default decoding policy on resumed root requests.

## Stage-aware correction to the compaction interpretation

The original message-content audit incorrectly inferred that the nonthinking compactor setting leaked into resumed roots. Both frozen arms already contained a separate common no-write rescue that sets `agent.build.options.chat_template_kwargs.enable_thinking=false`; native compaction removes the rescue prompt text used by the old classifier. A session-to-stage join finds zero false resumed-root requests in known no-rescue sessions in both arms, while false resumed-root requests occur in known rescue sessions. Real synthetic overflow cycles on OpenCode 1.18.21 restore both implicit and explicit root policies after a nonthinking compactor call. GPT-6 Pro retracted its leakage diagnosis and root-isolation GPU recommendation. The one-seed result is therefore retained as a negative screen of the single-factor nonthinking compactor policy under a common rescue policy: 13/43 for default versus 9/43 for nonthinking at equal charged time.

## Finding to decision chain

1. Nonthinking compaction lost on the requested endpoint in a single-factor one-seed screen → reject the branch; retain default. The prior root-leakage interpretation is withdrawn.
2. Arcgentica token error could have been framework accounting or real generation → exact v6 capture proved real reasoning-only cap exhaustion.
3. Explicit nonthinking might expose executable work → v7 produced compact code/tool turns and a `transform`, supporting one measured round-limit follow-up.
4. V8 did not return or validate a candidate despite four additional rounds → stop Arcgentica GPU experiments for this harness/model.
5. Exact native continuation saved requests/tokens but lost one correct output on the newer equal-time public30 screen → reject the wording branch.
6. Stage-aware audit and native-cycle fixtures disprove the claimed compactor-to-root leakage → do not spend a GPU pair on role isolation; next isolate whether the existing no-write rescue earns more timely correct outputs than the capacity it displaces.

Query labels were not deployed to any solver. V6 through v8 are post-hoc protocol diagnostics and are excluded from efficacy inference.
