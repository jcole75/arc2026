# Recovered pseudocode coder27 final-arm audit

As of `2026-09-09T10:03:20.392295608Z`, the recovered 27B arm has a terminal, recovery-final checkpoint for all 14 protocol-eligible tasks. The parent recovery run remains active because the sequential coder9 arm has started; this is an arm result, not a completed two-coder pipeline result.

Independent host-side recomputation from the final coder27 submission and records gives **6.5/15 top1 and 6.5/15 top2** (43.3333% each). The excluded task is `dd6b8c4b`; it contributes zero on the original 15-task denominator. The 14 eligible tasks contain 21 query rows; the original panel contains 23. `official_top*_points` remain null by design because this recovery run is not leaderboard-eligible. The 6.5 values are `official_equivalent_*` host diagnostics, and the query labels were read only by the host scorer.

The arm clocks are:

- coder27 startup-inclusive: **8033.509923458099 s**, from `container_create_invoked_unix` through `generation_finished_unix`;
- coder27 generation-only: **7784.512000799179 s**;
- reused teacher startup charge: **3964.9109160900116 s**;
- teacher-plus-coder charged arm total: **11998.420839548111 s**.

The matched-original half-time target is `1050.2663223743439 s`. Coder27 alone is 7.6490× that target; charging the reused teacher is 11.4242×. The prior autonomous27 run independently scores 7.5/15 top1 and top2 and has a completed startup-inclusive clock of `10064.0446870327 s`. The recovery coder arm is shorter than that policy-different autonomous run, but the handoff, runtime policy, and artifact path differ, so this is not a causal speed claim. The teacher charge is reported separately because the teacher was reused rather than rerun.

The observer status bug was arm-local: the coder27 stage had `STATUS.state=terminal`, `outcome=complete`, and `recovery_final=true`, but the base projection labeled any successful terminal arm as `unfinished` while the root run lacked its final `TERMINAL` marker. The recovery observer now promotes only that arm to `status=complete` when its recovery-final checkpoint and stage-terminal clock agree. The parent run remains `running` until both coder arms and root markers satisfy their existing gates.

Key immutable evidence:

- recovery plan: `/media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/bundle/PLAN.json` — SHA-256 `ec902e503ea1d4dafb782d9976448b84bdc86f6e059dcb7dfd1fbfe8ab17f1a7`;
- recovery cohort: `.../bundle/RECOVERY_COHORT.json` — SHA-256 `2213d71084f996c83595802bbec6b03af7a9c153aedd1dc6e33c125e0100b788`;
- coder27 records: `.../coder27/output/records.json` — SHA-256 `38f84c031d2173c39527f35657c7caeaf635c9efc14b7eda53444a1030887b38`;
- coder27 submission: `.../coder27/output/submission.json` — SHA-256 `273d5edd024d5eb0f9fa062a1b6acfd415f412fa494261a4a5e7a22cac26fe6d`;
- coder27 clock: `.../coder27/CLOCK.json` — SHA-256 `21aaeafed6d3d00c3dd76bcd6617ad71f869a3cde1984fb46c5352846927bfd4`;
- final recovery sidecar: `.../host_observer/live_score/checkpoints/coder27/16-0e781b2d2e9420d9a969148402ddeda58809553b28b5bba05711fa0827cbb0de.observer.json` — SHA-256 `47f62f80b20b7461ceb1eb4d688e1a19229f29cc7121c3b30b3f05b549f1402a`;
- autonomous27 clock: `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_autonomous_random15_20260908/text/CLOCK.json` — SHA-256 `0cc7fc1e2391985ff7644af6ac18ce0fee3bc39b5fc582956d89c6dc682498a5`;
- autonomous27 records: `.../text/pilot/records.json` — SHA-256 `5971bb738965f80eb5fe5ef9d4c6b16a492c60c25e367389990e13810ebc9570`;
- autonomous27 submission: `.../text/pilot/submission.json` — SHA-256 `0e3f8e3b9a0059034a06ab35091bc003f4b76f5846fea1036a496523e40ea8c8`.
