# Three-step provisional-code trigger: paired result

Three-step trigger seed09: 1/15 official top-1/top-2 (6.67%) in 16.56 minutes. One task and one query returned; all 15 tasks and 23 queries retained in denominators. 22,468,424 recorded tokens, a lower bound because incomplete responses lack usage.

Reject the three-step trigger as the default. Its paired results were 0/15 and 1/15, versus 5/15 and 2/15 for the six-step first-candidate control on the same two seeds and panel. These are repeated measurements on 15 tasks, not 30 independent tasks. This is budget censoring, not proof unfinished tasks are unsolvable.

The next GH200 run is live: retain six initial unchanged steps, allow two nonthinking rescue steps to produce a candidate, then return to ordinary reasoning in the same session if no candidate appears. Candidate-based repair remains training-only. There is no new total reasoning or output ceiling; the same startup-inclusive global budget applies.

The 30-minute public-only Kaggle feasibility run of the stronger six-step configuration is running on the NvidiaL4 class (four L4s). It includes setup and cleanup. This GH200 result is not an L4 speedup or competition score. We are measuring useful scored output per hour, including all overhead. Competition submission 56135363 remains a separate pending run.

Evidence: eval_out/opencode_rlm27_first_candidate_step3_halfbudget_seed09_random15_20260910/HOST_FINAL_SCORE.json, TOKEN_CAPTURE_AUDIT.json, WIRE_PHASE_OBSERVATION.json and HOST_SCORE_CURVE.json. Finalizer verified cutoff record/submission hashes unchanged.
