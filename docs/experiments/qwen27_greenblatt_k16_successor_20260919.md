# Prepared k16 search successor

Status: queued behind the active v2 run; dispatch requires successful completion and confirmed remote cleanup. This isolates broader sampling and does not repeat repair.

Question: does sampling 16 programs per task discover additional original-training-perfect rules at useful marginal cost? Same fixed full-training dev16/17-output panel, model, explicit I/O contract, temperature 0.8, seed 20260925, and 4096 completion ceiling. Four task requests concurrently, n=16, server max_num_seqs=64. Every task receives all original training pairs.

Measure strict original-training-perfect task coverage at k=1,2,4,8,16, validity, tokens, startup-to-cleanup time and training-only selected top-2 outputs on the entire denominator. Any-candidate query coverage is an oracle diagnostic only. Do not use query correctness to select or repair candidates. No automatic extra repair stage is authorized by this prepared script; review v2 before deciding. Keep v2 and v3 independent because concurrency can alter sampled results despite identical seeds. Stop scaling if extra samples primarily reproduce already solved tasks.

Run and server scripts: run_qwen27_greenblatt_fulltrain_multiseq_dev16_20260919_contract_k16_v3.sh and serve_gh200_qwen27_greenblatt_fulltrain_multiseq_dev16_20260919_contract_k16_v3.sh. Cleanup/selection continuation: scripts/finish_greenblatt_k16_search_20260919.sh. Training-only selection and full-denominator reporting: scripts/analyze_arc2_sample_budget_v1.py.

Selection frozen before v3: rank by training-perfect flag, exact training pair count, mean training pixel accuracy, execution validity, shorter response, sample index; take two distinct code hashes. No D4 verifier pass is required for this search-only scaling arm. Retrospective v2 results for this selector are 4/17 at k1, 5/17 at k2, 6/17 at k4; these are diagnostic until prospective validation.
