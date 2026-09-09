# Extracted fixture for the ensemble DRM resume/commit lifecycle.
#
# Provenance source: eval_out/drm_fix_20260907/ensemble_audit/drm_runtime/kaggle_drm_runner.py
# Provenance source_sha256: b14158e1a5d84daecb568c1cd93b963d212b64f2f60908cc29c4042e80ebfbdf
# Provenance source_line_start: 2565
# Provenance source_line_end_exclusive: 2651
# The block below is byte-for-byte the original source between those anchors.
# BEGIN_EXACT_BLOCK
    prehydrated_cohorts: set[str] = set()
    for cohort in cohorts:
        cohort.root.mkdir(parents=True, exist_ok=True)
        run_spec = cohort_run_specs[cohort.label]
        cohort_support_pairs = sum(
            len(challenges[task_id]["train"]) for task_id in cohort.task_ids
        )
        cohort_query_items = sum(
            len(challenges[task_id]["test"]) for task_id in cohort.eval_task_ids
        )
        run_report["cohorts"][cohort.label] = {
            "status": "queued",
            "task_ids": list(cohort.task_ids),
            "airv_task_ids": list(cohort.eval_task_ids),
            "task_count": len(cohort.task_ids),
            "support_pair_count": cohort_support_pairs,
            "query_count": cohort_query_items,
            "requested_ttt_task_view_draws": (
                args.ttt_task_epochs_per_parent * len(cohort.task_ids)
                if args.ttt_sampling_mode == "materialized_epochs"
                else None
            ),
            "requested_ttt_optimizer_steps": (
                cohort_max_steps[cohort.label]
                if args.ttt_sampling_mode == "online_complete_puzzles"
                else None
            ),
            "requested_airv_query_views_upper_bound": (
                (args.airv_num_aug + 1) * cohort_query_items
            ),
            "run_fingerprint": _json_sha256(run_spec),
            "effective_max_steps": cohort_max_steps[cohort.label],
        }
        if args.resume:
            cached_submission = _load_cached_cohort_submission(
                cohort,
                run_spec=run_spec,
                challenges=challenges,
            )
            if cached_submission is not None:
                for task_id in cohort.eval_task_ids:
                    merged_submission[task_id] = cached_submission[task_id]
                prehydrated_cohorts.add(cohort.label)
                run_report["cohorts"][cohort.label].update(
                    {
                        "status": "reused_submission",
                        "gpu": None,
                        "seconds": 0.0,
                    }
                )
    if prehydrated_cohorts:
        remaining_cohorts = [
            cohort for cohort in cohorts if cohort.label not in prehydrated_cohorts
        ]
        remaining_plan = _estimate_run_plan(
            challenges,
            remaining_cohorts,
            gpu_count=gpu_count,
            ttt_task_epochs_per_parent=args.ttt_task_epochs_per_parent,
            ttt_batch_size=args.ttt_batch_size,
            airv_augmentations_per_test_item=args.airv_num_aug,
            cohort_max_steps=cohort_max_steps,
            ema_snapshot_every=args.ema_snapshot_every,
            ttt_sampling_mode=args.ttt_sampling_mode,
        )
        reused_task_count = sum(
            len(cohort.task_ids)
            for cohort in cohorts
            if cohort.label in prehydrated_cohorts
        )
        run_report["remaining_planning_estimate_after_resume"] = remaining_plan
        print(
            f"[drm-kaggle] resume: reused {len(prehydrated_cohorts)}/"
            f"{len(cohorts)} cohorts ({reused_task_count} tasks); "
            f"remaining={len(remaining_cohorts)} cohorts; revised critical path~="
            f"{_format_duration(remaining_plan['critical_path_seconds'])}",
            flush=True,
        )
    validate_submission(merged_submission, all_challenges)
    _atomic_write_json(submission_path, merged_submission)
    _atomic_write_json(report_path, run_report)

    work_queue: queue.Queue[Cohort] = queue.Queue()
    for cohort in cohorts:
        if cohort.label not in prehydrated_cohorts:
            work_queue.put(cohort)
# END_EXACT_BLOCK
