# Full-panel concurrency amendment

User requested concurrency equal to the panel size: 16 training tasks and 15 evaluation tasks. The serving container already permits 30 sequences. Subsequent pseudocode and efficiency processes now use one worker per task; the screening pass does likewise. No server capacity change was needed. The in-flight first pseudocode replicate retains its four-worker setting and is not a matched timing comparator.

A delivery defect was discovered during this change: the initial pseudocode calls exhausted their 8,192-token budget with finish_reason=length and no final content. Subsequent processes explicitly disable extended thinking via chat_template_kwargs.enable_thinking=false; the earlier run is retained as failed setup evidence. This is a disclosed policy change, not an accuracy conclusion about natural-language programs. Small output budgets now apply to directly delivered content; quality remains to be measured.

Original remote bundles are preserved with the suffix -before-full-concurrency. Updated remote PLAN.json and SHA256SUMS record both amendments. A local copy of the updated training bundle is under eval_out/arc_full_concurrency_amendment_20260905/pseudodev. Each new arm writes EXECUTION_SETTINGS.json, and the dashboard distinguishes its actual concurrency from historical four-worker arms.

Twenty runner, efficiency, and dashboard tests passed. Model output delivery and full-panel throughput must be checked live; the tests are not model-quality evidence.
