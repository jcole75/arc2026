# Corrected DiffusionGemma direct-grid reconstruction, September 13

The four-epoch EOS-filled, exact-length-pair direct SFT finished all **5,784 optimizer updates** on the GH200 with Docker exit code 0 and zero OOM fallbacks in each epoch. The final adapter SHA-256 is `403ae67239e5a4937238a8cc5212d38ddeae2b7194d8875532f409e01dd49b56`. The adapter-access guard made the root-written weights readable to the queued checks without changing their bytes. The reconstruction generator then started under its own single GPU container and completed all 240 prompt-only draws. The local watcher copied records with matching SHA-256, scored them against workstation-only targets, and produced the [HTML report](</media/jcole75/8T/arc2026-runs/diffusiongemma-direct-eos-exact2-recon15-20260913/REPORT.html>) and [score chart](</media/jcole75/8T/arc2026-runs/diffusiongemma-direct-eos-exact2-recon15-20260913/score_timeline_top2.png>). The email receipt records a sent and MIME-verified message with the chart inline.

| Metric on the same 15 previously trained episodes | Earlier four-epoch adapter | Corrected EOS-filled adapter |
| --- | ---: | ---: |
| Samples | 240 | 240 |
| Parseable grids | 213 | **240** |
| Draws with correct output shape | 17 | **93** |
| Median newline-delimited raw lines | 62 | **6** |
| Selected top-2 exact reconstructions | 0/15 | **1/15** |
| Oracle exact in 16 draws/item | 1/15 | **1/15** |

The [host diagnostic](</media/jcole75/8T/arc2026-runs/diffusiongemma-direct-eos-exact2-recon15-20260913/HOST_DIAGNOSTIC.json>) SHA-256 is `82e01b0e72667127efb0cf38c66abf7206e51484f33201e5d90d5e306a4c27a3`; its records and host-only target hashes were rechecked. Generation used batch 12, 64 maximum denoising steps, and a 256-token canvas; the 240 draws took 89.6 seconds after 12.0 seconds of model loading and prompt preparation. This is a quick in-sample mechanism diagnostic, **not** ARC evaluation, task generalization, or L4 points/hour evidence.

The EOS-filled objective repaired a prominent output-length/shape failure, but exact content reconstruction barely changed: the same one of 15 items appeared in the oracle set. The code-generator in-sample fit check and the queued content-versus-EOS teacher-forced diagnostic should finish before more GH200 time is spent on source-disjoint ARC-1.5, AIRV/TTT, or ARC-2. If content prediction is strong but free generation stays weak, run a small same-checkpoint sampler ablation for self-conditioning and adaptive stopping. If content prediction is weak, fix the denoising training objective before sampling harder tasks.
