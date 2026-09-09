# NVARC teacher adapter export: verified training, transfer pending

The local RTX 3090 export completed on September 9 with 32 optimizer steps and 31,584 supervised label tokens. The mean training loss was 0.0129183; training took 36.48 seconds and the export worker took 60.56 seconds including setup and serialization. This is a runtime prerequisite, not an ARC solve or acceleration result.

The fixture uses only the two support training pairs of `aa4ec2a5`, with the remaining training input reserved for a leave-one-out check. No held-out output or official query output was supplied to training. The exported teacher uses the local NVARC Qwen3-4B checkpoint, BF16 base weights, rank 64, alpha 64, RS-LoRA scaling 8, and all seven attention/MLP projections. It follows the preserved profiling pipeline with the documented optimizer and learning-rate corrections; it is not a validation of the canonical 4-bit competition pipeline.

Root independently checked the saved files against their recorded hashes, the exact 504 tensor names and shapes, finite FP32 values, and 70,778,880 nonzero LoRA B elements. The adapter file SHA256 is `553f4367b767c7a389d210fed8f6b84e6440169c5aa2ea587557b51b7f6e0f2d`.

Artifacts: `/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_export_aa4ec2a5_20260909_shortipc/`. `ROOT_EXPORT_REVIEW.json` records the independent checks; `adapter/EXPORT_RECEIPT.json` records effective training settings, loss, supervision, live PEFT configuration, and tensor/file metadata.

The first attempt, preserved separately without `_shortipc`, failed during multiprocessing setup before training. The retry restored the profiling pipeline's short IPC socket directory while retaining model, dataset, cache, and generated artifacts on the 8 TB disk. The two runs have identical frozen training source and fixture bytes.

Next admission requirement: compare the authentic trained teacher against the Uno runtime on support-only inputs, including adapter precision. The exported adapters are FP32, whereas the current Uno loader casts teacher adapters to the activation dtype. A matching cast-reference comparison alone would not establish equivalence to the original teacher. Full generation and practical throughput measurements follow only after this transfer is understood.
