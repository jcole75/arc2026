# Local DRM + VICReg training performance

Measured on the local RTX 3090 with PyTorch 2.8.0+cu128, the width-1024
support-encoder DRM, sequence length 916, and
`cfg_full_ttt_airv_support_vicreg_eval`.

## Recommended recipe

Use:

```bash
python pretrain.py \
  --config-name cfg_full_ttt_airv_support_vicreg_eval_local_fast
```

The local fast config uses batch 40 and
`max-autotune-no-cudagraphs`. The first invocation for a new shape can spend a
few minutes compiling and tuning. That cost is amortized over a real training
run and the selected kernels are cached. Do not use `reduce-overhead` or
`max-autotune`: both enable CUDA graphs, which are incompatible with DRM's live
recurrent carry.

Run only when the GPU is otherwise free. Batch 40 used about 19.7 GiB reserved
in an isolated benchmark. A batch-44 attempt overlapped another evaluation and
therefore is not a valid capacity result; batch 40 remains the largest
isolated, verified setting.

## Measured throughput

| Variant | Batch | Mean step | Examples/s | Reserved |
| --- | ---: | ---: | ---: | ---: |
| Eager | 32 | 1.7631 s | 18.15 | 20.57 GiB |
| Compile default, original loss path | 40 | 1.3766 s | 29.06 | 19.76 GiB |
| Compile default, optimized exact loss path | 40 | 1.3719 s | 29.16 | 19.74 GiB |
| Max-autotune, optimized exact loss path | 40 | 1.2623 s | 31.69 | 19.72 GiB |

The recommended path is 9.1% faster than the prior compiled batch-40 baseline
and 74.6% faster than the eager batch-32 path. Data wait averaged about 0.1 ms,
so input loading is not the bottleneck.

## Quality-preserving code changes

- StableMax cross-entropy now evaluates the same piecewise transform directly
  in log space in float32. Tests compare values and gradients against the old
  float64 implementation, including compiled and extreme-logit cases.
- VICReg covariance uses an equivalent sample-space Gram calculation when the
  batch is smaller than the hidden dimension. For an `N x D` centered matrix
  with `N < D`, this replaces a `D x D` product with `N x N`. Tests compare the
  scalar and gradients against the original feature-space calculation.
- The two auxiliary support views are concatenated and passed through their
  shared encoder together, reducing launch overhead without changing the
  representations.
- Prediction argmax is reused by the accuracy calculation.

The objective, VICReg weight, recurrent depth, dropout, weight decay, and
training examples are unchanged.

## Reproduce the benchmark

From `drm/DenoisingRecursionModels`:

```bash
PYTHONPATH=. ../../.venv/bin/python benchmark_vicreg_training.py \
  --data-path data/arc_checkpoint_eval_suite_aug1000 \
  --config-name cfg_full_ttt_airv_support_vicreg_eval \
  --batch-size 40 \
  --warmup-steps 4 \
  --measure-steps 7 \
  --compile \
  --compile-mode max-autotune-no-cudagraphs \
  --output /tmp/drm_vicreg_max_autotune_b40.json
```

The benchmark synchronizes CUDA around every measured training step and records
loss metrics plus peak allocated/reserved memory. Use
`--float32-matmul-precision high` only for experiments; it was 2% slower in
this workload and is not part of the recommended recipe.
