#!/usr/bin/env python3
"""Check GDN outputs and every input gradient against a direct FP32 recurrence."""
import argparse
import json
from pathlib import Path


def recurrence(q, k, v, g, beta):
    import torch
    state = torch.zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3], device=q.device)
    outputs = []
    for index in range(q.shape[1]):
        state = state * g[:, index].exp()[..., None, None]
        key = k[:, index]
        error = (v[:, index] - (state * key[..., None]).sum(-2)) * beta[:, index, :, None]
        state = state + key[..., None] * error[..., None, :]
        outputs.append((state * (q[:, index] * q.shape[-1] ** -.5)[..., None]).sum(-2))
    return torch.stack(outputs, dim=1)


def main():
    import torch
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for length in (63, 129, 257):
        torch.manual_seed(length)
        q, k, v = [torch.randn(1, length, 2, 128, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
        # Match the legacy wrapper's BF16 normalization before FP32 recurrence.
        q, k = [x * torch.rsqrt((x*x).sum(-1, keepdim=True) + 1e-6) for x in (q, k)]
        inputs = [q.float(), k.float(), v.float(), -torch.rand(1, length, 2, device='cuda') * 3,
                  torch.rand(1, length, 2, device='cuda')]
        inputs = [x.detach().requires_grad_() for x in inputs]
        target = torch.randn_like(v).float()
        reference = recurrence(*inputs)
        expected = torch.autograd.grad((reference*target).sum(), inputs)
        actual, _ = chunk_gated_delta_rule(*inputs[:3], g=inputs[3], beta=inputs[4],
                                           use_qk_l2norm_in_kernel=False)
        gradients = torch.autograd.grad((actual*target).sum(), inputs)
        metrics = {}
        for name, ref, got in [('output', reference, actual), *zip(('dq','dk','dv','dg','dbeta'), expected, gradients)]:
            ref, got = ref.detach().float().flatten(), got.detach().float().flatten()
            error = float((got-ref).norm()/ref.norm())
            cosine = float(torch.nn.functional.cosine_similarity(ref[None],got[None]))
            ratio = float(got.norm()/ref.norm())
            metrics[name] = dict(relative_l2_error=error, cosine=cosine, norm_ratio=ratio)
            if not torch.isfinite(got).all() or error > .01 or cosine < .999 or not .99 < ratio < 1.01:
                args.output.write_text(json.dumps({'status':'FAIL','length':length,'metrics':metrics},indent=2)+'\n')
                raise RuntimeError(f'FP32 recurrence disagreement: {length} {name} {metrics[name]}')
        rows.append(dict(length=length, metrics=metrics))
    args.output.write_text(json.dumps({'status':'PASS','reference':'independent direct FP32 recurrence',
                                      'cases':rows,'optimizer_steps':0},indent=2)+'\n')


if __name__ == '__main__':
    main()
