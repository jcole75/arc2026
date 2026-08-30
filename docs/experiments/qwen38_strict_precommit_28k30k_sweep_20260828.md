# Qwen3.8-27B strict precommit 28K/30K sweep

Frozen before either candidate run starts on 2026-08-28.

## Why this sweep exists

The precommit budget has already been tested at 24,576 and 32,768 tokens. The
best single completed run is the GH200A 32K/c8 full-30 arm at 15.166667 official
points, 13.166667 strict points, 13 solved tasks, and 15,101.359 seconds wall
time. The host-matched repeats are noisy: GH200B's completed 24K/c8 full-30 arm
scored 13.833333 official and strict with 12 solved tasks in 23,401.851 seconds,
while its 32K/c8 repeat scored 11.0 official, 10.0 strict, and 10 solved tasks in
24,820.012 seconds. The missing high-value interval is therefore 28K/30K, not a
new 24K arm.

## Frozen arms

| Host | Precommit cap | Plan file SHA-256 | Canonical plan SHA-256 | Settings SHA-256 |
| --- | ---: | --- | --- | --- |
| GH200A | 28,672 | `288686c1ef8f2161f798ff1e4ed4a61b2dcedbec0a7808beca82838636665e9f` | `8a74f4a05ae3a25ff7b7734cd4a837ed4316357dc0ec16aeba8042ade4bdcf88` | `cdcb43b7437d756999b6955a29c611e0d27ef1d836ce18bf031bdfb78b982a47` |
| GH200B | 30,720 | `82c7b2efe47b89b20fd949baec350ee800c202dfb24d8b897938b49a64d060c9` | `aa139311799ae90dc61103d2e4d623883626298ad5e8514fc7a946541b87137a` | `90ea03004b9308ea16132c929c4d895de09b8911eee36e76b10dd173c57ed71b` |

The normalized argv arrays are byte-for-byte identical except for the
precommit token cap. Both use Qwen3.8-27B NVFP4, xhigh, 65,536 context, 32,768
code-stage output, global concurrency eight, a 14,400-second stage bound, the
same ordered first 15 ARC-2 holdout tasks (25 test queries), the same empty
NVARC input SHA-256
`50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e`,
and isolated bubblewrap sandboxes.

Test inputs are delivered only in the model prompt and are absent from agent
workspace files. Final solver execution on test inputs is host-side. The solver
and runtime-recovery stages now use the immutable host training fixture to stop
generation immediately after a candidate solver passes every training pair.
The patched evaluator SHA-256 is
`0f0917b27edb6f3d89dadc99ca7752f01d4f78f62fca37d8e8376cbfd1a9443c`;
the fallback runner and workspace runner SHA-256 values are
`a75db0ba50042cece46c4820716a756965a84e055d4869ab0ac24d120fdacc78`
and `7e5503ad2f9cf88c274182d02ddffe5685b966c0bd2ab3cd9cfb1901e58ab59e`.
Focused evaluator/fallback tests passed 65/65 and Ruff passed before deployment.

## Scheduling and evidence contract

The 28K and 30K waiters must not interrupt their healthy upstream 16K arms.
Each waiter validates the upstream PID/start time and requires a naturally
terminal 15/15 state before installing the frozen source and launching its new
root. A launch is valid only with eight active and seven pending jobs initially,
zero failed jobs, a healthy unchanged vLLM endpoint, and the exact plan/source
hashes above.

Selection is official task-macro top-1/top-2 first, strict no-test-execution
score separately, then solved tasks per wall-hour and total task time. Neither
arm may be promoted from partial results. At terminal, audit all 15 tasks and 25
queries, errors, forbidden access, training-stop events, candidate provenance,
task times, immutable dashboard output, and SHA256SUMS. Because host variance
has been material, a narrow winner should be confirmed against 32K on the same
host before changing the production default.

## Same-host strict 32K control queued after the 28K arm

At six completed matched tasks, the A/28K arm had 3.5 official and strict
points versus 3.0 for the historical A/32K reference, with 6,139.16 versus
10,224.21 summed task-seconds. This is encouraging but does not isolate the
token cap: the new arm also uses prompt-only test-input delivery and host-side
training-pass stopping, while the historical 32K reference predates those two
controls.

Therefore a strict 32K control was frozen and queued behind the naturally
terminal A/28K arm. Its task list and argv are identical to A/28K except for
`--precommit-output-limit 32768`. The plan file, canonical plan, and job-settings
SHA-256 values are respectively
`f2906668877941cf78cdeb13cf07bba9b2c77ac2e7a03eb95c1db17f72bfa41d`,
`6652af5c0d4ed4c9c2fe78274f86bdf084a9b044208e913c3c2432a374e5fa27`,
and `562782e695faa6ca65c474d31c13cc0d20998ebe719ac04ac7017ee5d6966a91`.
The transition script SHA-256 is
`4ecc2e05445cacff4be121495b24fc7476dcae57a7bc49d6a0c5130dc54872a7`.
The waiter validates A/28K PID `1096470`, start time `526445088`, its canonical
plan hash, a natural 15/15 terminal state, all frozen source hashes, vLLM model
identity, and isolated bubblewrap before launching. It neither interrupts nor
changes the active A/28K run.
