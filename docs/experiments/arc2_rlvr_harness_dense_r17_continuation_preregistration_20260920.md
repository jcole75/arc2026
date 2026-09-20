# Dense r17 continuation preregistration

Checkpoint 12 improved the matched task-disjoint dev8 screen from 3/8 to 4/8
exact official top-2 outputs while using slightly fewer total tokens and the
same shared wall clock. This is sufficient to continue training under the
existing goal, but not sufficient to promote the adapter.

The successor starts from the frozen update-12 adapter and optimizer, not from
the smoke update. It first performs one realistic update-13 smoke. If and only
if that update passes the existing policy-identity, finite-gradient, changed-
tensor, optimizer-continuity, and artifact checks, a fresh campaign starts
again from update 12 and targets 36 new verified updates, ending at update 48.

Configuration:

- initial adapter SHA-256:
  `9838d9f64360dbfb0475e8a49b14f02a88518028decefdc5d19845b35504b7bb`
- initial optimizer SHA-256:
  `27a08a41bf5a78eb917b907510ddee8b6646bdc52863a190c7b68a52e2f7450a`
- smoke: one update, at most four groups, seed `20260921`
- campaign: 36 new updates, at most 72 groups, seed `20260922`
- rollout budget: 600 seconds per sibling
- update bound: 20,000 causally exact generated-prefix tokens per request
- prior r16 tasks are excluded; the campaign also excludes smoke tasks
- query labels remain host-only; training reward cannot promote a checkpoint

After update 48, checkpoint selection still requires matched task-disjoint
development evidence. The fixed public holdout remains reserved for one frozen
confirmation, and NVFP4/L4 deployment evidence remains required.
