# Kaggle GPU budget, week of Fri 10-23 19:00 CT → Fri 10-30 19:00 CT

Jack 10-23: "be sure to budget on kaggle gpu hours over the next 7 days." Every account's quota resets Friday 19:00 CT
(00:00 UTC Sat). Numbers below are planning figures; fill the "start" column from Bubba (Boss, Ronen), ARC-3's
`kaggle quota` (Jack) and Mark's account page once read after tonight's reset.

## Unit costs (observed)
| run | wall | quota-h | source |
|---|---|---|---|
| eval-set timed test (4.5 h window, L4×4) | ~4.7 h | **~9** | Boss's 10-22 run (Bubba) |
| entry canary (short visible run) | ~0.5–1 h | **~1–2** | 10-20/22 canaries |
| submission scoring | — | **0** (Kaggle's scoring run; re-submitting a completed version costs nothing) | |

## Accounts and roles
| account | start (after reset) | already committed | role this week | reserve kept |
|---|---|---|---|---|
| Jack (jcole75, shared with ARC-3) | 60.0 (read 00:12 UTC 10-24; ARC-3 pair ~6 h pending) | ARC-3 share 40 h (Jack 10-22; ARC-3 expects 30–36 h, ≤ 6 h per UTC day) | ARC-2: 20 h for entry canaries + one spare | ≥ 10 h of ARC-2's 20 until Thu |
| Son | 30 (24 spendable, Bubba 19:12) | — | Son 10-23 20:20: "feel free to use them"; his submission work has priority | 10 h kept for his submissions |
| Boss (Bubba) | 30 (28 spendable) | — | timed tests: up to 2 (Sun, Wed) ≈ 18 h, owner OK pending | 2 h (Bubba's rule) |
| Ronen (scizical, via Bubba) | 30 (−~3 for the 10-23 rerun) | ~3 h | timed tests: up to 2 (Sat, Tue) ≈ 18 h (Son 10-23: Ronen uses his sparingly) | 1 h |
| Mark (markbarney, our token) | ? (likely 30; read his page) | — | timed tests (Jack 10-23: use teammates' hours); he also runs CASMI26/RSNA | 2 h |

## Plan (one timed test per day max, each answering one entry decision)
| day | account | test (only if it decides that day's entry) |
|---|---|---|
| Sat 10-24 | Ronen | Son's entry config, faithful timed test (long NVARC), cap A |
| Sun 10-25 | Boss | same, the one changed knob (cap / mask / lanes) |
| Mon 10-26 | Mark | next knob, or replicate if Sat/Sun disagree by < noise |
| Tue 10-27 | Ronen | next candidate |
| Wed 10-28 | Boss | next candidate |
| Thu 10-29 | — | canaries only; leftovers decided Thu evening |
| Fri 10-30 (before 19:00) | any with ≥ 9 h left | use-it-or-lose-it timed test |

Totals: 5 timed tests ≈ 45 quota-h across Ronen/Boss/Mark, plus ~2 canaries per entry change on Jack/Son. No account
goes below its reserve before Thursday; no timed test starts without a stated question and its quota cost in #arc-2.

## Rules
- State the quota cost before every push; no retry loops.
- Timed tests must use the long (hidden-run) NVARC setting from 10-24 on (the 10-22/10-23 timed runs used visible-mode
  fast NVARC, which gave Flash-Next extra clock).
- Experiments that are not real-L4-timing questions go to the GH200 or arc2-jobs boxes, not Kaggle.

Accounts other than Jack's have 30 h/week (Bubba 10-23 19:12). Jack asked the owners (10-23 18:58) whether this use is acceptable given their other competitions; timed tests on an account wait for its owner's OK.
