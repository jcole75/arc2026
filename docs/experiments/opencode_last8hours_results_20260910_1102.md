# OpenCode results completed in the last eight hours

Window: September 9 about 10:02pm through September 10 about6:02am America/Chicago (03:02–11:02UTC). Sources are final host scores and immutable terminal clocks, not file modification times. All scored runs below use the same exposed ARC-AGI-2 public-evaluation random15 panel (15tasks,23queries). Top1 equals top2 for these runs. Two seeds repeat the same tasks; they are not30independent items.

| Configuration | Official top2 points, seed10 / seed09 where paired | Startup-inclusive time per run |
|---|---:|---:|
| Teacher analysis followed by27B coder, early-code instruction | 6/15 | 54.73min including teacher |
| Direct early-code recovery | 2/15,1/15 | 16.6min |
| Six-step ordinary-thinking rescue | 2/15,2/15 | 16.6min |
| Nonthinking rescue | 2/15,0/15 | 16.6min |
| First candidate then thinking repair | 5/15,2/15 | 16.6min |
| Preload training/workspace context | 3/15,2/15 | 16.6min |
| Preserve partial candidates | 1/15 | 16.6min |
| Request code after three unchanged steps | 0/15,1/15 | 16.6min |
| Two-step rescue watchdog | 1/15,2/15 | 16.6min |
| Medium reasoning | 2/15,2/15 | 16.6min |
| Outer AIRV, maximum two samples | 1/15,2/15 | 16.6min /18.5min |
| Executable-first prompt | 1/15 | 16.6min |
| Dedicated text-only server, corrected admission | 2/15 | 16.6min |
| Rescue restricted to immediate code commitment | 1/15 | 16.6min |

These are23completed scored GH200 runs. The strongest fast arm's mean3.5/15 equals the earlier strong original's observed6/15 and1/15 mean; total paired time1987.1s versus4200.2s, or47.3%. This is preliminary efficiency evidence, not stable40% success or a competition result. The only40% run in this window was the slower teacher/coder pipeline. All newer fast variants failed to establish an improvement over the stronger first-candidate control.

Actual four-L4 feasibility v3 completed at0/15 in27.85min. Reaching model readiness consumed13.22min. It then ran inference under the remaining public budget but returned no completed answers. Two preceding L4 attempts were infrastructure failures (unsupported bridge flag, then model-alias mismatch), taking14.90and14.21min; neither is a model-quality score. The first GH text-only attempt also failed admission before solving and was corrected; its242.78s cost is retained separately.

The L4 trajectory audit found exploratory rescue loops, including45valid toolcalls without writing code on one task. The GH commitment-only treatment fixed that delivery behavior:9rescues eachusedonewrite/edit, onepassedtrainingimmediately, eightenteredfullthinkingrepair andnoneof thosepassedtrainingbycutoff. Anothertrainingpassingcandidate missedthequery. Thus reducingtokens/writingearlier doesnot byitself improveofficialscore.

The executable-first audit also found naturally returned nonstub programs that failedtraining butdidnot getanothermodelturn withthatfeedback. A separateexperiment repairingthat transitioniscurrentlyrunning; itwasnotincludedinthetablebeforeterminal. The nextprepared alternative gives12initial unchangedsteps insteadof6, keepingthe same990sglobalbudget. No currentrunningbundlewasmutated.

Competition submission56135363, the previouslytested4L4c16configuration, remainsPENDINGasof11:03UTC. The public-onlyfeasibilitytestsabove arenot itsleaderboardscore. The40%-at-half-timegoal, independentconfirmation andactual4L4validation remainunmet.

Machine-readable selected final-score rows: /tmp/last8_opencode_results.json. Individual experimentreportsandemailreceiptsareunder eval_out/<run_id>.
