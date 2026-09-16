# Research continuation: 08:45 UTC September 10

This turn made progress: finalized watchdog seed09, emailed its report/graph, retired the paired watchdog branch; repaired and launched actual Kaggle feasibility v2; prepared, dispatched and wire-verified medium reasoning seed10 on GH200, with paired seed09 queued. Goal remains unachieved. Do not mark complete or blocked.

## GH200 active and queued

Active: `opencode_rlm27_first_candidate_medium_halfbudget_random15_20260910`, STARTED1789029472.0342689 (08:37:52 UTC), controller1821083, dispatcher1821076. Global cutoff990s =>08:54:22 UTC, terminal shortly afterward. Model startup/generation confirmed live. At08:44:26 GPU94%,13active0waiting,75,720/97,871MiB,KV29.22%. Current first5 captured requests: reasoning_effort=medium, chat_template_kwargs enable_thinking=true/effortmedium, max_tokens32000, seed20260910. No capture errors; native history advances and HTTP200 responses complete. MEDIUM_WIRE_OBSERVATION.json persisted. Configuredoutput32768 unchanged, wire32000 matchescontrol. Sourceonly2fileschanged: policyvariant and evaluatorrootconfig/repairvariant. Full inputs identical.

Seed10 PLAN35138cd3495a0e0cbf7e983076092142cf128321e20699be5110d0ba81d471cd; manifest2a6b35e67581ede8677d462bfed656aae4a8c3ffeac257b12526d8182ef4741b; actualremoteargv7b3eac4b4c6611fc52bc1748d8a3e1afa4a13376408e9a3d3764a3e3aa69b5da. FrozenPLAN inherited stale matched_control_run_id from earlier rescue; COMPARISON_RECEIPT clarifies actual matchedcontrol=first_candidate_thinking_repair seed10. Do not mutate dispatchedbundle.

Queued: `opencode_rlm27_first_candidate_medium_halfbudget_seed09_random15_20260910`, dispatcher1825548 confirmedlive waitingoncontroller1821083/TERMINAL. PLANad0c58c710618337c1fd9f987c36cdeb5b6c3e1590e3bedaba0bc7295ed6f1a4; manifesta6b8c1e31bf24b3dc3e1aac3bcab4c58cef2fbb40e98b157308ae9eef4d88e92; actualargv8b430cc82ecfbb0332eea5fbc682bffb0bcaf2fe594128b7ba5e8429a05f2d43. Sourceidenticaltomedium10except_PUBLIC_SEED20260909; fixedinputbytesidentical. No next afterseed09yet. Root ownsdispatch.

Watchers: arc-rlm27-medium-seed10-host-score-20260910.service and seed09 counterpart; poll30. Dashboardcurrentpointerseed10 and queueAPIverifiedseed09. AttransitionpointermustadvanceafteractualSTARTED. Sourcepreparers scripts/prepare_opencode_first_candidate_medium_20260910.py and seed09counterpart. Deployment /tmp/deploy_next_direct.py (alreadyusedtwice; do notrerun). 792.878s between prior terminal and mediumstart is acknowledged operationalidle; don'thideit.

## Watchdog completed

Seed09 terminal1789028679.1560166; 2/15 top1/top2,5completedtasks7queries,993.8028605s,7.2449points/hour. Tokenslowerbound2,855,893=2,479,755prompt+376,138completion;144requests121usage23incomplete. Strictfinalizerpassedpre/postcutoffhashesfull15/23. EMAIL1a08a6d5f9e18329,receiptpersisted. Pairedwatchdog1,2versuscontrol5,2:retire. Reportdoc opencode_rlm27_rescue_watchdog_paired_results_20260910.md. Bothwatchdogseedsregisteredhistoricallydashboard. No goalgain.

## Kaggle active

Existingprivatekernel jcole75/opencode-first-candidate-l4-feasibility now savedversion2, RUNNING verified08:42UTC. Newlocalrun opencode_kaggle_first_candidate_thinking_repair_feasibility_v2_20260910. Pushedaround08:35–36UTC; cap1800s, approximatepublishcompletion09:06UTC (needactualproviderSTARTED forprecise). FourL4/private/offline3datasets/Dockerpin verifiedremote; localandpulledcellSOURCETEXTidentical (Kaggleconvertslisttostring, don'tcomparewholecellobjects). Sourcehash178369573ad8bb33f420506f5956c9b680519d64927941f9ab1cb0e15c720f00. PUSH_RECEIPT+KAGGLE_STATUSsaved, dashboardproviderrootpoints v2, cap/c15/15tasks23queries shown. NoGPU/modelreadinessobservedyetthroughproviderUI; API RUNNING alone.

SixfocusedCPUtests passed. CPU_ADMISSION_SMOKE.json proves actualfallbackargv+boundedworkeradmission and realPRootchild->loopbackbridge->LocalModelRelayfake-modelcall. Actualnotebookuncappedstage/rescuedeadline0/no-task-timeout/full32768 preserved; global1800caponly. Bridgeprobe executes BEFOREmodelassets/startup; exactpanelbytesactive. Patchedarchive b63c49ccc3861d4dbd90490aeb794e382373b5fc71ec72c571916febf62c95ec, manifest37entriespasses. Backportonlyfallback/evaluator/runnerbridgeplumbingandreferencebridge module; solverlogicunchanged.

V1failedbeforeinferenceunsupported--proot-rlm-bridge, no validmodelscore; archivedandemailedpreviously. V2mustnotbesubmittedcompetition; hiddenrerunexplicitrefusal. Competition submission56135363 remainsseparatePENDINGlatestquery. Do not duplicate it. Latestfreshquota25.41635unreservedGPUhoursbeforev2; userpubliccap30minstillapplies.

## Other observations and next work

Read-onlyaudit corrected nativecontrolfinal15taskscomplete7.5/15 in14881.21s; firstwrite1938.75smedian, firsttrainingpass1953.99smedian; primarybottleneckbeforeartifact. Earlyrunnablepromptalreadytested2/15half-time. No evidenceoftooltransportproblem; savedstrongcontrolhelper_calls0. Rescue request loopsdominatefailedstep3tokens.

Contextreuseaudit says native semanticcompactionalreadyactive; relayprefixcompactiondisabled. Prior131k/65k arm hadzeroobservedcompaction; nativecapturedmessagespeak39–48kchars. Proposed65kthresholdlikelynon-test; rootexplicitlydidnotprepare/queue. Distinguishsemanticmodelsummaryfromprefixtruncation. Receipt eval_out/recovery_live_audit_context_reuse_20260910/CONTEXT_REUSE_AUDIT.json prospectiveonly.

Dashboardfocusedtests16passed afterhistory/provider/mediumlabelchanges. APIcurrent+queueandKagglecardchecked. Preparedagentwasinterruptedafterfailingtimelydelivery; rootcreatedmediumbundles. recovery_bundlecompleted; recovery_live_auditcompleted/read-only. NoVastGPUlaunch,newrentals,full120resume,ortraininginthisturn.

Next: verifyactualL4startup/CPUbridgepass, keepstatusfresh; finalizemediumseed10~08:54:25 with tokenaudit+strictfinalizer thenHTMLgraph/email; checkseed09actualstart/pointer; queueusefulnextbeforeseed09terminal~09:11. Preservecurrentfrozenprotocols. Furtherresearchmustimprove6/15half-time, then separateconfirmation, thenactualL4gain; none yetachieved.
