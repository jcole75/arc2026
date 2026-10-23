# ARC-2 runs API: publishing our internal runs

Every internal ARC-AGI-2 run (accuracy panels with traces, serving speed and lever A/Bs, kernel benches, profiles)
goes to one place: the team pages at **https://arc.markbarney.net/team/arc2-evals** (team Google sign-in). A run
is one JSON document; the site stores it as sent and shows it. Publishing the same key again replaces the run, so
a job can publish as it goes.

The client is one stdlib-only file: [`tools/arc2runs/arc2runs.py`](../tools/arc2runs/arc2runs.py). Copy it next to
a job or put `tools/arc2runs` on `sys.path`.

## Token

Uploads need the site's upload token (ask Son). Put it in `~/.arc2runs/token` (one line), or point
`ARC2_RUNS_TOKEN_FILE` at a file holding it. Never paste it into a command line or a chat; the client never prints
it. `python tools/arc2runs/arc2runs.py check` tells you whether the token works.

## Quick start

```bash
python tools/arc2runs/arc2runs.py check                       # token ok? versions and kinds the site takes
python tools/arc2runs/arc2runs.py validate my_run.json        # check without sending
python tools/arc2runs/arc2runs.py publish my_run.json         # prints the run's page
python tools/arc2runs/arc2runs.py publish out/publish/        # a folder: run.json + trace_<task>_<i>.json
python tools/arc2runs/arc2runs.py delete my-run-key --yes
```

```python
import arc2runs as R

run = R.arms_run(
    "speed", "jc-lanes-k340-1022", "keep-340: 34 vs 40 lanes",
    [R.arm("34 lanes", metrics={"genTokS": 448.4, "lanes": 34, "stepMs": 75.8, "kvTokens": 1123853}),
     R.arm("40 lanes", metrics={"genTokS": 471.0, "lanes": 40, "stepMs": 84.9}, config={"seqsPerEngine": 20})],
    author="jack", question="Do 40 lanes still fit the KV pool and beat 34?", verdict="+5% tok/s, no preemptions",
    model={"name": "Flash-Next keep-340", "dense": "INT8", "kv": "INT4 per token-head", "layout": "DP2 x TP2 + EP4"},
    box={"job": "jc-lanes-k340-1022", "machine": "4x L4", "costUsd": 2.10, "hours": 1.4})
print(R.Client().publish(run))   # -> https://arc.markbarney.net/team/arc2-evals/jc-lanes-k340-1022
```

## The run document (apiVersion 2)

| field | | |
|---|---|---|
| `apiVersion` | required | `2` (version 1 documents, the first eval uploads, are read as accuracy runs) |
| `kind` | required | `accuracy`, `speed`, `kernel` or `profile` |
| `key` | required | the URL key: 1-100 of `a-z 0-9 . _ -`, starting with a letter or digit. Use the box job's client key |
| `title` | | one line |
| `createdAt` | | ISO UTC start of the run, e.g. `2026-10-21T16:23:52Z` (the client defaults to now) |
| `author` | | who ran it: `son`, `jack`, `keith` |
| `question`, `verdict` | | what the run asks, and the one-line answer (shown at the top and in the list) |
| `model` | | config shared by every arm, shown as chips: `name`, `mask`, `dense`, `kv`, `experts`, `indexer`, `layout`, `lanes`, `kernels`, ... any string or number |
| `env` | | env switches shared by every arm, `{NAME: value}` |
| `box` | | `{job, service, machine, costUsd, hours}` |
| `links` | | `[{label, url}]`: GCS traces, the job folder, a PR, a related run (`/team/arc2-evals/<key>`) |
| `notes` | | markdown |
| `tags` | | list of strings |

Any other field is stored and returned as sent.

### accuracy

A panel scored output by output. Adds `panel {name, outputs, note}`, `client {name, effort, maxTokens, attempts,
seed, ...}`, `summary`, `reference [{label, solved, outputs}]` (other systems on the same panel) and `rows`, one per
output:

- `summary`: `outputs`, `ran`, `solved`, `parsed` (answered: a grid could be read), `stop`, `length` (cap-outs: hit
  the token cap), `nearMiss`, `genTokS`, `clientSeconds`.
- `rows[]`: `outputKey` (`<task>_<test index>`, e.g. `7b5033c1_0`), `task`, `testIndex`, `ran`, `finish`
  (`stop`/`length`), `completionTokens`, `promptTokens`, `seconds`, `parsed`, `correct`, `sameShape`, `cellsWrong`,
  `testShape`, `reasoningChars`, `hasTrace`, `refSolved`/`refRuns` (a reference's per-output record), `error`.
- Traces, one per output, after the run: `{apiVersion, key, outputKey, task, testIndex, finish, usage, train,
  testInput, expected, answer, reasoning, content}` (max 3 MiB each). `Client.publish(run, traces)` sends both.

### speed, kernel, profile

Arms compared side by side: the page shows one column per arm, every metric as a row, the best arm per row in green
and each arm's ratio to the baseline arm.

- `arms[]` (1-64), each: `name` (unique, up to 80 characters), `label`, `status` (`ok`, `failed`, `skipped`),
  `error` (why it failed, or a note), `config` and `env` (what differs in this arm; chips), `metrics`
  (`{name: number or null}`, numbers only), `profile`, `details` (anything; folded away), `links`.
- `profile`: `{iterations, spanMsPerIter, gpuBusyFrac, familiesMs: {family: ms per decode step}}`; the page lays the
  families side by side, largest first.
- `baseline`: the arm the others are compared to (default: the first arm that ran).
- `headline`: the metric the runs list shows per arm (default `genTokS`).
- `metricInfo`: `{metric: {label, unit, better: "higher" | "lower"}}` for names not listed below.

Use `speed` for serving A/Bs and levers (lanes, KV dtype, embed-on-host, DBO, speculative decoding), `kernel` for
kernel benches (arms are the kernels), `profile` when the point is where the step goes. A scored panel is always
`accuracy`, levers like budget forcing included: publish one accuracy run per arm and link them.

### Metric names

| name | meaning | better |
|---|---|---|
| `genTokS` | decode tokens/s over the measured window, all lanes | higher |
| `perLaneTokS` | `genTokS / lanes` | higher |
| `promptTokS` | prefill tokens/s over the window | higher |
| `stepMs` | ms per decode step (`1000 * lanes / genTokS`) | lower |
| `lanes` | concurrent sequences | |
| `runningMean` | mean running requests over the window | |
| `windowSeconds` | length of the measured window | |
| `kvTokens` | KV cache pool, tokens per engine | higher |
| `kvGiB` | KV cache memory per engine | higher |
| `kvUsageMax` | max KV usage over the window, 0..1 | |
| `preemptions` | preemptions over the window | lower |
| `weightsGiB` | weights per GPU | lower |
| `serverReadySeconds` | server start to ready | lower |
| `solved`, `parsed`, `capOuts` | accuracy as an arm metric | higher, higher, lower |
| `<what>.m<rows>Us`, `<what>.m<rows>Ms` | a kernel timing at `rows` rows, e.g. `gdn_in_qkvz.m17Us`, `denseMsPerStep.m17` | lower |

Other names are fine: names with a unit part (`...Ms...`, `...Us...`, `...Seconds`) rank lower-is-better,
`...TokS...` higher-is-better, the rest are shown unranked unless `metricInfo` says otherwise.

## Limits and errors

Run documents up to 4 MiB, traces up to 3 MiB, 600 writes an hour per address. The client validates before
sending and retries 429/5xx with backoff. The site answers:

| status | error | meaning |
|---|---|---|
| 400 | `bad_key`, `bad_output` | the key or output key is malformed |
| 400 | `bad_document`, `bad_kind`, `unsupported_version`, `bad_arms` | the document does not match its kind; the message says what |
| 401 | `unauthorized` | missing or wrong token |
| 404 | `not_found` | a trace for a run that has not been published |
| 413 | `too_large` | over the size cap |
| 503 | `eval_uploads_not_configured`, `no_database` | the site is not set up for uploads |

HTTP, for other languages: `PUT /api/team/arc2-evals/machine/runs/<key>` (the document),
`PUT .../runs/<key>/traces/<task>_<i>`, `DELETE .../runs/<key>`, `GET /api/team/arc2-evals/machine/schema`, all
with header `X-ARC2-Eval-Token: <token>` and JSON bodies.

## Son's fnx jobs

The fnx box jobs (`D:\codex-work\arc2-vllm-fnx\jobs`) publish through this client from their downloads:

- accuracy: `python jobs/fnx_acc_k340/publish_evals.py <download> --key <client key> --arm int8 --cost 4.09`
- anything with serving phases or a kernel bench (`<phase>/summary.json`, `k8bench/k8bench.json`,
  `events.jsonl`): `python jobs/publish_run.py <download> --key <client key> --cost 1.36 [--question ..]
  [--verdict ..]`; both take `--dry-run` to write and validate `<download>/publish/run.json` first.
