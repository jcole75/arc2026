<!--
Author: Claude Opus 5.5 (Bubba sub-agent, idle-experts-what-they-do)
Date: 29-September-2026
PURPOSE: What the Flash-Next experts that our ARC-3 games never or barely use are actually for. Sends a
labelled probe set of forty-one non-ARC text/image domains (twenty natural languages, seven kinds of code,
math/LaTeX, chemistry, poetry, fiction, law, medicine, casual chat, JSON, markup, emoji posts, numeric
tables, generated grids/coordinates, photos, text-in-image) through the full 512-expert Flash-Next on
Jethro with the routing-counter hook, and compares every expert's per-domain use with its use on our ARC
training-game turns (the 7.07M-token control from docs/2026-09-28-arc-expert-usage.md §8). Covers the 42
never-routed experts, the ~1,000 barely-used ones, and all 6,144 experts Son's prune384 cut; flags cut
experts that fire on ARC-adjacent text. Measurement only; no model was changed or built.
SRP/DRY check: Pass - reuses the §8 serving recipe (serve_full.sh MODE=eu), hook (make_patch_full.py,
unchanged) and ARC counters (raw/stats_full_combined.json); new code is only the probe builder, the
sender and the analysis (arc3-kaggle/expert_usage/tools/{build,drive,analyze}_domains.py).
-->

# What the idle experts do — 29-Sep-2026

## Plain summary

**The experts our games don't use are the model's general-knowledge and other-languages experts.**
Son's cut takes away about one expert-choice in seventy on our game turns, but between a fifth and a third
of the routing on almost anything else: about a third for Chinese, Japanese, Korean, Hindi, Arabic,
Russian and most other languages; close to a third for medical abstracts, JSON and emoji-heavy posts;
about a fifth for plain English encyclopedia text and most code. Math, chemistry notation and tidy
grid-like text lose least — but one kind of number text, long rows of varied digits, loses a lot (point 5).

1. **The deepest never-used experts are Chinese experts.** Of the 35 never-used experts in the last six
   layers, most fire mainly on Chinese text, a few on Japanese, Korean or Vietnamese, one weakly on
   Spanish/German. Several are among the busiest experts in their layer on Chinese (one in the last layer
   gets nearly nineteen times an average expert's share on Chinese and little elsewhere).
2. **Five experts looked dead to everything we sent.** Four in the first layer and one in the last got zero
   picks across all forty-one domains (about three million tokens) as well as ARC; two more early ones got
   only a handful. Whatever they serve (rare scripts, unusual tokens) is not in this probe set.
3. **The ~1,000 barely-used experts are general-purpose, mostly languages and code.** Nine in ten of them
   reach at least average use in some domain; over two-fifths have a clear home in natural language, the
   rest mostly in code, law/medicine, chat, emoji posts and JSON/markup.
4. **All of Son's 6,144 cut experts are spread the same way.** Nearly all (about 94%) reach average use in
   at least one probe domain; only 24 never reach even a tenth of average anywhere. By home domain:
   languages first, then code, law/medicine, JSON/markup, images, emoji posts, chat. This is consistent
   with a mask computed on ARC traffic: it keeps what the games need and drops the rest of the world.
5. **Risk worth knowing about: long rows of random digits.** A probe of dense digit rows (no spaces,
   random digits) puts about a fifth of its routing on cut experts, and in one middle layer most of it.
   Our real game boards are dense rows too, but of long runs of the same colour letter; those use the
   kept experts (ARC loses only about one-seventieth). So a game with very busy, high-variety boards, or an
   agent that prints lots of varied numbers, would lean on experts the pruned model no longer has. Spaced
   grids, coordinate lists and spatial sentences ("the red block is left of the door at row 3") are much
   safer — between a twentieth and a fourteenth. About 260 cut experts are specialists for numbers/grids
   by our evidence rule; none is used by ARC at even half an average expert's rate, most at a tenth or less.

**What it means:** Son's mask is an ARC mask, not a general one. That's the point of it, and the games
don't miss what was cut. But the pruned model should not be trusted for anything outside the games — other
languages, reference knowledge, medical text — and a harness change that feeds the model varied digit
strings (for example printing raw grids as numbers instead of the letter rows it uses now) should be
checked against the full model first.

## 1. What was measured

**Model and hook.** The full, unpruned Flash-Next (512 experts per layer, rebuilt on Jethro, §8 of
`docs/2026-09-28-arc-expert-usage.md`) served in measurement mode (`serve_full.sh`, `MODE=eu`, eager, 2 GB
KV, two lanes), with the unchanged counting hook `tools/make_patch_full.py` (router picks, router weight,
top-1, and on every 32nd token each routed expert's output norm). Counters were zeroed per domain by
arming the hook with the domain's name, and a tiny flush request forced the final save.
**Check: for every domain the saved token counter equals the server-reported prompt tokens plus the
one-token flush, in all 48 layers** (46 of 46 domain files). Speed on this box with the hook armed: about
450 prompt tokens a second.

**Usage measure.** `rel` = an expert's summed renormalised top-10 router weight divided by tokens, times
512 — its share of the layer's routing relative to an average expert (1.0 = average, 0 = never picked).
Same statistic as §8, so ARC and probe numbers are directly comparable.

**Expert sets** (from the ARC control, 7.07M tokens):
- **ARC-never**: 42 experts with zero ARC picks (layer 0: 6, layer 1: 1, layers 42–47: 4, 3, 5, 8, 7, 8).
- **ARC-barely**: 1,034 experts with ARC `rel` under 0.01 (under 1% of an average expert's share).
- **Son-cut**: the 128 per layer (6,144 total) removed by Son's prune384. Every ARC-never and ARC-barely
  expert is in Son's cut.

**"Home" rule** (evidence floor, per the method review): a domain is named an expert's home only if the
expert got at least 50 picks there, `rel` ≥ 0.5 there, and `rel` there is at least 3× the expert's median
across all 41 probe domains. Otherwise it is "broad" (median domain uses it at half-average or more) or "no
clear home".

**Probe set** (41 domains, 3.03M tokens; built by `tools/build_domains.py`, sources in
`domains/probe_manifest.json`; nothing from any ARC game, held-out or otherwise):

| Domain | Source | Tokens |
|---|---|---|
| 20 languages (en, zh, ja, ko, ar, ru, de, es, hi at ~120k; fr, th, he, el, vi, tr, fa, bn, ta, sw, pl at ~60k) | Wikipedia articles (public `wikimedia/wikipedia` dump, random sample) | 1.87M |
| Code: Python, JS/TS, C/C++, Rust, Go, Java, shell+SQL (~60k each) | local CPython stdlib, node_modules, cargo crates; golang/go, guava, sakila, chinook on GitHub | 0.43M |
| Math/LaTeX | arXiv LaTeX sources, recent math and hep-th papers | 70k |
| Chemistry | PubChem: formula, SMILES, IUPAC name, InChI for random compounds | 69k |
| Poetry, fiction | Project Gutenberg (Whitman, Shakespeare, Dickinson, Blake…; Austen, Doyle, Melville, Shelley, Dickens, Carroll, Wilde) | 62k, 63k |
| Legal | Gutenberg: Blackstone's Commentaries (18th-century English law) + US Constitution (the EUR-Lex GDPR / AI Act fetch returned nothing) | 43k |
| Medical | PubMed abstracts (trials, case reports, pharmacology, oncology reviews) | 62k |
| Casual chat | DailyDialog everyday conversations, through the chat template | 101k |
| JSON, markup | local node_modules JSON; Markdown/HTML/YAML/XML | 61k, 62k |
| Emoji social posts | Mastodon public timelines, posts with emoji (mixed languages) | 36k |
| Numeric tables | public CSVs (CO₂, GDP, population, temperature, S&P 500) + generated tables | 66k |
| Grids/coords | generated here: digit grids, dense digit rows, coordinate lists, spatial sentences | 62k |
| Photos, text-in-image | farm photos (768 px); fiction paragraphs rendered as page images; vision path | 24k, 32k |

Text domains were sent raw (no chat template); chat and images through the chat template.
**Side checks** (kept out of the home rule because they re-use other domains' text): English Wikipedia
wrapped in the chat template (61k), and the grids probe split into its four kinds (spaced grids, dense
digit rows, coordinate lists, spatial sentences; 153k together).

## 2. How much of each domain's routing lands on Son's cut

"Cut share" = share of the full model's router weight that goes to experts Son removed (mean over layers;
worst layer in brackets). Same for the ARC-barely and ARC-never sets. Last column: how many cut experts
this domain drives to at least average use.

| Domain | Group | Tokens | Cut share | Worst layer | ARC-barely share | ARC-never share | Cut experts ≥ average |
|---|---|---|---|---|---|---|---|
| lang_zh | language | 121,850 | 33.7% | 52% (L45) | 5.79% | 0.29% | 1863 |
| lang_ta | language | 63,147 | 32.5% | 64% (L1) | 3.07% | 0.01% | 978 |
| lang_ja | language | 121,949 | 32.3% | 57% (L42) | 5.72% | 0.03% | 1531 |
| lang_bn | language | 64,453 | 31.9% | 57% (L1) | 2.88% | 0.00% | 1218 |
| lang_hi | language | 121,942 | 31.3% | 59% (L1) | 2.66% | 0.00% | 1110 |
| lang_th | language | 62,289 | 31.3% | 60% (L1) | 3.65% | 0.00% | 1378 |
| lang_ko | language | 122,105 | 31.2% | 42% (L13) | 4.57% | 0.01% | 1543 |
| lang_ar | language | 122,282 | 31.0% | 51% (L46) | 3.40% | 0.00% | 1335 |
| lang_fa | language | 62,465 | 30.5% | 70% (L46) | 4.02% | 0.00% | 1362 |
| lang_fr | language | 62,664 | 30.4% | 64% (L47) | 4.57% | 0.00% | 1428 |
| lang_ru | language | 121,897 | 30.0% | 56% (L46) | 4.27% | 0.00% | 1346 |
| medical | legal/medical | 61,952 | 29.6% | 48% (L25) | 3.64% | 0.00% | 1401 |
| json_data | JSON/markup | 61,284 | 29.5% | 41% (L11) | 4.13% | 0.00% | 1537 |
| social_emoji | emoji posts | 36,453 | 29.3% | 44% (L27) | 3.85% | 0.00% | 1739 |
| lang_vi | language | 61,807 | 29.2% | 42% (L42) | 3.68% | 0.01% | 1506 |
| lang_sw | language | 62,610 | 29.1% | 57% (L1) | 3.42% | 0.00% | 1334 |
| lang_de | language | 120,985 | 29.1% | 62% (L44) | 3.85% | 0.00% | 1476 |
| lang_pl | language | 61,626 | 28.9% | 59% (L45) | 4.26% | 0.00% | 1553 |
| lang_el | language | 61,965 | 28.6% | 56% (L46) | 2.54% | 0.00% | 1252 |
| lang_tr | language | 62,865 | 28.5% | 45% (L13) | 2.82% | 0.00% | 1168 |
| lang_es | language | 121,708 | 28.2% | 55% (L47) | 4.72% | 0.00% | 1476 |
| code_shell_sql | code | 61,252 | 27.2% | 41% (L23) | 4.08% | 0.00% | 1236 |
| lang_he | language | 62,335 | 26.2% | 47% (L44) | 3.46% | 0.00% | 1395 |
| markup | JSON/markup | 62,105 | 25.4% | 36% (L20) | 3.20% | 0.00% | 1308 |
| legal | legal/medical | 43,302 | 24.3% | 57% (L5) | 2.32% | 0.00% | 862 |
| code_c_cpp | code | 60,165 | 23.0% | 38% (L5) | 3.81% | 0.00% | 830 |
| lang_en | language | 121,997 | 22.9% | 46% (L5) | 2.24% | 0.00% | 1434 |
| code_java | code | 61,711 | 22.7% | 39% (L19) | 4.33% | 0.00% | 890 |
| code_rust | code | 62,926 | 22.5% | 33% (L21) | 3.28% | 0.00% | 949 |
| *lang_en_chat (side)* | language | 61,461 | 22.3% | 44% (L5) | 2.13% | 0.00% | 1409 |
| code_js_ts | code | 60,337 | 19.8% | 37% (L5) | 3.29% | 0.00% | 893 |
| code_go | code | 61,032 | 18.9% | 39% (L5) | 2.62% | 0.00% | 735 |
| poetry | literary | 61,100 | 18.7% | 46% (L27) | 0.99% | 0.00% | 585 |
| *gridkind_dense (side)* | ARC-adjacent | 24,536 | 18.0% | 69% (L29) | 0.80% | 0.00% | 576 |
| image_photos | images | 24,217 | 17.4% | 34% (L8) | 1.23% | 0.00% | 1074 |
| code_python | code | 61,916 | 16.8% | 42% (L5) | 1.34% | 0.00% | 915 |
| fiction | literary | 62,691 | 16.3% | 51% (L5) | 1.11% | 0.00% | 655 |
| casual_chat | chat | 101,054 | 15.7% | 31% (L28) | 2.48% | 0.00% | 824 |
| image_text | images | 31,851 | 15.2% | 35% (L12) | 0.85% | 0.00% | 761 |
| numeric_tables | ARC-adjacent | 66,467 | 14.2% | 28% (L29) | 1.05% | 0.00% | 858 |
| chem_smiles | chemistry | 69,101 | 11.3% | 33% (L13) | 0.27% | 0.00% | 394 |
| math_latex | math | 70,282 | 10.3% | 18% (L27) | 0.81% | 0.00% | 337 |
| grids_coords | ARC-adjacent | 62,089 | 8.3% | 30% (L13) | 0.35% | 0.00% | 433 |
| *gridkind_coords (side)* | ARC-adjacent | 62,197 | 7.3% | 34% (L13) | 0.33% | 0.00% | 427 |
| *gridkind_prose (side)* | ARC-adjacent | 39,158 | 5.1% | 21% (L13) | 0.25% | 0.00% | 222 |
| *gridkind_spaced (side)* | ARC-adjacent | 26,974 | 5.1% | 26% (L13) | 0.11% | 0.00% | 246 |
| **ARC (control)** | — | 7,074,487 | **1.4%** | 4% (L0) | 0.02% | 0.00% | 0 |

By layer band (cut share, mean over the band's layers):

| Domain | L0–3 | L4–15 | L16–31 | L32–41 | L42–47 |
|---|---|---|---|---|---|
| ARC (control) | 2.7 | 1.9 | 1.5 | 0.8 | 0.5 |
| lang_en | 16.9 | 31.4 | 26.8 | 17.9 | 7.9 |
| lang_en_chat | 16.4 | 30.4 | 26.7 | 16.8 | 7.4 |
| lang_zh | 31.5 | 33.8 | 32.4 | 32.7 | 39.9 |
| lang_ja | 31.8 | 29.3 | 31.3 | 30.5 | 44.0 |
| lang_hi | 36.7 | 33.8 | 30.0 | 26.2 | 34.3 |
| lang_ar | 27.6 | 32.3 | 30.1 | 27.9 | 37.8 |
| code_python | 15.0 | 22.9 | 19.9 | 12.0 | 6.0 |
| math_latex | 9.4 | 12.0 | 10.6 | 9.0 | 9.1 |
| chem_smiles | 9.6 | 16.9 | 13.3 | 7.4 | 2.1 |
| image_photos | 25.0 | 26.7 | 16.7 | 10.5 | 7.3 |
| numeric_tables | 14.3 | 18.1 | 18.6 | 8.8 | 3.6 |
| gridkind_dense | 15.2 | 22.6 | 24.1 | 13.7 | 1.7 |
| gridkind_spaced | 7.8 | 7.5 | 5.5 | 2.6 | 1.5 |

Readings:
- English and code lose most in the middle layers and little in the last six; the non-Latin-script
  languages lose heavily everywhere, including the first layers (script-level token handling: Tamil,
  Bengali, Hindi, Thai and Swahili all peak in layer 1) and the last layers (where the Chinese-specific
  experts sit).
- **The chat template is not the reason ARC looks different.** The same English text raw versus inside
  the chat template gives the same cut share (22.9% vs 22.3%) and the same per-band pattern. ARC's 1.4% is
  about content, not formatting.

## 3. The 42 never-used experts

`rel` on the named domain; "picks" = how many of that domain's tokens routed to it (top-10). "—" = below the
home rule.

| Layer | Expert | What lights it up | Strongest | Home |
|---|---|---|---|---|
| 0 | 181, 244, 271, 413 | nothing: zero picks in all 41 domains | — | — |
| 0 | 424 | one pick (a photo) | 0.002 | — |
| 0 | 236 | a little JS/TS, Rust, Java code | 0.07 (162 picks) | — |
| 1 | 116 | a handful of JSON / Go tokens | 0.003 (5 picks) | — |
| 42 | 148 | Chinese, some Japanese | 3.2 | Chinese |
| 42 | 135, 505, 324 | Chinese, weakly | 0.03–0.34 | — |
| 43 | 179 | Chinese | 2.7 | Chinese |
| 43 | 347 | photos, emoji posts, chat (weak) | 0.08 | — |
| 43 | 432 | Chinese, weakly | 0.07 | — |
| 44 | 93 | Vietnamese, Korean, Chinese | 2.8 | Vietnamese |
| 44 | 157 | Chinese, Japanese, Korean | 1.2 | Chinese |
| 44 | 13, 180 | Chinese | 0.67, 0.86 | Chinese |
| 44 | 112 | Chinese, weakly | 0.05 | — |
| 45 | 340 | Japanese and Chinese | 2.4 | Japanese |
| 45 | 92 | Japanese, Korean, Chinese | 1.4 | Japanese |
| 45 | 478, 91 | Chinese | 2.6, 0.74 | Chinese |
| 45 | 192, 463 | Korean/Japanese/Chinese, weakly | 0.43, 0.13 | — |
| 45 | 38 | Chinese, weakly | 0.23 | — |
| 45 | 506 | Spanish, German, Polish, weakly | 0.17 | — |
| 46 | 117, 183, 309, 79, 160 | Chinese | 0.5–3.5 | Chinese |
| 46 | 28, 449 | Chinese, weakly | 0.19, 0.23 | — |
| 47 | 312 | Chinese (also some Tamil) | **18.9** | Chinese |
| 47 | 432 | Chinese | **10.5** | Chinese |
| 47 | 32, 161 | Chinese (161 also Japanese) | 8.4, 5.4 | Chinese |
| 47 | 5, 130, 267 | Chinese, weakly | 0.24–0.39 | — |
| 47 | 371 | nothing: zero picks in all 41 domains | — | — |

So, all 42 accounted for: **19 have a clear language home (16 Chinese, 2 Japanese, 1 Vietnamese); 5 got
no picks at all; the other 18 are used only weakly — 12 of them lean Chinese, 1 Korean, 1 Spanish, and 4
show only traces (layer-0 expert 236 on code, layer-1 expert 116 on JSON, layer-0 expert 424 and layer-43
expert 347 on photos/chat).** The dead-looking ones (four in layer 0, one in layer 47) may serve tokens this
probe didn't include — other scripts (Armenian, Georgian, Amharic…), rare control or special tokens — or
may simply be unused. We can't tell from this data.

## 4. The barely-used and the cut experts, by layer

Home-domain group counts (home rule above). "none" = no clear home and not broad.

**ARC-barely (1,034):** languages 449, code 170, law/medicine 105, chat 72, no clear home 58, emoji posts
56, JSON/markup 54, numbers 23, images 21, math 7, poetry/fiction 6, chemistry 5, broad 5, grids 3.
930 of them reach at least average use somewhere.

| Layers | Top homes |
|---|---|
| 0–3 | languages 17, none 9, code 6 |
| 4–15 | languages 34, code 19, chat 15, law/medicine 13, images 9, numbers 7 |
| 16–31 | languages 75, code 51, law/medicine 50, chat 28, emoji 23, JSON/markup 17 |
| 32–41 | languages 158, code 60, law/medicine 27, emoji 23, chat 21, JSON/markup 19 |
| 42–47 | languages 165, code 34, none 26, law/medicine 13, JSON/markup 10 |

**Son-cut (6,144):** languages 2,259, code 810, law/medicine 747, JSON/markup 404, images 351, emoji posts
342, chat 282, numbers 188, no clear home 179, poetry/fiction 162, math 120, chemistry 115, broad 107,
grids 78. 5,755 reach at least average use in some domain; 24 never reach a tenth of average anywhere.

| Layers | Top homes |
|---|---|
| 0–3 | languages 197, code 67, images 57, law/medicine 43, none 40, JSON/markup 26 |
| 4–15 | languages 450, law/medicine 216, code 200, images 123, JSON/markup 101, emoji 95 |
| 16–31 | languages 637, code 282, law/medicine 272, JSON/markup 150, emoji 135, chat 114 |
| 32–41 | languages 530, code 168, law/medicine 149, JSON/markup 94, emoji 74, chat 65 |
| 42–47 | languages 445, code 93, law/medicine 67, none 55, JSON/markup 33, emoji 19 |

Images (the vision path) matter mostly early: 180 of the 351 image-home cut experts are in layers 0–15.
Every expert's full profile (top five domains, lift over its median and over ARC) is in
`domains/idle_expert_profiles.json`.

## 5. ARC-adjacent risk

Rule: a cut expert used at least at average level (`rel` ≥ 1, ≥ 50 picks) by the grids or numeric-tables
probe. **1,033 distinct cut experts pass that on one or both.** Most of those are general experts that
those probes also use (their median across domains is not low). The stricter set — cut experts whose
**home** is a grids or numbers probe — is **266** (78 grids, 188 numbers); ARC uses 211 of them at a
tenth of average or less and none at half. Biggest:

| Layer | Expert | Home | `rel` there | ARC `rel` | English `rel` |
|---|---|---|---|---|---|
| 29 | 53 | grids | 31.4 | 0.025 | 0.29 |
| 31 | 261 | numeric tables | 30.6 | 0.027 | 1.42 |
| 15 | 261 | numeric tables | 27.0 | 0.012 | 1.31 |
| 13 | 343 | grids | 25.9 | 0.120 | 0.88 |
| 13 | 53 | grids | 25.5 | 0.061 | 0.22 |
| 20 | 276 | numeric tables | 20.4 | 0.033 | 0.44 |
| 34 | 222 | numeric tables | 18.4 | 0.066 | 0.56 |
| 7 | 463 | numeric tables | 18.2 | 0.121 | 0.30 |
| 18 | 222 | numeric tables | 18.0 | 0.124 | 0.38 |
| 18 | 116 | grids | 17.3 | 0.096 | 1.39 |

(Full list in `domains/arc_adjacent_risk.json`.) Which *kind* of grid text drives it — the four sub-probes:

| Grid kind | Cut share | Worst layer |
|---|---|---|
| Dense rows of random digits, no spaces | **18.0%** | **69% (L29)** |
| Coordinate lists "(12, 7) -> (40, 3)" | 7.3% | 34% (L13) |
| Spatial sentences | 5.1% | 21% (L13) |
| Spaced digit grids | 5.1% | 26% (L13) |
| *ARC game turns (control)* | *1.4%* | *4% (L0)* |

**How ARC's own boards differ.** A training-game transcript (Functional Tiles, arm A) shows the board as
dense rows of hex characters, 64 wide, mostly long runs of one colour (`cccc…cbbbb`), plus Python list
printouts like `[[5,5,5,…]]`. That is dense but low-variety. The random-digit probe is dense and
high-variety, and that is what lands on cut experts — layers 13 and 29 in particular, which have
specialists that respond to varied digit strings (expert 53 in both). **Risk:** a board with many
different colours changing cell to cell, an agent that prints long varied number arrays, or a harness
change to numeric grid text would push more routing onto experts the pruned model no longer has. Check any
such change against the full model before trusting the pruned one with it.

## 6. Caveats

- **Prefill only, one pass per domain.** Routing on text the model reads, not on what it writes while
  playing. Around 60k–120k tokens per domain: enough for averages, not for rare-token behaviour (why the
  six "dead" experts stay unexplained).
- **Domain labels are coarse.** "Home = medical" means medical abstracts use it more than 3× its median,
  not that it knows medicine. Many experts are token- or format-level (scripts, digits, punctuation).
- **Different baselines.** Raw text domains were sent without the chat template; ARC went through it with
  board pictures. The English-in-chat side check shows the template barely moves the cut share, so the
  ARC comparison holds, but images are thin in both (photos 24k tokens, text-in-image 32k).
- **Mixed sources.** Emoji posts mix languages (Mastodon is multilingual) and a few URL fragments; legal
  is 18th-century English law plus the US Constitution, not modern statute or contracts; numeric tables mix real CSVs with generated ones; grids are generated.
- **Output norms were sampled** on every 32nd token (they're in the raw counters but not used here).
- **Draft-token layer** not measured (served without draft tokens), as in §8.

## Files (`arc3-kaggle/expert_usage/domains/`)

| File | What |
|---|---|
| `domain_summary.json` | per domain (+ ARC, side checks): cut / barely / never share, per layer, experts ≥ average |
| `idle_expert_profiles.json` | every ARC-never, ARC-barely and Son-cut expert: top five domains, lift, home |
| `arc_adjacent_risk.json` | grids/numbers risk: per-kind shares, 266 specialists, all ≥ average rows |
| `per_domain_expert_usage.json.gz` | `rel` and pick counts, every domain × 48 layers × 512 experts, plus ARC |
| `probe_manifest.json`, `probe_run_summary.json`, `probe_progress.json` | sources and hashes, per-domain tokens and timing, per-request log |

Tools: `tools/build_domains.py` (probe set), `tools/drive_domains.py` (sender, arms the hook per domain),
`tools/analyze_domains.py` (everything above). Raw hook counters (158 MB JSON) and the probe texts stay on
the Mac Mini under `~/expert-probe-data/` — not committed. Server stopped after the run; Jethro's memory
returned to idle.
