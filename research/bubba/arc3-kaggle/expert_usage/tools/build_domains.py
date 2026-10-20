"""
Author: Claude Opus 5.5 (Bubba sub-agent, idle-experts-what-they-do)
Date: 29-September-2026
PURPOSE: Build the labelled non-ARC probe set used to find out what Flash-Next's idle experts are for.
  One JSONL per domain under OUT_DIR (default ~/expert-probe-data), each line one request:
    {"kind": "text", "text": ...}                       -> sent raw to /v1/completions (no chat template)
    {"kind": "chat", "messages": [...]}                 -> sent to /v1/chat/completions (casual chat)
    {"kind": "image", "image": path, "text": prompt}    -> chat request with one picture (vision path)
  Sources are public (Wikipedia random articles, Project Gutenberg, PubMed abstracts, arXiv LaTeX,
  PubChem, EUR-Lex / Gutenberg law, Mastodon public posts, GitHub raw files, public CSVs) or local
  (Python stdlib, node_modules, cargo crate sources, farm camera photos) or generated here (numeric
  tables, grids/coordinates, text-in-image renders). Nothing from any ARC game. Over-collects by
  characters; the sender (drive_domains.py) caps each domain by the server's own token count.
  Writes OUT_DIR/manifest.json with per-domain source notes, line counts, chars, and sha256.
  Usage: python3 build_domains.py [OUT_DIR] [only_domain,...]
SRP/DRY check: Pass - data collection only; sending lives in drive_domains.py, counting in the server hook
  (make_patch_full.py), analysis in analyze_domains.py.
"""
import concurrent.futures as cf, glob, gzip, hashlib, html, io, json, os, random, re, sys, tarfile, time
import urllib.parse, urllib.request

OUT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/expert-probe-data")
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
UA = "BubbaExpertProbe/1.0 (research probe; low volume)"
rng = random.Random(20260929)
os.makedirs(OUT, exist_ok=True)
MANIFEST = os.path.join(OUT, "manifest.json")
manifest = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}


def get(url, timeout=60, data=None, headers=None):
    h = {"User-Agent": UA}
    h.update(headers or {})
    for attempt in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=timeout).read()
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(2 + 3 * attempt)


def chunks(text, size):
    """Split on paragraph boundaries into pieces of about `size` characters."""
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if len(cur) + len(para) > size and cur:
            out.append(cur); cur = ""
        while len(para) > size * 1.5:
            out.append(para[:size]); para = para[size:]
        cur += (("\n\n" if cur else "") + para)
    if cur.strip():
        out.append(cur)
    return [c for c in out if len(c.strip()) > 50]


def write(domain, items, source):
    path = os.path.join(OUT, domain + ".jsonl")
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    blob = open(path, "rb").read()
    chars = sum(len(it.get("text", "")) + len(json.dumps(it.get("messages", ""), ensure_ascii=False)) for it in items)
    manifest[domain] = {"source": source, "lines": len(items), "chars": chars,
                        "sha256": hashlib.sha256(blob).hexdigest()}
    json.dump(manifest, open(MANIFEST, "w"), indent=1, ensure_ascii=False)
    print(f"{domain}: {len(items)} lines, {chars} chars", flush=True)


def want(d):
    return ONLY is None or d in ONLY


def text_items(texts, size):
    items = []
    for t in texts:
        items += [{"kind": "text", "text": c} for c in chunks(t, size)]
    rng.shuffle(items)
    return items


# ---------------------------------------------------------------- natural languages (Wikipedia)
def wiki_random(lang, char_budget, min_chars=1200):
    """Articles from the public wikimedia/wikipedia dump on Hugging Face (20231101 snapshot): one row group
    of the language's first parquet shard read by byte range, articles sampled at random from it. (The
    live Wikipedia API rate-limits a bulk fetch; this reads a few MB per language instead.)"""
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    fs = HfFileSystem()
    files = sorted(f["name"] for f in fs.ls(f"datasets/wikimedia/wikipedia/20231101.{lang}") if f["name"].endswith(".parquet"))
    pf = pq.ParquetFile(fs.open(files[0], "rb", block_size=2 ** 22))
    rows = pf.read_row_group(0, columns=["text"]).column("text").to_pylist()
    rng.shuffle(rows)
    got, total = [], 0
    for txt in rows:
        if len(txt) >= min_chars:
            got.append(txt[:20000]); total += min(len(txt), 20000)
            if total >= char_budget:
                break
    return got


LANGS = {  # code: (char budget, chunk chars). Budgets over-collect; the sender caps by tokens.
    "en": (520_000, 6000), "zh": (220_000, 2500), "ja": (240_000, 2500), "ko": (300_000, 3000),
    "ar": (420_000, 5000), "ru": (480_000, 5000), "de": (520_000, 6000), "es": (520_000, 6000),
    "hi": (380_000, 4000),
    "fr": (260_000, 6000), "th": (160_000, 3000), "he": (220_000, 4000), "el": (220_000, 4000),
    "vi": (240_000, 5000), "tr": (240_000, 5000), "fa": (220_000, 4000), "bn": (180_000, 3500),
    "ta": (160_000, 3000), "sw": (220_000, 5000), "pl": (240_000, 5000),
}
for lang, (budget, size) in LANGS.items():
    d = "lang_" + lang
    if want(d):
        write(d, text_items(wiki_random(lang, budget), size), f"{lang} Wikipedia articles (wikimedia/wikipedia 20231101 dump on Hugging Face, random sample of one row group)")


# ---------------------------------------------------------------- code
def files_text(paths, char_budget, per_file=12000, min_chars=400):
    rng.shuffle(paths)
    out, total = [], 0
    for p in paths:
        try:
            t = open(p, encoding="utf-8", errors="strict").read()
        except Exception:
            continue
        if len(t) < min_chars or "PRIVATE KEY" in t or re.search(r"(sk-[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20})", t):
            continue
        out.append(t[:per_file]); total += min(len(t), per_file)
        if total >= char_budget:
            break
    return out


def gh_files(repo, dirs, exts, char_budget):
    """Raw source files from a public GitHub repo via the contents API (gh CLI for auth'd rate limit)."""
    import subprocess
    out, total = [], 0
    for d in dirs:
        try:
            lst = json.loads(subprocess.run(["gh", "api", f"repos/{repo}/contents/{d}"], capture_output=True,
                                            text=True, timeout=60).stdout)
        except Exception:
            continue
        files = [f for f in lst if isinstance(f, dict) and f.get("type") == "file" and f["name"].endswith(exts)
                 and "_test" not in f["name"]]
        rng.shuffle(files)
        for f in files[:12]:
            try:
                t = get(f["download_url"]).decode("utf-8")
            except Exception:
                continue
            out.append(t[:12000]); total += min(len(t), 12000)
            if total >= char_budget:
                return out
    return out


PY_STD = "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/lib/python3.9"
NM = "/opt/homebrew/lib/node_modules"
CARGO = os.path.expanduser("~/.cargo/registry/src")
CODE_BUDGET = 260_000
if want("code_python"):
    ps = [p for p in glob.glob(PY_STD + "/**/*.py", recursive=True) if "/site-packages/" not in p and "/test" not in p]
    write("code_python", text_items(files_text(ps, CODE_BUDGET), 6000), "CPython 3.9 standard library (local)")
if want("code_js_ts"):
    ps = [p for p in glob.glob(NM + "/**/*.[jt]s", recursive=True)
          if not p.endswith((".min.js", ".d.ts")) and "/dist/" not in p]
    write("code_js_ts", text_items(files_text(ps, CODE_BUDGET), 6000), "JavaScript/TypeScript from global node_modules (local)")
if want("code_c_cpp"):
    ps = glob.glob(CARGO + "/**/*.c", recursive=True) + glob.glob(CARGO + "/**/*.cc", recursive=True) \
        + glob.glob("/opt/homebrew/include/absl/**/*.cc", recursive=True) + glob.glob("/opt/homebrew/include/absl/**/*.h", recursive=True)
    write("code_c_cpp", text_items(files_text(ps, CODE_BUDGET), 6000), "C sources bundled in cargo crates + Abseil C++ (local)")
if want("code_rust"):
    ps = [p for p in glob.glob(CARGO + "/**/src/**/*.rs", recursive=True) if "/tests/" not in p]
    write("code_rust", text_items(files_text(ps, CODE_BUDGET), 6000), "Rust crate sources in ~/.cargo registry (local)")
if want("code_go"):
    write("code_go", text_items(gh_files("golang/go", ["src/strings", "src/net/http", "src/sort", "src/bufio",
                                                       "src/encoding/json", "src/image", "src/sync"], (".go",),
                                         CODE_BUDGET), 6000), "golang/go standard library (GitHub raw)")
if want("code_java"):
    write("code_java", text_items(gh_files("google/guava", [
        "guava/src/com/google/common/collect", "guava/src/com/google/common/base",
        "guava/src/com/google/common/io", "guava/src/com/google/common/math"], (".java",), CODE_BUDGET), 6000),
        "google/guava Java sources (GitHub raw)")
if want("code_shell_sql"):
    sh = [p for p in glob.glob("/opt/homebrew/**/*.sh", recursive=True) + glob.glob(NM + "/**/*.sh", recursive=True)]
    t = files_text(sh, 140_000, min_chars=300)
    t += gh_files("jOOQ/sakila", ["postgres-sakila-db", "mysql-sakila-db"], (".sql",), 60_000)
    t += gh_files("lerocha/chinook-database", ["ChinookDatabase/DataSources"], ("_PostgreSql.sql",), 40_000)
    write("code_shell_sql", text_items(t, 6000), "shell scripts (local Homebrew/node_modules) + SQL (jOOQ/sakila, chinook; GitHub raw)")


# ---------------------------------------------------------------- math / LaTeX (arXiv sources)
if want("math_latex"):
    texts, total = [], 0
    for cat in ["math.CO", "math.AP", "math.NT", "math.PR", "math.AG", "math.DG", "math.OC", "hep-th"]:
        feed = get(f"http://export.arxiv.org/api/query?search_query=cat:{cat}&sortBy=submittedDate&max_results=6").decode()
        for aid in re.findall(r"<id>http://arxiv.org/abs/([^<]+)</id>", feed)[:4]:
            aid = re.sub(r"v\d+$", "", aid)
            try:
                raw = get(f"https://arxiv.org/e-print/{aid}", timeout=120)
                time.sleep(3)
            except Exception:
                continue
            tex = ""
            try:
                with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
                    for m in tf.getmembers():
                        if m.name.endswith(".tex") and m.isfile():
                            tex += tf.extractfile(m).read().decode("utf-8", "ignore") + "\n"
            except tarfile.ReadError:
                try:
                    tex = gzip.decompress(raw).decode("utf-8", "ignore")
                except Exception:
                    tex = raw.decode("utf-8", "ignore") if raw[:1] in b"%\\" else ""
            tex = re.sub(r"(?m)^%.*\n", "", tex)
            if "\\begin" in tex:
                texts.append(tex[:40000]); total += min(len(tex), 40000)
        if total > 450_000:
            break
    write("math_latex", text_items(texts, 5000), "arXiv LaTeX sources, recent papers in math.* and hep-th")


# ---------------------------------------------------------------- chemistry (PubChem)
if want("chem_smiles"):
    lines = []
    cids = rng.sample(range(1, 200_000), 3000)
    for i in range(0, len(cids), 150):
        batch = ",".join(map(str, cids[i:i + 150]))
        try:
            csv = get(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{batch}/property/"
                      "MolecularFormula,SMILES,IUPACName,MolecularWeight,InChI/CSV").decode()
        except Exception:
            continue
        lines += csv.strip().splitlines()[1:]
        time.sleep(0.4)
    blocks = ["CID,MolecularFormula,SMILES,IUPACName,MolecularWeight,InChI\n" + "\n".join(lines[j:j + 25])
              for j in range(0, len(lines), 25)]
    write("chem_smiles", [{"kind": "text", "text": b} for b in blocks],
          "PubChem compound properties (formula, SMILES, IUPAC name, InChI) for random CIDs")


# ---------------------------------------------------------------- Gutenberg (poetry, fiction, law fallback)
def gutenberg(n):
    """Plain text from a Project Gutenberg mirror (gutenberg.org itself was returning 504 on 29-Sep)."""
    ds = str(n)
    sub = "/".join(ds[:-1]) if len(ds) > 1 else "0"
    for base in ["http://mirror.csclub.uwaterloo.ca/gutenberg", "https://mirrors.xmission.com/gutenberg",
                 "https://gutenberg.pglaf.org"]:
        for fn in [f"{n}-0.txt", f"{n}.txt", f"{n}-8.txt"]:
            try:
                t = get(f"{base}/{sub}/{n}/{fn}", timeout=60).decode("utf-8", "ignore")
            except Exception:
                continue
            s = t.find("*** START"); e = t.find("*** END")
            return t[t.find("\n", s) + 1:e] if s >= 0 and e > s else t
    print("gutenberg miss", n, flush=True)
    return ""


def middle(t, n):
    a = max(0, len(t) // 2 - n // 2)
    return t[a:a + n]


if want("poetry"):
    write("poetry", text_items([middle(gutenberg(n), 70_000) for n in [1322, 1041, 12242, 2383, 574, 26715]], 4000),
          "Project Gutenberg poetry: Leaves of Grass, Shakespeare's Sonnets, Dickinson, Keats-era anthologies, Blake, others")
if want("fiction"):
    write("fiction", text_items([middle(gutenberg(n), 60_000) for n in [1342, 1661, 2701, 84, 98, 11, 174]], 6000),
          "Project Gutenberg English novels (Austen, Doyle, Melville, Shelley, Dickens, Carroll, Wilde), middle sections")


# ---------------------------------------------------------------- legal
if want("legal"):
    texts = []
    for celex in ["32016R0679", "32024R1689"]:  # GDPR, EU AI Act
        try:
            h = get(f"https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}", timeout=120).decode("utf-8", "ignore")
            t = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", "", h)))
            t = re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", t))
            if "Article" in t and len(t) > 50_000:
                texts.append(middle(t, 220_000))
        except Exception:
            pass
    src = f"EUR-Lex: GDPR and EU AI Act (English HTML), {len(texts)} of 2 fetched"
    if sum(map(len, texts)) < 200_000:
        texts += [middle(gutenberg(n), 150_000) for n in [30802, 5]]
        src += " + Project Gutenberg: Blackstone's Commentaries, US Constitution"
    write("legal", text_items(texts, 6000), src)


# ---------------------------------------------------------------- medical (PubMed abstracts)
if want("medical"):
    texts = []
    for term in ["randomized controlled trial[pt] AND 2023[dp]", "case reports[pt] AND 2022[dp]",
                 "clinical guideline AND pharmacology AND 2021[dp]", "systematic review[pt] AND oncology AND 2024[dp]"]:
        es = json.loads(get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
            dict(db="pubmed", term=term, retmax=160, retmode="json"))))
        ids = es["esearchresult"]["idlist"]
        for i in range(0, len(ids), 80):
            texts.append(get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode(
                dict(db="pubmed", id=",".join(ids[i:i + 80]), rettype="abstract", retmode="text")), timeout=120).decode())
            time.sleep(0.5)
    write("medical", text_items(texts, 6000), "PubMed abstracts (trials, case reports, pharmacology, oncology reviews)")


# ---------------------------------------------------------------- casual chat (DailyDialog)
if want("casual_chat"):
    items = []
    try:
        urls = json.loads(get("https://huggingface.co/api/datasets/roskoN/dailydialog/parquet/full/train"))
    except Exception:
        urls = []
    rows = []
    try:
        import pyarrow.parquet as pq
        for u in urls[:1]:
            tb = pq.read_table(io.BytesIO(get(u, timeout=300)))
            rows = tb.to_pylist()
    except Exception as e:
        print("dailydialog parquet failed:", e)
    for r in rows:
        utt = r.get("utterances") or r.get("dialog") or []
        if len(utt) >= 4:
            msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": u.strip()} for i, u in enumerate(utt)]
            if msgs[-1]["role"] == "assistant":
                msgs = msgs[:-1]
            items.append({"kind": "chat", "messages": msgs})
    rng.shuffle(items)
    # group several dialogues per request so prompts are not all template
    grouped = []
    for j in range(0, min(len(items), 2400), 6):
        m = []
        for it in items[j:j + 6]:
            m += it["messages"] if not m else [{"role": "assistant", "content": "haha ok"}] + it["messages"]
        grouped.append({"kind": "chat", "messages": m})
    write("casual_chat", grouped, "DailyDialog (everyday English conversations), several dialogues per request, chat template")


# ---------------------------------------------------------------- structured data and markup (local)
if want("json_data"):
    ps = [p for p in glob.glob(NM + "/**/*.json", recursive=True) if 800 < os.path.getsize(p) < 400_000
          and "package-lock" not in p]
    write("json_data", text_items(files_text(ps, 320_000, per_file=8000), 6000), "JSON files from global node_modules (schemas, manifests, data)")
if want("markup"):
    ps = glob.glob(NM + "/**/*.md", recursive=True) + glob.glob(NM + "/**/*.html", recursive=True) \
        + glob.glob(NM + "/**/*.yml", recursive=True) + glob.glob(NM + "/**/*.xml", recursive=True) \
        + glob.glob("/opt/homebrew/share/doc/**/*.html", recursive=True)
    write("markup", text_items(files_text(ps, 320_000, per_file=8000), 6000), "Markdown, HTML, YAML, XML from local node_modules / Homebrew docs")


# ---------------------------------------------------------------- emoji-heavy social posts (Mastodon public)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF]")
if want("social_emoji"):
    posts = []
    for inst in ["mas.to", "mstdn.social", "mastodon.world", "techhub.social", "fosstodon.org", "hachyderm.io"]:
        max_id = None
        for _ in range(40):
            q = "limit=40" + (f"&max_id={max_id}" if max_id else "")
            try:
                d = json.loads(get(f"https://{inst}/api/v1/timelines/public?{q}", timeout=30))
            except Exception:
                break
            if not d:
                break
            max_id = d[-1]["id"]
            for s in d:
                t = html.unescape(re.sub(r"<[^>]+>", " ", s.get("content", ""))).strip()
                t = re.sub(r"https?://\S+", "", t)
                if len(EMOJI.findall(t)) >= 1 and len(t) > 30:
                    posts.append(re.sub(r"\s+", " ", t))
            if len(posts) > 3000:
                break
        if len(posts) > 3000:
            break
    rng.shuffle(posts)
    posts = list(dict.fromkeys(posts))
    write("social_emoji", [{"kind": "text", "text": "\n\n".join(posts[j:j + 30])} for j in range(0, len(posts), 30)],
          "Mastodon public timelines (posts with at least one emoji, links stripped)")


# ---------------------------------------------------------------- numbers (real CSVs + generated tables)
if want("numeric_tables"):
    texts = []
    for u in ["https://raw.githubusercontent.com/datasets/co2-ppm/main/data/co2-mm-mlo.csv",
              "https://raw.githubusercontent.com/datasets/gdp/main/data/gdp.csv",
              "https://raw.githubusercontent.com/datasets/population/main/data/population.csv",
              "https://raw.githubusercontent.com/datasets/global-temp/main/data/monthly.csv",
              "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"]:
        try:
            t = get(u).decode()
            texts.append(middle(t, 60_000))
        except Exception:
            pass
    for _ in range(40):  # generated wide tables of floats / ints / dates
        cols = rng.randint(5, 12)
        rows = ["\t".join(f"col_{c}" for c in range(cols))]
        for r in range(60):
            rows.append("\t".join(rng.choice([f"{rng.uniform(-1e4, 1e4):.3f}", str(rng.randint(0, 10**7)),
                                               f"{rng.gauss(0, 1):.6f}", f"20{rng.randint(10, 26)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"])
                                  for _ in range(cols)))
        texts.append("\n".join(rows))
    write("numeric_tables", text_items(texts, 5000), "public CSVs (datasets/* on GitHub: CO2, GDP, population, temperature, S&P 500) + generated numeric tables")


# ---------------------------------------------------------------- grids and coordinates (generated, ARC-adjacent risk probe)
if want("grids_coords"):
    texts = []
    words = ["left", "right", "above", "below", "north", "south", "east", "west", "next to", "diagonal from",
             "inside", "outside", "corner", "edge", "center", "row", "column"]
    for i in range(160):
        kind = i % 4
        if kind == 0:  # digit matrices
            h, w = rng.randint(5, 30), rng.randint(5, 30)
            g = "\n".join(" ".join(str(rng.choice([0, 0, 0, rng.randint(0, 9)])) for _ in range(w)) for _ in range(h))
            texts.append(f"Grid {h}x{w}:\n{g}")
        elif kind == 1:  # dense digit rows without spaces
            h, w = rng.randint(8, 40), rng.randint(8, 40)
            texts.append("\n".join("".join(str(rng.randint(0, 9)) for _ in range(w)) for _ in range(h)))
        elif kind == 2:  # coordinate lists
            texts.append("\n".join(f"point {j}: ({rng.randint(0, 63)}, {rng.randint(0, 63)}) -> ({rng.randint(0, 63)}, {rng.randint(0, 63)})"
                                   for j in range(80)))
        else:  # spatial prose
            s = []
            for _ in range(40):
                s.append(f"The {rng.choice(['red', 'blue', 'green', 'yellow', 'grey'])} {rng.choice(['square', 'block', 'shape', 'tile', 'object'])} "
                         f"is {rng.choice(words)} the {rng.choice(['wall', 'player', 'door', 'key', 'box'])} at row {rng.randint(0, 30)}, column {rng.randint(0, 30)}; "
                         f"move it {rng.choice(['up', 'down', 'left', 'right'])} by {rng.randint(1, 9)}.")
            texts.append(" ".join(s))
    write("grids_coords", text_items(texts, 5000), "generated here: digit grids, coordinate lists, spatial sentences (not from any ARC game)")


# ---------------------------------------------------------------- images (vision path)
if want("image_photos") or want("image_text"):
    from PIL import Image, ImageDraw, ImageFont
    imgdir = os.path.join(OUT, "images"); os.makedirs(imgdir, exist_ok=True)
    if want("image_photos"):
        ph = [p for p in glob.glob(os.path.expanduser("~/GitHub/farm-2026/public/photos/**/*.jpg"), recursive=True)]
        rng.shuffle(ph)
        items = []
        for i, p in enumerate(ph[:60]):
            try:
                im = Image.open(p).convert("RGB"); im.thumbnail((768, 768))
                q = os.path.join(imgdir, f"photo_{i:03d}.jpg"); im.save(q, quality=88)
                items.append({"kind": "image", "image": q, "text": "Describe this picture."})
            except Exception:
                pass
        write("image_photos", items, "farm camera / phone photos from farm-2026 site (birds, coop, yard), resized to 768px")
    if want("image_text"):
        font = None
        for f in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
            if os.path.exists(f):
                font = ImageFont.truetype(f, 18); break
        src_txt = open(os.path.join(OUT, "fiction.jsonl")).read() if os.path.exists(os.path.join(OUT, "fiction.jsonl")) else ""
        paras = [json.loads(l)["text"] for l in src_txt.splitlines()][:60]
        items = []
        for i, t in enumerate(paras[:50]):
            im = Image.new("RGB", (768, 768), (250, 250, 245)); dr = ImageDraw.Draw(im)
            words, line, y = t.split(), "", 12
            for w in words:
                if dr.textlength(line + " " + w, font=font) > 740:
                    dr.text((14, y), line, fill=(20, 20, 20), font=font); y += 24; line = w
                    if y > 740: break
                else:
                    line = (line + " " + w).strip()
            q = os.path.join(imgdir, f"textimg_{i:03d}.png"); im.save(q)
            items.append({"kind": "image", "image": q, "text": "Read the text in this image."})
        write("image_text", items, "generated here: fiction paragraphs rendered as 768px page images")

print("done", OUT)
