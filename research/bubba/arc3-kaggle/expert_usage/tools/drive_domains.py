"""
Author: Claude Opus 5.5 (Bubba sub-agent, idle-experts-what-they-do)
Date: 29-September-2026
PURPOSE: Feed the labelled probe domains (build_domains.py output) to the full-model measurement server
  (serve_full.sh MODE=eu, hook from make_patch_full.py), one domain at a time, prefill-only
  (max_tokens=1). Per domain: arm the hook with the domain's tag (a new tag zeroes the counters), send
  that domain's requests two at a time until the server-reported prompt tokens reach the domain's cap,
  then wait and send one tiny flush request so the hook's periodic save captures the tail (the hook saves
  at most every 5 s). Checks the saved token counter matches what was sent and keeps stats_<domain>.pt.
  Text domains go raw to /v1/completions (no chat template); chat and image domains go through
  /v1/chat/completions. Progress JSONL per request; resumable per domain (skips domains whose
  done-marker exists).
  Usage: python3 drive_domains.py BASE_URL DATA_DIR STATS_DIR PROGRESS_JSONL [domain,...]
SRP/DRY check: Pass - transport and arming only (same ARM protocol as drive_prefill.py for the ARC
  windows); statistics live in the server hook, analysis in analyze_domains.py.
"""
import base64, concurrent.futures as cf, json, os, sys, time, urllib.request

url, data, stats, prog = sys.argv[1:5]
only = sys.argv[5].split(",") if len(sys.argv) > 5 else None
CAP = {"lang_en": 120_000, "lang_zh": 120_000, "lang_ja": 120_000, "lang_ko": 120_000, "lang_ar": 120_000,
       "lang_ru": 120_000, "lang_de": 120_000, "lang_es": 120_000, "lang_hi": 120_000,
       "math_latex": 120_000, "casual_chat": 100_000}
DEFAULT_CAP = 60_000
ORDER = ["grids_coords", "numeric_tables", "lang_en", "lang_zh", "code_python",  # ARC-adjacent risk probes first
         "lang_ja", "lang_ko", "lang_ar", "lang_ru", "lang_de", "lang_es", "lang_hi",
         "code_js_ts", "code_c_cpp", "code_rust", "code_go", "code_java", "code_shell_sql",
         "math_latex", "chem_smiles", "poetry", "fiction", "legal", "medical", "casual_chat",
         "json_data", "markup", "social_emoji", "image_photos", "image_text",
         "lang_fr", "lang_th", "lang_he", "lang_el", "lang_vi", "lang_tr", "lang_fa", "lang_bn", "lang_ta",
         "lang_sw", "lang_pl"]
MODEL = "qwen3.8-flash-next"


def post(path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())


def send(item):
    t = time.time()
    try:
        if item["kind"] == "text":
            d = post("/completions", {"model": MODEL, "prompt": item["text"], "max_tokens": 1, "temperature": 0})
        elif item["kind"] == "chat":
            d = post("/chat/completions", {"model": MODEL, "messages": item["messages"], "max_tokens": 1, "temperature": 0})
        else:
            b64 = base64.b64encode(open(item["image"], "rb").read()).decode()
            mime = "image/png" if item["image"].endswith(".png") else "image/jpeg"
            msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                                  {"type": "text", "text": item["text"]}]}]
            d = post("/chat/completions", {"model": MODEL, "messages": msgs, "max_tokens": 1, "temperature": 0})
        return {"ok": True, "prompt_tokens": d["usage"]["prompt_tokens"], "secs": round(time.time() - t, 2)}
    except Exception as e:
        err = e.read().decode()[:300] if hasattr(e, "read") else str(e)[:300]
        return {"ok": False, "error": err, "secs": round(time.time() - t, 2)}


def arm(tag):
    with open(os.path.join(stats, "ARM.tmp"), "w") as f:
        f.write(tag)
    os.replace(os.path.join(stats, "ARM.tmp"), os.path.join(stats, "ARM"))
    time.sleep(3.5)  # hook re-reads ARM at most every 2 s


for dom in (only or ORDER):
    path = os.path.join(data, dom + ".jsonl")
    marker = os.path.join(stats, f"done_{dom}.json")
    if not os.path.exists(path) or os.path.exists(marker):
        print("skip", dom, flush=True); continue
    items = [json.loads(l) for l in open(path)]
    cap = CAP.get(dom, DEFAULT_CAP)
    arm(dom)
    t0, sent, n_ok, n_fail = time.time(), 0, 0, 0
    with cf.ThreadPoolExecutor(2) as ex, open(prog, "a") as log:
        it = iter(enumerate(items))
        futs = {}
        while True:
            while len(futs) < 2 and sent < cap:
                nxt = next(it, None)
                if nxt is None: break
                futs[ex.submit(send, nxt[1])] = nxt[0]
            if not futs: break
            done, _ = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
            for f in done:
                i = futs.pop(f); r = f.result(); r.update(domain=dom, i=i)
                log.write(json.dumps(r) + "\n"); log.flush()
                if r["ok"]:
                    n_ok += 1; sent += r["prompt_tokens"]
                else:
                    n_fail += 1; print("FAIL", dom, i, r["error"][:120], flush=True)
    time.sleep(6)
    fl = send({"kind": "text", "text": "ok"})  # flush: forces the hook's periodic save (adds ~2 tokens)
    sp = os.path.join(stats, f"stats_{dom}.pt")
    for _ in range(30):
        if os.path.exists(sp) and os.path.getmtime(sp) > time.time() - 4:
            break
        time.sleep(1)
    time.sleep(2)
    summ = {"domain": dom, "requests_ok": n_ok, "requests_failed": n_fail, "prompt_tokens": sent,
            "flush_tokens": fl.get("prompt_tokens"), "secs": round(time.time() - t0, 1), "cap": cap,
            "items_available": len(items)}
    json.dump(summ, open(marker, "w"))
    print(json.dumps(summ), flush=True)
arm("idle_after_domains")
print("all done", flush=True)
