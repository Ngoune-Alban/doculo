"""A local web UI for Doculo.

Bound to 127.0.0.1 and built from a single self-contained page: no CDN
stylesheets, no web fonts, no analytics. A tool whose selling point is that
documents never leave the machine cannot load assets from the internet, and it
has to work with the wifi off.

The model is loaded once when the server starts and stays resident, so asking a
follow-up question costs a prompt evaluation rather than a model load.
"""
from __future__ import annotations

import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from . import config, llamacpp, rag
from .store import Index

_state: dict = {"llm": None, "index": None, "threads": None}

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Doculo — offline document assistant</title>
<style>
  :root { --bg:#faf9f7; --fg:#1c1a17; --mut:#6b645c; --line:#e2ddd6; --accent:#a3441f; --card:#fff; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#17161a; --fg:#eceaf0; --mut:#a09aa8; --line:#2f2c35; --accent:#e08b62; --card:#1f1e23; }
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .wrap { max-width:780px; margin:0 auto; padding:32px 20px 72px; }
  header { border-bottom:1px solid var(--line); padding-bottom:16px; margin-bottom:24px; }
  h1 { margin:0 0 4px; font-size:26px; letter-spacing:-.02em; }
  .sub { color:var(--mut); font-size:14px; }
  .pill { display:inline-block; font-size:12px; color:var(--mut); border:1px solid var(--line);
          border-radius:99px; padding:2px 10px; margin-right:6px; }
  form { display:flex; gap:8px; margin:0 0 8px; }
  input[type=text] { flex:1; padding:12px 14px; font-size:16px; color:var(--fg); background:var(--card);
                     border:1px solid var(--line); border-radius:10px; }
  input[type=text]:focus { outline:2px solid var(--accent); outline-offset:-1px; }
  button { padding:12px 18px; font-size:15px; font-weight:600; color:#fff; background:var(--accent);
           border:0; border-radius:10px; cursor:pointer; }
  button:disabled { opacity:.55; cursor:default; }
  .hint { color:var(--mut); font-size:13px; margin-bottom:26px; }
  .hint code { cursor:pointer; border-bottom:1px dotted var(--mut); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px;
          padding:18px 20px; margin-bottom:14px; }
  .q { font-weight:600; margin-bottom:8px; }
  .a { white-space:pre-wrap; }
  .src { margin-top:12px; padding-top:10px; border-top:1px solid var(--line);
         font-size:13px; color:var(--mut); }
  .src b { color:var(--fg); font-weight:600; }
  .meta { font-size:12px; color:var(--mut); margin-top:6px; }
  .none { color:var(--mut); font-style:italic; }
  .drop { border:1.5px dashed var(--line); border-radius:12px; padding:16px; text-align:center;
          color:var(--mut); font-size:14px; margin-bottom:14px; transition:border-color .15s, background .15s; }
  .drop.over { border-color:var(--accent); background:color-mix(in srgb, var(--accent) 7%, transparent); }
  .drop b { color:var(--fg); }
  .drop input { display:none; }
  .link { color:var(--accent); text-decoration:underline; cursor:pointer; }
  .docs { font-size:13px; color:var(--mut); margin:-4px 0 22px; }
  .docs summary { cursor:pointer; }
  .doc { display:flex; align-items:center; gap:8px; padding:5px 0;
         border-bottom:1px solid var(--line); }
  .doc:last-child { border-bottom:0; }
  .doc .nm { flex:1; color:var(--fg); }
  .doc .ct { font-variant-numeric:tabular-nums; }
  .doc .rm { border:1px solid var(--line); background:transparent; color:var(--mut);
             border-radius:7px; padding:2px 9px; font-size:12px; font-weight:500; cursor:pointer; }
  .doc .rm:hover { border-color:var(--accent); color:var(--accent); }
  .forgot { margin-top:8px; font-style:italic; }
  footer { margin-top:32px; font-size:12px; color:var(--mut); border-top:1px solid var(--line); padding-top:14px; }
</style>
</head>
<body><div class="wrap">
<header>
  <h1>Doculo</h1>
  <div class="sub">Answers from your own documents. Fully offline — nothing leaves this machine.</div>
  <div style="margin-top:12px">
    <span class="pill" id="docs">…</span><span class="pill" id="model">…</span><span class="pill">offline</span>
  </div>
</header>

<form id="f" autocomplete="off">
  <input type="text" id="q" placeholder="e.g. What are the payment terms with our rice supplier?" required>
  <button id="go" type="submit">Ask</button>
</form>
<div class="hint">
  Try:
  <code onclick="fill(this)">What are the payment terms with our rice supplier?</code> ·
  <code onclick="fill(this)">How much did we spend in Q2 2026?</code> ·
  <code onclick="fill(this)">What credit did we agree with Mama Ngozi?</code>
</div>

<div class="drop" id="drop">
  Drop PDFs here, or <span class="link" id="browse">choose files</span> — they stay on this machine.
  <input type="file" id="file" accept="application/pdf,.pdf" multiple>
</div>

<details class="docs" id="docsPanel">
  <summary>Documents in the knowledge base</summary>
  <div id="docList"></div>
</details>

<div id="out"></div>

<footer>Retrieval and generation both run locally through llama.cpp. Sources are taken
from the retrieved passages, never written by the model.</footer>
</div>
<script>
const out = document.getElementById('out');
function fill(el){ document.getElementById('q').value = el.textContent.trim(); }
function esc(s){ const d=document.createElement('div'); d.textContent=s; return d.innerHTML; }
// Models emit markdown bold unprompted. Applied after escaping, so the input is
// already inert and this cannot introduce markup beyond <b>.
function fmt(s){ return esc(s).replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>'); }

function refreshStatus(){
  return fetch('/api/status').then(r=>r.json()).then(s=>{
    document.getElementById('docs').textContent = s.documents + ' docs · ' + s.chunks + ' chunks';
    document.getElementById('model').textContent = s.model;
    const list = document.getElementById('docList');
    list.innerHTML = s.files.map(f =>
      '<div class="doc"><span class="nm">' + esc(f.name) + '</span>' +
      '<span class="ct">' + f.chunks + ' chunk' + (f.chunks === 1 ? '' : 's') + '</span>' +
      '<button class="rm" data-doc="' + esc(f.name) + '" data-owned="' + f.owned + '" title="' +
      (f.owned ? 'Delete this uploaded file and remove it from the knowledge base'
               : 'Remove from the knowledge base. Your file stays where it is.') +
      '">Remove</button></div>'
    ).join('') || '<div class="doc">nothing indexed yet</div>';
    if(s.forgotten.length){
      list.innerHTML += '<div class="forgot">Forgotten, still on disk: ' +
        s.forgotten.map(esc).join(', ') + '</div>';
    }
    list.querySelectorAll('.rm').forEach(b =>
      b.addEventListener('click', () => forget(b.dataset.doc, b.dataset.owned === 'true')));
  });
}
refreshStatus();

async function forget(name, owned){
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = '<div class="q">Removing ' + esc(name) + '</div><div class="a none">…</div>';
  out.prepend(card);
  try {
    const r = await fetch('/api/forget', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({document:name, delete:owned})
    });
    const d = await r.json();
    if(!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    const wasDeleted = d.deleted.includes(name);
    card.innerHTML = '<div class="q">Removed ' + esc(name) + '</div><div class="a">' +
      (wasDeleted ? 'Deleted from disk and removed from the knowledge base.'
                  : 'Removed from the knowledge base. The file is untouched on disk, and will stay out of the index until you restore it.') +
      '</div><div class="meta">corpus now ' + d.documents + ' docs, ' + d.chunks + ' chunks</div>';
    refreshStatus();
  } catch(err) {
    card.innerHTML = '<div class="q">Could not remove ' + esc(name) +
      '</div><div class="a none">' + esc(String(err)) + '</div>';
  }
}

// ── upload ──────────────────────────────────────────────────────────────────
const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
document.getElementById('browse').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => { if(fileInput.files.length) send(fileInput.files); });

// dragover must be cancelled or the browser navigates to the dropped file.
['dragenter','dragover'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault(); drop.classList.add('over');
}));
['dragleave','drop'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault(); drop.classList.remove('over');
}));
drop.addEventListener('drop', e => {
  if(e.dataTransfer.files.length) send(e.dataTransfer.files);
});

async function send(fileList){
  const names = [...fileList].map(f => f.name);
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = '<div class="q">Adding ' + names.length + ' file(s)</div>' +
                   '<div class="a none">reading and embedding…</div>';
  out.prepend(card);
  const body = new FormData();
  for(const f of fileList) body.append('files', f);
  try {
    const r = await fetch('/api/upload', {method:'POST', body});
    if(!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    const bits = [];
    if(d.added.length)     bits.push('<b>Added:</b> ' + d.added.map(esc).join(', '));
    if(d.changed.length)   bits.push('<b>Updated:</b> ' + d.changed.map(esc).join(', '));
    if(d.unchanged.length) bits.push('<b>Already indexed:</b> ' + d.unchanged.map(esc).join(', '));
    if(d.skipped.length)   bits.push('<b>Ignored (not a PDF):</b> ' + d.skipped.map(esc).join(', '));
    if(d.pages_without_text) bits.push(d.pages_without_text + ' page(s) had no text layer and were skipped');
    if(!bits.length) bits.push('Nothing changed.');
    card.innerHTML = '<div class="q">Documents updated</div><div class="a">' +
                     bits.join('<br>') + '</div>' +
                     '<div class="meta">' + d.chunks_embedded + ' chunk(s) embedded · corpus now ' +
                     d.documents + ' docs, ' + d.chunks + ' chunks</div>';
    refreshStatus();
  } catch(err) {
    card.innerHTML = '<div class="q">Upload failed</div><div class="a none">' + esc(String(err)) + '</div>';
  }
  fileInput.value = '';
}

document.getElementById('f').addEventListener('submit', async e => {
  e.preventDefault();
  const q = document.getElementById('q').value.trim();
  if(!q) return;
  const btn = document.getElementById('go');
  btn.disabled = true; btn.textContent = 'Thinking…';
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = '<div class="q">'+esc(q)+'</div><div class="a none">thinking…</div>';
  out.prepend(card);
  try {
    const r = await fetch('/api/ask', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({question:q})
    });
    const d = await r.json();
    let html = '<div class="q">'+esc(q)+'</div><div class="a">'+fmt(d.answer)+'</div>';
    if(d.sources && d.sources.length){
      html += '<div class="src">'+d.sources.map(s=>'<b>Source:</b> '+esc(s)).join('<br>')+'</div>';
    }
    html += '<div class="meta">'+d.seconds+'s · '+(d.completion_tokens ?? '?')+' tokens</div>';
    card.innerHTML = html;
  } catch(err) {
    card.innerHTML = '<div class="q">'+esc(q)+'</div><div class="a none">error: '+esc(String(err))+'</div>';
  }
  btn.disabled = false; btn.textContent = 'Ask';
  document.getElementById('q').value = '';
});
</script>
</body></html>
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["index"] = Index.load()
    print(f"index: {_state['index'].summary}", flush=True)
    print(f"loading {config.model_name()} (CPU)…", flush=True)
    _state["llm"] = llamacpp.LlamaServer(
        config.model_path(),
        ctx_size=config.CONTEXT_CTX_SIZE,
        threads=_state["threads"],
    ).start()

    # Answering /health does not fault the weights in. Without this, the first
    # real question pays ~20s of page-in on top of its own inference while every
    # later one takes ~6s — the worst possible moment to be slowest, since it is
    # the first thing anyone tries.
    t0 = time.monotonic()
    try:
        _state["llm"].chat("You are a helpful assistant.", "Say ready.", max_tokens=1)
    except llamacpp.LlamaCppError as e:
        print(f"warm-up failed, continuing anyway: {e}", flush=True)
    print(f"ready ({time.monotonic() - t0:.0f}s warm-up)", flush=True)
    try:
        yield
    finally:
        _state["llm"].stop()


app = FastAPI(title="Doculo", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return PAGE


@app.get("/api/status")
def status() -> JSONResponse:
    index: Index = _state["index"]
    upload_dir = config.UPLOAD_DIR.resolve()
    files = []
    for key, meta in index.docs.items():
        path = Path(key)
        files.append(
            {
                "name": meta.get("name", path.name),
                "chunks": meta.get("chunks", 0),
                # "owned" means Doculo put the file there, so deleting it is ours
                # to do. Anything else is the user's own file.
                "owned": path.resolve().is_relative_to(upload_dir),
            }
        )
    return JSONResponse(
        {
            "documents": len(index.docs),
            "chunks": len(index),
            "model": config.model_name(),
            "files": sorted(files, key=lambda f: f["name"]),
            "forgotten": sorted(Path(k).name for k in index.excluded),
        }
    )


@app.post("/api/ask")
async def ask(payload: dict) -> JSONResponse:
    question = (payload or {}).get("question", "").strip()
    if not question:
        return JSONResponse({"error": "question is required"}, status_code=400)
    t0 = time.monotonic()
    result = rag.answer(question, _state["index"], _state["llm"])
    return JSONResponse(
        {
            "question": question,
            "answer": result.text,
            "sources": result.sources,
            "grounded": result.grounded,
            "seconds": round(time.monotonic() - t0, 1),
            "completion_tokens": result.usage.get("completion_tokens"),
        }
    )


@app.post("/api/forget")
async def forget(payload: dict) -> JSONResponse:
    """Retire a document from the knowledge base.

    `delete` is honoured only for files Doculo itself stores in documents/. A file
    the user pointed Doculo at is theirs; it is dropped from the index and left
    untouched on disk.
    """
    target = (payload or {}).get("document", "").strip()
    if not target:
        return JSONResponse({"error": "document is required"}, status_code=400)
    index: Index = _state["index"]
    forgotten, deleted = index.forget(target, delete_file=bool((payload or {}).get("delete")))
    if not forgotten:
        return JSONResponse({"error": f"no indexed document matching {target!r}"}, status_code=404)
    index.save()
    return JSONResponse(
        {
            "forgotten": forgotten,
            "deleted": deleted,
            "documents": len(index.docs),
            "chunks": len(index),
        }
    )


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...), folder: str = Form("")) -> JSONResponse:
    """Add PDFs to the corpus and re-index incrementally.

    Files are copied into a folder on this machine and indexed there; nothing is
    forwarded anywhere. Re-indexing only embeds what actually changed, so
    re-uploading the same file costs a text comparison rather than an embed.
    """
    target = Path(folder).expanduser() if folder else config.UPLOAD_DIR
    target.mkdir(parents=True, exist_ok=True)

    saved, skipped = [], []
    for f in files:
        name = Path(f.filename or "").name
        if not name.lower().endswith(".pdf"):
            # Reported back rather than dropped silently — a user who drags in a
            # .docx deserves to be told it was ignored, not left wondering.
            skipped.append(name or "(unnamed)")
            continue
        dest = target / name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(name)

    index: Index = _state["index"]
    report = index.sync(target, verbose=False)
    index.save()
    return JSONResponse(
        {
            "saved": saved,
            "skipped": skipped,
            "added": report.added,
            "changed": report.changed,
            "unchanged": [n for n in report.unchanged if n in saved],
            "chunks_embedded": report.chunks_embedded,
            "pages_without_text": report.pages_without_text,
            "documents": len(index.docs),
            "chunks": len(index),
        }
    )


def serve(*, host: str = "127.0.0.1", port: int = 8000, threads: int | None = None) -> int:
    import uvicorn

    _state["threads"] = threads
    print(f"Doculo on http://{host}:{port}  (Ctrl-C to stop)", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0
