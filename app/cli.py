"""Doculo command line.

    python -m app ingest sample_docs      # index a folder of PDFs
    python -m app ask "What are the payment terms with Sahel Rice?"
    python -m app chat                    # interactive, model stays loaded
    python -m app status                  # what is indexed
    python -m app serve                   # local web UI

argparse rather than click/typer: the point of this project is that it installs
and runs on a modest laptop, so the dependency list stays as short as it can be.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import config, llamacpp, rag
from .store import Index


def _print_report(report) -> None:
    for label, names in (
        ("added", report.added),
        ("changed", report.changed),
        ("removed", report.removed),
    ):
        for n in names:
            print(f"  {label:>8}: {n}")
    if report.unchanged:
        print(f"  unchanged: {len(report.unchanged)} document(s)")


def cmd_ingest(args: argparse.Namespace) -> int:
    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        print(f"not a folder: {folder}", file=sys.stderr)
        return 2
    index = Index.load()
    print(f"indexing {folder}…")
    t0 = time.monotonic()
    report = index.sync(folder)
    if not report.touched:
        print(f"nothing changed — {index.summary}")
        return 0
    index.save()
    _print_report(report)
    print(
        f"done in {time.monotonic() - t0:.1f}s — {index.summary}, "
        f"{report.chunks_embedded} chunk(s) embedded"
    )
    if report.pages_without_text:
        print(
            f"note: {report.pages_without_text} page(s) had no text layer and were "
            f"skipped. Scanned images need OCR, which Doculo does not do yet."
        )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    index = Index.load()
    if not len(index):
        print("nothing indexed yet — run: python -m app ingest <folder>")
        return 0
    print(f"{index.summary}")
    print(f"model:     {config.model_name()}")
    print(f"gguf:      {config.model_path()}")
    print(f"embedder:  {config.EMBED_MODEL.name}")
    print(f"index dir: {config.INDEX_DIR}")
    for folder in sorted(index.roots):
        print(f"folder:    {folder}")
    for key, meta in sorted(index.docs.items(), key=lambda kv: kv[1].get("name", kv[0])):
        print(f"  {meta['chunks']:>4} chunk(s)  {meta.get('name', key)}")
    if index.excluded:
        print("forgotten (present on disk, deliberately not indexed):")
        for key in sorted(index.excluded):
            print(f"        {Path(key).name}")
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    index = Index.load()
    forgotten, deleted = index.forget(args.document, delete_file=args.delete)
    if not forgotten:
        print(f"no indexed document matching {args.document!r}", file=sys.stderr)
        print("run: python -m app status", file=sys.stderr)
        return 2
    index.save()
    for name in forgotten:
        if name in deleted:
            print(f"  deleted and removed from the index: {name}")
        else:
            print(f"  removed from the index: {name} (file left on disk)")
    if args.delete and not deleted:
        print(
            "note: --delete only removes files Doculo itself stores "
            f"({config.UPLOAD_DIR}). Your own files are never deleted."
        )
    print(f"{index.summary}")
    return 0


def cmd_unforget(args: argparse.Namespace) -> int:
    index = Index.load()
    restored = index.unforget(args.document)
    if not restored:
        print(f"{args.document!r} is not on the forgotten list", file=sys.stderr)
        return 2
    index.save()
    print(f"  restored: {', '.join(restored)}")
    print("run `python -m app ingest <folder>` to index it again")
    return 0


def _load_index_or_explain() -> Index | None:
    index = Index.load()
    if not len(index):
        print(
            "nothing indexed yet — run: python -m app ingest <folder>",
            file=sys.stderr,
        )
        return None
    return index


def cmd_ask(args: argparse.Namespace) -> int:
    index = _load_index_or_explain()
    if index is None:
        return 2
    with llamacpp.LlamaServer(
        config.model_path(), ctx_size=config.CONTEXT_CTX_SIZE, threads=args.threads
    ) as llm:
        t0 = time.monotonic()
        result = rag.answer(args.question, index, llm, k=args.top_k)
        elapsed = time.monotonic() - t0
    print()
    print(result.render())
    if args.verbose:
        print()
        cited = {id(h) for h in result.hits}
        for i, h in enumerate(result.retrieved, start=1):
            mark = "*" if id(h) in cited else " "
            print(f"  {mark}[{i}] {h.score:.3f}  {h.chunk.citation}")
        print(f"  {elapsed:.1f}s  {result.usage}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    index = _load_index_or_explain()
    if index is None:
        return 2
    print(f"Doculo — {index.summary}. Loading {config.model_name()}…")
    with llamacpp.LlamaServer(
        config.model_path(), ctx_size=config.CONTEXT_CTX_SIZE, threads=args.threads
    ) as llm:
        print("Ready. Ask a question, or Ctrl-D to quit.\n")
        while True:
            try:
                question = input("? ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not question:
                continue
            t0 = time.monotonic()
            result = rag.answer(question, index, llm, k=args.top_k)
            print()
            print(result.render())
            if args.verbose:
                print(f"\n  {time.monotonic() - t0:.1f}s  {result.usage}")
            print()


def cmd_serve(args: argparse.Namespace) -> int:
    from . import web

    return web.serve(host=args.host, port=args.port, threads=args.threads)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app",
        description="Doculo — offline Q&A over your own business documents.",
    )
    p.add_argument("--threads", type=int, default=None, help="CPU threads for llama.cpp")
    p.add_argument("-v", "--verbose", action="store_true", help="show retrieval scores and timings")
    sub = p.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="index a folder of PDFs")
    ing.add_argument("folder")
    ing.set_defaults(func=cmd_ingest)

    st = sub.add_parser("status", help="show what is indexed")
    st.set_defaults(func=cmd_status)

    fg = sub.add_parser("forget", help="remove a document from the knowledge base")
    fg.add_argument("document", help="filename as shown by `status`, or a full path")
    fg.add_argument(
        "--delete",
        action="store_true",
        help="also delete the file (only for files Doculo stores in documents/)",
    )
    fg.set_defaults(func=cmd_forget)

    ufg = sub.add_parser("unforget", help="undo forget, so the document can be indexed again")
    ufg.add_argument("document")
    ufg.set_defaults(func=cmd_unforget)

    ask = sub.add_parser("ask", help="ask one question and exit")
    ask.add_argument("question")
    ask.add_argument("-k", "--top-k", type=int, default=config.TOP_K)
    ask.set_defaults(func=cmd_ask)

    ch = sub.add_parser("chat", help="interactive session, model loaded once")
    ch.add_argument("-k", "--top-k", type=int, default=config.TOP_K)
    ch.set_defaults(func=cmd_chat)

    sv = sub.add_parser("serve", help="run the local web UI")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except llamacpp.LlamaCppError as e:
        print(f"\nllama.cpp error: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
