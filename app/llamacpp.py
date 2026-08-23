"""Thin wrappers around the llama.cpp binaries.

Everything Doculo does at inference time goes through `llama-embedding` and
`llama-server` — the same llama.cpp toolchain the ADTC evaluator already
requires on PATH for `llama-bench`. No Python bindings, so nothing compiles at
install time, and there is exactly one inference runtime in the whole system.

Both paths force `-ngl 0` (CPU only) to match the Standard Laptop profile: the
challenge targets a machine with integrated graphics, and the profiler measures
CPU-only throughput.

Generation goes through `llama-server` rather than `llama-cli` for two reasons:
the model is loaded once instead of once per question, and the server applies
the model's own chat template, so swapping the GGUF for a different family
needs no prompt-format changes here.
"""
from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import TracebackType

# bge-small-en-v1.5 is a 512-token CLS-pooled encoder. Feeding it more than its
# training window silently truncates, so chunking targets this budget.
EMBED_CTX = 512
EMBED_DIM = 384

_WHITESPACE = re.compile(r"\s+")


class LlamaCppError(RuntimeError):
    """A llama.cpp binary failed or produced unparseable output."""


def require(binary: str) -> str:
    """Resolve a llama.cpp binary on PATH, or explain how to install it."""
    path = shutil.which(binary)
    if not path:
        raise LlamaCppError(
            f"{binary} not found on PATH. Install llama.cpp:\n"
            f"  brew install llama.cpp                 # macOS\n"
            f"  or build from https://github.com/ggml-org/llama.cpp"
        )
    return path


def _flatten(text: str) -> str:
    """Collapse a chunk to a single line — llama-embedding splits input on \\n."""
    return _WHITESPACE.sub(" ", text).strip()


def embed(texts: list[str], model: Path, *, threads: int | None = None) -> list[list[float]]:
    """Embed `texts` in one process launch; returns L2-normalised vectors.

    One launch for the whole batch rather than one per chunk: model load
    dominates the cost for a 36 MB encoder, so per-chunk launches make
    ingestion roughly an order of magnitude slower.
    """
    if not texts:
        return []
    binary = require("llama-embedding")
    lines = [_flatten(t) for t in texts]
    if any(not line for line in lines):
        raise LlamaCppError("cannot embed an empty chunk")

    # `-f` needs a real seekable file; llama.cpp reads it with std::ifstream and
    # gets nothing from a pipe such as /dev/stdin.
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
        fh.flush()
        cmd = [
            binary,
            "-m", str(model),
            "-c", str(EMBED_CTX),
            # Non-causal encoders need the whole sequence in a single ubatch, so
            # batch and ubatch must both be >= the context window.
            "-b", str(EMBED_CTX),
            "-ub", str(EMBED_CTX),
            "--pooling", "cls",        # bge-* pools on the CLS token, not the mean
            "--embd-normalize", "2",   # L2, so cosine similarity is a plain dot product
            "--embd-output-format", "json",
            "-ngl", "0",
            "--no-warmup",
            # No --log-disable here: llama-embedding prints the embedding JSON
            # through the same LOG() channel, so disabling logs discards the
            # actual output. Diagnostics go to stderr; stdout stays clean.
            "-f", fh.name,
        ]
        if threads:
            cmd.extend(["-t", str(threads)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    if proc.returncode != 0:
        raise LlamaCppError(
            f"llama-embedding exited {proc.returncode}\n{proc.stderr[-2000:]}"
        )

    start = proc.stdout.find("{")
    if start == -1:
        raise LlamaCppError(
            f"no JSON in llama-embedding output.\nstdout:\n{proc.stdout[:500]}\n"
            f"stderr:\n{proc.stderr[-800:]}"
        )
    try:
        payload = json.loads(proc.stdout[start:])
    except json.JSONDecodeError as e:
        raise LlamaCppError(f"llama-embedding output was not valid JSON: {e}") from e

    vectors = [row["embedding"] for row in payload["data"]]
    if len(vectors) != len(lines):
        raise LlamaCppError(f"expected {len(lines)} embeddings, got {len(vectors)}")
    return vectors


def _free_port() -> int:
    """Ask the OS for an unused loopback port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaServer:
    """A local llama-server process, bound to loopback only.

    Used as a context manager:

        with LlamaServer(model) as llm:
            answer = llm.chat(system, user)

    Binds 127.0.0.1 explicitly — the assistant must not be reachable off the
    machine, and nothing in the request path ever leaves it.
    """

    def __init__(
        self,
        model: Path,
        *,
        ctx_size: int = 4096,
        threads: int | None = None,
        port: int | None = None,
        startup_timeout_s: float = 180.0,
    ) -> None:
        self.model = Path(model)
        self.ctx_size = ctx_size
        self.threads = threads
        self.port = port or _free_port()
        self.startup_timeout_s = startup_timeout_s
        self._proc: subprocess.Popen | None = None
        self._log = tempfile.NamedTemporaryFile(
            "w+", suffix=".log", prefix="doculo-server-", delete=False
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "LlamaServer":
        if not self.model.exists():
            raise LlamaCppError(
                f"model not found at {self.model}\nRun: bash download_model.sh"
            )
        cmd = [
            require("llama-server"),
            "-m", str(self.model),
            "-c", str(self.ctx_size),
            "-ngl", "0",
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--no-warmup",
        ]
        if self.threads:
            cmd.extend(["-t", str(self.threads)])
        self._proc = subprocess.Popen(
            cmd, stdout=self._log, stderr=subprocess.STDOUT, text=True
        )

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise LlamaCppError(
                    f"llama-server exited {self._proc.returncode} during startup:\n"
                    f"{self._tail_log()}"
                )
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(0.25)
        self.stop()
        raise LlamaCppError(
            f"llama-server did not become healthy within {self.startup_timeout_s:.0f}s:\n"
            f"{self._tail_log()}"
        )

    def _tail_log(self, n: int = 2000) -> str:
        try:
            self._log.flush()
            return Path(self._log.name).read_text(errors="replace")[-n:]
        except OSError:
            return "(server log unavailable)"

    def chat(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 320,
        temperature: float = 0.0,
        seed: int = 42,
        repeat_penalty: float = 1.15,
    ) -> tuple[str, dict]:
        """One greedy chat completion; returns (text, usage).

        Greedy by default on purpose: an answer quoting a payment term or an
        invoice total must be reproducible, and sampling is where small models
        invent figures that were never in the context.

        The repeat penalty is not cosmetic — greedy decoding on a 1-2B model
        reliably falls into restating the same sentence until it hits the token
        limit, which is what this prevents.
        """
        body = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
                "repeat_penalty": repeat_penalty,
                "cache_prompt": True,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                payload = json.load(r)
        except urllib.error.HTTPError as e:
            raise LlamaCppError(
                f"llama-server returned {e.code}: {e.read()[:500]!r}"
            ) from e
        except urllib.error.URLError as e:
            raise LlamaCppError(
                f"could not reach llama-server at {self.base_url}: {e}\n{self._tail_log()}"
            ) from e
        return payload["choices"][0]["message"]["content"].strip(), payload.get("usage", {})

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None
        try:
            self._log.close()
        except OSError:
            pass

    def __enter__(self) -> "LlamaServer":
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
