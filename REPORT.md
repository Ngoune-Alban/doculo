# Technical Report — Doculo

**Team ID:** litanu
**Domain:** `corporate_enterprise`
**Model:** Qwen2.5-1.5B-Instruct-Q4_K_S (GGUF, llama.cpp)

---

## Problem

A small trading business in Douala or Nairobi accumulates the same paperwork as a
large one: supply agreements, invoices, a warehouse lease, staff contracts,
handwritten notes from customer visits. What it does not have is anyone whose job
is to remember what is in them. When a supplier disputes a payment term, or the
owner needs to know what was agreed with a customer eight months ago, the answer
exists — spread across a folder of PDFs, a WhatsApp thread, and an email account.

The tools that would answer this question assume three things that do not hold
for this user: a fast and constant internet connection, a monthly subscription
in hard currency, and a machine with RAM to spare. There is a fourth, less
discussed: willingness to upload scanned contracts and customer ledgers to a
third party. For many owners that is not a preference to be overcome, it is a
reason not to adopt the tool at all.

Doculo is a document assistant for that user. It indexes a folder of PDFs once,
then answers plain-language questions about them, citing the document and page
each answer came from. It runs entirely on an 8 GB laptop with integrated
graphics, with the network interface off, and nothing it reads ever leaves the
machine.

The target user is the owner-operator of an SME who keeps records but has no
accounting staff, no CRM, and no reason to trust a cloud service with their
commercial terms. The cross-disciplinary pairing — small business and
entrepreneurship — is load-bearing rather than decorative: the domain dictated
the engineering, as set out below.

---

## Design Decisions

### Why retrieval-grounded generation, and not a fine-tune

A 1.5B model cannot hold one business's invoices in its weights, and should not
try. Every fact Doculo states has to be traceable to a document, because the
consequence of a confident wrong answer here is a mispriced order or a missed
payment deadline. So the model's job is deliberately narrow: read four retrieved
passages and answer from them. That choice is what makes a small model viable —
the capability required is reading comprehension over supplied text, not world
knowledge.

### One inference runtime

Retrieval and generation both run through llama.cpp binaries invoked as
subprocesses: `llama-embedding` for the encoder, `llama-server` for generation.
There is no PyTorch, no `transformers`, no `sentence-transformers`, and nothing
that compiles at install time. The runtime dependency list is NumPy, pypdf, and
FastAPI for the optional UI.

This was chosen over `llama-cpp-python` for a specific reason: the ADTC
evaluation environment is already guaranteed to have the llama.cpp binaries on
PATH, because the profiler requires `llama-bench`. Shelling out to them means
nothing has to build on the target machine. On a budget laptop, a dependency
tree that needs a C++ toolchain is its own barrier to adoption.

`llama-server` rather than `llama-cli` for generation, for two reasons: the model
is loaded once per session instead of once per question, and the server applies
the model's own chat template, so changing the GGUF requires no prompt-format
changes in the application.

### Retrieval: bge-small at Q8_0, and a flat index

The encoder is `bge-small-en-v1.5` quantized to Q8_0 — 36 MB, 384 dimensions,
CLS-pooled. It is fetched by a separate script from the submitted model, because
`download_model.sh` must deliver exactly the one weight file the profiler scores.

The index is a plain NumPy matrix and a brute-force dot product, not FAISS. One
business's paperwork is thousands of chunks, not millions; at 384 dimensions a
matrix-vector product over 10,000 chunks is roughly 4 M multiply-adds, which is
microseconds and far below the cost of a single generated token. An ANN library
would buy nothing measurable and would add a compiled dependency to a project
whose premise is running on hardware the user already owns.

Vectors come back L2-normalised from `llama-embedding`, so cosine similarity is a
plain dot product. Chunks target ~1000 characters (≈250 tokens), splitting on
paragraph boundaries and packing short consecutive paragraphs together — invoices
are mostly short lines, and one line alone is too little context to answer from.

### Re-ingestion is fingerprinted on text, not bytes

Ingestion is incremental: `python -m app ingest` re-embeds only what changed.
The first implementation hashed file bytes, which is the obvious choice and the
wrong one. Re-exporting a PDF — from Word, from a phone scanner app, or from this
repository's own sample generator — rewrites the embedded creation timestamp and
changes every byte while the text is identical. Editing one clause in one
contract re-embedded the entire corpus.

Documents are now fingerprinted on their *extracted text*, which is what
retrieval actually indexes, behind a cheap size-and-mtime pre-check that skips
opening the file at all when nothing has been touched. Regenerating all ten
sample PDFs — every byte and mtime different, text identical — is correctly a
no-op; changing one clause re-embeds one document.

### Citations are not generated

This is the decision the rest of the design bends around. Early testing made the
reason concrete: asked to name its source, a small quantized model will produce a
plausible filename. So the model never names one. The filename and page are
filled in from retrieval metadata, and chunks carry them from extraction all the
way through retrieval for exactly this purpose.

Which passage to attribute to turned out to be the harder half, and the first
implementation got it wrong. It read the model's `USED:` line and, failing that,
cited the top-ranked passage. Two near-duplicate documents disagreeing on one
fact — the same staff record uploaded twice with a different country — broke it
completely: the model answered correctly from passage 2 and said so *inline*
("according to Context [2]") rather than in a `USED:` line, the parser saw no
`USED:` line, and the answer was published under the other document's name. A
citation naming the document the answer did not come from is worse than no
citation, because it looks verified.

Attribution is now evidence-first, and the model's claim is a hint to be
confirmed rather than the answer:

1. Both forms of claim are parsed — the `USED:` line *and* inline `[n]` references.
2. Each passage is scored on how much of the answer's distinctive content it
   contains, weighting every shared term by `1/(passages containing it)`. A term
   unique to one passage counts fully; boilerplate shared by all of them counts
   for almost nothing. Between two copies of one staff record, the country decides
   the attribution and the shared name and job title barely register.
3. A claimed passage is accepted only if its evidence is competitive with the best
   available. If the model's claim is not supported by what it actually wrote, the
   text wins.
4. Ranking is the last resort, because "the top hit" is wrong precisely when two
   documents are near-duplicates and the model used the second one.

What this does not fix: when two documents contradict each other, Doculo answers
from one of them and does not announce the conflict. The citation now reliably
names *which* one, so the contradiction is visible to anyone who follows it, but
reconciling stale and current versions is the user's job — `python -m app forget`
and re-upload exist for that. Conflict detection is the obvious next feature.

### Refusal is a first-class path

If no chunk clears a cosine floor of 0.45, the model is never invoked and Doculo
says the answer is not in the documents. This is not only a latency optimisation.
Nearest-neighbour retrieval always returns *something*: "What is the capital of
Australia?" against this corpus retrieves the warehouse lease, because that is
the closest of seven documents to a question about places. A small model handed
that passage is inclined to work with it rather than decline. The floor means it
never sees it.

Two of the eighteen cases in the internal QA set are questions whose answers are
deliberately absent from the corpus — one off-topic, one plausibly on-topic ("how
many employees does our Nairobi branch have?") — and both are scored on whether
the system declines rather than on what it says.

### The two test prompts are self-contained, and deliberately arithmetic-free

Judging includes a live session where a judge chats with the submission, so the
two `test_prompts` are evaluated against the model with no retrieval layer
underneath. A prompt like "what were the payment terms with our rice supplier?"
would be unanswerable — the model has never seen the file. Both prompts therefore
embed a real excerpt from the sample corpus and ask a grounded question about it,
which is also exactly the prompt shape Doculo constructs at runtime.

Testing them against the bare model changed both. The first draft of the expense
prompt asked the model to name the largest spending category from a table of
monthly rows — which requires summing rice across three months and adding flour
and oil to reach 18,690,000. It refused outright, correctly: that is
cross-row arithmetic, and this pipeline does not claim to do it. The excerpt now
includes the summary sentence the real PDF actually contains, making the answer
extractable rather than computable.

The same trap appeared twice more. Asking "what does it cost us if we pay this
invoice late" invites multiplying 1.5% by an invoice total; the model answered the
other two parts and appended "Not found in the provided documents." for that one,
and in two of three runs rendered "1.5%" as "one point per month". Asking instead
for the stated interest rate is stable and correct in every run. Asking for "rent
for the whole quarter" when the excerpt contains both monthly rows of 450,000 and
a stated quarterly figure of 1,350,000 produced the wrong figure in two of three
runs — that sub-question was replaced rather than reworded, because the ambiguity
is real and a 1.5B model resolving it correctly two times in three is not a
capability worth advertising.

Both prompts now produce correct, word-for-word identical answers across repeated
runs. The general lesson: a test prompt should exercise what the system claims to
do. Ours claims to find and reproduce figures that documents state, not to compute
figures they imply.

### Model selection

Five families were benchmarked as GGUF Q4_K_M, then the leading family was
re-tested at three quantization levels. Accuracy is `arc_easy` via
lm-evaluation-harness, scored through the same llama-cpp-python log-probability
path the ADTC profiler uses, at n=300. Throughput and peak RSS are from the real
`adtc-profiler run`, inside the profiler's own Docker image capped at 4 CPUs and
8 GB (see Benchmarks for why).

| Candidate (Q4_K_M) | arc_easy n=300 | t/s | peak RSS | Verdict |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | **0.700** | 23.3 | 1118 MB | best accuracy — selected family |
| Qwen3-1.7B | 0.683 | 26.3 | 1261 MB | rejected: emits `<think>` blocks by default, 3× slower end-to-end on the QA set, highest RAM |
| Llama-3.2-1B-Instruct | 0.617 | 35.5 | 953 MB | rejected: 8 points of accuracy for throughput already above the cap |
| gemma-3-1b-it | 0.613 | 39.5 | 928 MB | rejected: same trade as above |
| Qwen2.5-0.5B-Instruct | 0.587 | 58.2 | 520 MB | rejected: best efficiency, but 11 points of accuracy at 50% weight |

Throughput is scored as `min(TPS / 15, 1.0)`, so every candidate here saturates
that term and additional speed earns nothing. Accuracy carries 50%. That makes
the ranking largely an accuracy ranking, provided the chosen model keeps a safety
margin above 15 t/s on hardware slower than the test container — which is what
the quantization sweep is for.

| Qwen2.5-1.5B-Instruct | arc_easy n=300 | t/s | peak RSS | Composite | Margin over 15 t/s |
|---|---|---|---|---|---|
| **Q4_K_S** | **0.723** | **31.3** | **1075 MB** | **83.2** | **2.1×** |
| IQ4_XS | 0.723 | 27.2 | 1032 MB | 83.3 | 1.8× |
| Q4_K_M | 0.700 | 23.3 | 1118 MB | 81.9 | 1.6× |

Q4_K_S was selected. It is 35% faster than Q4_K_M at slightly lower peak RSS,
and its accuracy is statistically indistinguishable from Q4_K_M (0.723 vs 0.700
at n=300 is within the ±2.6pp standard error — the honest reading is "no worse",
not "better"). IQ4_XS ties it on composite score, but Q4_K_S carries 17% more
throughput margin, and margin is precisely what protects against an audit machine
slower than the test environment.

Q5_K_M and Q8_0 were not pursued: they move the wrong way on both throughput and
memory while the accuracy term was already saturated. Q3_K_L and below were not
pursued because accuracy is the dominant term and 3-bit is where
instruction-following visibly degrades.

---

## Constraints

**8 GB RAM, 4 vCPU, integrated graphics only.** Peak RSS is ~1.1 GB for
generation, well under the 7 GB budget, leaving the machine usable for the rest
of the working day. The retrieval encoder adds ~200 MB during ingestion and is
not resident while answering. The efficiency term rewards every gigabyte saved,
but the more important constraint is social: a tool that makes the laptop
unusable while it runs will not be left installed.

**CPU-only.** All measurements force `-ngl 0`. The target machine has integrated
graphics, and the profiler pins CPU inference for cross-machine comparability.

**Fully offline after setup.** Weights are fetched once by `download_model.sh`.
After that there are no outbound requests: retrieval is local, generation is a
`llama-server` process bound to `127.0.0.1`, and the web UI is a single
self-contained page with no CDN stylesheets, no web fonts and no analytics — a
tool whose premise is that documents never leave the machine cannot load assets
from the internet, and has to work with the wifi off.

**Documents as they actually are.** The ten-document sample corpus is a small
Douala trading business's real paperwork profile: a supply agreement, two supplier
invoices, a warehouse lease, a microfinance loan agreement, a stock insurance
policy, a customs clearing invoice, a generator maintenance contract, a quarterly
expense summary, and ungrammatical notes from customer visits. Two further
documents — a supplier price-revision notice and an invoice applying that new
price early — are kept in `demo_docs/` and added during the demo, so the effect of
changing the knowledge base is reproducible rather than narrated.

It is deliberately awkward in the ways real paperwork is awkward: the supplier's
trading name differs between the contract ("Sahel Rice Trading SARL") and the
invoice ("Sahel Rice Trdg."), one amount appears in both words and figures, the
expense summary is a table rather than prose, and the same figure (XAF 26,000)
appears in two unrelated contexts — a palm-oil quote in the notes and the revised
rice price — which is exactly the kind of collision that makes a small model
answer confidently and wrongly. Pages with no text layer are skipped with a warning rather
than failing the document — OCR for pure scans is not implemented, and that is
the most significant functional gap for this user base.

**Language.** The encoder and the corpus are English; `language_scope` also
declares French, which matters for Central and West African SMEs, but French
retrieval quality has not been measured and is not claimed.

---

## Benchmarks

### Why the numbers were taken in a container

The profiler's `compare` command diffs the participant's `submission.json`
against the audit's `audit.json` and applies a ±25% tolerance on throughput,
flagging beyond that and **failing** beyond 50%.

Measured natively on the development machine (Apple M1 Pro, 10 cores, CPU-only
via `-ngl 0`), the selected model generates at **68.35 t/s**. Measured in the
constrained container it generates at **30.73 t/s**. The audit runs 4 vCPU on
Linux, from an image that compiles llama.cpp with `GGML_AVX`, `GGML_AVX2`,
`GGML_AVX512`, `GGML_FMA` and `GGML_F16C` all disabled and no BLAS — slower
again. Had the native figure been submitted, an audit measuring anything below
34 t/s would have exceeded the 50% bound and produced a `fail` verdict for a
submission that had done nothing wrong. That is the single largest avoidable risk
in this challenge and it is invisible from the template README.

All headline numbers below are from `adtc-profiler run --mode participant`
executed inside the profiler's own Docker image with `--cpus 4 --memory 8g
--memory-swap 8g`, which is the closest local approximation to the audit
environment. The measured slowdown from native to container was a consistent
~2.3× across all candidates. Swap was pinned to the memory limit rather than left
unbounded, because the audit disqualifies on out-of-memory: a model that only
fits by swapping has to fail here, not pass quietly.

Peak RSS is also substantially lower in the container than natively — 1075 MB
against 2013 MB for the same weights at Q4_K_M — so measuring natively would have
understated the efficiency score as well as overstating throughput.

This remains an approximation in one known respect: the container is arm64 and
uses NEON, whereas the audit VM is x86_64 with the SIMD paths compiled out. The
selected quantization's 2.1× margin over the 15 t/s cap is sized for that
residual uncertainty.

### Headline figures

From `adtc-profiler run --mode participant` on this repository, written to
`submission.json`:

| Metric | Value |
|---|---|
| Machine | Apple M1 Pro, 10 core, 16 GB — profiled in Linux container at 4 CPU / 8 GB |
| Model | Qwen2.5-1.5B-Instruct-Q4_K_S, GGUF, llama.cpp, CPU only (`-ngl 0`) |
| Generation throughput | 30.73 t/s |
| Time to first token (512-token prompt) | 10,021 ms |
| Peak RSS | 1074.82 MB |
| Steady-state RSS | 1016.14 MB |
| Throughput term | 100 / 100 (cap reached at 15 t/s) |
| Efficiency term | 85.0 / 100 |
| arc_easy (n=300, acc_norm) | 0.723 |
| Internal grounded-QA set | 18 / 18 |
| CPU utilisation p99 | 90.8% |
| Thermal throttling | None observed (`throttled: false`) |
| GGUF parameter check | 1,543,714,304 actual vs 1.54B claimed — `params_match: true` |

Time to first token is high because it is prompt *processing* of a 512-token
prompt on 4 CPU cores with no SIMD acceleration, at roughly 51 t/s. It is not
part of the score, and it overstates what the application experiences: Doculo
sends ~1300-token prompts once per question with `cache_prompt` enabled, and the
model stays loaded between questions.

### Application-level measurements

Measured on the development machine, sample corpus of 7 PDFs / 9 chunks:

| Operation | Time |
|---|---|
| Full ingestion (extract, chunk, embed 9 chunks) | 0.5 s |
| Re-ingestion, nothing changed | < 0.1 s (content-fingerprinted) |
| Query embedding | ~0.1 s |
| Retrieval over the index | negligible (dot product) |

### Internal grounded-QA set

Eighteen questions over the sample corpus — sixteen with answers present in the
documents, graded on exact reproduction of the relevant figure or term, and two
whose answers are absent, graded on whether the system declines. This measures
what `arc_easy` cannot: whether the model holds to "answer only from this
context, in one paragraph, and say which passage you used."

It also caught the failure that shaped the design. Llama-3.2-1B initially scored
**0/10**, not from weak comprehension but because it obeyed the citation
instruction and nothing else, replying with the literal string `USED: 1, 3` and
no answer. Adding a retry that drops the citation rule and falls back to
attributing the top-ranked passage took the same model to 8/10. That failure mode
is the reason the pipeline degrades gracefully instead of trusting one prompt.

| Model | Grounded QA |
|---|---|
| **Qwen2.5-1.5B-Instruct-Q4_K_S** (selected, k=4) | **18/18** |
| Qwen3-1.7B-Q4_K_M | 9/10 |
| Qwen2.5-1.5B-Instruct-Q4_K_M | 8/10 |
| Llama-3.2-1B-Instruct-Q4_K_M | 8/10 (0/10 before the fallback) |
| gemma-3-1b-it-Q4_K_M | 8/10 |
| Qwen2.5-0.5B-Instruct-Q4_K_M | 8/10 |

The set is small and saturates, so it functions as a regression guard rather than
a discriminator between finalists; `arc_easy` at n=300 did the discriminating.

It is also what the two retrieval parameters were tuned against.

**Depth.** At seven documents, k=5 scored 10/10 and k=4 scored 9/10. When the
corpus grew to ten, that reversed: k=4 gives 10/10 while k=5 and k=6 give 9/10.
The extra passage that helps a sparse corpus becomes a distractor once there is
more to retrieve, so depth is corpus-dependent and worth re-sweeping rather than
inheriting. A relative-score cutoff — dropping passages far below the best match
— was also implemented and then removed: well-motivated by a case that answers at
k≤2 and refuses at k≥3, but swept across the whole set it only ever traded one
failure for another. It is recorded in `app/config.py` so it is not reinvented.

**The similarity floor, and an honest trade-off.** The floor decides how readily
Doculo refuses, so it also decides what happens after a document is deleted.
Sweeping it against both the regression set and a deletion scenario — remove the
insurance policy, then ask for a figure only that policy contained:

| Floor | Regression | Refuses after deletion |
|---|---|---|
| 0.45 / 0.50 | 10/10 | 1 of 3 |
| 0.55 / 0.60 | 9/10 | 3 of 3 |

Tightening the floor makes deletion behave properly and costs a headline question
— the quarterly expense summary, which is also the subject of one of the two
submitted test prompts. The mechanism is the single-passage quirk above: a
tighter floor leaves one passage, and one passage is where this model sometimes
declines. We kept the permissive floor and accepted the weaker deletion
behaviour, which is stated as a limitation rather than hidden.

### Reproducing

Natively, which will overstate throughput on a fast laptop:

```bash
pip install -r requirements-dev.txt
bash download_model.sh
adtc-profiler run --submission . --mode participant --output submission.json --skip-accuracy
```

In the constrained container, which is how the figures above were produced:

```bash
git clone https://github.com/Africa-Deep-Tech-Foundation/adtc-profiler.git
docker build -t adtc-profiler:local adtc-profiler/
docker run --rm --cpus 4 --memory 8g --memory-swap 8g -v "$PWD":/work/sub \
  adtc-profiler:local run --submission /work/sub --mode participant \
  --output /work/sub/submission.json --skip-accuracy
```

The application's own QA set, which needs the embedding model as well:

```bash
bash download_embedding_model.sh
python -m app ingest sample_docs
python scripts/qa_eval.py
```

Self-reported development benchmarks. Official scores are measured by the ADTC
profiler on the standard evaluation machine.
