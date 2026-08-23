# Doculo

**A private, fully offline AI assistant that answers questions from a small business's own documents.**

Africa Deep Tech Challenge 2026 — Laptop LLM track · domain `corporate_enterprise`

Point Doculo at a folder of invoices, contracts, leases and notes. Then ask it
questions in plain language and get answers grounded in those files, each one
citing the document and page it came from. No internet, no subscription, no data
leaving the machine — on a laptop with 8 GB of RAM and no discrete GPU.

```
? What are the payment terms with our rice supplier, and what is the late payment interest?

  Payment is due within thirty (30) days of the invoice date, with a two percent (2%)
  discount for settling within ten (10) days. Amounts outstanding after thirty days
  accrue interest at 1.5% per month, calculated daily.

  Source: supply_agreement_sahel_rice.pdf, page 2
```

---

## Why this exists

Most AI productivity tools assume fast internet, a monthly subscription in hard
currency, and a machine that can spare 16 GB of RAM. Small and medium
businesses are left with the alternative: digging back through folders, WhatsApp
threads and email trying to remember what was agreed, invoiced or promised. And
handing scanned contracts and customer ledgers to a cloud AI service is a real
trust barrier, not a hypothetical one.

Doculo is built for the owner of a trading business in Douala or Nairobi who
keeps their paperwork without accounting staff, without a CRM, and often without
reliable connectivity.

| Use case | Example question |
|---|---|
| Contract & invoice recall | "What were the payment terms with our rice supplier?" |
| Pre-signing due diligence | "What did we agree about price reviews?" |
| Customer history lookup | "What credit arrangement did we agree with Mama Ngozi?" |
| Non-accountant oversight | "How much did we spend in Q2 and on what?" |

---

## How it works

```
PDFs ──► extract text (pypdf) ──► chunk, keeping page numbers
                                        │
                                        ▼
                         embed each chunk  ── llama-embedding + bge-small (36 MB)
                                        │
                                        ▼
                              vectors.npy + chunks.json   (local, gitignored)

question ──► embed ──► cosine top-k ──► grounded prompt ──► llama-server ──► answer
                              │                                                  │
                              └────────────── citations ◄────────────────────────┘
                                     (from retrieval metadata, never generated)
```

Three design decisions worth calling out:

**One runtime.** Retrieval and generation both go through llama.cpp binaries
(`llama-embedding`, `llama-server`) as subprocesses. There is no PyTorch, no
`transformers`, no `sentence-transformers`, and nothing that compiles at install
time — the dependency list is NumPy, pypdf, and FastAPI for the optional UI.

**The model never writes a citation.** It cites by passage *number*; those
numbers are validated against the passages actually retrieved, and the filename
and page are filled in from retrieval metadata. A citation can point at the
wrong passage, but it can never name a document that does not exist.

**It refuses.** If nothing in the corpus clears the similarity floor, the model
is never called and Doculo says so. Given any passage at all, a small quantized
model tends to answer from it rather than decline.

---

## Quick start

Requires Python 3.11+ and llama.cpp on PATH (`brew install llama.cpp`, or build
from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)).

```bash
pip install -r requirements.txt

bash download_model.sh              # the submitted LLM  (~940 MB)
bash download_embedding_model.sh    # the retrieval encoder (~36 MB)

python -m app ingest sample_docs    # index the bundled sample corpus
python -m app ask "How much did we spend in Q2 2026?"
```

To check a checkout end to end — prerequisites, submission files, git hygiene,
ingestion and the grounded-QA regression set:

```bash
bash scripts/verify.sh          # add --fast to skip the model-dependent checks
```

Other commands:

```bash
python -m app chat        # interactive; the model stays loaded between questions
python -m app status      # what is indexed
python -m app serve       # local web UI on http://127.0.0.1:8000 (drag PDFs in to add them)
python -m app -v ask "…"  # show retrieval scores; * marks the cited passages
```

Re-running `ingest` is incremental: documents are fingerprinted by their
extracted text, so only new or genuinely edited files are re-embedded — and
re-exporting a PDF without changing a word costs nothing. Edit a contract,
re-ingest, ask the same question, and the answer changes with it.

The web UI accepts drag-and-drop PDFs, which land in `documents/` (gitignored —
your own contracts should never be committed) and are indexed immediately without
a restart. The index spans every folder it has been pointed at, so uploading does
not displace the sample corpus.

### Sample corpus

`sample_docs/` holds ten PDFs for a fictional Douala trading business:

| Document | Contains |
|---|---|
| `supply_agreement_sahel_rice.pdf` | price per sack, payment terms, price-revision clause |
| `invoice_SRT_2026_0142.pdf`, `invoice_KM_2026_0087.pdf` | two suppliers, different terms (30 vs 45 days) |
| `warehouse_lease_bassa.pdf` | rent, deposit, notice period, who repairs what |
| `microfinance_loan_agreement.pdf` | facility, collateral pledged, early-settlement fee, default |
| `stock_insurance_policy.pdf` | cover, exclusions, deductible, claim window |
| `customs_clearing_invoice.pdf` | duty, VAT, free storage days before demurrage |
| `generator_maintenance_contract.pdf` | annual fee, scope, exclusions |
| `expenses_q2_2026.pdf` | quarterly expense table |
| `customer_notes_ngozi.pdf` | ungrammatical notes on customer credit |

They are deliberately awkward in the ways real SME paperwork is awkward: the
supplier's name differs between contract and invoice, one amount appears in both
words and figures, and XAF 26,000 appears in two unrelated places — a palm-oil
quote and the revised rice price.

`demo_docs/` holds two more that are **not** indexed at the start — a supplier
price-revision notice and an invoice applying that new price early. Add them
during a demo to show answers and citations changing with the knowledge base.
Regenerate everything with `python scripts/make_sample_docs.py`.

Questions the corpus answers well:

```
Does our insurance cover water damage from a roof leak?
What did we pledge as security for the loan, and what happens if we miss two repayments?
How many free storage days do we get at the port before demurrage?
What is the early settlement fee on the loan?
Who is responsible for repairing the warehouse roof?
```

---

## ADTC submission

| File | Purpose |
|---|---|
| `metadata.json` | Team, model and test-prompt metadata |
| `download_model.sh` | Fetches the submitted `.gguf` to `model/`, checksum-verified |
| `REPORT.md` | Technical writeup: problem, design decisions, constraints, benchmarks |
| `app/` | The Doculo application (not profiled — see REPORT.md) |
| `DEMO.md` | Reproducible demo script, with the verified question bank and known limitations |

Model weights are never committed; `model/*.gguf` is gitignored and the
evaluator fetches them fresh.

To profile locally against the official harness:

```bash
pip install -r requirements-dev.txt
adtc-profiler run --submission . --mode participant --output submission.json --skip-accuracy
```

---

## Limitations

- **PDFs with a text layer only.** Pages that are pure scans are skipped with a
  warning; OCR is not implemented.
- **Single-turn questions.** Each question is answered independently; there is no
  conversational follow-up yet.
- **English corpus.** The retrieval encoder is English; French document support
  is the next step, and matters for Central and West African SMEs.
- **No cross-document arithmetic.** Doculo reports figures it finds. It does not
  add up totals that no document states.

## License

GNU GPL v3 — see [LICENSE](LICENSE).
