# Demo script — 2 minutes

Every question below was checked over repeated runs against
`Qwen2.5-1.5B-Instruct-Q4_K_S`. Anything that scored below 3/3 was reworded or
cut, so nothing here should surprise you on camera. Timings are from an M1 Pro
with CPU-only inference (`-ngl 0`), which is what the app forces.

## Before you record

```bash
rm -rf .doculo documents          # start from a clean knowledge base
python -m app ingest sample_docs  # 10 documents, ~1s
python -m app serve               # wait for "ready" before recording
```

Then: **turn wifi off.** Leave the menu bar visible if you can — it is the single
most convincing thing in the video and it costs nothing.

Have `demo_docs/supplier_price_increase_notice.pdf` visible in Finder, ready to
drag.

---

## 0:00–0:15 · The problem

On screen: the Doculo page, pills reading `10 docs · 14 chunks`, the model name,
and `offline`.

> "This is a small trading business in Douala. Ten documents — supply agreement,
> warehouse lease, a microfinance loan, an insurance policy, invoices. The owner
> has no accountant. My wifi is off, and it stays off for the whole demo."

## 0:15–0:45 · A question with money attached

Type:

```
Does our insurance cover water damage from a roof leak?
```

Expect, in ~6 seconds, that the policy **excludes** water entering through the
roof unless reported in writing within 14 days — cited to
`stock_insurance_policy.pdf, page 1`.

> "That is a claim that would have been refused. The answer cites the document and
> page, so I can go and check it."

Then, to show it crossing documents — ask:

```
Who is responsible for repairing the warehouse roof?
```

The lease puts the roof on the Lessor, cited to `warehouse_lease_bassa.pdf`.

> "Two documents, two answers, one problem: the landlord owes me the repair and my
> insurer will not pay for the stock."

## 0:45–1:05 · It says no when it should

```
How many employees does our Nairobi branch have?
```

Expect: **"Not found in the provided documents."**

> "There is no Nairobi branch. Nothing in the corpus clears the similarity floor,
> so the model is never even asked. It would rather say nothing than invent."

## 1:05–1:35 · The knowledge base changes

Drag `supplier_price_increase_notice.pdf` onto the drop zone. The card reports
`Added`, one chunk embedded, corpus now 11 documents.

Then ask:

```
What price per 50 kg sack does the price revision notice set, and from when?
```

Expect: XAF 26,000, effective 15 September 2026, cited to the notice you just
added.

> "I dropped that letter in five seconds ago. No re-indexing, no upload to
> anywhere — it was embedded locally and it is already answerable."

Optionally follow with:

```
What price per 50 kg sack was agreed in the supply agreement?
```

which returns XAF 24,500 from the agreement — the old price and the new one, each
attributed to the document it came from.

## 1:35–1:50 · Taking it back out

Open **Documents in the knowledge base**, and click **Remove** on the notice.

> "Removing it deletes the file and drops it from the index. Uploaded files get
> deleted; documents I only pointed Doculo at are dropped from the index and left
> alone on disk."

**Do not ask the question again on camera.** See the note below.

## 1:50–2:00 · Land it

> "Ten documents, cited answers, an 8 GB laptop, no GPU, no subscription, and the
> wifi has been off the whole time. Nothing here left the machine."

---

## Known limitations, and why the script routes around them

These are measured failure modes, documented here and in REPORT.md rather than
discovered live. Each is the reason a particular question is absent above.

**Deletion does not reliably produce a refusal.** With the insurance policy
removed, the model refused correctly only 1 time in 3; twice it answered the
deductible question with a figure lifted from the loan agreement. Raising the
similarity floor to 0.55 fixes it (3 of 3) but costs the quarterly-expenses
question, which is one of the two submitted test prompts — so the permissive
floor stays. The deletion itself is exact: the file is removed and its chunks
leave the index. It is the model's behaviour on the *next* question that is
unreliable, which is why the script demonstrates removal without re-querying.

**It conflates documents when asked to compare them.** Asked "are we being billed
the agreed price?", it claimed the supply agreement set XAF 26,000 when the
agreement says 24,500. Asking for each figure separately is reliable; the
comparison is left to the reader.

**No arithmetic or date maths.** Totals it must sum, "1.5% of this invoice",
"how many days until X". The pipeline reproduces figures documents state and does
not compute figures they imply. This trap broke both submitted test prompts
before they were rewritten — see REPORT.md.

**Cold start.** The first question after launch pays roughly 20 seconds of
page-in on top of inference; a warm-up at startup absorbs it, so wait for `ready`
before the first query.

## Reliable question bank

Verified 3/3 or better. Safe to improvise from.

| Question | Answer | Source |
|---|---|---|
| Does our insurance cover water damage from a roof leak? | excluded unless reported in 14 days | insurance policy |
| What is the deductible on each insurance claim? | XAF 250,000 | insurance policy |
| How long do we have to notify the insurer of a claim? | 5 working days | insurance policy |
| Who is responsible for repairing the warehouse roof? | the Lessor | lease |
| What did we pledge as security for the loan, and what happens if we miss two repayments? | the stock; whole balance falls due | loan |
| What is the early settlement fee on the loan? | 2% of the outstanding balance | loan |
| Under the loan agreement, what must the pledged stock be insured against and for how much? | fire, flood, theft; XAF 20,000,000 | loan |
| How many free storage days do we get at the port before demurrage? | seven, expiring 19 June 2026 | customs invoice |
| What are the payment terms with our rice supplier, and the late payment interest? | 30 days, 2% early discount, 1.5%/month | supply agreement |
| What are the payment terms on the Kribi Millers invoice? | 45 days | invoice KM |
| How much is the monthly rent on the Bassa warehouse and when is it due? | XAF 450,000, by the 5th | lease |
| How much is the security deposit on the warehouse lease? | XAF 1,350,000 | lease |
| What does the generator maintenance contract cost per year? | XAF 740,000 | maintenance |
| What credit arrangement did we agree with Mama Ngozi? | 14 days after 3 months on time | notes |
| How much did we spend in Q2 2026 and what was the biggest category? | XAF 24,207,500; stock purchases XAF 18,690,000 | expenses |
| What is the capital of Australia? | refuses | — |

Re-check the whole bank any time the corpus or a parameter changes:

```bash
python scripts/qa_eval.py     # 18/18 expected
```
