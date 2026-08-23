"""Retrieve, ground, answer, cite.

Two rules this module enforces, both learned from watching a 1B model fail:

The model never names a source. It cites by passage *number*, those numbers are
validated against the passages actually retrieved, and the filename and page are
filled in from retrieval metadata. A number out of range is discarded. So a
citation can point at the wrong passage, but it can never name a document that
does not exist or a page that was never retrieved.

A refusal is only a refusal when the whole answer is one. Small models append
stray "not found" lines while answering each passage in turn; matching that
phrase anywhere in the output throws away correct answers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import config, llamacpp
from .store import Hit, Index

# bge-* asymmetric retrieval: passages are embedded bare, queries get this
# prefix. Skipping it costs a few points of recall.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

SYSTEM = (
    "You are a careful assistant for a small business. You answer questions "
    "about the company's own documents.\n\n"
    "Rules:\n"
    "1. Use ONLY the numbered context passages. Never use outside knowledge.\n"
    "2. Write ONE short answer of two or three sentences that answers the "
    "question directly. Do not work through the passages one by one, and do "
    "not copy passage text you were not asked about.\n"
    "3. Reproduce figures, dates, names and payment terms exactly as written.\n"
    "4. If none of the passages answer the question, reply with exactly this "
    f"and nothing else: {config.NOT_FOUND}\n"
    "5. End with a final line naming the passage numbers you used, in this "
    "form: USED: 1, 3"
)

# Retry prompt for models that answer the citation rule and nothing else.
SYSTEM_NO_CITATION = "\n".join(
    line for line in SYSTEM.splitlines() if not line.startswith("5.")
).replace(
    "5. End with a final line naming the passage numbers you used, in this form: USED: 1, 3",
    "",
).strip()

# Anchored on the marker itself, with no leading wildcard. An earlier version used
# a lazy `[^\n]*?` prefix to absorb scaffolding like "NOTES: - USED: 1" — but on a
# single-line answer ending in "USED: 1" that prefix expanded across the whole
# sentence and deleted the answer. Leftover labels are handled by _tidy instead.
_USED_LINE = re.compile(r"\bUSED\s*:\s*([^\n]*)", re.IGNORECASE)
_NUMBER = re.compile(r"\d+")

# Models routinely reference a passage inline — "according to Context [2]",
# "as stated in [1]" — instead of, or as well as, the USED line. Ignoring these
# meant falling back to citing the top-ranked passage, which is a different
# document whenever the model used anything but the first one.
_INLINE_REF = re.compile(
    r"(?:context|passage|source|document|as stated in|per)\s*\[?(\d+)\]?|\[(\d+)\]",
    re.IGNORECASE,
)

# Tokens worth comparing: words of four or more characters, or anything with a
# digit in it (amounts, dates, invoice numbers). Shorter words are function words
# and match everywhere.
_TOKEN = re.compile(r"[^\W\d_]{4,}|[\w.,/%-]*\d[\w.,/%-]*", re.UNICODE)

# Models sometimes put the citation under its own heading — "NOTES:\n- USED: 1",
# or inline as "... NOTES: - USED: 1". Removing the marker leaves that heading
# dangling. Trimmed line-by-line rather than with one anchored regex, which was
# fiddly to get right and worse to read.
_LABELS = r"notes?|sources?|references?|citations?"
_LABEL_LINE = re.compile(rf"^[-*\s]*(?:{_LABELS})\s*:?\s*[-*\s]*$", re.IGNORECASE)
_BULLET_LINE = re.compile(r"^[-*\s]*$")
_TRAILING_LABEL = re.compile(rf"\s(?:{_LABELS})\s*:\s*[-*\s]*$", re.IGNORECASE)


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)     # passages actually cited
    retrieved: list[Hit] = field(default_factory=list)  # everything considered
    grounded: bool = True
    usage: dict = field(default_factory=dict)

    @property
    def sources(self) -> list[str]:
        """Deduplicated citations, in the order the passages were presented."""
        seen: list[str] = []
        for h in self.hits:
            if h.chunk.citation not in seen:
                seen.append(h.chunk.citation)
        return seen

    def render(self) -> str:
        if not self.grounded:
            return self.text
        return "\n".join([self.text, "", *(f"Source: {s}" for s in self.sources)])


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [
        f"[{i}] ({h.chunk.citation})\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    ]
    return "CONTEXT:\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z ]", "", text.lower()).strip()


def is_refusal(text: str) -> bool:
    """True only when the answer as a whole is the refusal."""
    body = _normalise(text)
    target = _normalise(config.NOT_FOUND)
    # Allow a little leading politeness, but not a full answer with a stray
    # refusal line hanging off the end.
    return body == target or (body.startswith(target) and len(body) < len(target) + 40)


def _tidy(text: str) -> str:
    """Trim whitespace and any citation heading left orphaned by the USED strip."""
    lines = text.strip().split("\n")
    while lines and (_LABEL_LINE.match(lines[-1]) or _BULLET_LINE.match(lines[-1])):
        lines.pop()
    return _TRAILING_LABEL.sub("", "\n".join(lines).rstrip()).strip()


def _tokens(text: str) -> set[str]:
    return {m.group(0).lower().strip(".,/") for m in _TOKEN.finditer(text)}


def evidence(text: str, hits: list[Hit]) -> list[float]:
    """How much distinctive content each passage shares with the answer.

    Each shared term is weighted by 1/(number of passages containing it), so a
    term unique to one passage counts fully while boilerplate present in all of
    them counts for almost nothing. With two versions of the same staff record
    differing only in a country, "Nigeria" decides the attribution and the shared
    name and job title barely register.

    Weighting rather than subtracting the common set matters when an unrelated
    passage is also retrieved: intersecting across all three leaves the shared
    boilerplate of the near-duplicate pair uncancelled, and the margin collapses
    to a single term.
    """
    if not hits:
        return []
    per = [_tokens(h.chunk.text) for h in hits]
    df: dict[str, int] = {}
    for terms in per:
        for t in terms:
            df[t] = df.get(t, 0) + 1
    answer = _tokens(text)
    return [
        round(sum(1.0 / df[t] for t in answer & terms), 3) for terms in per
    ]


def split_citations(text: str, hits: list[Hit]) -> tuple[str, list[Hit]]:
    """Strip the USED line and work out which passages the answer actually used.

    Attribution is evidence-first. The model's own claim — a USED line, or an
    inline "[2]" — is treated as a hint to be confirmed, not as truth: it points
    at the wrong passage often enough that trusting it produces citations that
    name a document the answer did not come from. Ranking is the last resort,
    because "the top hit" is wrong exactly when two documents are near-duplicates
    and the model used the second one.
    """
    body = text
    claimed: list[int] = []

    match = None
    for match in _USED_LINE.finditer(text):
        pass  # keep the last occurrence
    if match is not None:
        body = (text[: match.start()] + text[match.end():]).strip()
        claimed = [int(n) for n in _NUMBER.findall(match.group(1))]

    for m in _INLINE_REF.finditer(body):
        claimed.append(int(m.group(1) or m.group(2)))

    valid = []
    for i in claimed:
        if 1 <= i <= len(hits) and i not in valid:
            valid.append(i)

    scores = evidence(body, hits)
    best = max(scores) if scores else 0.0

    # A claimed passage is accepted only if its evidence is competitive with the
    # best available. Requiring merely "> 0" accepted the wrong passage of a
    # near-duplicate pair, since both share the answer's boilerplate terms.
    if best > 0:
        supported = [i for i in valid if scores[i - 1] >= best * 0.9]
        if supported:
            return _tidy(body), [hits[i - 1] for i in supported]
        # Nothing the model claimed is backed by what it wrote — trust the text.
        return _tidy(body), [h for h, s in zip(hits, scores) if s >= best * 0.9]

    # No distinctive overlap at all — a short or heavily paraphrased answer.
    # Prefer what the model claimed, then the best-ranked passage.
    if valid:
        return _tidy(body), [hits[i - 1] for i in valid]
    return _tidy(body), hits[:1]


def retrieve(
    question: str,
    index: Index,
    *,
    k: int = config.TOP_K,
    embed_model: Path | None = None,
    min_similarity: float = config.MIN_SIMILARITY,
) -> list[Hit]:
    """Top-k chunks above the similarity floor."""
    embed_model = embed_model or config.EMBED_MODEL
    qvec = llamacpp.embed([QUERY_PREFIX + question], embed_model)[0]
    return [h for h in index.search(qvec, k=k) if h.score >= min_similarity]


def answer(
    question: str,
    index: Index,
    llm: llamacpp.LlamaServer,
    *,
    k: int = config.TOP_K,
    embed_model: Path | None = None,
    min_similarity: float = config.MIN_SIMILARITY,
) -> Answer:
    """Answer `question` from `index`, or refuse if nothing relevant was found."""
    hits = retrieve(
        question, index, k=k, embed_model=embed_model, min_similarity=min_similarity
    )
    if not hits:
        # Refusing before the model runs is faster and safer than letting it see
        # weakly-related text: given any passage at all, a small model tends to
        # answer from it rather than decline.
        return Answer(question=question, text=config.NOT_FOUND, grounded=False)

    prompt = build_prompt(question, hits)
    raw, usage = llm.chat(SYSTEM, prompt, max_tokens=config.MAX_ANSWER_TOKENS)
    text, cited = split_citations(raw, hits)

    if not text:
        # Some small models satisfy rule 5 and forget the other four, replying
        # with nothing but "USED: 1, 3". Asking again without the citation rule
        # recovers a real answer; attribution falls back to the best passage.
        raw, usage = llm.chat(
            SYSTEM_NO_CITATION, prompt, max_tokens=config.MAX_ANSWER_TOKENS
        )
        text, _ = split_citations(raw, hits)
        cited = hits[:1]
        if not text:
            return Answer(
                question=question,
                text=config.NOT_FOUND,
                retrieved=hits,
                grounded=False,
                usage=usage,
            )

    if is_refusal(text):
        # No sources under a refusal — citing documents beneath "I could not
        # find this" reads as a contradiction.
        return Answer(
            question=question,
            text=config.NOT_FOUND,
            retrieved=hits,
            grounded=False,
            usage=usage,
        )

    return Answer(
        question=question, text=text, hits=cited, retrieved=hits, usage=usage
    )
