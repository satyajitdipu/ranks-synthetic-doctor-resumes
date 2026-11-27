"""E1 - Grounded question answering over the synthetic fee/bond corpus.

Pipeline (all deterministic, CPU-only, standard library):

1. Query normalisation: lowercase, tokenise, map Romanised Hindi/Bengali and
   English synonyms to canonical tokens with a static offline alias table,
   and parse the academic session ("2025-26", "2025/26", "2025-2026" ...).
2. Session filter: documents tied to a different session are removed BEFORE
   any ranking happens.
3. Hybrid retrieval: BM25 (lexical) + hashed word/char n-gram vectors
   (a lightweight dense-style representation; NOT a neural embedding),
   fused with Reciprocal Rank Fusion (RRF), top-K returned.
4. Grounded answer construction: intent + college detection, selection of
   relevant documents from the retrieved top-K only, query-term coverage
   check, field extraction from document text, concise templated answer
   with document-ID citations.
5. Numeric guard: every number in the answer must appear in the cited
   documents (and only those), and cited session-specific documents must
   match the requested session. Anything else becomes a refusal.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from data import COLLEGES, COLLEGE_BY_ID, Document

# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------

# Static offline alias dictionary: surface token -> canonical token(s).
ALIASES: dict[str, str] = {
    # English variants
    "fees": "fee", "charges": "fee", "charge": "fee", "cost": "fee",
    "pay": "payment", "paying": "payment", "paid": "payment",
    "deadline": "last date",
    "breaking": "broken", "break": "broken", "breach": "broken",
    "fine": "penalty",
    "year": "years", "yrs": "years",
    "security": "deposit",
    # Hindi (Romanised)
    "shulk": "fee", "shulka": "fee", "kharcha": "fee", "kharch": "fee",
    "padhai": "tuition", "padai": "tuition",
    "chhatrawas": "hostel", "chhatravas": "hostel", "chatrawas": "hostel", "chhatravaas": "hostel",
    "jurmana": "penalty", "jurmaana": "penalty", "dand": "penalty",
    "zamanat": "deposit", "jamanat": "deposit",
    "saal": "years", "sal": "years", "varsh": "years",
    "seva": "service", "sewa": "service",
    "antim": "last", "tithi": "date",
    # Bengali (Romanised)
    "khoroch": "fee", "khorch": "fee", "maine": "fee",
    "chhatrabas": "hostel", "chatrabas": "hostel", "chhatrabash": "hostel",
    "jorimana": "penalty", "jorimaana": "penalty",
    "joma": "deposit", "jama": "deposit",
    "bochor": "years", "bochhor": "years", "bachhar": "years",
    "sheba": "service", "seba": "service",
    "shesh": "last", "tarikh": "date", "tarik": "date",
}

STOPWORDS: frozenset[str] = frozenset(
    # English
    "a an the is are was were be of for to in at on by and or what which when how much many "
    "does do did require requires required with from this that it its about please tell me "
    "long per my our there".split()
    # Hindi (Romanised) function words
    + "ki ka ke kitni kitna kitne hai hain mein me liye kya aur se ko kab rashi batao".split()
    # Bengali (Romanised) function words
    + "er e te koto kobe ki ar ta ti taka dewar deoar diye hobe kon".split()
)

# Tokens that may appear in a question without having to be present in the
# evidence text (question framing / generic institution words).
COVERAGE_EXEMPT: frozenset[str] = frozenset(
    "medical college institute sciences session fee amount".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+")
SESSION_RE = re.compile(r"\b(20\d{2})\s*[-/]\s*(\d{2}|\d{4})\b")


def parse_session(text: str) -> Optional[str]:
    """Return the session in canonical 'YYYY-YY' form, or None if absent/invalid."""
    match = SESSION_RE.search(text)
    if not match:
        return None
    start = int(match.group(1))
    end_raw = match.group(2)
    end = int(end_raw) if len(end_raw) == 4 else (start // 100) * 100 + int(end_raw)
    if end != start + 1:
        return None
    return f"{start}-{end % 100:02d}"


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation with alias normalisation (stopwords kept)."""
    out: list[str] = []
    for raw in TOKEN_RE.findall(text.lower()):
        mapped = ALIASES.get(raw, raw)
        out.extend(mapped.split())
    return out


def content_tokens(text: str) -> list[str]:
    """Normalised tokens with stopwords and single characters removed."""
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def normalize_query(query: str) -> str:
    """Human-readable normalised form of a query (used for display/debugging)."""
    return " ".join(content_tokens(query))


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------


class BM25Index:
    """Classic Okapi BM25 over whole documents."""

    def __init__(self, docs: Sequence[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: dict[str, list[str]] = {
            d.doc_id: content_tokens(f"{d.title}\n{d.text}") for d in docs
        }
        self.tf: dict[str, Counter[str]] = {k: Counter(v) for k, v in self.doc_tokens.items()}
        n_docs = len(docs)
        self.avgdl = sum(len(v) for v in self.doc_tokens.values()) / max(n_docs, 1)
        df: Counter[str] = Counter()
        for toks in self.doc_tokens.values():
            df.update(set(toks))
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def score(self, query_tokens: Sequence[str], doc_id: str) -> float:
        tf = self.tf[doc_id]
        dl = len(self.doc_tokens[doc_id])
        total = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if not freq:
                continue
            denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            total += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / denom
        return total


class HashedNgramVectorizer:
    """Lightweight dense-style vectors via the hashing trick.

    Features: word unigrams, word bigrams and character 3-grams of each word.
    Features are hashed with hashlib.blake2b (stable across processes, unlike
    Python's salted built-in hash()). This captures surface/spelling
    similarity only; it is NOT a semantic neural embedding.
    """

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        return index, sign

    @staticmethod
    def _features(tokens: Sequence[str]) -> list[str]:
        feats: list[str] = [f"w:{t}" for t in tokens]
        feats += [f"b:{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for t in tokens:
            padded = f"#{t}#"
            feats += [f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2)]
        return feats

    def vectorize(self, text: str) -> dict[int, float]:
        counts: Counter[str] = Counter(self._features(content_tokens(text)))
        vec: dict[int, float] = {}
        for feat, count in sorted(counts.items()):
            idx, sign = self._bucket(feat)
            vec[idx] = vec.get(idx, 0.0) + sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0:
            return {}
        return {i: v / norm for i, v in vec.items()}

    @staticmethod
    def cosine(a: dict[int, float], b: dict[int, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(i, 0.0) for i, v in a.items())


@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    rank: int
    rrf_score: float
    bm25_score: float
    vector_score: float


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Standard RRF: score(d) = sum over rankings of 1 / (k + rank)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(self, docs: Sequence[Document], rrf_k: int = 60) -> None:
        self.docs: dict[str, Document] = {d.doc_id: d for d in docs}
        self.bm25 = BM25Index(docs)
        self.vectorizer = HashedNgramVectorizer()
        self.doc_vectors: dict[str, dict[int, float]] = {
            d.doc_id: self.vectorizer.vectorize(f"{d.title}\n{d.text}") for d in docs
        }
        self.rrf_k = rrf_k

    def candidate_ids(self, session: Optional[str]) -> list[str]:
        """Session filter applied BEFORE ranking. Session-independent docs always pass."""
        return [
            doc_id for doc_id, d in self.docs.items()
            if session is None or d.session is None or d.session == session
        ]

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedDoc]:
        session = parse_session(query)
        candidates = self.candidate_ids(session)
        q_tokens = content_tokens(query)
        q_vec = self.vectorizer.vectorize(query)

        bm25_scores = {d: self.bm25.score(q_tokens, d) for d in candidates}
        vec_scores = {d: self.vectorizer.cosine(q_vec, self.doc_vectors[d]) for d in candidates}

        # Deterministic orderings: score desc, then doc_id asc. Zero-signal docs are dropped.
        bm25_rank = [d for d in sorted(candidates, key=lambda d: (-bm25_scores[d], d)) if bm25_scores[d] > 0]
        vec_rank = [d for d in sorted(candidates, key=lambda d: (-vec_scores[d], d)) if vec_scores[d] > 0]

        fused = reciprocal_rank_fusion([bm25_rank, vec_rank], k=self.rrf_k)
        ordered = sorted(fused, key=lambda d: (-fused[d], d))[:top_k]
        return [
            RetrievedDoc(d, i + 1, round(fused[d], 6), round(bm25_scores[d], 4), round(vec_scores[d], 4))
            for i, d in enumerate(ordered)
        ]


# --------------------------------------------------------------------------
# Numeric guard
# --------------------------------------------------------------------------

NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
CITATION_RE = re.compile(r"\[([A-Z0-9\-]+)\]")


def extract_numbers(text: str) -> list[str]:
    """Extract numbers as canonical digit strings ('7,50,000' -> '750000')."""
    out: list[str] = []
    for raw in NUMBER_RE.findall(text):
        value = raw.replace(",", "").rstrip(".")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        value = value.lstrip("0") or "0"
        out.append(value)
    return out


def strip_citations(text: str) -> str:
    return CITATION_RE.sub("", text)


@dataclass
class NumericCheck:
    passed: bool
    checked_numbers: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def verify_numbers(
    answer: str,
    cited_doc_ids: Sequence[str],
    docs: dict[str, Document],
    query_session: Optional[str] = None,
) -> NumericCheck:
    """Verify every number in `answer` against the CITED documents only.

    Rejects when:
      * a cited ID does not exist,
      * the answer contains numbers but cites nothing,
      * any number is absent from the cited documents' text,
      * a cited session-specific document belongs to a different session
        than the one the question asked about (wrong-session contamination).
    """
    reasons: list[str] = []
    numbers = extract_numbers(strip_citations(answer))

    unknown = [d for d in cited_doc_ids if d not in docs]
    if unknown:
        reasons.append(f"unknown cited document(s): {', '.join(unknown)}")
    cited = [docs[d] for d in cited_doc_ids if d in docs]

    if numbers and not cited:
        reasons.append("answer contains numbers but cites no documents")

    if query_session is not None:
        wrong = [d.doc_id for d in cited if d.session is not None and d.session != query_session]
        if wrong:
            reasons.append(f"cited document(s) from a different session: {', '.join(wrong)}")

    allowed: set[str] = set()
    for d in cited:
        allowed.update(extract_numbers(d.text))
    unverified = [n for n in numbers if n not in allowed]
    if unverified:
        reasons.append(f"number(s) not found in cited documents: {', '.join(unverified)}")

    return NumericCheck(passed=not reasons, checked_numbers=numbers,
                        unverified_numbers=unverified, reasons=reasons)


# --------------------------------------------------------------------------
# Grounded answering
# --------------------------------------------------------------------------

# intent -> (document type, field label, regex capturing the value in doc text)
FIELD_PATTERNS: dict[str, tuple[str, str, re.Pattern[str]]] = {
    "tuition": ("fee", "annual MBBS tuition fee", re.compile(r"Annual tuition fee \(MBBS\):\s*(Rs [\d,]+)")),
    "hostel": ("fee", "hostel fee (per year)", re.compile(r"Hostel fee \(per year\):\s*(Rs [\d,]+)")),
    "deposit": ("fee", "refundable caution deposit", re.compile(r"Caution deposit \(refundable\):\s*(Rs [\d,]+)")),
    "last_date": ("fee", "last date for fee payment", re.compile(r"Last date for payment:\s*(\d{1,2} [A-Z][a-z]+ \d{4})")),
    "bond_penalty": ("bond", "service bond penalty", re.compile(r"Bond penalty:\s*(Rs [\d,]+)")),
    "bond_service": ("bond", "service bond obligation", re.compile(r"Service obligation:\s*(\d+ years?)")),
}


def detect_intent(tokens: Sequence[str]) -> Optional[str]:
    """Rule-based intent detection on normalised tokens (priority ordered)."""
    t = set(tokens)
    if "last" in t and "date" in t:
        return "last_date"
    if "bond" in t and ("penalty" in t or "broken" in t):
        return "bond_penalty"
    if "bond" in t and ("years" in t or "service" in t or "obligation" in t or "duration" in t):
        return "bond_service"
    if "bond" in t:
        return "bond_penalty"
    if "deposit" in t or "caution" in t:
        return "deposit"
    if "hostel" in t:
        return "hostel"
    if "tuition" in t or "fee" in t:
        return "tuition"
    return None


def detect_colleges(tokens: Sequence[str]) -> list[str]:
    t = set(tokens)
    return [c.college_id for c in COLLEGES if any(a in t for a in c.aliases)]


@dataclass
class QAResponse:
    query: str
    answer: str
    citations: list[str]
    refused: bool
    reason: str
    retrieved: list[RetrievedDoc]
    intent: Optional[str] = None
    session: Optional[str] = None
    numeric_check: Optional[NumericCheck] = None


REFUSAL_PREFIX = "I cannot answer this from the available documents"


class GroundedQA:
    def __init__(self, docs: Sequence[Document], top_k: int = 5) -> None:
        self.retriever = HybridRetriever(docs)
        self.docs = self.retriever.docs
        self.top_k = top_k

    def _refuse(self, query: str, reason: str, retrieved: list[RetrievedDoc],
                intent: Optional[str], session: Optional[str],
                check: Optional[NumericCheck] = None) -> QAResponse:
        return QAResponse(query, f"{REFUSAL_PREFIX}: {reason}.", [], True, reason,
                          retrieved, intent, session, check)

    def answer(self, query: str) -> QAResponse:
        session = parse_session(query)
        tokens = content_tokens(query)
        retrieved = self.retriever.retrieve(query, top_k=self.top_k)
        intent = detect_intent(tokens)

        if intent is None:
            return self._refuse(query, "the question type is not supported (fees, deposit, "
                                "last date, bond penalty, bond service only)", retrieved, None, session)
        colleges = detect_colleges(tokens)
        if not colleges:
            return self._refuse(query, "no known college could be identified in the question",
                                retrieved, intent, session)
        if len(colleges) > 1:
            return self._refuse(query, "the question mentions more than one college",
                                retrieved, intent, session)
        college_id = colleges[0]
        doc_type, label, pattern = FIELD_PATTERNS[intent]

        # Only documents that were actually retrieved may be used as evidence.
        relevant = [
            self.docs[r.doc_id] for r in retrieved
            if self.docs[r.doc_id].doc_type == doc_type
            and self.docs[r.doc_id].college_id == college_id
            and (doc_type != "fee" or session is None or self.docs[r.doc_id].session == session)
        ]
        if not relevant:
            what = f"{label} for {COLLEGE_BY_ID[college_id].name}"
            if doc_type == "fee" and session:
                what += f" (session {session})"
            return self._refuse(query, f"no retrieved document states the {what}",
                                retrieved, intent, session)

        # Query-term coverage: every content word must be supported by the evidence.
        evidence_tokens: set[str] = set()
        for d in relevant:
            evidence_tokens.update(content_tokens(f"{d.title}\n{d.text}"))
        uncovered = sorted({
            t for t in tokens
            if t not in evidence_tokens and t not in COVERAGE_EXEMPT and not t.isdigit()
        })
        if uncovered:
            return self._refuse(query, "the documents do not cover the requested detail ("
                                + ", ".join(uncovered) + ")", retrieved, intent, session)

        relevant.sort(key=lambda d: (d.session or "", d.doc_id))
        parts: list[str] = []
        citations: list[str] = []
        for d in relevant:
            match = pattern.search(d.text)
            if not match:
                return self._refuse(query, f"document {d.doc_id} does not state the {label}",
                                    retrieved, intent, session)
            scope = f" for session {d.session}" if d.session else ""
            parts.append(f"{match.group(1)}{scope} [{d.doc_id}]")
            citations.append(d.doc_id)
        college = COLLEGE_BY_ID[college_id]
        answer = f"The {label} at {college.name}, {college.city} is " + "; ".join(parts) + "."

        check = verify_numbers(answer, citations, self.docs, session)
        if not check.passed:
            return self._refuse(query, "numeric guard rejected the draft answer ("
                                + "; ".join(check.reasons) + ")", retrieved, intent, session, check)
        return QAResponse(query, answer, citations, False, "grounded", retrieved, intent, session, check)


def format_response(resp: QAResponse) -> str:
    lines = [f"Q: {resp.query}",
             f"   normalised: {normalize_query(resp.query)} | session={resp.session} | intent={resp.intent}",
             "   retrieved top-K: " + ", ".join(f"{r.rank}.{r.doc_id}" for r in resp.retrieved),
             f"A: {resp.answer}"]
    if resp.numeric_check is not None:
        nc = resp.numeric_check
        lines.append(f"   numeric guard: {'PASS' if nc.passed else 'FAIL'} "
                     f"(checked {nc.checked_numbers} against cited {resp.citations})")
    return "\n".join(lines)
