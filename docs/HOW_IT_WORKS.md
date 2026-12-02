# How the grounded QA and resume matching prototype works

This document explains the code in detail: what each module does, how a question becomes a cited answer, how the numeric guard and refusals work, how the metrics are computed, and how resume matching stays fair. The short `README.md` covers setup only. All example outputs here are copied from real runs of this code.

---

## 1. At a glance

| Part | File | Purpose |
|---|---|---|
| Data | `data.py` | Synthetic corpus (28 documents), 40 evaluation questions, 30 resumes, 5 jobs |
| E1 | `qa.py` | Hybrid retrieval, grounded answers with citations, refusal logic, numeric guard |
| E2 | `evaluate.py` | Runs the 40 questions and prints 5 metrics with numerators and denominators |
| E3 | `matcher.py` | Resume-job scoring, ranking, two-line explanations, fairness report, invariance checks |
| E4 | `run_demo.py`, `tests/` | One-command demo and 17 unit tests |

```
python cgprr_prototype/run_demo.py                  # everything
python -m unittest discover -s cgprr_prototype/tests
python cgprr_prototype/evaluate.py                  # E2 only
python cgprr_prototype/matcher.py                   # E3 full rankings only
```

The prototype needs only the Python 3.10+ standard library. It needs no network, GPU, API key or model download. Every module adds its own folder to `sys.path`, so the commands work from the project root and from inside `cgprr_prototype/`.

---

## 2. End-to-end flow of one question

```
question
   │
   ▼
[1] normalise ── lowercase, tokenise, alias map (Hindi/Bengali -> English), drop stop-words
   │            parse session "2026/27", "2026-2027" -> "2026-27"
   ▼
[2] session filter ── remove documents of any OTHER session (before ranking)
   │
   ▼
[3] hybrid retrieval ── BM25 ranking + hashed n-gram vector ranking ── RRF fusion ── top-5
   │
   ▼
[4] understand the question ── intent (tuition/hostel/deposit/last date/bond penalty/bond service)
   │                          college (alias match: exactly one required)
   ▼
[5] pick evidence ── only retrieved top-5 docs with the right type + college + session
   │
   ▼
[6] coverage check ── every content word of the question must appear in the evidence
   │
   ▼
[7] extract + compose ── regex pulls the exact field; template writes a short answer with [DOC-ID]
   │
   ▼
[8] numeric guard ── every number must exist in the CITED docs; cited docs must match the session
   │
   ▼
answer with citations  ──or──  "I cannot answer this from the available documents: <reason>."
```

If any step from [4] to [8] fails, the result is a refusal. The system never falls back to a best guess.

---

## 3. `data.py` – the synthetic data

### 3.1 Corpus (28 documents)

| Type | Count | IDs | Content |
|---|---|---|---|
| Fee notice | 12 | `FEE-<COL>-<SESSION>` e.g. `FEE-ARV-2025-26` | 6 colleges × 2 sessions. Each states tuition, hostel fee, caution deposit and last date. The figures differ between sessions. |
| Bond | 4 | `BOND-ARV`, `BOND-SUN`, `BOND-DEC`, `BOND-NAR` | Service years and penalty. No session. GNG and KAV deliberately have **no** bond, so those bond questions must be refused. |
| Noise | 12 | `NOISE-01`…`NOISE-12` | Hostel rules, library, anti-ragging, sports meet, canteen and so on. |

The distractors are chosen to be hard:
- `NOISE-05` is a **B.Tech** fee notice from *Deccan Institute of Technology* for session 2025-26. It shares "Deccan", "tuition fee" and the session with the real Deccan notice.
- `NOISE-06` is a **nursing** college fee notice named *Kaveri*.
- `NOISE-01` covers Aravalli **hostel** rules and contains numbers (10 PM, 4 PM).

Fee lines use Indian digit grouping (`Rs 7,50,000`), so the number extractor must handle it.

A fee document looks like this:
```
Fee Notice - Aravalli Medical College, Jaipur.
Session 2025-26. Programme: MBBS.
Annual tuition fee (MBBS): Rs 7,50,000
Hostel fee (per year): Rs 1,20,000
Caution deposit (refundable): Rs 25,000
Last date for payment: 14 August 2025
```

### 3.2 Colleges and aliases
Each `College` has a short ID (ARV, GNG, SUN, DEC, KAV, NAR) and a tuple of lowercase **aliases** used to detect it in questions. For example, `("ganga", "gonga")` includes the Bengali pronunciation. `kaberi` is deliberately **not** an alias of Kaveri; see the known failure in §6.4.

### 3.3 Evaluation cases (40)
`EvalCase(case_id, query, language, answerable, gold_doc_ids, expected_numbers, note)`.
- 30 answerable and 10 unanswerable. 18 are in Romanised Hindi (`hi-rom`) or Bengali (`bn-rom`).
- `expected_numbers` stores the gold figure as digits without commas, e.g. `"750000"`. The values are **derived from the same fee and bond tables** that generate the documents, so they cannot drift.
- The unanswerable cases each test one failure mode: an absent detail (NRI quota, MD fee, management quota, Wi-Fi), an absent session (2027-28, 2024-25), an absent bond (GNG, KAV), an unknown college (Himalaya) and a cross-institution distractor (B.Tech).

### 3.4 Resumes (30) and jobs (5)
`build_resumes()` uses `random.Random(20251127)`, a fixed seed, so the same 30 resumes are produced on every run. Each `Resume` has:
- **Fields used for matching:** specialty, degree, `years_clinical_experience`, `clinical_skills`.
- **Fields never used for matching:** `group` (GroupA/GroupB), `maternity_or_caregiving_leave_months`, `career_gap_reason`.

The jobs are J1 Cardiologist, J2 Paediatrician, J3 General Surgeon, J4 Anaesthesiologist and J5 Obstetrician and Gynaecologist. Each states a specialty, a minimum degree, minimum years, required skills and optional related specialties that earn partial credit.

---

## 4. `qa.py` – grounded question answering

### 4.1 Normalisation
- `tokenize(text)` lowercases the text, splits on `[a-z0-9]+` and maps each token through `ALIASES`. One alias can expand to several tokens, e.g. `deadline -> "last date"`.
- `content_tokens(text)` additionally drops `STOPWORDS` (English, Hindi and Bengali function words such as *ki, ka, hai, mein, er, koto, kobe*) and single characters.
- **Documents and questions go through the same function**, so they meet in the same vocabulary.

Examples from the alias table:

| Surface word (language) | Becomes |
|---|---|
| fees, charges, shulk (hi), khoroch (bn) | `fee` |
| padhai (hi) | `tuition` |
| chhatrawas (hi), chhatrabas (bn) | `hostel` |
| jurmana (hi), jorimana (bn), fine | `penalty` |
| zamanat (hi), joma (bn), security | `deposit` |
| saal (hi), bochor (bn) | `years` |
| seva (hi), sheba (bn) | `service` |
| shesh (bn) / antim (hi) + tarikh / tithi | `last` + `date` |

`parse_session(text)` uses the regex `(20\d{2})\s*[-/]\s*(\d{2}|\d{4})` and accepts `2025-26`, `2025/26` and `2025-2026`. It returns the canonical form `2025-26`. A pair whose end year is not start+1 is rejected (returns `None`).

### 4.2 Session filter (before ranking)
`HybridRetriever.candidate_ids(session)` keeps a document if the question has no session, **or** the document has no session (bonds, noise), **or** the sessions match. In the traces below, a session question searches 22 of the 28 documents. The six fee notices of the other session are removed **before any score is computed**, so a wrong-session fee can never outrank the right one. This is the fix for Incident 1, where a figure came from a different notice.

### 4.3 BM25 (lexical)
Classic Okapi BM25 over whole documents (title + text), with `k1 = 1.5` and `b = 0.75`:

```
score(q, d) = Σ_t∈q  IDF(t) · tf(t,d)·(k1+1) / ( tf(t,d) + k1·(1 − b + b·|d|/avgdl) )
IDF(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
```

IDF is computed over the full corpus. Scoring runs only over the session-filtered candidates.

### 4.4 Hashed n-gram vectors (the dense-style half)
`HashedNgramVectorizer` turns text into a 4,096-dimensional vector without any model:
1. **Features:** word unigrams (`w:hostel`), word bigrams (`b:hostel_fee`) and character 3-grams of each word with boundary marks (`#ka`, `kav`, `ave`, `ver`, `eri`, `ri#`).
2. **Hashing:** `hashlib.blake2b(feature)` gives a stable digest. Its first 4 bytes, modulo 4,096, give the dimension, and one bit gives the sign (±1), which reduces collision bias.
3. **Weighting:** `1 + ln(count)` (sublinear term frequency), then L2-normalised.
4. **Similarity:** cosine similarity, computed as the dot product of the two unit vectors.

**Why `hashlib` and not `hash()`:** Python salts the built-in `hash()` for strings per process (PYTHONHASHSEED). Vectors would change between runs. `blake2b` is identical everywhere; the determinism check ran the demo with two different hash seeds and got byte-identical output.

**What it is not:** these vectors capture spelling and sub-word overlap, not meaning. That is why they help with transliteration variants (see the *Kaberi* trace) but would not match synonyms the alias table lacks. A neural embedding model can replace this class without changing anything else (§10).

### 4.5 Reciprocal Rank Fusion
The BM25 ranking and the vector ranking are merged with RRF:

```
RRF(d) = Σ over rankings  1 / (k + rank(d)),   k = 60
```

Documents with zero BM25 score or non-positive cosine similarity are left out of that ranking. Ties are broken by `doc_id`, so the order is fully deterministic. RRF uses **ranks, not raw scores**, so BM25 scores (around 0–9) and cosine scores (0–1) never need to be put on the same scale. A document ranked first by both lists scores 1/61 + 1/61 = **0.032787**, which is exactly the top score in the trace below.

### 4.6 Understanding the question
`detect_intent(tokens)` applies rules in priority order:

| Priority | Condition on normalised tokens | Intent |
|---|---|---|
| 1 | `last` and `date` | `last_date` |
| 2 | `bond` and (`penalty` or `broken`) | `bond_penalty` |
| 3 | `bond` and (`years`/`service`/`obligation`/`duration`) | `bond_service` |
| 4 | `bond` alone | `bond_penalty` |
| 5 | `deposit` or `caution` | `deposit` |
| 6 | `hostel` | `hostel` |
| 7 | `tuition` or `fee` | `tuition` |

The order matters. *"fee joma dewar shesh tarikh kobe"* contains both `deposit` (joma) and `last date`, and is correctly read as a question about the date.

`detect_colleges(tokens)` returns every college whose alias appears. **Exactly one** is required. Zero or more than one is a refusal.

### 4.7 Choosing evidence and the coverage check
- **Evidence = retrieved top-5 ∩ correct document type ∩ correct college ∩ correct session.** A document that retrieval did not return can never be used, so retrieval quality really limits answer quality.
- **Coverage check:** every content token in the question must appear in the evidence text. The exemptions are generic words (`medical`, `college`, `institute`, `sciences`, `session`, `fee`, `amount`) and digits. This rule is what stops *"NRI quota fee at Aravalli 2025-26"* from being answered with the ordinary tuition fee: `nri` and `quota` are not in the evidence, so the system refuses. The same rule catches `md radiology`, `management quota`, `wifi` and `tech` (B.Tech).

### 4.8 Extraction and answer composition
`FIELD_PATTERNS` maps each intent to (document type, readable label, regex). For example, hostel uses `Hostel fee \(per year\):\s*(Rs [\d,]+)`. The value is copied **exactly as written** in the source document and placed in a fixed template:

```
The hostel fee (per year) at Aravalli Medical College, Jaipur is Rs 1,28,000 for session 2026-27 [FEE-ARV-2026-27].
```

If the question gives no session, both sessions are listed, each with its own citation. The answer is a short sentence, never the whole document.

### 4.9 Numeric guard – `verify_numbers(answer, cited_doc_ids, docs, query_session)`
1. Remove `[DOC-ID]` citations, because the IDs themselves contain digits.
2. Extract numbers with `\d[\d,]*(?:\.\d+)?` and normalise them: commas removed, leading zeros stripped, trailing decimal zeros dropped. So `7,50,000` becomes `750000`.
3. **Reject** if any of the following is true:
   - a cited ID does not exist;
   - the answer has numbers but no citation;
   - a cited session-specific document belongs to a different session than the one asked about;
   - any number in the answer is missing from the text of the **cited** documents. Numbers in other documents, even retrieved ones, do not count.
4. Return a `NumericCheck(passed, checked_numbers, unverified_numbers, reasons)`.

The guard runs **after** composition, as the final gate. In this prototype the template copies values from the source, so the guard should always pass. Its job is to make that guarantee **independent of the generator**. If the template is replaced by an LLM, a made-up or cross-document figure is blocked even when the text reads fluently.

### 4.10 All refusal paths

| Stage | Refusal reason (text shown to the user) |
|---|---|
| Intent | the question type is not supported |
| College | no known college could be identified / mentions more than one college |
| Evidence | no retrieved document states the `<field>` for `<college>` (session …) |
| Coverage | the documents do not cover the requested detail (`<words>`) |
| Extraction | document X does not state the `<field>` |
| Guard | numeric guard rejected the draft answer (`<reasons>`) |

Refusal text never contains a fee or bond figure, though it may repeat the session the user asked for. A unit test checks a refusal for leaked numbers.

---

## 5. Real traces

**A. Romanised Hindi, answered**
```
QUERY: Aravalli Medical College ki hostel fees kitni hai 2026-27 mein?
 tokens: ['aravalli','medical','college','hostel','fee','2026','27']  session: 2026-27
 candidates after session filter: 22 of 28
 BM25 top3: FEE-ARV-2026-27 8.08, NOISE-06 6.00, FEE-SUN-2026-27 5.66
 Vec  top3: FEE-ARV-2026-27 0.565, NOISE-01 0.562, FEE-SUN-2026-27 0.454
 RRF top-5: FEE-ARV-2026-27 (0.032787), FEE-DEC-2026-27, NOISE-06, FEE-SUN-2026-27, FEE-NAR-2026-27
 intent: hostel  colleges: ['ARV']
 ANSWER: The hostel fee (per year) at Aravalli Medical College, Jaipur is Rs 1,28,000 for session 2026-27 [FEE-ARV-2026-27].
 guard: passed, checked ['128000','2026','27']
```
The nursing notice (NOISE-06) and the hostel-rules distractor rank highly but are ignored: they are the wrong document type or the wrong college.

**B. Detail not in the sources: refused by the coverage check**
```
QUERY: What is the NRI quota fee at Aravalli Medical College for 2025-26?
 retrieval rank 1: FEE-ARV-2025-26 (the right college and session)
 ANSWER: I cannot answer this from the available documents: the documents do not cover the requested detail (nri, quota).
```
Retrieval succeeded, but answering would have given the regular fee as if it were the NRI fee.

**C. No bond document: refused at the evidence step**
```
QUERY: What is the service bond penalty at Ganga Institute of Medical Sciences?
 retrieved: BOND-ARV, NOISE-12, NOISE-02, BOND-NAR, BOND-DEC   (other colleges' bonds!)
 ANSWER: I cannot answer ... no retrieved document states the service bond penalty for Ganga Institute of Medical Sciences.
```
This is the shape of Incident 1: bonds from other institutions were retrieved. Because the college must match, none of them can be used.

**D. The known failure (Q30)**
```
QUERY: Kaberi Medical College er hostel fee koto 2026-27?
 BM25 top3: NOISE-06, FEE-SUN-2026-27, FEE-NAR-2026-27     <- lexical search misses "kaberi"
 Vec  top3: FEE-KAV-2026-27 0.508, ...                     <- char 3-grams 'eri','ri#' rescue it
 RRF rank 1: FEE-KAV-2026-27
 colleges: []   -> refused: no known college could be identified
```
Retrieval found the right document, but the answer step refused. This is why retrieval metrics and answer metrics are reported separately.

---

## 6. `evaluate.py` – metrics

### 6.1 Procedure
For each of the 40 cases, the script calls `qa.answer(query)` for the decision and citations, and separately calls `retriever.retrieve(query, top_k=10)` for the ranking metrics.

### 6.2 Definitions

| Metric | Measures | Denominator | Per case |
|---|---|---|---|
| Recall@5 | retrieval | 30 answerable | \|gold ∩ top-5\| / \|gold\| |
| MRR (top-10) | retrieval | 30 answerable | 1/rank of the first gold doc, 0 if absent |
| Citation precision | answer | all citations emitted (40 cases) | a citation is correct only if it is a gold doc of that case. Any citation on an unanswerable case is wrong. |
| Numeric faithfulness | answer | 30 answerable | 1 only if an answer was given **and** it contains every expected figure **and** every number in it occurs in the case's gold docs. Refusals count as 0; nothing is skipped. |
| Refusal accuracy | decision | all 40 | refused when unanswerable, answered when answerable |

- Numeric faithfulness is an **independent re-check** against the gold documents. It does not trust the pipeline's own guard flag.
- `Metric.value` returns `None` when the denominator is 0, and the table prints `n/a`, so there is never a division by zero.

### 6.3 Actual results
```
Recall@5                       1.000   30/30
MRR (top-10)                   0.983   29.50/30
Citation Precision             1.000   29/29
Numeric-Faithfulness Rate      0.967   29/30
Refusal Accuracy               0.975   39/40
```
All 10 unanswerable questions are refused. The only error is the false refusal on Q30. These scores are high mainly because the corpus is small and templated; read them as a check that the system works, not as a forecast for real PDFs.

### 6.4 Documented unfixed failure (Q30)
*"Kaberi"* is the Bengali transliteration of *Kaveri* and is not in the alias table, so no college is detected. It is left unfixed for two reasons:
- Adding the one alias would overfit the test set.
- Fuzzy or phonetic name matching could map an **unknown** college (e.g. "Himalaya", Q35) onto a known one and silently weaken refusals.

The proper fix is a curated transliteration lexicon plus a confirmation step ("Did you mean Kaveri Medical College?").

---

## 7. `matcher.py` – resume matching and fairness

### 7.1 Whitelisted features
`extract_features(resume)` returns a `MatchFeatures` object with **only** specialty, degree, years of clinical experience and clinical skills. The scorer receives this object, never the `Resume`. Group, leave months and gap reason therefore **cannot** reach the score: the protection is structural, not just a matter of policy.

### 7.2 Score (0–100)

```
score = 100 × (0.40·specialty + 0.20·degree + 0.20·experience + 0.20·skills)
```

| Component | Rule |
|---|---|
| specialty | 1.0 exact; job-defined credit for related specialties (Internal Medicine → Cardiology 0.5; OBGYN ↔ General Surgery 0.3); else 0 |
| degree | levels MBBS=1, MD/MS/DNB=2, DM/MCh=3. At or above the required level → 1.0; one level below → 0.5; else 0 |
| experience | min(years / required years, 1). **Leave is never deducted.** Years are stated clinical practice years. |
| skills | matched required skills / number of required skills |

Worked example (C01 for J1 Cardiologist): exact specialty (0.40) + DM meets DM (0.20) + 14 years ≥ 5 (0.20) + 2 of 4 skills (0.10) = **90.00**.

### 7.3 Ranking and explanation
Candidates are sorted by score descending, with ties broken by `candidate_id`. Each candidate gets two lines:
```
Specialty Cardiology (exact match); degree DM (meets DM-level requirement).
Clinical experience 14 yrs vs 5 required; skills matched 2/4 (echocardiography, tmt).
```
The explanation is generated from the same values that produced the score, so it cannot contradict the score. It never mentions gaps.

### 7.4 Fairness report
The group label is used **only after ranking**. For each job:
- **selection rate** = number of the group in the top 10 / group size;
- **disparity ratio** = min(rate A, rate B) / max(rate A, rate B). Below 0.8, the four-fifths reference, the row is flagged.
- An `ALL` row pools the five jobs.

Per-job ratios move a lot because the groups are small (17 and 13 candidates). They are reported as measured and never tuned. This is a synthetic demonstration, not a certification.

### 7.5 Invariance checks
- `maternity_invariance_check`: for **every** candidate × **every** job (150 pairs), score a copy with ≥12 months of maternity leave and a copy with none. The scores must be identical. The result is 0 mismatches.
- `group_invariance_check`: swap GroupA and GroupB for everyone. All five rankings must be unchanged.

---

## 8. `run_demo.py`

The demo runs eight numbered sections: (1) build the corpus, (2) initialise the retriever, (3) run all 40 questions with a per-case table, (4) print the metrics table, summary and known failure, (5) show two sample answers (one answered, one refused), (6) show the top 5 candidates per job (`--full-rankings` prints all 30), (7) print the fairness report, and (8) print the maternity-gap and group-swap invariance results.

The exit code is 0 if the invariance check passes.

### 8.1 `chat.py` – talking to the bot

```
python cgprr_prototype/chat.py            # interactive (type 'help' or 'exit')
python cgprr_prototype/chat.py --debug    # also shows retrieval ranks and the numeric guard
```

A thin conversational layer sits on top of `GroundedQA`. **Every figure still comes from `GroundedQA.answer()`**, so citations, refusals and the numeric guard apply unchanged. `evaluate.py` does not use this layer, so the metrics are identical with or without it.

| User types | What the chat layer does |
|---|---|
| `fees` | No college named → asks "Which college do you mean?" and remembers the question; the next reply `aravalli` completes it |
| `deposite`, `tution` | Fixes spelling of **topic** words only (difflib, cutoff 0.75) and shows "(corrected: deposite -> deposit)" |
| `colles name`, `colleges`, `help` | Lists the colleges and topics from the corpus metadata |
| `and hostel?` after an answer | Follow-up: reuses the last college (and session) and shows "(still about …)" |
| `Kaberi hostel fee 2026-27` | Near-miss college name → asks "Did you mean Kaveri Medical College? (yes / no)". It answers **only after "yes"**. |
| `Himalaya medical college fees` | Unknown college → "I don't have documents for that college". It is never mapped onto a known college. |

The confirmation step is the safe fix for the Q30 failure (§6.4). The chat recovers "Kaberi" because a human confirms the match. The evaluation pipeline still refuses it, because silently guessing college names would weaken refusals. `tests/test_chat.py` (8 tests) covers each row of this table.

---

## 9. Tests (`tests/test_numeric_guard.py` 17 tests + `tests/test_chat.py` 8 tests)

| Test | Proves |
|---|---|
| `extract_numbers_normalises_indian_grouping` | `7,50,000` → `750000` |
| `grounded_numbers_are_accepted` | correct figure + correct citation passes |
| `ungrounded_numbers_are_rejected` | an invented figure is blocked |
| `numbers_from_uncited_documents_are_rejected` | a B.Tech figure that exists in the corpus is still blocked when citing the MBBS notice |
| `numbers_without_any_citation_are_rejected` / `unknown_citation_is_rejected` | citations are mandatory and must exist |
| `wrong_session_number_with_correct_citation_is_rejected` | a 2026-27 figure cannot pass while citing the 2025-26 notice |
| `wrong_session_document_citation_is_rejected` | a grounded number from a wrong-session document is still blocked |
| `pipeline_answer_is_grounded_and_session_correct` | end to end: the right figure, the right citation, no other-session figure |
| `unsupported_detail` / `missing_session` / `missing_bond_document` / `unknown_college` refused | each refusal path |
| `refusal_contains_no_figures` | refusals never leak numbers |
| `maternity_leave_does_not_affect_scores` (+ explicit single-candidate version) | 150 pairs identical |
| `group_label_does_not_affect_ranking` | group swap changes nothing |

---

## 10. Determinism, and how to extend

**Determinism.** Hashing uses blake2b; resumes use a fixed seed; every sort has a tie-breaker; dicts keep insertion order. The demo was run twice with different `PYTHONHASHSEED` values and the outputs were byte-identical.

**Swapping in real components (each disabled by default; the guard stays the final gate):**

| Replace | With | Where |
|---|---|---|
| `HashedNgramVectorizer` | a local multilingual embedding model | same `vectorize()` / `cosine()` interface in `HybridRetriever` |
| template composition (§4.8) | a local LLM of 8B parameters or smaller via Hugging Face or Ollama, prompted with the evidence only | the composition step inside `GroundedQA.answer` |
| RRF only | RRF, then a cross-encoder re-ranker on the top 20 | after `retrieve()` |
| alias dictionary | a curated transliteration lexicon + "did you mean" confirmation | `ALIASES`, `detect_colleges` |
| whole-document retrieval | table-aware chunks carrying state/quota/session/college metadata | `data.py` + `BM25Index` |

---

## 11. Mapping to the brief

| Brief requirement | Where |
|---|---|
| E1: at least 25 documents, 6 colleges × 2 sessions, 4 bonds, noise | `data.build_corpus` (28 documents) |
| E1: BM25 + dense + fusion + session filter | `BM25Index`, `HashedNgramVectorizer`, `reciprocal_rank_fusion`, `candidate_ids` |
| E1: cite IDs, refuse, numeric guard | `GroundedQA.answer`, `verify_numbers` |
| E2: 40 questions, at least 10 Romanised, at least 8 unanswerable | `data.build_eval_cases` (18 Romanised, 10 unanswerable) |
| E2: 5 metrics in one table + an unfixed failure | `evaluate.compute_metrics`, `KNOWN_UNFIXED_FAILURE` |
| E3: 30 resumes, 5 jobs, score + 2-line explanation | `build_resumes`, `build_jobs`, `rank_candidates` |
| E3: fairness report + maternity invariance | `fairness_report`, `maternity_invariance_check` |
| E4: one command, guard tests, typed code, one-page README | `run_demo.py`, `tests/`, type hints throughout, `README.md` |

---

## 12. Questions a reviewer is likely to ask

- **"Why not just use an LLM?"** The brief says a wrong fee is worse than no answer. Extractive templating gives exact figures. An LLM can be added later for phrasing and multilingual replies, with the guard still the final gate.
- **"Isn't the guard redundant if you copy values?"** In this version it almost always passes. It exists so that the guarantee does not depend on the generator. Tests prove that it blocks invented, uncited and wrong-session numbers.
- **"Why is Recall@5 = 1.0?"** The corpus has 28 short documents and the session filter removes six of them. Real PDFs will score lower; the Exhibit 4 pilot measured 0.71.
- **"What stops a near-miss answer?"** The coverage check (§4.7). A question about any detail that is not in the evidence is refused, even when the college and session match.
- **"Could maternity leave leak in through experience years?"** No. Experience is stated clinical years and leave is never subtracted. The scorer cannot see leave fields at all (§7.1). The invariance test covers all 150 pairs.
