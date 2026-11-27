# CGPRR Part E: Grounded QA and Resume Matching Prototype

**Purpose.** This is a small, deterministic prototype that runs on the CPU only. It (E1) answers fee and service-bond questions about medical colleges. Questions can be in English or in Romanised Hindi or Bengali. Every answer cites the documents it uses and passes a numeric guard. It (E2) evaluates that pipeline on 40 cases. It (E3) ranks synthetic doctor resumes against 5 jobs, produces a fairness report and checks that maternity leave cannot change a score.

## Architecture
| File | Role |
|---|---|
| `data.py` | Synthetic corpus of 28 documents: 12 fee notices (6 colleges x 2 sessions), 4 bond documents and 12 distractors. Also holds the 40 evaluation cases, 30 seeded resumes and 5 jobs. |
| `qa.py` | Builds the answer in these steps: alias normalisation (Hindi/Bengali to canonical tokens), session parse, **session filter before ranking**, then BM25 and hashed n-gram vectors fused with RRF (k=60) into a top-5 list. Intent and college detection pick the relevant documents from that top-5 list only. A query-term coverage check runs next, then field extraction and a short answer with `[DOC-ID]` citations. A **numeric guard** checks the result: numbers must appear in the *cited* documents, and the session must match. Anything else is refused. |
| `evaluate.py` | Runs the 40 cases. Reports Recall@5, MRR, citation precision, numeric faithfulness and refusal accuracy, with the numerator and denominator for each. |
| `matcher.py` | Scores candidates using only whitelisted features: specialty, degree, years of clinical experience and skills. Produces rankings, two-line explanations, a GroupA/GroupB top-10 selection-rate report and invariance checks. |
| `run_demo.py` | Runs everything end to end. |

The vectors are **lightweight dense-style representations**. They come from word unigrams, word bigrams and character 3-grams, hashed with `hashlib.blake2b`, so they are stable across processes, unlike `hash()`. They capture spelling overlap, **not** meaning. They are not neural embeddings.

For a full technical walkthrough with real traces, see `docs/HOW_IT_WORKS.md`.

## Requirements and commands
Python 3.10 or later, standard library only. You don't need `pip install`, a GPU, internet access or an API key. Run from the folder that contains `cgprr_prototype/`:
```
python cgprr_prototype/run_demo.py                  # add --full-rankings to print all 30 candidates per job
python -m unittest discover -s cgprr_prototype/tests
python cgprr_prototype/chat.py                      # chat with the bot (add --debug to see retrieval + guard)
python cgprr_prototype/evaluate.py                  # evaluation only
python cgprr_prototype/matcher.py                   # full rankings and fairness only
```

## Real vs synthetic or stubbed
- **Real (implemented):** BM25, hashed n-gram vectors, RRF, session filtering, alias normalisation, refusal logic, numeric guard, metrics, matcher, fairness arithmetic and invariance tests.
- **Synthetic:** all colleges, fees, bonds, resumes, jobs and group labels. None of them describe real institutions or people.
- **Stubbed:** "generation" is extractive and template-based. No LLM is used. The fairness report demonstrates the method on synthetic data. It is **not** a real-world hiring fairness certification. Some per-job disparity ratios fall below 0.8 because each job's top-10 comes from small groups of 17 and 13. These ratios are measured, not tuned.

## Known unfixed failure
Q30 spells *Kaveri* as **"Kaberi"**, a Bengali transliteration. That spelling is not in the static alias dictionary, so no college is found and the system refuses. Retrieval still ranks the correct document first, so this shows the gap between retrieval accuracy and answer accuracy. The failure is left unfixed for two reasons. Adding the one spelling would overfit the evaluation set. Fuzzy name matching could map unknown colleges to known ones and weaken refusals.

## Future improvements
- Optional local models, off by default: a local Hugging Face LLM of 8B parameters or smaller, or Ollama, to phrase answers. The numeric guard would stay as the final gate. Local embedding models could replace or add to the hashed vectors.
- A curated transliteration lexicon with a confirmation step when a name match is uncertain.
- Splitting documents into chunks for longer real notices, and a larger, harder evaluation set with more distractors.
- Fairness checks with confidence intervals and larger candidate pools.
