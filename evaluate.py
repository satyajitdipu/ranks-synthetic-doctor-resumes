"""E2 - Evaluation of the grounded QA pipeline on 40 synthetic cases.

Metric definitions (denominators are explicit and printed):

* Recall@5 (retrieval)        - mean over ANSWERABLE cases of
                                |gold docs in top-5| / |gold docs|.
* MRR (retrieval, cutoff 10)  - mean over ANSWERABLE cases of 1/rank of the
                                first gold doc in the top-10 list (0 if absent).
* Citation Precision (answer) - correct citations / all citations emitted
                                across ALL 40 cases. A citation is correct only
                                if it is a gold doc of that case, so any
                                citation on an unanswerable case is wrong.
* Numeric-Faithfulness (answer) - over ANSWERABLE cases: an answer was given,
                                it contains every expected gold figure, and
                                every number in it occurs in the case's gold
                                documents (independent re-check, not the
                                pipeline's own guard flag). Refusals count as
                                failures; nothing is skipped.
* Refusal Accuracy (decision) - over ALL 40 cases: refused when unanswerable,
                                answered when answerable.

Retrieval metrics measure whether the right document was found; answer
metrics measure what was actually said. They are reported separately.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import Document, EvalCase, build_corpus, build_eval_cases  # noqa: E402
from qa import GroundedQA, QAResponse, extract_numbers, strip_citations  # noqa: E402

RECALL_K = 5
MRR_CUTOFF = 10


@dataclass
class CaseResult:
    case: EvalCase
    response: QAResponse
    ranked_ids: list[str]  # top-MRR_CUTOFF retrieval list
    recall_at_k: Optional[float]  # None for unanswerable cases
    reciprocal_rank: Optional[float]
    correct_citations: int
    total_citations: int
    numerically_faithful: Optional[bool]  # None for unanswerable cases
    decision_correct: bool


@dataclass(frozen=True)
class Metric:
    name: str
    numerator: float
    denominator: int
    scope: str

    @property
    def value(self) -> Optional[float]:
        return None if self.denominator == 0 else self.numerator / self.denominator


def safe_ratio(numerator: float, denominator: int) -> Optional[float]:
    return None if denominator == 0 else numerator / denominator


def _numerically_faithful(case: EvalCase, resp: QAResponse, docs: dict[str, Document]) -> bool:
    if resp.refused:
        return False
    numbers = extract_numbers(strip_citations(resp.answer))
    gold_numbers: set[str] = set()
    for doc_id in case.gold_doc_ids:
        gold_numbers.update(extract_numbers(docs[doc_id].text))
    has_expected = all(n in numbers for n in case.expected_numbers)
    all_grounded = all(n in gold_numbers for n in numbers)
    return has_expected and all_grounded


def evaluate_case(case: EvalCase, qa: GroundedQA) -> CaseResult:
    resp = qa.answer(case.query)
    ranked_ids = [r.doc_id for r in qa.retriever.retrieve(case.query, top_k=MRR_CUTOFF)]
    gold = set(case.gold_doc_ids)

    recall: Optional[float] = None
    rr: Optional[float] = None
    faithful: Optional[bool] = None
    if case.answerable:
        recall = len(gold & set(ranked_ids[:RECALL_K])) / len(gold)
        rr = 0.0
        for rank, doc_id in enumerate(ranked_ids, start=1):
            if doc_id in gold:
                rr = 1.0 / rank
                break
        faithful = _numerically_faithful(case, resp, qa.docs)

    correct_cites = sum(1 for c in resp.citations if c in gold)
    decision_correct = (not resp.refused) if case.answerable else resp.refused
    return CaseResult(case, resp, ranked_ids, recall, rr, correct_cites, len(resp.citations),
                      faithful, decision_correct)


def run_evaluation(qa: Optional[GroundedQA] = None,
                   cases: Optional[Sequence[EvalCase]] = None) -> list[CaseResult]:
    qa = qa or GroundedQA(build_corpus())
    cases = list(cases) if cases is not None else build_eval_cases()
    return [evaluate_case(c, qa) for c in cases]


def compute_metrics(results: Sequence[CaseResult]) -> list[Metric]:
    answerable = [r for r in results if r.case.answerable]
    return [
        Metric(f"Recall@{RECALL_K}", sum(r.recall_at_k or 0.0 for r in answerable), len(answerable),
               "retrieval, answerable cases"),
        Metric(f"MRR (top-{MRR_CUTOFF})", sum(r.reciprocal_rank or 0.0 for r in answerable), len(answerable),
               "retrieval, answerable cases"),
        Metric("Citation Precision", sum(r.correct_citations for r in results),
               sum(r.total_citations for r in results), "answer, all emitted citations"),
        Metric("Numeric-Faithfulness Rate", sum(1 for r in answerable if r.numerically_faithful),
               len(answerable), "answer, answerable cases"),
        Metric("Refusal Accuracy", sum(1 for r in results if r.decision_correct), len(results),
               "decision, all cases"),
    ]


def format_metrics_table(metrics: Sequence[Metric]) -> str:
    header = f"{'Metric':<28}{'Value':>8}   {'Num/Den':<12}Scope"
    lines = [header, "-" * len(header) + "-" * 20]
    for m in metrics:
        value = "n/a" if m.value is None else f"{m.value:.3f}"
        num = f"{m.numerator:.2f}" if m.numerator != int(m.numerator) else str(int(m.numerator))
        lines.append(f"{m.name:<28}{value:>8}   {num + '/' + str(m.denominator):<12}{m.scope}")
    return "\n".join(lines)


def format_case_table(results: Sequence[CaseResult]) -> str:
    lines = [f"{'ID':<4} {'Lang':<7}{'Ans?':<5}{'R@5':>5}{'RR':>6}  {'Decision':<9}{'OK?':<6}{'Cites':<7}{'NumOK':<6}Detail"]
    for r in results:
        decision = "refused" if r.response.refused else "answered"
        mark = "yes" if r.decision_correct else "WRONG"
        recall = "-" if r.recall_at_k is None else f"{r.recall_at_k:.1f}"
        rr = "-" if r.reciprocal_rank is None else f"{r.reciprocal_rank:.2f}"
        num = "-" if r.numerically_faithful is None else ("yes" if r.numerically_faithful else "NO")
        detail = ",".join(r.response.citations) if not r.response.refused else r.response.reason[:48]
        lines.append(f"{r.case.case_id:<4} {r.case.language:<7}{'yes' if r.case.answerable else 'no':<5}"
                     f"{recall:>5}{rr:>6}  {decision:<9}{mark:<6}{f'{r.correct_citations}/{r.total_citations}':<7}"
                     f"{num:<6}{detail}")
    return "\n".join(lines)


KNOWN_UNFIXED_FAILURE = (
    "Q30 'Kaberi Medical College er hostel fee koto 2026-27?' - 'Kaberi' is the Bengali\n"
    "  transliteration of 'Kaveri'. The static alias dictionary does not contain it, so no college\n"
    "  is identified and the system refuses an answerable question. Retrieval may still rank the\n"
    "  correct document (character n-grams overlap), which shows why retrieval metrics and answer\n"
    "  metrics must be read separately. Not fixed because (a) adding this one spelling would just\n"
    "  overfit the evaluation set, and (b) the general fix - fuzzy/phonetic matching of college\n"
    "  names - can map an unknown college onto a known one and would weaken the refusal path for\n"
    "  unanswerable questions (e.g. Q35). A safe fix needs a curated transliteration lexicon plus\n"
    "  a confirmation step, which is out of scope for this prototype."
)


def summarize(results: Sequence[CaseResult]) -> str:
    n = len(results)
    n_ans = sum(1 for r in results if r.case.answerable)
    n_rom = sum(1 for r in results if r.case.language != "en")
    false_refusals = [r.case.case_id for r in results if r.case.answerable and r.response.refused]
    false_answers = [r.case.case_id for r in results if not r.case.answerable and not r.response.refused]
    retrieval_misses = [r.case.case_id for r in results if r.case.answerable and (r.recall_at_k or 0) < 1]
    q30 = next((r for r in results if r.case.case_id == "Q30"), None)
    q30_status = "not evaluated"
    if q30 is not None:
        q30_status = ("STILL FAILING (refused)" if q30.response.refused else "now answered")
        q30_status += f"; gold doc in top-5: {'yes' if (q30.recall_at_k or 0) == 1 else 'no'}"
    return "\n".join([
        f"Cases evaluated: {n} ({n_ans} answerable, {n - n_ans} unanswerable, {n_rom} Romanised Hindi/Bengali)",
        f"False refusals (answerable but refused): {false_refusals or 'none'}",
        f"False answers (unanswerable but answered): {false_answers or 'none'}",
        f"Retrieval misses (gold not in top-{RECALL_K}): {retrieval_misses or 'none'}",
        f"Known unfixed failure status - Q30: {q30_status}",
    ])


def main() -> None:
    results = run_evaluation()
    print(format_case_table(results))
    print()
    print(format_metrics_table(compute_metrics(results)))
    print()
    print(summarize(results))
    print()
    print("Documented unfixed failure:\n  " + KNOWN_UNFIXED_FAILURE)


if __name__ == "__main__":
    main()
