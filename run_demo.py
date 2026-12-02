"""End-to-end runner for the grounded QA and resume matching prototype.

Usage (from the project root):
    python cgprr_prototype/run_demo.py               # full demo
    python cgprr_prototype/run_demo.py --full-rankings   # also print all 30 candidates per job
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import build_corpus, build_eval_cases  # noqa: E402
from evaluate import (KNOWN_UNFIXED_FAILURE, compute_metrics, format_case_table,  # noqa: E402
                      format_metrics_table, run_evaluation, summarize)
from matcher import (fairness_report, format_fairness_report, format_ranking,  # noqa: E402
                     group_invariance_check, maternity_invariance_check, run_matching)
from qa import GroundedQA, format_response  # noqa: E402


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def main(argv: list[str]) -> int:
    full_rankings = "--full-rankings" in argv

    banner("1. Build synthetic corpus")
    corpus = build_corpus()
    counts: dict[str, int] = {}
    for d in corpus:
        counts[d.doc_type] = counts.get(d.doc_type, 0) + 1
    print(f"Documents: {len(corpus)}  " + ", ".join(f"{k}={v}" for k, v in counts.items()))

    banner("2. Initialise hybrid retriever (BM25 + hashed n-gram vectors + RRF)")
    qa = GroundedQA(corpus, top_k=5)
    print(f"Indexed {len(qa.docs)} documents; vector dim={qa.retriever.vectorizer.dim}; "
          f"RRF k={qa.retriever.rrf_k}; top-K={qa.top_k}")

    banner("3. Run all evaluation questions")
    cases = build_eval_cases()
    results = run_evaluation(qa, cases)
    print(format_case_table(results))

    banner("4. Evaluation metrics")
    print(format_metrics_table(compute_metrics(results)))
    print()
    print(summarize(results))
    print()
    print("Documented unfixed failure:\n  " + KNOWN_UNFIXED_FAILURE)

    banner("5. Sample grounded Q&A responses")
    for query in ("Aravalli Medical College ki hostel fees kitni hai 2026-27 mein?",
                  "What is the NRI quota fee at Aravalli Medical College for 2025-26?"):
        print(format_response(qa.answer(query)))
        print()

    banner("6. Resume matching - top 5 candidates per job")
    resumes, jobs, rankings = run_matching()
    print(f"Resumes: {len(resumes)}  Jobs: {len(jobs)}  Rankings produced: {len(rankings)}")
    for job in jobs:
        print(format_ranking(job, rankings[job.job_id], limit=None if full_rankings else 5))
        print()

    banner("7. Fairness report (top-10 selection rates, GroupA vs GroupB)")
    print(format_fairness_report(fairness_report(rankings, resumes)))

    banner("8. Maternity-gap invariance")
    inv = maternity_invariance_check(resumes, jobs)
    print(f"Compared {inv.comparisons} (candidate, job) score pairs with vs without a maternity gap: "
          f"{len(inv.mismatches)} mismatches -> {'PASS' if inv.passed else 'FAIL'}")
    for cid, jid, a, b in inv.mismatches:
        print(f"  MISMATCH {cid} {jid}: {a} vs {b}")
    print(f"Group-label swap leaves all 5 rankings unchanged: "
          f"{'PASS' if group_invariance_check(resumes, jobs) else 'FAIL'}")
    return 0 if inv.passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
