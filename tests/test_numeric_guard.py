"""Unit tests for the numeric guard, refusal behaviour and matching invariance.

Run from the project root:
    python -m unittest discover -s cgprr_prototype/tests
"""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import build_corpus, build_jobs, build_resumes  # noqa: E402
from matcher import (group_invariance_check, maternity_invariance_check,  # noqa: E402
                     score_candidate)
from qa import GroundedQA, extract_numbers, verify_numbers  # noqa: E402


class NumericGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qa = GroundedQA(build_corpus())
        cls.docs = cls.qa.docs

    def test_extract_numbers_normalises_indian_grouping(self) -> None:
        self.assertEqual(extract_numbers("Rs 7,50,000 and 25,00,000"), ["750000", "2500000"])

    def test_grounded_numbers_are_accepted(self) -> None:
        answer = "The tuition fee is Rs 7,50,000 for session 2025-26 [FEE-ARV-2025-26]."
        check = verify_numbers(answer, ["FEE-ARV-2025-26"], self.docs, "2025-26")
        self.assertTrue(check.passed, check.reasons)

    def test_ungrounded_numbers_are_rejected(self) -> None:
        answer = "The tuition fee is Rs 7,75,000 for session 2025-26 [FEE-ARV-2025-26]."
        check = verify_numbers(answer, ["FEE-ARV-2025-26"], self.docs, "2025-26")
        self.assertFalse(check.passed)
        self.assertIn("775000", check.unverified_numbers)

    def test_numbers_from_uncited_documents_are_rejected(self) -> None:
        # 2,10,000 exists in the corpus (NOISE-05, B.Tech) but not in the cited document.
        answer = "The tuition fee is Rs 2,10,000 [FEE-DEC-2025-26]."
        check = verify_numbers(answer, ["FEE-DEC-2025-26"], self.docs, "2025-26")
        self.assertFalse(check.passed)
        self.assertIn("210000", check.unverified_numbers)

    def test_numbers_without_any_citation_are_rejected(self) -> None:
        check = verify_numbers("The tuition fee is Rs 7,50,000.", [], self.docs)
        self.assertFalse(check.passed)

    def test_unknown_citation_is_rejected(self) -> None:
        check = verify_numbers("Fee Rs 7,50,000 [FEE-XYZ-2025-26].", ["FEE-XYZ-2025-26"], self.docs)
        self.assertFalse(check.passed)

    def test_wrong_session_number_with_correct_citation_is_rejected(self) -> None:
        # 7,95,000 is the 2026-27 fee; citing the 2025-26 notice must fail.
        answer = "The tuition fee is Rs 7,95,000 for session 2025-26 [FEE-ARV-2025-26]."
        check = verify_numbers(answer, ["FEE-ARV-2025-26"], self.docs, "2025-26")
        self.assertFalse(check.passed)

    def test_wrong_session_document_citation_is_rejected(self) -> None:
        # Number is grounded in the cited doc, but that doc is for the wrong session.
        answer = "The tuition fee is Rs 7,95,000 [FEE-ARV-2026-27]."
        check = verify_numbers(answer, ["FEE-ARV-2026-27"], self.docs, "2025-26")
        self.assertFalse(check.passed)
        self.assertTrue(any("different session" in r for r in check.reasons))

    def test_pipeline_answer_is_grounded_and_session_correct(self) -> None:
        resp = self.qa.answer("What is the MBBS tuition fee at Aravalli Medical College for 2025-26?")
        self.assertFalse(resp.refused, resp.reason)
        self.assertEqual(resp.citations, ["FEE-ARV-2025-26"])
        self.assertIn("7,50,000", resp.answer)
        self.assertNotIn("7,95,000", resp.answer)

    def test_unsupported_detail_is_refused(self) -> None:
        resp = self.qa.answer("What is the NRI quota fee at Aravalli Medical College for 2025-26?")
        self.assertTrue(resp.refused)
        self.assertEqual(resp.citations, [])

    def test_missing_session_is_refused(self) -> None:
        resp = self.qa.answer("What is the MBBS tuition fee at Aravalli Medical College for 2027-28?")
        self.assertTrue(resp.refused)

    def test_missing_bond_document_is_refused(self) -> None:
        resp = self.qa.answer("Kaveri Medical College ka bond jurmana kitna hai?")
        self.assertTrue(resp.refused)

    def test_unknown_college_is_refused(self) -> None:
        resp = self.qa.answer("What is the hostel fee at Himalaya Medical College for 2025-26?")
        self.assertTrue(resp.refused)

    def test_refusal_contains_no_figures(self) -> None:
        resp = self.qa.answer("Sundarban Medical College er hostel er wifi charge koto?")
        self.assertTrue(resp.refused)
        self.assertEqual(extract_numbers(resp.answer), [])


class MatchingInvarianceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.resumes = build_resumes()
        self.jobs = build_jobs()

    def test_maternity_leave_does_not_affect_scores(self) -> None:
        result = maternity_invariance_check(self.resumes, self.jobs)
        self.assertEqual(result.comparisons, len(self.resumes) * len(self.jobs))
        self.assertEqual(result.mismatches, [])

    def test_explicit_single_candidate_maternity_invariance(self) -> None:
        base = replace(self.resumes[0], maternity_or_caregiving_leave_months=0, career_gap_reason=None)
        with_leave = replace(base, maternity_or_caregiving_leave_months=18, career_gap_reason="maternity leave")
        for job in self.jobs:
            self.assertEqual(score_candidate(base, job), score_candidate(with_leave, job), job.job_id)

    def test_group_label_does_not_affect_ranking(self) -> None:
        self.assertTrue(group_invariance_check(self.resumes, self.jobs))


if __name__ == "__main__":
    unittest.main()
