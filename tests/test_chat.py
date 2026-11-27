"""Tests for the conversational layer (chat.py). Grounding must be unchanged."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chat import ChatSession, fix_spelling  # noqa: E402
from data import build_corpus  # noqa: E402
from qa import GroundedQA  # noqa: E402

QA = GroundedQA(build_corpus())


class ChatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chat = ChatSession(QA)

    def test_bare_topic_asks_for_college_then_answers(self) -> None:
        self.assertIn("Which college", self.chat.respond("fees"))
        reply = self.chat.respond("aravalli")
        self.assertIn("7,50,000", reply)
        self.assertIn("[FEE-ARV-2025-26]", reply)

    def test_misspelt_college_list_request(self) -> None:
        reply = self.chat.respond("colles name")
        self.assertIn("Kaveri Medical College", reply)
        self.assertIn("Narmada Medical College", reply)

    def test_topic_typo_is_corrected(self) -> None:
        fixed, fixes = fix_spelling("deposite")
        self.assertEqual(fixed, "deposit")
        self.assertEqual(fixes, [("deposite", "deposit")])

    def test_follow_up_keeps_college(self) -> None:
        self.chat.respond("Aravalli hostel fee 2026-27")
        reply = self.chat.respond("deposite")
        self.assertIn("30,000", reply)  # ARV 2026-27 caution deposit
        self.assertIn("[FEE-ARV-2026-27]", reply)

    def test_near_miss_college_needs_confirmation(self) -> None:
        self.assertIn("Did you mean Kaveri Medical College", self.chat.respond("Kaberi hostel fee 2026-27"))
        reply = self.chat.respond("yes")
        self.assertIn("1,50,000", reply)
        self.assertIn("[FEE-KAV-2026-27]", reply)

    def test_rejected_confirmation_does_not_answer(self) -> None:
        self.chat.respond("Kaberi hostel fee 2026-27")
        reply = self.chat.respond("no")
        self.assertIn("Which college", reply)
        self.assertNotIn("Rs", reply)

    def test_unknown_college_is_not_mapped_to_a_known_one(self) -> None:
        self.chat.respond("Aravalli hostel fee 2026-27")  # earlier context must not leak in
        reply = self.chat.respond("Himalaya medical college fees 2025-26")
        self.assertIn("don't have documents", reply)
        self.assertNotIn("Rs", reply)

    def test_unsupported_detail_still_refused(self) -> None:
        reply = self.chat.respond("What is the NRI quota fee at Aravalli Medical College for 2025-26?")
        self.assertIn("cannot answer", reply)
        self.assertNotIn("7,50,000", reply)


if __name__ == "__main__":
    unittest.main()
