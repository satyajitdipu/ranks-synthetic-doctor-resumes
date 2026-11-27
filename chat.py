"""Interactive chat with the grounded QA bot (E1).

The chat layer makes the bot conversational WITHOUT weakening grounding:
  * spelling fixes for topic words ("deposite" -> "deposit", "colles" -> "college");
  * "which colleges?" / "help" answered from the corpus metadata;
  * asks "Which college?" when a question has none, and remembers the answer;
  * remembers the college, session and topic for follow-ups ("and the deposit?");
  * near-miss college names are CONFIRMED, never assumed ("Kaberi" -> "Did you mean
    Kaveri Medical College?"). This is the safe fix for the documented Q30 failure.

Every factual reply still comes from GroundedQA.answer(), so citations, refusals and the
numeric guard apply exactly as in the evaluation. The evaluation (evaluate.py) does not
use this layer, so its metrics are unchanged.

Usage (from the project root):
    python cgprr_prototype/chat.py                 # interactive: type 'exit' to quit
    python cgprr_prototype/chat.py "Kaveri Medical College hostel fee 2026-27"
    python cgprr_prototype/chat.py --debug         # also show retrieval and numeric-guard details
"""

from __future__ import annotations

import difflib
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import COLLEGE_BY_ID, COLLEGES, build_corpus  # noqa: E402
from qa import (ALIASES, STOPWORDS, TOKEN_RE, GroundedQA, content_tokens,  # noqa: E402
                detect_colleges, detect_intent, format_response, parse_session)

# Words the spell-fixer may correct towards (topic and meta words only - never college names).
TOPIC_VOCAB: tuple[str, ...] = tuple(sorted(set(ALIASES) | {
    "fee", "fees", "tuition", "hostel", "deposit", "caution", "bond", "penalty", "service", "years",
    "last", "date", "payment", "college", "colleges", "medical", "institute", "name", "names", "list",
    "help", "session", "mbbs", "annual", "refundable", "obligation",
}))
COLLEGE_ALIASES: dict[str, str] = {a: c.college_id for c in COLLEGES for a in c.aliases}

INTENT_PHRASE: dict[str, str] = {
    "tuition": "tuition fee", "hostel": "hostel fee", "deposit": "caution deposit",
    "last_date": "last date for payment", "bond_penalty": "bond penalty", "bond_service": "bond service years",
}
YES = {"yes", "y", "yeah", "yep", "ok", "okay", "haan", "ha", "han", "ji", "hyan", "hya", "correct", "right"}
NO = {"no", "n", "nope", "nahi", "na", "naa"}
GREETINGS = {"hi", "hello", "hey", "namaste", "namaskar", "nomoskar", "hii", "helo"}
NAME_WORDS = {"name", "names", "naam", "nam", "list", "all", "which", "kon", "kaun", "konta"}

HELP_TEXT = (
    "I answer questions about MBBS fees and service bonds, with a source for every figure.\n"
    "  Colleges: " + ", ".join(c.name for c in COLLEGES) + "\n"
    "  Topics:   tuition fee, hostel fee, caution deposit, last date to pay (2025-26 or 2026-27),\n"
    "            bond penalty, bond service years\n"
    "  Language: English, or Hindi / Bengali typed in English letters\n"
    "  Examples: 'Aravalli hostel fee 2026-27', 'Deccan ka bond jurmana kitna hai?', 'colleges'"
)


def fix_spelling(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Correct misspelt topic words only. College names are never auto-corrected."""
    fixes: list[tuple[str, str]] = []
    words: list[str] = []
    for raw in TOKEN_RE.findall(text.lower()):
        word = raw
        known = (raw in TOPIC_VOCAB or raw in STOPWORDS or raw in COLLEGE_ALIASES
                 or raw in YES or raw in NO or raw.isdigit() or len(raw) < 4)
        if not known:
            match = difflib.get_close_matches(raw, TOPIC_VOCAB, n=1, cutoff=0.75)
            if match:
                word = match[0]
                fixes.append((raw, word))
        words.append(word)
    # keep the session string intact (tokenising splits "2026-27")
    session = parse_session(text)
    fixed = " ".join(words)
    if session:
        fixed += f" {session}"
    return fixed, fixes


def near_miss_college(text: str) -> Optional[tuple[str, str]]:
    """Return (college ID, misspelt word) if a word looks like (but is not) a known college alias."""
    for raw in TOKEN_RE.findall(text.lower()):
        if len(raw) < 4 or raw in TOPIC_VOCAB or raw in STOPWORDS or raw in COLLEGE_ALIASES:
            continue
        match = difflib.get_close_matches(raw, list(COLLEGE_ALIASES), n=1, cutoff=0.75)
        if match:
            return COLLEGE_ALIASES[match[0]], raw
    return None


def drop_word(question: str, word: str) -> str:
    return " ".join(w for w in question.split() if w != word)


@dataclass
class ChatSession:
    qa: GroundedQA
    debug: bool = False
    college_id: Optional[str] = None
    session: Optional[str] = None
    intent: Optional[str] = None
    pending: dict = field(default_factory=dict)  # {"kind": "confirm"|"need_college"|"need_topic", ...}

    # ------------------------------------------------------------------
    def respond(self, user_text: str) -> str:
        text = user_text.strip()
        if not text:
            return ""
        low_tokens = TOKEN_RE.findall(text.lower())

        # 1. Answer to a pending "Did you mean ...?" question.
        if self.pending.get("kind") == "confirm" and low_tokens and set(low_tokens) <= (YES | NO):
            pending, self.pending = self.pending, {}
            if set(low_tokens) & YES:
                name = COLLEGE_BY_ID[pending["college_id"]].name
                return self._answer(f"{pending['question']} {name}", note=f"(using {name})")
            self.pending = {"kind": "need_college", "question": pending["question"]}
            return "Okay. Which college do you mean?\n  " + ", ".join(c.name for c in COLLEGES)

        fixed, fixes = fix_spelling(text)
        tokens = set(content_tokens(fixed)) | set(fixed.split())
        fix_note = ("(corrected: " + ", ".join(f"{a} -> {b}" for a, b in fixes) + ")") if fixes else ""

        # 2. Greetings, help and "which colleges?"
        if tokens & GREETINGS and len(low_tokens) <= 3:
            return "Hello! " + HELP_TEXT
        if tokens & {"help", "menu"} or text.strip("? ").lower() in {"what can you do", "topics"}:
            return HELP_TEXT
        asks_colleges = ("college" in tokens or "colleges" in tokens) and (
            bool(tokens & NAME_WORDS) or fixed.strip() in {"college", "colleges"})
        if asks_colleges and not detect_colleges(content_tokens(fixed)):
            lines = [f"  - {c.name}, {c.city}" for c in COLLEGES]
            return "\n".join(filter(None, [fix_note, "I have fee notices (2025-26 and 2026-27) for:"] + lines
                                        + ["Bond rules exist for Aravalli, Sundarban, Deccan and Narmada."]))

        question = fixed
        q_tokens = content_tokens(question)
        colleges = detect_colleges(q_tokens)
        intent = detect_intent(q_tokens)

        # 3. User is answering our "Which college?" / "What topic?" question.
        if self.pending.get("kind") == "need_college" and colleges and intent is None:
            question = f"{self.pending['question']} {question}"
            self.pending = {}
            return self._answer(question, note=fix_note)
        if self.pending.get("kind") == "need_topic" and intent is not None and not colleges:
            question = f"{question} {COLLEGE_BY_ID[self.pending['college_id']].name}"
            self.pending = {}
            return self._answer(question, note=fix_note)
        self.pending = {}

        # 4. No college in the message.
        if not colleges:
            guess = near_miss_college(text)
            if guess:
                college_id, word = guess
                self.pending = {"kind": "confirm", "college_id": college_id, "question": drop_word(question, word)}
                return f"Did you mean {COLLEGE_BY_ID[college_id].name}? (yes / no)"
            if tokens & {"college", "institute", "medical"}:
                return ("I don't have documents for that college, so I can't give its figures.\n"
                        "I cover: " + ", ".join(c.name for c in COLLEGES))
            if intent is not None and self.college_id:
                name = COLLEGE_BY_ID[self.college_id].name
                return self._answer(f"{question} {name}", note=" ".join(filter(None, [fix_note, f"(still about {name})"])))
            if intent is not None:
                self.pending = {"kind": "need_college", "question": question}
                return ("Which college do you mean?\n  " + ", ".join(c.name for c in COLLEGES)
                        + "\n(Other colleges are not in my documents.)")
            return "I did not understand that. " + HELP_TEXT

        # 5. College but no topic.
        if intent is None:
            if self.intent:
                return self._answer(f"{question} {INTENT_PHRASE[self.intent]}", note=fix_note)
            self.pending = {"kind": "need_topic", "college_id": colleges[0]}
            name = COLLEGE_BY_ID[colleges[0]].name
            return (f"What would you like to know about {name}? Tuition fee, hostel fee, caution deposit, "
                    "last date to pay, or bond penalty / service years.")

        return self._answer(question, note=fix_note)

    # ------------------------------------------------------------------
    def _answer(self, question: str, note: str = "") -> str:
        # Carry the session forward for fee follow-ups when the user did not give one.
        if parse_session(question) is None and self.session:
            intent = detect_intent(content_tokens(question))
            if intent in ("tuition", "hostel", "deposit", "last_date"):
                question = f"{question} {self.session}"
        resp = self.qa.answer(question)
        if not resp.refused:
            colleges = detect_colleges(content_tokens(question))
            self.college_id = colleges[0] if colleges else self.college_id
            self.intent = resp.intent
            self.session = resp.session or self.session
        body = format_response(resp) if self.debug else resp.answer
        return "\n".join(filter(None, [note.strip(), body]))


def main(argv: list[str]) -> int:
    debug = "--debug" in argv
    args = [a for a in argv if a != "--debug"]
    chat = ChatSession(GroundedQA(build_corpus()), debug=debug)

    if args:  # single question mode
        print(f"Bot: {chat.respond(' '.join(args))}")
        return 0

    print("CGPRR Counsellor Assist - offline prototype (synthetic data). Type 'help' or 'exit'.")
    print(HELP_TEXT)
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user.lower() in {"exit", "quit", "q", "bye"}:
            break
        reply = chat.respond(user)
        if reply:
            print(f"Bot: {reply}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
