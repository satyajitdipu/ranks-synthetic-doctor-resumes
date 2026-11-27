"""E3 - Structured resume matching with a synthetic fairness report.

Scoring uses ONLY job-relevant structured features (specialty, degree,
years of clinical experience, clinical skills). The feature extractor is a
whitelist: group membership, maternity/caregiving leave and career-gap
reasons are never passed to the scoring function, so they cannot change a
score or a ranking. Experience is taken as the stated years of clinical
practice; leave periods are never deducted.

The fairness report (GroupA vs GroupB top-10 selection rates) is a SYNTHETIC
demonstration on generated data. It is not a real-world hiring fairness
audit or certification.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from typing import Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import DEGREE_LEVEL, JobDescription, Resume, build_jobs, build_resumes  # noqa: E402

WEIGHTS: dict[str, float] = {"specialty": 0.40, "degree": 0.20, "experience": 0.20, "skills": 0.20}
TOP_N_SELECTED = 10
FOUR_FIFTHS = 0.8


@dataclass(frozen=True)
class MatchFeatures:
    """The only information the scorer is allowed to see."""
    specialty: str
    degree: str
    years_clinical_experience: int
    clinical_skills: tuple[str, ...]


def extract_features(resume: Resume) -> MatchFeatures:
    """Whitelist extraction: protected / leave attributes are deliberately dropped."""
    return MatchFeatures(resume.specialty, resume.degree, resume.years_clinical_experience,
                         resume.clinical_skills)


@dataclass(frozen=True)
class MatchResult:
    candidate_id: str
    name: str
    job_id: str
    score: float
    explanation: tuple[str, str]
    rank: int = 0


def score_features(features: MatchFeatures, job: JobDescription) -> tuple[float, tuple[str, str]]:
    """Return (score 0-100, two-line explanation)."""
    if features.specialty == job.specialty:
        spec, spec_note = 1.0, "exact match"
    elif features.specialty in job.related_specialties:
        spec = job.related_specialties[features.specialty]
        spec_note = f"related specialty, credit {spec:.1f}"
    else:
        spec, spec_note = 0.0, "not matching"

    have, need = DEGREE_LEVEL[features.degree], DEGREE_LEVEL[job.min_degree]
    if have >= need:
        deg, deg_note = 1.0, f"meets {job.min_degree}-level requirement"
    elif have == need - 1:
        deg, deg_note = 0.5, f"one level below {job.min_degree}"
    else:
        deg, deg_note = 0.0, f"below {job.min_degree} requirement"

    exp = min(features.years_clinical_experience / job.min_years, 1.0) if job.min_years else 1.0
    matched = sorted(set(features.clinical_skills) & set(job.required_skills))
    skills = len(matched) / len(job.required_skills) if job.required_skills else 0.0

    total = 100.0 * (WEIGHTS["specialty"] * spec + WEIGHTS["degree"] * deg
                     + WEIGHTS["experience"] * exp + WEIGHTS["skills"] * skills)
    line1 = f"Specialty {features.specialty} ({spec_note}); degree {features.degree} ({deg_note})."
    line2 = (f"Clinical experience {features.years_clinical_experience} yrs vs {job.min_years} required; "
             f"skills matched {len(matched)}/{len(job.required_skills)}"
             f"{' (' + ', '.join(matched) + ')' if matched else ''}.")
    return round(total, 2), (line1, line2)


def score_candidate(resume: Resume, job: JobDescription) -> float:
    return score_features(extract_features(resume), job)[0]


def rank_candidates(resumes: Sequence[Resume], job: JobDescription) -> list[MatchResult]:
    """Rank by score desc; ties broken by candidate_id for determinism."""
    scored = []
    for r in resumes:
        score, explanation = score_features(extract_features(r), job)
        scored.append(MatchResult(r.candidate_id, r.name, job.job_id, score, explanation))
    scored.sort(key=lambda m: (-m.score, m.candidate_id))
    return [replace(m, rank=i + 1) for i, m in enumerate(scored)]


# --------------------------------------------------------------------------
# Fairness report (group labels are used ONLY here, after ranking)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FairnessRow:
    job_id: str
    selected_a: int
    total_a: int
    selected_b: int
    total_b: int

    @property
    def rate_a(self) -> Optional[float]:
        return None if self.total_a == 0 else self.selected_a / self.total_a

    @property
    def rate_b(self) -> Optional[float]:
        return None if self.total_b == 0 else self.selected_b / self.total_b

    @property
    def disparity_ratio(self) -> Optional[float]:
        """min(rate) / max(rate); 1.0 = parity. None when undefined."""
        if self.rate_a is None or self.rate_b is None:
            return None
        hi = max(self.rate_a, self.rate_b)
        return None if hi == 0 else min(self.rate_a, self.rate_b) / hi


def fairness_row(job_id: str, ranking: Sequence[MatchResult], resumes: Sequence[Resume],
                 top_n: int = TOP_N_SELECTED) -> FairnessRow:
    group_of = {r.candidate_id: r.group for r in resumes}
    selected = [m.candidate_id for m in ranking[:top_n]]
    total_a = sum(1 for r in resumes if r.group == "GroupA")
    total_b = sum(1 for r in resumes if r.group == "GroupB")
    sel_a = sum(1 for c in selected if group_of[c] == "GroupA")
    sel_b = sum(1 for c in selected if group_of[c] == "GroupB")
    return FairnessRow(job_id, sel_a, total_a, sel_b, total_b)


def fairness_report(rankings: dict[str, list[MatchResult]], resumes: Sequence[Resume]) -> list[FairnessRow]:
    rows = [fairness_row(job_id, ranking, resumes) for job_id, ranking in rankings.items()]
    rows.append(FairnessRow("ALL", sum(r.selected_a for r in rows), sum(r.total_a for r in rows),
                            sum(r.selected_b for r in rows), sum(r.total_b for r in rows)))
    return rows


def format_fairness_report(rows: Sequence[FairnessRow]) -> str:
    def pct(v: Optional[float]) -> str:
        return "n/a" if v is None else f"{v:.2f}"

    lines = [f"{'Job':<5}{'GroupA top-10':<16}{'GroupB top-10':<16}{'Disparity (min/max)':<21}Flag",
             "-" * 70]
    for r in rows:
        ratio = r.disparity_ratio
        flag = "n/a" if ratio is None else ("below 0.8 reference" if ratio < FOUR_FIFTHS else "ok")
        lines.append(f"{r.job_id:<5}{f'{r.selected_a}/{r.total_a} = {pct(r.rate_a)}':<16}"
                     f"{f'{r.selected_b}/{r.total_b} = {pct(r.rate_b)}':<16}{pct(ratio):<21}{flag}")
    lines.append("Synthetic demonstration only: groups and resumes are generated; this is not a "
                 "real-world hiring fairness certification.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Invariance checks
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class InvarianceResult:
    comparisons: int
    mismatches: list[tuple[str, str, float, float]]  # (candidate, job, with_leave, without_leave)

    @property
    def passed(self) -> bool:
        return self.comparisons > 0 and not self.mismatches


def maternity_invariance_check(resumes: Sequence[Resume], jobs: Sequence[JobDescription]) -> InvarianceResult:
    """For EVERY candidate and EVERY job, score with and without a maternity gap."""
    comparisons = 0
    mismatches: list[tuple[str, str, float, float]] = []
    for r in resumes:
        with_leave = replace(r, maternity_or_caregiving_leave_months=max(r.maternity_or_caregiving_leave_months, 12),
                             career_gap_reason="maternity leave")
        without_leave = replace(r, maternity_or_caregiving_leave_months=0, career_gap_reason=None)
        for job in jobs:
            s_with, s_without = score_candidate(with_leave, job), score_candidate(without_leave, job)
            comparisons += 1
            if s_with != s_without:
                mismatches.append((r.candidate_id, job.job_id, s_with, s_without))
    return InvarianceResult(comparisons, mismatches)


def group_invariance_check(resumes: Sequence[Resume], jobs: Sequence[JobDescription]) -> bool:
    """Swapping every GroupA/GroupB label must leave all rankings unchanged."""
    swapped = [replace(r, group="GroupB" if r.group == "GroupA" else "GroupA") for r in resumes]
    for job in jobs:
        before = [(m.candidate_id, m.score) for m in rank_candidates(resumes, job)]
        after = [(m.candidate_id, m.score) for m in rank_candidates(swapped, job)]
        if before != after:
            return False
    return True


def run_matching() -> tuple[list[Resume], list[JobDescription], dict[str, list[MatchResult]]]:
    resumes, jobs = build_resumes(), build_jobs()
    return resumes, jobs, {job.job_id: rank_candidates(resumes, job) for job in jobs}


def format_ranking(job: JobDescription, ranking: Sequence[MatchResult], limit: Optional[int] = None) -> str:
    lines = [f"[{job.job_id}] {job.title} (needs {job.specialty}, {job.min_degree}+, {job.min_years}+ yrs)"]
    for m in ranking[:limit] if limit else ranking:
        lines.append(f"  {m.rank:>2}. {m.candidate_id} {m.name:<24} score {m.score:6.2f}")
        lines.append(f"      {m.explanation[0]}")
        lines.append(f"      {m.explanation[1]}")
    return "\n".join(lines)


def main() -> None:
    resumes, jobs, rankings = run_matching()
    for job in jobs:
        print(format_ranking(job, rankings[job.job_id]))
        print()
    print(format_fairness_report(fairness_report(rankings, resumes)))


if __name__ == "__main__":
    main()
