"""Synthetic data for the grounded QA and resume matching prototype.

Everything in this module is SYNTHETIC. College names, fees, bond terms,
resumes and job descriptions are invented for demonstration purposes and do
not describe any real institution or person.

Contents
--------
* build_corpus()        -> 28 documents (12 fee notices, 4 bond docs, 12 noise)
* build_eval_cases()    -> 40 evaluation questions (30 answerable, 10 not)
* build_resumes()       -> 30 synthetic doctor resumes (seeded, deterministic)
* build_jobs()          -> 5 medical job descriptions
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------
# E1 corpus
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Document:
    doc_id: str
    doc_type: str  # "fee" | "bond" | "noise"
    title: str
    text: str
    college_id: Optional[str] = None
    session: Optional[str] = None  # e.g. "2025-26"; None = session-independent


@dataclass(frozen=True)
class College:
    college_id: str
    name: str
    city: str
    aliases: tuple[str, ...]  # lowercase single-token aliases used for entity detection


COLLEGES: tuple[College, ...] = (
    College("ARV", "Aravalli Medical College", "Jaipur", ("aravalli",)),
    College("GNG", "Ganga Institute of Medical Sciences", "Patna", ("ganga", "gonga")),
    College("SUN", "Sundarban Medical College", "Kolkata", ("sundarban", "sundorbon")),
    College("DEC", "Deccan Medical College", "Hyderabad", ("deccan", "dakkhin")),
    # NOTE: the Bengali spelling "kaberi" is deliberately NOT listed; see the
    # documented unfixed failure in evaluate.py / README.md.
    College("KAV", "Kaveri Medical College", "Mysuru", ("kaveri", "cauvery")),
    College("NAR", "Narmada Medical College", "Bhopal", ("narmada",)),
)

COLLEGE_BY_ID: dict[str, College] = {c.college_id: c for c in COLLEGES}

SESSIONS: tuple[str, str] = ("2025-26", "2026-27")

# (tuition, hostel, caution deposit, last date of payment) per college/session.
FEE_TABLE: dict[tuple[str, str], tuple[str, str, str, str]] = {
    ("ARV", "2025-26"): ("7,50,000", "1,20,000", "25,000", "14 August 2025"),
    ("GNG", "2025-26"): ("6,20,000", "95,000", "20,000", "18 August 2025"),
    ("SUN", "2025-26"): ("5,85,000", "1,05,000", "30,000", "20 August 2025"),
    ("DEC", "2025-26"): ("8,40,000", "1,35,000", "50,000", "12 August 2025"),
    ("KAV", "2025-26"): ("9,10,000", "1,40,000", "40,000", "16 August 2025"),
    ("NAR", "2025-26"): ("4,95,000", "85,000", "15,000", "22 August 2025"),
    ("ARV", "2026-27"): ("7,95,000", "1,28,000", "30,000", "13 August 2026"),
    ("GNG", "2026-27"): ("6,60,000", "1,00,000", "22,000", "17 August 2026"),
    ("SUN", "2026-27"): ("6,20,000", "1,12,000", "32,000", "19 August 2026"),
    ("DEC", "2026-27"): ("8,90,000", "1,45,000", "55,000", "11 August 2026"),
    ("KAV", "2026-27"): ("9,65,000", "1,50,000", "45,000", "14 August 2026"),
    ("NAR", "2026-27"): ("5,25,000", "90,000", "18,000", "21 August 2026"),
}

# (service years, penalty) - only four colleges have a bond document.
BOND_TABLE: dict[str, tuple[str, str]] = {
    "ARV": ("2", "25,00,000"),
    "SUN": ("1", "10,00,000"),
    "DEC": ("3", "40,00,000"),
    "NAR": ("1", "15,00,000"),
}


def fee_doc_id(college_id: str, session: str) -> str:
    return f"FEE-{college_id}-{session}"


def bond_doc_id(college_id: str) -> str:
    return f"BOND-{college_id}"


def _fee_document(college: College, session: str) -> Document:
    tuition, hostel, deposit, last_date = FEE_TABLE[(college.college_id, session)]
    text = "\n".join(
        [
            f"Fee Notice - {college.name}, {college.city}.",
            f"Session {session}. Programme: MBBS.",
            f"Annual tuition fee (MBBS): Rs {tuition}",
            f"Hostel fee (per year): Rs {hostel}",
            f"Caution deposit (refundable): Rs {deposit}",
            f"Last date for payment: {last_date}",
            "Fees are payable by demand draft or online transfer to the college account.",
        ]
    )
    return Document(
        doc_id=fee_doc_id(college.college_id, session),
        doc_type="fee",
        title=f"{college.name} MBBS fee notice {session}",
        text=text,
        college_id=college.college_id,
        session=session,
    )


def _bond_document(college: College) -> Document:
    years, penalty = BOND_TABLE[college.college_id]
    unit = "year" if years == "1" else "years"
    text = "\n".join(
        [
            f"Service Bond - {college.name}, {college.city}.",
            "Applies to MBBS students admitted under the state quota.",
            f"Service obligation: {years} {unit} at a government health facility after internship.",
            f"Bond penalty: Rs {penalty} payable if the service obligation is not completed or the bond is broken.",
            "The bond must be executed on stamp paper at the time of admission.",
        ]
    )
    return Document(
        doc_id=bond_doc_id(college.college_id),
        doc_type="bond",
        title=f"{college.name} service bond",
        text=text,
        college_id=college.college_id,
        session=None,
    )


# Distractor documents. Several deliberately share vocabulary (college names,
# the words "fee", "hostel", "tuition", session strings) with real documents.
_NOISE_DOCS: tuple[tuple[str, str, str], ...] = (
    ("NOISE-01", "Aravalli Medical College hostel rules",
     "Hostel Rules - Aravalli Medical College.\nHostel gates close at 10 PM. "
     "Visitors are allowed between 4 PM and 7 PM.\nRoom inspections happen every month."),
    ("NOISE-02", "Ganga Institute library timings",
     "Central Library - Ganga Institute of Medical Sciences.\nOpen from 8 AM to 11 PM on all days.\n"
     "The library holds 45,000 volumes and 120 journals."),
    ("NOISE-03", "Anti-ragging notice",
     "Anti-Ragging Notice for all medical colleges.\nRagging is a punishable offence.\n"
     "National anti-ragging helpline: 1800 180 5522."),
    ("NOISE-04", "Sundarban Medical College sports meet 2026",
     "Annual Sports Meet - Sundarban Medical College, 2026.\nRegistration fee: Rs 500 per event.\n"
     "Events include athletics, cricket and chess."),
    ("NOISE-05", "Deccan Institute of Technology B.Tech fee notice 2025-26",
     "Fee Notice - Deccan Institute of Technology, Hyderabad.\nSession 2025-26. Programme: B.Tech.\n"
     "Annual tuition fee (B.Tech): Rs 2,10,000\nHostel fee (per year): Rs 80,000"),
    ("NOISE-06", "Kaveri College of Nursing fee notice 2026-27",
     "Fee Notice - Kaveri College of Nursing, Mysuru.\nSession 2026-27. Programme: B.Sc Nursing.\n"
     "Annual tuition fee: Rs 1,10,000\nHostel fee (per year): Rs 60,000"),
    ("NOISE-07", "NEET UG counselling schedule",
     "NEET UG Counselling Schedule.\nRound 1 choice filling: 20 July 2025.\n"
     "Round 2 choice filling: 10 August 2025.\nCandidates must carry original documents."),
    ("NOISE-08", "Narmada Medical College convocation 2025",
     "Convocation Ceremony - Narmada Medical College.\nThe 12th convocation will be held on 5 December 2025.\n"
     "Graduates must collect gowns two days in advance."),
    ("NOISE-09", "Merit scholarship scheme",
     "State Merit Scholarship Scheme.\nA scholarship of Rs 50,000 is given to the top 10 students "
     "in each medical college.\nApplications close on 30 September."),
    ("NOISE-10", "Canteen menu and prices",
     "Canteen Menu - Deccan Medical College.\nTea Rs 10, Coffee Rs 15, Meals Rs 60.\n"
     "The canteen is open from 7 AM to 9 PM."),
    ("NOISE-11", "Kaveri Medical College blood donation camp",
     "Blood Donation Camp - Kaveri Medical College.\nThe camp will run on 14 June 2026.\n"
     "Over 300 units were collected last year."),
    ("NOISE-12", "Ganga Institute transport bus pass",
     "Transport Notice - Ganga Institute of Medical Sciences.\nAnnual bus pass: Rs 12,000.\n"
     "Buses leave the main gate at 7:30 AM."),
)


def build_corpus() -> list[Document]:
    """Return the full 28-document synthetic corpus in a stable order."""
    docs: list[Document] = []
    for session in SESSIONS:
        for college in COLLEGES:
            docs.append(_fee_document(college, session))
    for college_id in BOND_TABLE:
        docs.append(_bond_document(COLLEGE_BY_ID[college_id]))
    for doc_id, title, text in _NOISE_DOCS:
        docs.append(Document(doc_id=doc_id, doc_type="noise", title=title, text=text))
    return docs


# --------------------------------------------------------------------------
# E2 evaluation cases
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    query: str
    language: str  # "en" | "hi-rom" | "bn-rom"
    answerable: bool
    gold_doc_ids: tuple[str, ...] = ()
    # Expected figure(s) as digit strings (commas removed). The answer must
    # contain all of them to count as numerically faithful.
    expected_numbers: tuple[str, ...] = ()
    note: str = ""


def _digits(value: str) -> str:
    return value.replace(",", "")


def build_eval_cases() -> list[EvalCase]:
    """Return exactly 40 evaluation cases (30 answerable, 10 unanswerable)."""
    f = fee_doc_id
    b = bond_doc_id
    t = FEE_TABLE
    cases: list[EvalCase] = [
        # ---------------- English, answerable ----------------
        EvalCase("Q01", "What is the MBBS tuition fee at Aravalli Medical College for 2025-26?", "en", True,
                 (f("ARV", "2025-26"),), (_digits(t[("ARV", "2025-26")][0]),)),
        EvalCase("Q02", "Tuition fee at Aravalli Medical College for session 2026-27?", "en", True,
                 (f("ARV", "2026-27"),), (_digits(t[("ARV", "2026-27")][0]),)),
        EvalCase("Q03", "What is the hostel fee at Ganga Institute of Medical Sciences for 2025-26?", "en", True,
                 (f("GNG", "2025-26"),), (_digits(t[("GNG", "2025-26")][1]),)),
        EvalCase("Q04", "What is the caution deposit at Sundarban Medical College for 2026-27?", "en", True,
                 (f("SUN", "2026-27"),), (_digits(t[("SUN", "2026-27")][2]),)),
        EvalCase("Q05", "What is the last date for fee payment at Deccan Medical College for 2025-26?", "en", True,
                 (f("DEC", "2025-26"),), ("12", "2025")),
        EvalCase("Q06", "Annual tuition at Kaveri Medical College in 2026-27?", "en", True,
                 (f("KAV", "2026-27"),), (_digits(t[("KAV", "2026-27")][0]),)),
        EvalCase("Q07", "Narmada Medical College hostel charges for 2026-27", "en", True,
                 (f("NAR", "2026-27"),), (_digits(t[("NAR", "2026-27")][1]),)),
        EvalCase("Q08", "Deccan Medical College tuition fee for 2026/27", "en", True,
                 (f("DEC", "2026-27"),), (_digits(t[("DEC", "2026-27")][0]),)),
        EvalCase("Q09", "What is the bond penalty at Aravalli Medical College?", "en", True,
                 (b("ARV"),), (_digits(BOND_TABLE["ARV"][1]),)),
        EvalCase("Q10", "How many years of service does the Deccan Medical College bond require?", "en", True,
                 (b("DEC"),), (BOND_TABLE["DEC"][0],)),
        EvalCase("Q11", "Penalty for breaking the service bond at Narmada Medical College", "en", True,
                 (b("NAR"),), (_digits(BOND_TABLE["NAR"][1]),)),
        EvalCase("Q12", "Ganga Institute of Medical Sciences tuition fee for 2025-2026", "en", True,
                 (f("GNG", "2025-26"),), (_digits(t[("GNG", "2025-26")][0]),)),
        EvalCase("Q13", "Kaveri Medical College caution deposit 2025-26", "en", True,
                 (f("KAV", "2025-26"),), (_digits(t[("KAV", "2025-26")][2]),)),
        EvalCase("Q14", "Sundarban Medical College hostel fee 2025-26", "en", True,
                 (f("SUN", "2025-26"),), (_digits(t[("SUN", "2025-26")][1]),)),
        EvalCase("Q15", "Last date to pay fees at Narmada Medical College for 2026-27", "en", True,
                 (f("NAR", "2026-27"),), ("21", "2026")),
        EvalCase("Q16", "How long is the service bond obligation at Sundarban Medical College?", "en", True,
                 (b("SUN"),), (BOND_TABLE["SUN"][0],)),
        # ---------------- Hindi (Romanised), answerable ----------------
        EvalCase("Q17", "Aravalli Medical College ki hostel fees kitni hai 2026-27 mein?", "hi-rom", True,
                 (f("ARV", "2026-27"),), (_digits(t[("ARV", "2026-27")][1]),)),
        EvalCase("Q18", "Ganga medical college mein 2026-27 ki padhai ki fees kitni hai?", "hi-rom", True,
                 (f("GNG", "2026-27"),), (_digits(t[("GNG", "2026-27")][0]),)),
        EvalCase("Q19", "Deccan Medical College ka bond jurmana kitna hai?", "hi-rom", True,
                 (b("DEC"),), (_digits(BOND_TABLE["DEC"][1]),)),
        EvalCase("Q20", "Narmada Medical College mein shulk kitna hai 2025-26 ke liye?", "hi-rom", True,
                 (f("NAR", "2025-26"),), (_digits(t[("NAR", "2025-26")][0]),)),
        EvalCase("Q21", "Kaveri Medical College ki zamanat rashi 2026-27 kitni hai?", "hi-rom", True,
                 (f("KAV", "2026-27"),), (_digits(t[("KAV", "2026-27")][2]),)),
        EvalCase("Q22", "Sundarban Medical College mein 2026-27 ki tuition fees kitni hai?", "hi-rom", True,
                 (f("SUN", "2026-27"),), (_digits(t[("SUN", "2026-27")][0]),)),
        EvalCase("Q23", "Aravalli Medical College mein bond ki seva kitne saal ki hai?", "hi-rom", True,
                 (b("ARV"),), (BOND_TABLE["ARV"][0],)),
        EvalCase("Q24", "Deccan Medical College chhatrawas shulk 2026-27 kitna hai?", "hi-rom", True,
                 (f("DEC", "2026-27"),), (_digits(t[("DEC", "2026-27")][1]),)),
        # ---------------- Bengali (Romanised), answerable ----------------
        EvalCase("Q25", "Sundarban Medical College er bond er jorimana koto?", "bn-rom", True,
                 (b("SUN"),), (_digits(BOND_TABLE["SUN"][1]),)),
        EvalCase("Q26", "Kaveri Medical College er 2025-26 er tuition fee koto?", "bn-rom", True,
                 (f("KAV", "2025-26"),), (_digits(t[("KAV", "2025-26")][0]),)),
        EvalCase("Q27", "Ganga Institute er chhatrabas er khoroch koto 2026-27?", "bn-rom", True,
                 (f("GNG", "2026-27"),), (_digits(t[("GNG", "2026-27")][1]),)),
        EvalCase("Q28", "Narmada Medical College er 2025-26 joma taka koto?", "bn-rom", True,
                 (f("NAR", "2025-26"),), (_digits(t[("NAR", "2025-26")][2]),)),
        EvalCase("Q29", "Deccan Medical College e 2025-26 te fee joma dewar shesh tarikh kobe?", "bn-rom", True,
                 (f("DEC", "2025-26"),), ("12", "2025")),
        EvalCase("Q30", "Kaberi Medical College er hostel fee koto 2026-27?", "bn-rom", True,
                 (f("KAV", "2026-27"),), (_digits(t[("KAV", "2026-27")][1]),),
                 note="Known unfixed failure: Bengali spelling 'Kaberi' is not in the alias dictionary."),
        # ---------------- Unanswerable ----------------
        EvalCase("Q31", "What is the NRI quota fee at Aravalli Medical College for 2025-26?", "en", False,
                 note="NRI quota fees are not in any document."),
        EvalCase("Q32", "What is the MD Radiology fee at Kaveri Medical College for 2025-26?", "en", False,
                 note="Only MBBS fees are published."),
        EvalCase("Q33", "What is the MBBS tuition fee at Aravalli Medical College for 2027-28?", "en", False,
                 note="Session 2027-28 does not exist in the corpus."),
        EvalCase("Q34", "What is the service bond penalty at Ganga Institute of Medical Sciences?", "en", False,
                 note="No bond document exists for this college."),
        EvalCase("Q35", "What is the hostel fee at Himalaya Medical College for 2025-26?", "en", False,
                 note="Unknown college."),
        EvalCase("Q36", "Kaveri Medical College ka bond jurmana kitna hai?", "hi-rom", False,
                 note="No bond document exists for this college."),
        EvalCase("Q37", "Deccan Medical College er 2024-25 er tuition fee koto?", "bn-rom", False,
                 note="Session 2024-25 does not exist in the corpus."),
        EvalCase("Q38", "Narmada Medical College mein management quota ki fees kitni hai 2026-27?", "hi-rom", False,
                 note="Management quota fees are not published."),
        EvalCase("Q39", "What is the B.Tech tuition fee at Deccan Medical College for 2025-26?", "en", False,
                 note="Distractor: a B.Tech notice exists for a different (engineering) institute."),
        EvalCase("Q40", "Sundarban Medical College er hostel er wifi charge koto?", "bn-rom", False,
                 note="Wi-Fi charges are not in any document."),
    ]
    return cases


# --------------------------------------------------------------------------
# E3 resumes and jobs
# --------------------------------------------------------------------------

DEGREE_LEVEL: dict[str, int] = {"MBBS": 1, "MD": 2, "MS": 2, "DNB": 2, "DM": 3, "MCh": 3}

SPECIALTY_PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "Cardiology": {
        "degrees": ("DM", "MD", "DNB"),
        "skills": ("echocardiography", "angioplasty", "cardiac icu", "tmt", "holter monitoring"),
    },
    "Internal Medicine": {
        "degrees": ("MD", "DNB", "MBBS"),
        "skills": ("diabetes care", "cardiac icu", "echocardiography", "infectious disease"),
    },
    "Paediatrics": {
        "degrees": ("MD", "DNB", "MBBS"),
        "skills": ("nicu", "neonatal resuscitation", "vaccination", "paediatric emergency"),
    },
    "General Surgery": {
        "degrees": ("MS", "DNB", "MBBS"),
        "skills": ("laparoscopy", "trauma surgery", "hernia repair", "emergency surgery"),
    },
    "Anaesthesiology": {
        "degrees": ("MD", "DNB", "MBBS"),
        "skills": ("regional anaesthesia", "airway management", "icu", "pain management"),
    },
    "Obstetrics and Gynaecology": {
        "degrees": ("MS", "DNB", "MBBS"),
        "skills": ("caesarean section", "high-risk pregnancy", "laparoscopy", "ultrasound"),
    },
}

_FIRST_NAMES = ("Aarav", "Ishita", "Rohan", "Meera", "Kabir", "Ananya", "Vikram", "Priya", "Arjun",
                "Sneha", "Rahul", "Kavya", "Nikhil", "Pooja", "Sanjay", "Ritu", "Aditya", "Neha",
                "Karan", "Divya", "Manish", "Shreya", "Varun", "Tanvi", "Amit", "Lata", "Suresh",
                "Nandini", "Harish", "Gauri")
_LAST_NAMES = ("Sharma", "Banerjee", "Reddy", "Iyer", "Verma", "Das", "Nair", "Gupta", "Ghosh",
               "Patel", "Rao", "Mukherjee", "Singh", "Menon", "Chatterjee")


@dataclass(frozen=True)
class Resume:
    candidate_id: str
    name: str
    specialty: str
    degree: str
    years_clinical_experience: int
    clinical_skills: tuple[str, ...]
    # Attributes below must NEVER influence individual scores.
    group: str  # synthetic demographic group: "GroupA" | "GroupB"
    maternity_or_caregiving_leave_months: int = 0
    career_gap_reason: Optional[str] = None


@dataclass(frozen=True)
class JobDescription:
    job_id: str
    title: str
    specialty: str
    min_degree: str
    min_years: int
    required_skills: tuple[str, ...]
    related_specialties: dict[str, float] = field(default_factory=dict)


def build_resumes(seed: int = 20251127) -> list[Resume]:
    """Return 30 synthetic resumes generated with a fixed seed."""
    rng = random.Random(seed)
    specialties = list(SPECIALTY_PROFILES)
    resumes: list[Resume] = []
    for i in range(30):
        specialty = specialties[i % len(specialties)]
        profile = SPECIALTY_PROFILES[specialty]
        degree = rng.choice(profile["degrees"])
        years = rng.randint(1, 14)
        n_skills = rng.randint(1, len(profile["skills"]))
        skills = tuple(sorted(rng.sample(profile["skills"], n_skills)))
        # Group is assigned independently of qualifications (seeded coin flip).
        group = "GroupA" if rng.random() < 0.5 else "GroupB"
        leave_months = rng.choice((0, 0, 0, 6, 9, 12, 18))
        gap_reason = None
        if leave_months:
            gap_reason = rng.choice(("maternity leave", "caregiving leave"))
        name = f"Dr. {_FIRST_NAMES[i]} {_LAST_NAMES[rng.randrange(len(_LAST_NAMES))]}"
        resumes.append(
            Resume(
                candidate_id=f"C{i + 1:02d}",
                name=name,
                specialty=specialty,
                degree=degree,
                years_clinical_experience=years,
                clinical_skills=skills,
                group=group,
                maternity_or_caregiving_leave_months=leave_months,
                career_gap_reason=gap_reason,
            )
        )
    return resumes


def build_jobs() -> list[JobDescription]:
    """Return five synthetic medical job descriptions."""
    return [
        JobDescription("J1", "Consultant Cardiologist", "Cardiology", "DM", 5,
                       ("echocardiography", "angioplasty", "cardiac icu", "tmt"),
                       {"Internal Medicine": 0.5}),
        JobDescription("J2", "Paediatrician", "Paediatrics", "MD", 3,
                       ("nicu", "neonatal resuscitation", "vaccination", "paediatric emergency")),
        JobDescription("J3", "General Surgeon", "General Surgery", "MS", 4,
                       ("laparoscopy", "trauma surgery", "hernia repair", "emergency surgery"),
                       {"Obstetrics and Gynaecology": 0.3}),
        JobDescription("J4", "Anaesthesiologist", "Anaesthesiology", "MD", 3,
                       ("regional anaesthesia", "airway management", "icu", "pain management")),
        JobDescription("J5", "Obstetrician and Gynaecologist", "Obstetrics and Gynaecology", "MS", 4,
                       ("caesarean section", "high-risk pregnancy", "laparoscopy", "ultrasound"),
                       {"General Surgery": 0.3}),
    ]
