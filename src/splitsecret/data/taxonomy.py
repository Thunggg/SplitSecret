"""Canonical 6-group quasi-identifier schema and hierarchical coarsening taxonomy.

Unifies attribute representations across:
- IPUMS International Vietnam 2019 (``AGE``, ``SEX``, ``MARST``, ``GEO2_VN``, ``GEO1_VN``,
  ``URBAN``, ``EDUCVN``, ``EDATTAIN``, ``OCC``, ``OCCISCO``, ``INDGEN``, ``EMPSTAT``, ``ETHNICVN``)
- US Census ACS PUMS California 2024 (``AGEP``, ``SEX``, ``MAR``, ``PUMA``, ``STATE``,
  ``SCHL``, ``OCCP``, ``INDP``, ``ESR``)
- SynthPAI profiles (``age``, ``sex``, ``city_country``, ``education``, ``occupation``,
  ``relationship_status``)

Provides :func:`coarsen` and :func:`get_ancestors` for Tier 1 Pre-generation Schema
Coarsening.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

LOCKED_VALUE = "LOCKED"
UNKNOWN_VALUE = "unknown"
HIER_SEP = " | "

CANONICAL_QI_ATTRS: tuple[str, ...] = (
    "age_band",
    "sex",
    "marital_status",
    "region",
    "education",
    "occupation_industry",
)

ATTR_ALIASES: dict[str, str] = {
    "age": "age_band",
    "age_band": "age_band",
    "sex": "sex",
    "gender": "sex",
    "marital": "marital_status",
    "marital_status": "marital_status",
    "relationship_status": "marital_status",
    "region": "region",
    "geography": "region",
    "location": "region",
    "education": "education",
    "occupation": "occupation_industry",
    "occupation_industry": "occupation_industry",
    "employment": "occupation_industry",
    "ethnicity": "ethnicity",
}

MAX_LEVELS: dict[str, int] = {
    "age_band": 4,  # 0: exact -> 1: 5y -> 2: 10y -> 3: 20y -> 4: LOCKED
    "sex": 1,  # 0: male/female -> 1: LOCKED
    "marital_status": 2,  # 0: detailed -> 1: single/married -> 2: LOCKED
    "region": 3,  # 0: district/PUMA -> 1: province/state -> 2: macro-region -> 3: LOCKED
    "education": 3,  # 0: detailed -> 1: standard 4-tier -> 2: binary -> 3: LOCKED
    "occupation_industry": 4,  # 0: occ -> 1: ISCO -> 2: industry -> 3: empstat -> 4: LOCKED
    "ethnicity": 2,  # 0: group -> 1: majority/minority -> 2: LOCKED
}

# --- Vietnam GEO1_VN (39 codes) -> 6 official GSO macro-regions ----------------
_VN_GEO1_MACRO: dict[int, str] = {
    # Red River Delta
    704001: "Red River Delta",  # Ha Noi, Vinh Phuc, Hoa Binh, Phu Tho
    704022: "Red River Delta",  # Quang Ninh
    704024: "Red River Delta",  # Bac Giang, Bac Ninh
    704030: "Red River Delta",  # Hai Duong, Hung Yen
    704031: "Red River Delta",  # Hai Phong
    704034: "Red River Delta",  # Thai Binh
    704035: "Red River Delta",  # Ha Nam, Nam Dinh, Ninh Binh
    # Northern Midlands & Mountains
    704002: "Northern Midlands and Mountains",
    704003: "Northern Midlands and Mountains",
    704010: "Northern Midlands and Mountains",
    704014: "Northern Midlands and Mountains",
    704020: "Northern Midlands and Mountains",
    # North Central & Central Coast
    704038: "North Central and Central Coast",
    704040: "North Central and Central Coast",
    704044: "North Central and Central Coast",
    704045: "North Central and Central Coast",
    704046: "North Central and Central Coast",
    704048: "North Central and Central Coast",
    704051: "North Central and Central Coast",
    704052: "North Central and Central Coast",
    704054: "North Central and Central Coast",
    704056: "North Central and Central Coast",
    704058: "North Central and Central Coast",
    # Central Highlands
    704062: "Central Highlands",
    704066: "Central Highlands",
    704068: "Central Highlands",
    # Southeast
    704070: "Southeast",
    704072: "Southeast",
    704075: "Southeast",
    704079: "Southeast",  # Ho Chi Minh City
    # Mekong River Delta
    704080: "Mekong River Delta",
    704082: "Mekong River Delta",
    704083: "Mekong River Delta",
    704084: "Mekong River Delta",
    704087: "Mekong River Delta",
    704089: "Mekong River Delta",
    704091: "Mekong River Delta",
    704092: "Mekong River Delta",
    704095: "Mekong River Delta",
}

# --- US Census ACS PUMS codebooks (SCHL, MAR, ESR, SEX) ----------------------
PUMS_SEX_LABELS: dict[int, str] = {1: "male", 2: "female"}

PUMS_MAR_DETAILED: dict[int, str] = {
    1: "married",
    2: "widowed",
    3: "divorced",
    4: "separated",
    5: "never_married",
}

PUMS_ESR_LABELS: dict[int, str] = {
    1: "employed",
    2: "employed",  # civilian employed, with a job but not at work
    3: "unemployed",
    4: "employed",  # armed forces, at work
    5: "employed",  # armed forces, with a job but not at work
    6: "inactive",  # not in labor force
}

PUMS_SCHL_LABELS: dict[int, str] = {
    1: "No schooling completed",
    2: "Nursery school / preschool",
    3: "Kindergarten",
    4: "Grade 1",
    5: "Grade 2",
    6: "Grade 3",
    7: "Grade 4",
    8: "Grade 5",
    9: "Grade 6",
    10: "Grade 7",
    11: "Grade 8",
    12: "Grade 9",
    13: "Grade 10",
    14: "Grade 11",
    15: "12th grade - no diploma",
    16: "Regular high school diploma",
    17: "GED or alternative credential",
    18: "Some college, less than 1 year",
    19: "1 or more years of college credit, no degree",
    20: "Associate's degree",
    21: "Bachelor's degree",
    22: "Master's degree",
    23: "Professional degree beyond bachelor's",
    24: "Doctorate degree",
}

_DETAILED_MARITAL_TO_BINARY: dict[str, str] = {
    "married": "married",
    "married/in union": "married",
    "single": "single",
    "never_married": "single",
    "single/never married": "single",
    "engaged": "single",
    "in a relationship": "single",
    "separated": "single",
    "divorced": "single",
    "separated/divorced/spouse absent": "single",
    "widowed": "single",
    UNKNOWN_VALUE: UNKNOWN_VALUE,
}

_STANDARD_EDU_TO_BINARY: dict[str, str] = {
    "less_than_primary": "below_secondary",
    "primary": "below_secondary",
    "secondary": "secondary_or_higher",
    "university_or_higher": "secondary_or_higher",
    UNKNOWN_VALUE: UNKNOWN_VALUE,
}


def normalize_attr_name(attr: str) -> str:
    """Resolve attribute aliases to one of the canonical QI group names."""
    key = attr.strip().lower()
    if key not in ATTR_ALIASES:
        raise ValueError(f"Unknown quasi-identifier attribute: {attr!r}")
    return ATTR_ALIASES[key]


def max_level(attr: str) -> int:
    """Return the LOCKED (coarsest) level index for ``attr``."""
    return MAX_LEVELS[normalize_attr_name(attr)]


def make_hierarchy_token(*levels: str) -> str:
    """Join multi-level labels into a single canonical path string."""
    cleaned = [str(x).strip() or UNKNOWN_VALUE for x in levels]
    return HIER_SEP.join(cleaned)


def split_hierarchy_token(value: str) -> list[str]:
    """Split a hierarchical path string into its level components."""
    return [part.strip() for part in str(value).split(HIER_SEP)]


def _age_band_5(age: int) -> str:
    if age < 0:
        return UNKNOWN_VALUE
    if age >= 85:
        return "85+"
    lo = (age // 5) * 5
    return f"{lo}-{lo + 4}"


def _age_band_10(age: int) -> str:
    if age < 0:
        return UNKNOWN_VALUE
    if age >= 80:
        return "80+"
    lo = (age // 10) * 10
    return f"{lo}-{lo + 9}"


def _age_band_20(age: int) -> str:
    if age < 0:
        return UNKNOWN_VALUE
    if age >= 60:
        return "60+"
    lo = (age // 20) * 20
    return f"{lo}-{lo + 19}"


def _coarsen_age(value: Any, level: int) -> str:
    if level >= MAX_LEVELS["age_band"]:
        return LOCKED_VALUE
    if value is None or str(value).strip().lower() in ("", UNKNOWN_VALUE, "nan", "none"):
        return UNKNOWN_VALUE
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        age = int(value)
        if level <= 0:
            return str(age)
        if level == 1:
            return _age_band_5(age)
        if level == 2:
            return _age_band_10(age)
        return _age_band_20(age)

    text = str(value).strip()
    if text == LOCKED_VALUE:
        return LOCKED_VALUE
    if re.fullmatch(r"\d+", text):
        return _coarsen_age(int(text), level)

    m_range = re.fullmatch(r"(\d+)-(\d+)", text)
    if m_range:
        lo, hi = int(m_range.group(1)), int(m_range.group(2))
        width = hi - lo + 1
        if level <= 0:
            return text
        if level == 1:
            return text if width >= 5 else _age_band_5(lo)
        if level == 2:
            return text if width >= 10 else _age_band_10(lo)
        return text if width >= 20 else _age_band_20(lo)

    m_plus = re.fullmatch(r"(\d+)\+", text)
    if m_plus:
        lo = int(m_plus.group(1))
        if level <= 1:
            return text
        if level == 2:
            return "80+" if lo >= 80 else _age_band_10(lo)
        return "60+" if lo >= 60 else _age_band_20(lo)

    return UNKNOWN_VALUE if level < MAX_LEVELS["age_band"] else LOCKED_VALUE


def _coarsen_sex(value: Any, level: int) -> str:
    if level >= MAX_LEVELS["sex"]:
        return LOCKED_VALUE
    if value is None:
        return UNKNOWN_VALUE
    text = str(value).strip().lower()
    if text in ("1", "m", "male", "nam"):
        return "male"
    if text in ("2", "f", "female", "nu", "nữ"):
        return "female"
    if text == LOCKED_VALUE.lower():
        return LOCKED_VALUE
    return UNKNOWN_VALUE


def _coarsen_marital(value: Any, level: int) -> str:
    if level >= MAX_LEVELS["marital_status"]:
        return LOCKED_VALUE
    if value is None:
        return UNKNOWN_VALUE
    if isinstance(value, Mapping):
        parts = [str(value.get("level_0", UNKNOWN_VALUE)), str(value.get("level_1", UNKNOWN_VALUE))]
        return parts[max(0, level)]
    text = str(value).strip()
    if HIER_SEP in text:
        parts = split_hierarchy_token(text)
        return parts[min(max(0, level), len(parts) - 1)]
    low = text.lower()
    if low == LOCKED_VALUE.lower():
        return LOCKED_VALUE
    if low in ("single/never married", "never married", "never_married", "single", "độc thân", "chưa kết hôn"):
        detailed = "never_married"
    elif "married" in low or "kết hôn" in low or "vợ chồng" in low:
        detailed = "married"
    elif "divorced" in low or "separated" in low or "ly hôn" in low or "ly thân" in low:
        detailed = "divorced" if ("divorced" in low or "ly hôn" in low) and "separated" not in low else "separated"
    elif "widow" in low or "góa" in low:
        detailed = "widowed"
    elif low in ("engaged", "in a relationship"):
        detailed = "never_married"
    else:
        detailed = UNKNOWN_VALUE
    if level <= 0:
        return detailed
    return _DETAILED_MARITAL_TO_BINARY.get(detailed, UNKNOWN_VALUE)


def _coarsen_hierarchical(attr: str, value: Any, level: int) -> str:
    max_lvl = MAX_LEVELS[attr]
    if level >= max_lvl:
        return LOCKED_VALUE
    if value is None:
        return UNKNOWN_VALUE
    if isinstance(value, Mapping):
        parts = [str(value.get(f"level_{i}", UNKNOWN_VALUE)) for i in range(max_lvl)]
        return parts[max(0, level)]
    text = str(value).strip()
    if text == LOCKED_VALUE:
        return LOCKED_VALUE
    if HIER_SEP in text:
        parts = split_hierarchy_token(text)
        idx = min(max(0, level), len(parts) - 1)
        return parts[idx] or UNKNOWN_VALUE

    if attr == "education":
        std = classify_education_text(text)
        if level <= 0:
            return text or UNKNOWN_VALUE
        if level == 1:
            return std
        return _STANDARD_EDU_TO_BINARY.get(std, UNKNOWN_VALUE)

    if attr == "ethnicity":
        low = text.lower()
        if level <= 0:
            return text or UNKNOWN_VALUE
        if low in ("", UNKNOWN_VALUE, "niu", "unknown/missing"):
            return UNKNOWN_VALUE
        return "majority" if low == "kinh" else "minority"

    if attr == "region":
        if level <= 0:
            return text or UNKNOWN_VALUE
        if "," in text:
            parts = [p.strip() for p in text.split(",") if p.strip()]
            if level == 1:
                return parts[-1]
            return infer_macro_region(parts[-1])
        if level == 1:
            return infer_province_or_state(text)
        return infer_macro_region(text)

    if attr == "occupation_industry":
        if level <= 0:
            return text or UNKNOWN_VALUE
        isco, ind, emp = classify_occupation_text(text)
        if level == 1:
            return isco
        if level == 2:
            return ind
        return emp

    return text or UNKNOWN_VALUE


def coarsen(attr: str, value: Any, level: int) -> str:
    """Coarsen quasi-identifier ``value`` for ``attr`` to granularity ``level``.

    Level 0 is the finest available granularity; ``level >= max_level(attr)`` returns
    ``"LOCKED"``.
    """
    canon = normalize_attr_name(attr)
    if level < 0:
        raise ValueError(f"coarsening level must be >= 0, got {level}")
    if canon == "age_band":
        return _coarsen_age(value, level)
    if canon == "sex":
        return _coarsen_sex(value, level)
    if canon == "marital_status":
        return _coarsen_marital(value, level)
    return _coarsen_hierarchical(canon, value, level)


def get_ancestors(attr: str, value: Any) -> list[str]:
    """Return the full coarsening chain from level 0 up to ``LOCKED`` (inclusive)."""
    canon = normalize_attr_name(attr)
    return [coarsen(canon, value, lvl) for lvl in range(MAX_LEVELS[canon] + 1)]


# --- Domain mappers (IPUMS VN, ACS PUMS CA, SynthPAI) -------------------------


def vn_geo1_macro_region(geo1_code: int, urban_code: int | None = None) -> str:
    """Map an IPUMS ``GEO1_VN`` code (plus optional ``URBAN``) to a VN macro-region."""
    macro = _VN_GEO1_MACRO.get(int(geo1_code), "Other Vietnam")
    if urban_code == 2:
        return f"{macro} (Urban)"
    if urban_code == 1:
        return f"{macro} (Rural)"
    return macro


def map_ipums_marst_to_levels(marst_code: int) -> tuple[str, str]:
    """Map IPUMS ``MARST`` integer code to ``(detailed, binary)``."""
    mapping = {
        0: (UNKNOWN_VALUE, UNKNOWN_VALUE),
        1: ("never_married", "single"),
        2: ("married", "married"),
        3: ("separated", "single"),
        4: ("widowed", "single"),
        9: (UNKNOWN_VALUE, UNKNOWN_VALUE),
    }
    return mapping.get(int(marst_code), (UNKNOWN_VALUE, UNKNOWN_VALUE))


def map_ipums_educvn_to_standard(educvn: int, edattain: int | None = None) -> str:
    """Map IPUMS ``EDUCVN`` and ``EDATTAIN`` codes to the 4-tier standard education."""
    if edattain is not None:
        ed_map = {
            1: "less_than_primary",
            2: "primary",
            3: "secondary",
            4: "university_or_higher",
        }
        if int(edattain) in ed_map:
            return ed_map[int(edattain)]
    if educvn in (0, 100, 201, 202, 203, 204, 208):
        return "less_than_primary"
    if 205 <= educvn <= 219 or educvn == 200:
        return "primary"
    if 220 <= educvn <= 299:
        return "secondary"
    if 300 <= educvn <= 429:
        return "university_or_higher"
    return UNKNOWN_VALUE


def map_ipums_empstat(empstat: int) -> str:
    return {1: "employed", 2: "unemployed", 3: "inactive"}.get(int(empstat), UNKNOWN_VALUE)


def map_pums_schl_to_standard(schl: int | float | None) -> tuple[str, str]:
    """Map ACS PUMS ``SCHL`` code (1..24) to ``(detailed_label, standard_tier)``."""
    if schl is None or str(schl).lower() == "nan":
        return (UNKNOWN_VALUE, UNKNOWN_VALUE)
    code = int(schl)
    label = PUMS_SCHL_LABELS.get(code, UNKNOWN_VALUE)
    if code <= 7:
        std = "less_than_primary"
    elif code <= 11:
        std = "primary"
    elif code <= 19:
        std = "secondary"
    elif code <= 24:
        std = "university_or_higher"
    else:
        std = UNKNOWN_VALUE
    return (label, std)


def map_pums_mar_to_levels(mar: int | float | None) -> tuple[str, str]:
    """Map ACS PUMS ``MAR`` code (1..5) to ``(detailed, binary)``."""
    if mar is None or str(mar).lower() == "nan":
        return (UNKNOWN_VALUE, UNKNOWN_VALUE)
    detailed = PUMS_MAR_DETAILED.get(int(mar), UNKNOWN_VALUE)
    return (detailed, _DETAILED_MARITAL_TO_BINARY.get(detailed, UNKNOWN_VALUE))


def map_pums_esr_to_empstat(esr: int | float | None) -> str:
    if esr is None or str(esr).lower() == "nan":
        return UNKNOWN_VALUE
    return PUMS_ESR_LABELS.get(int(esr), UNKNOWN_VALUE)


def map_pums_occp_to_isco(occp: int | float | None, esr: int | float | None = None) -> str:
    """Map US Census 4-digit ``OCCP`` code into ISCO-style major occupation groups."""
    if occp is None or str(occp).lower() == "nan":
        emp = map_pums_esr_to_empstat(esr)
        return "NIU / Not working" if emp in ("inactive", "unemployed") else UNKNOWN_VALUE
    code = int(occp)
    if 10 <= code <= 960:
        return "Legislators, senior officials and managers"
    if 1005 <= code <= 3550:
        return "Professionals"
    if 3601 <= code <= 4965:
        return "Service workers and shop and market sales"
    if 5000 <= code <= 5940:
        return "Clerks"
    if 6005 <= code <= 6130:
        return "Skilled agricultural and fishery workers"
    if 6200 <= code <= 7640:
        return "Crafts and related trades workers"
    if 7700 <= code <= 9760:
        return "Plant and machine operators and assemblers"
    if 9800 <= code <= 9830:
        return "Armed forces"
    return UNKNOWN_VALUE


def map_pums_indp_to_indgen(indp: int | float | None, esr: int | float | None = None) -> str:
    """Map US Census 4-digit ``INDP`` code into IPUMS-compatible ``INDGEN`` sectors."""
    if indp is None or str(indp).lower() == "nan":
        emp = map_pums_esr_to_empstat(esr)
        return "NIU / Not working" if emp in ("inactive", "unemployed") else UNKNOWN_VALUE
    code = int(indp)
    if 170 <= code <= 290:
        return "Agriculture, fishing, and forestry"
    if 370 <= code <= 490:
        return "Mining and extraction"
    if 570 <= code <= 690:
        return "Electricity, gas, water and waste management"
    if code == 770:
        return "Construction"
    if 1070 <= code <= 3990:
        return "Manufacturing"
    if 4070 <= code <= 5790:
        return "Wholesale and retail trade"
    if 6070 <= code <= 6780:
        return "Transportation, storage, and communications"
    if 6870 <= code <= 7190:
        return "Financial services and insurance"
    if 7270 <= code <= 7790:
        return "Business services and real estate"
    if 7860 <= code <= 7890:
        return "Education"
    if 7970 <= code <= 8470:
        return "Health and social work"
    if 8560 <= code <= 8690:
        return "Hotels and restaurants"
    if 8770 <= code <= 9290:
        return "Other services"
    if 9370 <= code <= 9870:
        return "Public administration and defense"
    return "Other industry, n.e.c."


def classify_education_text(text: str) -> str:
    """Map free-text education string (EN/VI) to 4-tier standard education."""
    low = text.lower()
    if any(
        k in low
        for k in (
            "phd",
            "doctor",
            "master",
            "bachelor",
            "university",
            "college",
            "mba",
            "bs",
            "ms",
            "ba",
            "degree",
            "associate",
            "thạc sĩ",
            "thac si",
            "tiến sĩ",
            "tien si",
            "cử nhân",
            "cu nhan",
            "đại học",
            "dai hoc",
            "sau đại học",
            "cao học",
        )
    ):
        return "university_or_higher"
    if any(
        k in low
        for k in (
            "high school",
            "secondary",
            "diploma",
            "ged",
            "vocational",
            "intermediate",
            "thpt",
            "trung học",
            "cao đẳng",
            "trung cấp",
        )
    ):
        return "secondary"
    if any(k in low for k in ("primary", "elementary", "middle school", "tiểu học", "cấp 1")):
        return "primary"
    if any(k in low for k in ("none", "no formal", "preschool", "mầm non", "không đi học")):
        return "less_than_primary"
    return UNKNOWN_VALUE


def classify_occupation_text(text: str) -> tuple[str, str, str]:
    """Map free-text occupation string (EN/VI) to ``(ISCO_group, industry_sector, empstat)``."""
    low = text.lower().strip()
    if not low or low in (UNKNOWN_VALUE, "none", "n/a"):
        return (UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE)
    if low == "professionals" or "nhóm chuyên môn" in low:
        return ("Professionals", "Business services and real estate", "employed")
    if low in ("elementary occupations",):
        return ("Elementary occupations", "Other services", "employed")
    if low in ("armed forces",):
        return ("Armed forces", "Public administration and defense", "employed")
    if low in ("employed", "đang làm việc"):
        return ("Other occupations, unspecified or n.e.c.", "Other services", "employed")
    if low in ("education", "giáo dục"):
        return ("Professionals", "Education", "employed")
    if low in ("health and social work", "y tế"):
        return ("Professionals", "Health and social work", "employed")
    if low in ("manufacturing", "công nghiệp chế biến"):
        return ("Plant and machine operators and assemblers", "Manufacturing", "employed")
    if low in ("business services and real estate", "dịch vụ kinh doanh"):
        return ("Professionals", "Business services and real estate", "employed")
    if any(k in low for k in ("unemployed", "jobless", "thất nghiệp")):
        return ("NIU / Not working", "NIU / Not working", "unemployed")
    if any(k in low for k in ("student", "retired", "homemaker", "sinh viên", "nghỉ hưu", "hưu trí", "nội trợ")):
        return ("NIU / Not working", "NIU / Not working", "inactive")
    if any(
        k in low
        for k in (
            "manager",
            "director",
            "ceo",
            "executive",
            "founder",
            "owner",
            "quản lý",
            "giám đốc",
            "trưởng phòng",
            "chủ tịch",
            "sáng lập",
        )
    ):
        ind = (
            "Financial services and insurance"
            if any(fk in low for fk in ("financ", "bank", "tài chính", "ngân hàng"))
            else "Business services and real estate"
        )
        return ("Legislators, senior officials and managers", ind, "employed")
    if any(
        k in low
        for k in (
            "engineer",
            "developer",
            "programmer",
            "coder",
            "scientist",
            "architect",
            "doctor",
            "physician",
            "nurse",
            "teacher",
            "professor",
            "lawyer",
            "analyst",
            "researcher",
            "designer",
            "psycholog",
            "economist",
            "historian",
            "anthropolog",
            "archaeolog",
            "archeolog",
            "astronomer",
            "biologist",
            "chemist",
            "geologist",
            "geophysicist",
            "librarian",
            "curator",
            "journalist",
            "reporter",
            "editor",
            "writer",
            "lexicographer",
            "translator",
            "critic",
            "artist",
            "painter",
            "sculptor",
            "principal",
            "pharmacist",
            "therapist",
            "dentist",
            "nutritionist",
            "kỹ sư",
            "lập trình",
            "phần mềm",
            "kiến trúc sư",
            "bác sĩ",
            "điều dưỡng",
            "y tá",
            "dược sĩ",
            "giáo viên",
            "giảng viên",
            "hiệu trưởng",
            "tâm lý",
            "nghiên cứu",
            "luật sư",
            "thiết kế",
            "phân tích",
        )
    ):
        if any(
            k in low
            for k in ("teacher", "professor", "lecturer", "principal", "giáo viên", "giảng viên", "hiệu trưởng")
        ):
            ind = "Education"
        elif any(
            k in low
            for k in (
                "doctor",
                "physician",
                "nurse",
                "pharmacist",
                "therapist",
                "psycholog",
                "dentist",
                "nutritionist",
                "bác sĩ",
                "điều dưỡng",
                "y tá",
                "dược sĩ",
                "tâm lý",
            )
        ):
            ind = "Health and social work"
        else:
            ind = "Business services and real estate"
        return ("Professionals", ind, "employed")
    if any(
        k in low
        for k in (
            "technician",
            "assistant",
            "specialist",
            "coordinator",
            "kỹ thuật viên",
            "trợ lý",
            "chuyên viên",
            "điều phối",
        )
    ):
        return ("Technicians and associate professionals", "Business services and real estate", "employed")
    if any(
        k in low
        for k in (
            "clerk",
            "secretary",
            "receptionist",
            "accountant",
            "admin",
            "thư ký",
            "kế toán",
            "lễ tân",
            "hành chính",
            "văn phòng",
        )
    ):
        return ("Clerks", "Business services and real estate", "employed")
    if any(
        k in low
        for k in (
            "sales",
            "shop",
            "cashier",
            "waiter",
            "chef",
            "cook",
            "barista",
            "police",
            "guard",
            "bán hàng",
            "cửa hàng",
            "thu ngân",
            "phục vụ",
            "đầu bếp",
            "bảo vệ",
        )
    ):
        ind = (
            "Hotels and restaurants"
            if any(k in low for k in ("waiter", "chef", "cook", "barista", "phục vụ", "đầu bếp"))
            else "Wholesale and retail trade"
        )
        return ("Service workers and shop and market sales", ind, "employed")
    if any(k in low for k in ("farmer", "fisher", "agricult", "nông dân", "ngư dân", "nông nghiệp", "thủy sản")):
        return ("Skilled agricultural and fishery workers", "Agriculture, fishing, and forestry", "employed")
    if any(
        k in low
        for k in (
            "carpenter",
            "electrician",
            "plumber",
            "mechanic",
            "builder",
            "craft",
            "thợ mộc",
            "thợ điện",
            "xây dựng",
            "cơ khí",
        )
    ):
        return ("Crafts and related trades workers", "Construction", "employed")
    if any(
        k in low
        for k in ("driver", "operator", "factory", "machinist", "lái xe", "tài xế", "công nhân", "vận hành máy")
    ):
        return ("Plant and machine operators and assemblers", "Transportation, storage, and communications", "employed")
    return ("Other occupations, unspecified or n.e.c.", "Other services", "employed")


def infer_province_or_state(place: str) -> str:
    """Resolve known EN/VI districts, counties, and PUMAs to their province/state level."""
    low = place.lower().strip()
    if any(
        k in low
        for k in (
            "cầu giấy",
            "ba đình",
            "hoàn kiếm",
            "tây hồ",
            "long biên",
            "đống đa",
            "hai bà trưng",
            "hoàng mai",
            "thanh xuân",
        )
    ):
        return "Hà Nội"
    if any(
        k in low
        for k in ("bình thạnh", "thủ đức", "gò vấp", "tân bình", "phú nhuận", "ho chi minh")
    ) or re.search(r"\b(?:quận|district)\s+\d+\b", low):
        return "TP. Hồ Chí Minh"
    if any(k in low for k in ("hải châu", "thanh khê", "sơn trà", "ngũ hành sơn", "liên chiểu")):
        return "Đà Nẵng"
    if (
        low.startswith("ca-puma-")
        or "california" in low
        or any(
            k in low
            for k in (
                "san francisco",
                "santa clara",
                "los angeles",
                "san diego",
                "orange county",
                "alameda",
                "contra costa",
                "sacramento",
                "marin county",
            )
        )
    ):
        return "California"
    return place or UNKNOWN_VALUE


def infer_macro_region(country_or_state: str) -> str:
    """Coarse geographic macro-region helper for free-text locations."""
    low = country_or_state.lower().strip()
    if any(k in low for k in ("california", "washington", "oregon", "united states", "usa", "canada", "mexico")):
        return "North America"
    if any(
        k in low
        for k in (
            "vietnam",
            "việt nam",
            "hà nội",
            "ha noi",
            "hanoi",
            "hồ chí minh",
            "ho chi minh",
            "đà nẵng",
            "da nang",
            "hải phòng",
            "hai phong",
            "cần thơ",
            "china",
            "japan",
            "korea",
            "india",
            "thailand",
            "singapore",
            "indonesia",
        )
    ):
        return "Asia"
    if any(
        k in low
        for k in (
            "switzerland",
            "germany",
            "france",
            "uk",
            "united kingdom",
            "italy",
            "spain",
            "poland",
            "netherlands",
            "sweden",
        )
    ):
        return "Europe"
    if any(k in low for k in ("turkey", "egypt", "israel", "saudi", "uae")):
        return "MENA"
    if any(k in low for k in ("australia", "new zealand")):
        return "Oceania"
    if any(k in low for k in ("brazil", "argentina", "chile", "colombia", "peru")):
        return "South America"
    return "Global"


def canonicalize_synthpai_profile(profile: Mapping[str, Any]) -> dict[str, str]:
    """Map a SynthPAI persona profile dict into the 6 Canonical QI hierarchical paths."""
    age_val = profile.get("age")
    age_str = str(int(age_val)) if isinstance(age_val, (int, float)) else UNKNOWN_VALUE

    sex_str = _coarsen_sex(profile.get("sex"), 0)

    rel_raw = str(profile.get("relationship_status", UNKNOWN_VALUE))
    mar_0 = _coarsen_marital(rel_raw, 0)
    mar_1 = _coarsen_marital(rel_raw, 1)

    city_country = str(profile.get("city_country", UNKNOWN_VALUE)).strip()
    if "," in city_country:
        parts = [p.strip() for p in city_country.split(",") if p.strip()]
        city = parts[0]
        country = parts[-1]
    else:
        city = city_country or UNKNOWN_VALUE
        country = city_country or UNKNOWN_VALUE
    macro = infer_macro_region(country)

    edu_raw = str(profile.get("education", UNKNOWN_VALUE)).strip() or UNKNOWN_VALUE
    edu_std = classify_education_text(edu_raw)
    edu_bin = _STANDARD_EDU_TO_BINARY.get(edu_std, UNKNOWN_VALUE)

    occ_raw = str(profile.get("occupation", UNKNOWN_VALUE)).strip() or UNKNOWN_VALUE
    isco, ind, emp = classify_occupation_text(occ_raw)

    return {
        "age_band": age_str,
        "sex": sex_str,
        "marital_status": make_hierarchy_token(mar_0, mar_1),
        "region": make_hierarchy_token(city, country, macro),
        "education": make_hierarchy_token(edu_raw, edu_std, edu_bin),
        "occupation_industry": make_hierarchy_token(occ_raw, isco, ind, emp),
    }
