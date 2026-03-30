"""
PREDICT - Risk Stratification
Maps Agatston scores to clinical risk categories.

Based on MESA (Multi-Ethnic Study of Atherosclerosis) guidelines and
ACC/AHA cardiovascular risk assessment standards.
"""

from typing import Dict, Tuple


# Risk category definitions based on Agatston score
RISK_CATEGORIES = {
    "minimal": {
        "score_range": (0, 0),
        "label": "Minimal Risk",
        "description": "No detectable coronary calcium",
        "10yr_event_rate": "1-2%",
        "recommendation": "Continue preventive care. Reassess in 5-10 years.",
        "color": "#4CAF50",  # Green
    },
    "mild": {
        "score_range": (1, 100),
        "label": "Mild Risk",
        "description": "Minimal coronary calcium deposits",
        "10yr_event_rate": "5-10%",
        "recommendation": "Lifestyle modifications. Consider statin therapy. Reassess in 3-5 years.",
        "color": "#FFC107",  # Yellow
    },
    "moderate": {
        "score_range": (101, 400),
        "label": "Moderate Risk",
        "description": "Moderate coronary calcium burden",
        "10yr_event_rate": "10-15%",
        "recommendation": "Statin therapy recommended. Aggressive risk factor management. Reassess in 2-3 years.",
        "color": "#FF9800",  # Orange
    },
    "severe": {
        "score_range": (401, float("inf")),
        "label": "Severe Risk",
        "description": "Extensive coronary calcium burden",
        "10yr_event_rate": ">15%",
        "recommendation": "High-intensity statin therapy. Consider cardiology referral. Annual reassessment.",
        "color": "#F44336",  # Red
    },
}

# Percentile-based risk (age and gender specific — simplified)
PERCENTILE_REFERENCE = {
    # (age_group, gender): {percentile: score}
    ("45-54", "M"): {25: 0, 50: 3, 75: 62, 90: 248},
    ("45-54", "F"): {25: 0, 50: 0, 75: 2, 90: 35},
    ("55-64", "M"): {25: 0, 50: 36, 75: 210, 90: 633},
    ("55-64", "F"): {25: 0, 50: 1, 75: 37, 90: 160},
    ("65-74", "M"): {25: 7, 50: 109, 75: 473, 90: 1177},
    ("65-74", "F"): {25: 0, 50: 14, 75: 113, 90: 415},
    ("75+", "M"): {25: 58, 50: 310, 75: 892, 90: 1982},
    ("75+", "F"): {25: 0, 50: 60, 75: 266, 90: 769},
}


def classify_risk(agatston_score: float) -> Dict:
    """Classify cardiovascular risk based on Agatston score.

    Args:
        agatston_score: Total Agatston calcium score.

    Returns:
        Dict with risk category details.
    """
    for category_key, category in RISK_CATEGORIES.items():
        low, high = category["score_range"]
        if low <= agatston_score <= high:
            return {
                "category": category_key,
                "label": category["label"],
                "description": category["description"],
                "10yr_event_rate": category["10yr_event_rate"],
                "recommendation": category["recommendation"],
                "color": category["color"],
                "agatston_score": float(agatston_score),
            }

    # Fallback (shouldn't reach here)
    return RISK_CATEGORIES["severe"]


def get_percentile_rank(
    agatston_score: float,
    age: int,
    gender: str = "M",
) -> Dict:
    """Get age/gender-adjusted percentile rank for an Agatston score.

    Based on the MESA population reference data.

    Args:
        agatston_score: Total Agatston score.
        age: Patient age in years.
        gender: 'M' or 'F'.

    Returns:
        Dict with percentile information.
    """
    # Determine age group
    if age < 55:
        age_group = "45-54"
    elif age < 65:
        age_group = "55-64"
    elif age < 75:
        age_group = "65-74"
    else:
        age_group = "75+"

    key = (age_group, gender.upper())
    reference = PERCENTILE_REFERENCE.get(key)

    if reference is None:
        return {"percentile": "Unknown", "age_group": age_group}

    # Find percentile
    percentile = "<25th"
    for pct in sorted(reference.keys()):
        if agatston_score >= reference[pct]:
            percentile = f"≥{pct}th"
        else:
            break

    return {
        "percentile": percentile,
        "age_group": age_group,
        "gender": gender.upper(),
        "reference_scores": reference,
    }


def generate_clinical_report(
    agatston_score: float,
    calcium_volume_mm3: float = None,
    num_lesions: int = None,
    age: int = None,
    gender: str = None,
) -> str:
    """Generate a formatted clinical report.

    Args:
        agatston_score: Total Agatston score.
        calcium_volume_mm3: Total calcium volume.
        num_lesions: Number of distinct calcium lesions.
        age: Patient age (optional, for percentile).
        gender: Patient gender (optional, for percentile).

    Returns:
        Formatted report string.
    """
    risk = classify_risk(agatston_score)

    report = []
    report.append("=" * 60)
    report.append("  CORONARY ARTERY CALCIUM SCORING REPORT")
    report.append("=" * 60)
    report.append("")
    report.append(f"  Agatston Score:     {agatston_score:.1f}")

    if calcium_volume_mm3 is not None:
        report.append(f"  Calcium Volume:     {calcium_volume_mm3:.1f} mm³")
    if num_lesions is not None:
        report.append(f"  Number of Lesions:  {num_lesions}")

    report.append("")
    report.append(f"  Risk Category:      {risk['label']}")
    report.append(f"  Description:        {risk['description']}")
    report.append(f"  10-Year Event Rate: {risk['10yr_event_rate']}")
    report.append("")
    report.append(f"  Recommendation:")
    report.append(f"    {risk['recommendation']}")

    if age is not None and gender is not None:
        pct = get_percentile_rank(agatston_score, age, gender)
        report.append("")
        report.append(f"  Age-Adjusted Rank:  {pct['percentile']} percentile")
        report.append(f"  Reference Group:    {pct['age_group']}, {pct['gender']}")

    report.append("")
    report.append("=" * 60)
    report.append("  NOTE: This is an automated analysis. Clinical")
    report.append("  interpretation should be performed by a qualified")
    report.append("  physician.")
    report.append("=" * 60)

    return "\n".join(report)


if __name__ == "__main__":
    """Demo: Generate reports for various score levels."""
    test_scores = [0, 15, 85, 250, 580, 1200]

    for score in test_scores:
        print(generate_clinical_report(
            agatston_score=score,
            calcium_volume_mm3=score * 0.8,
            num_lesions=max(1, score // 50),
            age=60,
            gender="M",
        ))
        print()
