
import os
import re
import pandas as pd

# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/india/processed/indian_refined_cleaned.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/hybrid_investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading refined Indian dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset records: {len(df)}")
print(f"Dataset columns: {len(df.columns)}")

# ============================================================
# 1. EXPLICIT HYBRID KEYWORD DETECTION
# ============================================================

print("\n" + "=" * 75)
print("1. EXPLICIT HYBRID KEYWORD DETECTION")
print("=" * 75)

explicit_pattern = re.compile(
    r"\b(?:hybrid|hev|phev|mhev)\b"
    r"|\bplug[\s-]?in\b"
    r"|\bself[\s-]?charging\b",
    flags=re.IGNORECASE
)

df["Explicit_Hybrid_Match"] = (
    df["Model"]
    .astype(str)
    .str.contains(explicit_pattern, na=False)
)

explicit_matches = df[
    df["Explicit_Hybrid_Match"]
].copy()

print(
    f"Explicit hybrid-labelled records: "
    f"{len(explicit_matches)}"
)

if not explicit_matches.empty:
    print(
        explicit_matches[
            ["Model", "Make", "Model year", "Fuel type"]
        ].to_string(index=False)
    )

# ============================================================
# 2. KNOWN HYBRID MODEL FAMILY INVESTIGATION
# ============================================================

print("\n" + "=" * 75)
print("2. KNOWN HYBRID MODEL FAMILY INVESTIGATION")
print("=" * 75)

# These are candidates for manual verification.
# A model-family name alone does not prove every variant is hybrid.

known_hybrid_patterns = {
    "Lexus ES 300h": r"\bES\s*300h\b",
    "Lexus NX 300h": r"\bNX\s*300h\b",
    "Lexus RX 450h": r"\bRX\s*450h\b",
    "Toyota Camry Hybrid": r"\bCamry\b.*\bHybrid\b",
    "Toyota Prius": r"\bPrius\b",
    "Honda Accord Hybrid": r"\bAccord\b.*\bHybrid\b",
    "Honda City e:HEV": r"\bCity\b.*\be:HEV\b",
    "Maruti Grand Vitara Hybrid": r"\bGrand\s+Vitara\b.*\bHybrid\b",
    "Maruti Invicto Hybrid": r"\bInvicto\b",
    "Toyota Urban Cruiser Hyryder Hybrid": r"\bHyryder\b",
    "Toyota Innova Hycross Hybrid": r"\bInnova\s+Hycross\b",
    "MG Hector Hybrid": r"\bHector\b.*\bHybrid\b",
    "BMW 330e": r"\b330e\b",
    "BMW 530e": r"\b530e\b",
    "BMW 740e": r"\b740e\b",
    "BMW i8": r"\bi8\b",
}

candidate_frames = []

for family, pattern in known_hybrid_patterns.items():

    matches = df[
        df["Model"].astype(str).str.contains(
            pattern,
            case=False,
            regex=True,
            na=False
        )
    ].copy()

    if not matches.empty:

        matches["Candidate_Family"] = family

        candidate_frames.append(matches)

        print(f"\n{family}: {len(matches)} record(s)")

        print(
            matches[
                ["Model", "Make", "Model year", "Fuel type"]
            ].to_string(index=False)
        )

if candidate_frames:

    known_candidates = pd.concat(
        candidate_frames,
        ignore_index=True
    ).drop_duplicates()

else:

    known_candidates = pd.DataFrame(
        columns=list(df.columns) + ["Candidate_Family"]
    )

# ============================================================
# 3. COMBINE CANDIDATES
# ============================================================

print("\n" + "=" * 75)
print("3. COMBINED HYBRID REVIEW")
print("=" * 75)

explicit_review = explicit_matches.copy()

explicit_review["Detection_Reason"] = (
    "Explicit hybrid keyword"
)

known_review = known_candidates.copy()

known_review["Detection_Reason"] = (
    "Known hybrid model family candidate"
)

review_df = pd.concat(
    [explicit_review, known_review],
    ignore_index=True,
    sort=False
)

review_df = review_df.drop_duplicates(
    subset=["Model", "Model year", "Make"]
)

print(f"\nTotal unique candidates: {len(review_df)}")

if not review_df.empty:

    review_columns = [
        "Model",
        "Make",
        "Model year",
        "Fuel type",
        "Engine size (CC)",
        "Max power (BHP)",
        "Mileage (km/L)",
        "Detection_Reason"
    ]

    review_columns = [
        col for col in review_columns
        if col in review_df.columns
    ]

    print(
        review_df[review_columns].to_string(index=False)
    )

review_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "hybrid_review_candidates.csv"
    ),
    index=False
)

# ============================================================
# 4. CHECK KNOWN LEXUS ES 300h
# ============================================================

print("\n" + "=" * 75)
print("4. LEXUS ES 300h CHECK")
print("=" * 75)

lexus_matches = df[
    df["Model"].astype(str).str.contains(
        r"\bES\s*300h\b",
        case=False,
        regex=True,
        na=False
    )
].copy()

if lexus_matches.empty:

    print("Lexus ES 300h not found in the refined dataset.")

else:

    print(
        lexus_matches[
            [
                "Model",
                "Make",
                "Model year",
                "Fuel type",
                "Mileage (km/L)"
            ]
        ].to_string(index=False)
    )

# ============================================================
# 5. CHECK CHEVROLET FALSE POSITIVE
# ============================================================

print("\n" + "=" * 75)
print("5. CHEVROLET FALSE-POSITIVE CHECK")
print("=" * 75)

chevrolet_matches = df[
    df["Make"].astype(str).str.contains(
        "Chevrolet",
        case=False,
        na=False
    )
]

print(
    f"Chevrolet records retained: "
    f"{len(chevrolet_matches)}"
)

if not chevrolet_matches.empty:

    print(
        chevrolet_matches[
            ["Model", "Make", "Model year"]
        ].head(20).to_string(index=False)
    )

# ============================================================
# 6. CREATE MANUAL REVIEW TEMPLATE
# ============================================================

print("\n" + "=" * 75)
print("6. CREATING MANUAL REVIEW TEMPLATE")
print("=" * 75)

manual_review = review_df.copy()

manual_review["Verified_Hybrid"] = ""
manual_review["Verification_Source"] = ""
manual_review["Review_Notes"] = ""

manual_review.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "manual_hybrid_verification.csv"
    ),
    index=False
)

# ============================================================
# 7. SUMMARY REPORT
# ============================================================

summary = pd.DataFrame([
    {
        "Investigation": "Original refined dataset",
        "Records": len(df)
    },
    {
        "Investigation": "Explicit hybrid keyword matches",
        "Records": len(explicit_matches)
    },
    {
        "Investigation": "Known hybrid family candidates",
        "Records": len(known_candidates)
    },
    {
        "Investigation": "Unique review candidates",
        "Records": len(review_df)
    },
    {
        "Investigation": "Retained Chevrolet records",
        "Records": len(chevrolet_matches)
    },
    {
        "Investigation": "Lexus ES 300h records",
        "Records": len(lexus_matches)
    }
])

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "hybrid_investigation_summary.csv"
    ),
    index=False
)

print("\n" + "=" * 75)
print("HYBRID INVESTIGATION COMPLETED")
print("=" * 75)

print(summary.to_string(index=False))

print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(f" - {filename}")

print("\nIMPORTANT:")
print("No dataset records were deleted or modified.")
print("Verify candidates before excluding any vehicle.")
