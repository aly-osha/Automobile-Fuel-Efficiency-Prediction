
import os
import re
import pandas as pd

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/india/processed/indian_conventional_verified.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/hybrid_investigation_v2"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading verified Indian dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset records: {len(df)}")

# Normalise text for searching without changing source columns.
df["Model_Search"] = df["Model"].fillna("").astype(str)
df["Make_Search"] = df["Make"].fillna("").astype(str)

# ============================================================
# 3. EXPLICIT HYBRID KEYWORD DETECTION
# ============================================================

print("\n" + "=" * 75)
print("1. EXPLICIT HYBRID KEYWORD DETECTION")
print("=" * 75)

explicit_pattern = (
    r"\bhybrid\b"
    r"|\bHEV\b"
    r"|\bPHEV\b"
    r"|\bMHEV\b"
    r"|\bplug[\s-]?in\b"
    r"|\bself[\s-]?charging\b"
    r"|\be[\s-]?POWER\b"
)

explicit_mask = df["Model_Search"].str.contains(
    explicit_pattern,
    case=False,
    regex=True,
    na=False
)

explicit_candidates = df[explicit_mask].copy()

print(f"Explicit hybrid keyword matches: {len(explicit_candidates)}")

if not explicit_candidates.empty:
    print(
        explicit_candidates[
            ["Model", "Make", "Model year", "Fuel type"]
        ].to_string(index=False)
    )

# ============================================================
# 4. KNOWN HYBRID MODEL FAMILY DETECTION
# ============================================================

print("\n" + "=" * 75)
print("2. KNOWN HYBRID MODEL FAMILY INVESTIGATION")
print("=" * 75)

# Each rule is restricted to a manufacturer and model name.
# These are review candidates, not automatic confirmations.

hybrid_rules = [
    {
        "make": "Lexus",
        "pattern": r"\bES\s*300h\b",
        "family": "Lexus ES 300h"
    },
    {
        "make": "Lexus",
        "pattern": r"\bNX\s*300h\b",
        "family": "Lexus NX 300h"
    },
    {
        "make": "Lexus",
        "pattern": r"\bRX\s*450h\b",
        "family": "Lexus RX 450h"
    },
    {
        "make": "Toyota",
        "pattern": r"\bCamry\s+Hybrid\b",
        "family": "Toyota Camry Hybrid"
    },
    {
        "make": "Toyota",
        "pattern": r"\bPrius\b",
        "family": "Toyota Prius"
    },
    {
        "make": "Toyota",
        "pattern": r"\bHyr(y|i)der\b",
        "family": "Toyota Urban Cruiser Hyryder"
    },
    {
        "make": "Toyota",
        "pattern": r"\bInnova\s+Hycross\b",
        "family": "Toyota Innova Hycross"
    },
    {
        "make": "Honda",
        "pattern": r"\bCity\s+e\s*:\s*HEV\b",
        "family": "Honda City e:HEV"
    },
    {
        "make": "Honda",
        "pattern": r"\bAccord\s+Hybrid\b",
        "family": "Honda Accord Hybrid"
    },
    {
        "make": "Maruti",
        "pattern": r"\bGrand\s+Vitara\b",
        "family": "Maruti Grand Vitara"
    },
    {
        "make": "Maruti",
        "pattern": r"\bInvicto\b",
        "family": "Maruti Invicto"
    },
    {
        "make": "Volvo",
        "pattern": r"\bXC90\b.*\bT8\b|\bT8\b.*\bXC90\b",
        "family": "Volvo XC90 T8"
    },
    {
        "make": "BMW",
        "pattern": r"\b330e\b|\b530e\b|\b740e\b|\bi8\b",
        "family": "BMW plug-in hybrid family"
    },
    {
        "make": "MG",
        "pattern": r"\bHector\s+Hybrid\b",
        "family": "MG Hector Hybrid"
    }
]

candidate_frames = []

for rule in hybrid_rules:

    make_mask = (
        df["Make_Search"].str.strip().str.lower()
        == rule["make"].lower()
    )

    model_mask = df["Model_Search"].str.contains(
        rule["pattern"],
        case=False,
        regex=True,
        na=False
    )

    matches = df[make_mask & model_mask].copy()

    if not matches.empty:

        matches["Detection_Reason"] = (
            "Known model family: " + rule["family"]
        )

        candidate_frames.append(matches)

        print(f"\n{rule['family']}: {len(matches)} record(s)")

        print(
            matches[
                ["Model", "Make", "Model year", "Fuel type"]
            ].to_string(index=False)
        )

# ============================================================
# 5. COMBINE ALL CANDIDATES
# ============================================================

print("\n" + "=" * 75)
print("3. COMBINED HYBRID REVIEW CANDIDATES")
print("=" * 75)

explicit_candidates["Detection_Reason"] = (
    "Explicit hybrid keyword in model name"
)

all_frames = [explicit_candidates] + candidate_frames

all_candidates = pd.concat(
    all_frames,
    ignore_index=True
)

# Remove duplicate candidate rows.
all_candidates = all_candidates.drop_duplicates(
    subset=[
        "Model",
        "Make",
        "Model year",
        "Fuel type",
        "Engine size (CC)",
        "Max power (BHP)",
        "Seats",
        "Mileage (km/L)"
    ]
)

# Keep original dataset columns plus detection reason.
original_columns = [
    column for column in df.columns
    if column not in ["Model_Search", "Make_Search"]
]

review_columns = original_columns + ["Detection_Reason"]

all_candidates = all_candidates[review_columns]

print(f"\nUnique candidate records: {len(all_candidates)}")

if not all_candidates.empty:
    print(all_candidates.to_string(index=False))

# ============================================================
# 6. SPECIFIC VOLVO XC90 T8 CHECK
# ============================================================

print("\n" + "=" * 75)
print("4. VOLVO XC90 T8 CHECK")
print("=" * 75)

volvo_mask = (
    df["Make_Search"].str.strip().str.lower().eq("volvo")
    &
    df["Model_Search"].str.contains(
        r"\bXC90\b",
        case=False,
        regex=True,
        na=False
    )
)

volvo_records = df[volvo_mask].copy()

if volvo_records.empty:
    print("No Volvo XC90 records found.")
else:
    print(
        volvo_records[
            [
                "Model",
                "Make",
                "Model year",
                "Fuel type",
                "Transmission",
                "Mileage (km/L)"
            ]
        ].to_string(index=False)
    )

# ============================================================
# 7. CHECK HIGH-MILEAGE VEHICLES
# ============================================================

print("\n" + "=" * 75)
print("5. HIGH-MILEAGE RECORD CHECK")
print("=" * 75)

high_mileage = df[
    df["Mileage (km/L)"] >= 35
].copy()

print(f"Records with mileage >= 35 km/L: {len(high_mileage)}")

if not high_mileage.empty:
    print(
        high_mileage[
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
# 8. CREATE MANUAL VERIFICATION TEMPLATE
# ============================================================

print("\n" + "=" * 75)
print("6. MANUAL VERIFICATION TEMPLATE")
print("=" * 75)

manual_review = all_candidates.copy()

manual_review["Verified_Hybrid"] = ""
manual_review["Verification_Source"] = ""
manual_review["Verification_Notes"] = ""

# Add an explicit Volvo review row if it wasn't detected
# by the known model-family rules.
if not volvo_records.empty:

    for _, record in volvo_records.iterrows():

        already_present = (
            (manual_review["Model"] == record["Model"])
            &
            (manual_review["Make"] == record["Make"])
        ).any()

        if not already_present:

            new_row = record[review_columns].to_dict()

            new_row["Detection_Reason"] = (
                "Volvo XC90 review candidate"
            )

            manual_review = pd.concat(
                [
                    manual_review,
                    pd.DataFrame([new_row])
                ],
                ignore_index=True
            )

            manual_review["Verified_Hybrid"] = (
                manual_review.get(
                    "Verified_Hybrid",
                    pd.Series("", index=manual_review.index)
                )
            )

            manual_review["Verification_Source"] = (
                manual_review.get(
                    "Verification_Source",
                    pd.Series("", index=manual_review.index)
                )
            )

            manual_review["Verification_Notes"] = (
                manual_review.get(
                    "Verification_Notes",
                    pd.Series("", index=manual_review.index)
                )
            )

# Save candidate report.
candidate_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_review_candidates_v2.csv"
)

all_candidates.to_csv(
    candidate_path,
    index=False
)

# Save manual verification template.
manual_path = os.path.join(
    OUTPUT_DIR,
    "manual_hybrid_verification_v2.csv"
)

manual_review.to_csv(
    manual_path,
    index=False
)

# ============================================================
# 9. GENERATE INVESTIGATION SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "Investigation": "Original verified dataset",
        "Records": len(df)
    },
    {
        "Investigation": "Explicit hybrid keyword matches",
        "Records": len(explicit_candidates)
    },
    {
        "Investigation": "Known model family candidate records",
        "Records": sum(
            len(frame) for frame in candidate_frames
        )
    },
    {
        "Investigation": "Unique hybrid review candidates",
        "Records": len(all_candidates)
    },
    {
        "Investigation": "Volvo XC90 records",
        "Records": len(volvo_records)
    },
    {
        "Investigation": "High mileage records >= 35 km/L",
        "Records": len(high_mileage)
    }
])

summary_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_investigation_summary_v2.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 75)
print("HYBRID INVESTIGATION V2 COMPLETED")
print("=" * 75)

print(summary.to_string(index=False))

print("\nGenerated files:")
print(candidate_path)
print(manual_path)
print(summary_path)

print("\nIMPORTANT:")
print("No dataset records were deleted or modified.")
print("All matches require manual verification.")
