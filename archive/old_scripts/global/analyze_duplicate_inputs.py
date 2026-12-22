
import os
import pandas as pd
import numpy as np

INPUT_PATH = (
    "outputs/global/error_analysis/investigation/"
    "identical_input_combinations.csv"
)

OUTPUT_DIR = "outputs/global/error_analysis/investigation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nLoading identical input combinations...")

df = pd.read_csv(INPUT_PATH)

print(f"Identical input groups: {len(df)}")

# Variation in actual MPG within identical input groups
df["Actual MPG Variation"] = (
    df["Actual_MPG_Values"] if "Actual_MPG_Values" in df.columns
    else np.nan
)

print("\nGroups with different actual MPG values:")

if "Actual_MPG_Values" in df.columns:
    variable_groups = df[df["Actual_MPG_Values"] > 1]
    print(f"Groups with varying actual MPG: {len(variable_groups)}")
else:
    variable_groups = pd.DataFrame()
    print("Actual MPG variation column not available.")

print("\nGroups with multiple vehicle models:")
multiple_models = df[df["Unique_Models"] > 1]
print(len(multiple_models))

print("\nGroups with multiple manufacturers:")
multiple_makes = df[df["Unique_Makes"] > 1]
print(len(multiple_makes))

print("\nLargest repeated input groups:")
print(
    df.sort_values("Vehicle_Count", ascending=False)
    .head(20)
    .to_string(index=False)
)

df.to_csv(
    f"{OUTPUT_DIR}/duplicate_input_analysis.csv",
    index=False
)

print("\nDuplicate input analysis saved successfully!")
