from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent
outputs = folder / "outputs"

data = pd.read_csv(
    outputs / "expanded_participant_table.csv"
)

# Follow Trecey's existing primary exclusion.
# Keep the original 64-person table unchanged.
main = data.loc[
    data["participant_id"] != "hunt20"
].copy()

if len(main) != 63 or main["participant_id"].duplicated().any():
    raise ValueError("Expected 63 unique participants.")

main.to_csv(
    outputs / "model_data_as_recorded_63.csv",
    index=False
)

# Alternative handling of questionable double-support values.
sensitivity = main.copy()
audit_rows = []

for index, participant in sensitivity.iterrows():
    participant_id = participant["participant_id"]

    recording = pd.read_csv(
        folder / "source_cache" / f"{participant_id}.ts",
        sep=r"\s+",
        header=None
    )

    # PhysioNet columns 12 and 13:
    # double-support seconds and percentage.
    percentage = recording[12]

    valid = (
        recording[11].notna()
        & percentage.notna()
        & (recording[11] >= 0)
        & percentage.between(0, 100)
    )

    if valid.sum() < 2:
        raise ValueError(
            f"Too few retained measurements for {participant_id}"
        )

    for unit, column in [("sec", 11), ("pct", 12)]:
        values = recording.loc[valid, column]

        summaries = {
            "mean": values.mean(),
            "sd": values.std(ddof=1),
            "median": values.median(),
            "iqr": values.quantile(0.75) - values.quantile(0.25),
        }

        for statistic, value in summaries.items():
            name = f"double_support_{statistic}_{unit}"
            sensitivity.loc[index, name] = value

    audit_rows.append({
        "participant_id": participant_id,
        "original_measurements": len(recording),
        "omitted_double_support_measurements": int((~valid).sum()),
        "retained_double_support_measurements": int(valid.sum()),
    })

sensitivity.to_csv(
    outputs / "model_data_double_support_sensitivity_63.csv",
    index=False
)

audit = pd.DataFrame(audit_rows)
audit.to_csv(
    outputs / "double_support_sensitivity_audit.csv",
    index=False
)

print("Prepared both versions with", len(main), "participants.")
print("\nParticipants by diagnosis:")
print(main["diagnosis"].value_counts().to_string())

print("\nDouble-support measurements omitted in sensitivity version:")
print(
    audit.loc[
        audit["omitted_double_support_measurements"] > 0
    ].to_string(index=False)
)

print("\nOther gait summaries and participant characteristics unchanged.")
print("Original files preserved. No models trained yet.")
