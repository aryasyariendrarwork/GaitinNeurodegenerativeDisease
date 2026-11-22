from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent
rows = []

for file in sorted((folder / "source_cache").glob("*.ts")):
    data = pd.read_csv(file, sep=r"\s+", header=None)

    seconds = data[11]
    percentage = data[12]

    negative = seconds < 0
    outside_range = (percentage < 0) | (percentage > 100)

    rows.append({
        "participant_id": file.stem,
        "total_measurements": len(data),
        "negative_seconds_count": int(negative.sum()),
        "percentage_outside_0_100_count": int(outside_range.sum()),
        "percentage_flagged": 100 * outside_range.mean(),
        "minimum_percentage": percentage.min(),
        "maximum_percentage": percentage.max(),
    })

audit = pd.DataFrame(rows)

if len(audit) != 64:
    raise ValueError("Expected recordings for 64 participants.")

output = folder / "outputs" / "double_support_quality_audit.csv"
audit.to_csv(output, index=False)

flagged = audit[
    (audit["negative_seconds_count"] > 0)
    | (audit["percentage_outside_0_100_count"] > 0)
]

print(flagged.round(2).to_string(index=False))
print("\nSaved:", output)
print("Original recordings and participant table were not changed.")
