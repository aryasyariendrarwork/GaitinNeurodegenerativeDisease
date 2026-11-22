from pathlib import Path
import pandas as pd

# Find the participant table beside this script.
folder = Path(__file__).resolve().parent
output_folder = folder / "outputs"

data = pd.read_csv(
    output_folder / "expanded_participant_table.csv"
)

# Check that each person appears only once.
if data["participant_id"].duplicated().any():
    raise ValueError("Duplicate participant IDs found.")

groups = {
    "All participants": data,
    "Controls": data[data["diagnosis"] == "Control"],
    "PD": data[data["diagnosis"] == "PD"],
    "HD": data[data["diagnosis"] == "HD"],
    "ALS": data[data["diagnosis"] == "ALS"],
}

characteristics = {
    "Age (years)": ("age_years", 1),
    "Height (m)": ("height_m", 2),
    "Weight (kg)": ("weight_kg", 1),
    "Walking speed (m/s)": ("walking_speed_m_s", 2),
}

table = {}

for group_name, participants in groups.items():
    n = len(participants)
    column = {"Participants, n": str(n)}

    # Report the categories exactly as recorded in the source.
    gender = participants["recorded_gender"].str.lower().str.strip()

    for category in ["f", "m"]:
        count = int((gender == category).sum())
        column[f"Recorded gender {category}, n (%)"] = (
            f"{count} ({100 * count / n:.1f}%)"
        )

    # Describe each numeric characteristic using its median
    # and the interval containing the middle 50% of values.
    for label, (variable, decimals) in characteristics.items():
        values = participants[variable].dropna()

        if values.empty:
            summary = "Not available"
        else:
            median = values.median()
            q25 = values.quantile(0.25)
            q75 = values.quantile(0.75)

            summary = (
                f"{median:.{decimals}f} "
                f"[{q25:.{decimals}f}–{q75:.{decimals}f}]"
            )

        column[label] = summary
        column[f"{label} missing, n"] = str(
            participants[variable].isna().sum()
        )

    table[f"{group_name} (n={n})"] = column

table = pd.DataFrame(table)
table.index.name = "Characteristic"

# Save a spreadsheet version.
table.to_csv(
    output_folder / "table_I_participant_characteristics_all64.csv"
)

# Save a readable version that opens in a web browser.
note = (
    "Continuous characteristics are reported as median "
    "[25th–75th percentile], calculated from available values. "
    "Missing values were not imputed. Gender categories f and m "
    "are reproduced as recorded in PhysioNet. "
    "All 64 participants are included; no exclusions were applied."
)

html = (
    '<html><head><meta charset="utf-8">'
    "<style>"
    "body {font-family: Arial; padding: 24px;}"
    "table {border-collapse: collapse;}"
    "th, td {border: 1px solid #ccc; padding: 10px;}"
    "th {background: #eef2f5;}"
    "</style></head><body>"
    "<h2>Table I. Participant characteristics</h2>"
    + table.to_html()
    + f"<p>{note}</p></body></html>"
)

html_path = (
    output_folder / "table_I_participant_characteristics_all64.html"
)
html_path.write_text(html, encoding="utf-8")

print(table.to_string())
print("\n" + note)
print("\nSaved both Table I files in:", output_folder)