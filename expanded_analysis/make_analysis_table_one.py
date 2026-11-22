"""Build manuscript Table I for the 63 participants included in modelling.
Run: .venv/bin/python expanded_analysis/make_analysis_table_one.py
Requires pandas only. Original tables and source data are preserved.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
DEST = OUT / 'manuscript_tables'


def continuous(series, decimals):
    values = pd.to_numeric(series, errors='raise').dropna()
    if values.empty:
        return 'Not available'
    return f'{values.median():.{decimals}f} [{values.quantile(.25):.{decimals}f}–{values.quantile(.75):.{decimals}f}]'


def main():
    DEST.mkdir(exist_ok=True)
    source = pd.read_csv(OUT / 'expanded_participant_table.csv')
    analysis = pd.read_csv(OUT / 'model_data_as_recorded_63.csv')
    split = pd.read_csv(OUT / 'development_comparisons' / 'participant_split.csv')
    assert not source.participant_id.duplicated().any()
    assert not analysis.participant_id.duplicated().any()
    assert len(source) == 64 and len(analysis) == 63
    assert set(source.participant_id) - set(analysis.participant_id) == {'hunt20'}
    assert set(source.participant_id) - {'hunt20'} == set(analysis.participant_id)
    assert set(split.participant_id) == set(analysis.participant_id)
    assert analysis.diagnosis.value_counts().to_dict() == {'HD': 19, 'Control': 16, 'PD': 15, 'ALS': 13}
    ids = set(analysis.participant_id)
    people = source.loc[source.participant_id.isin(ids)].copy()
    assert int(people.disease.sum()) == 47
    groups = [('All participants', people)]
    groups += [('Controls' if name == 'Control' else name, people.loc[people.diagnosis == name])
               for name in ['Control', 'PD', 'HD', 'ALS']]
    columns = {}
    for name, group in groups:
        n = len(group)
        values = {'Participants, n': str(n)}
        for gender, label in [('f', 'Recorded gender f, n (%)'), ('m', 'Recorded gender m, n (%)')]:
            count = int((group.recorded_gender == gender).sum())
            values[label] = f'{count} ({100 * count / n:.1f}%)'
        for field, label, decimals in [('age_years', 'Age (years)', 1),
                                        ('height_m', 'Height (m)', 2),
                                        ('weight_kg', 'Weight (kg)', 1),
                                        ('walking_speed_m_s', 'Walking speed (m/s)', 2)]:
            values[label] = continuous(group[field], decimals)
            values[label + ' missing, n'] = str(int(group[field].isna().sum()))
        columns[f'{name} (n={n})'] = values
    table = pd.DataFrame(columns)
    table.index.name = 'Characteristic'
    stem = 'table_I_participant_characteristics_analysis63'
    table.to_csv(DEST / (stem + '.csv'))
    note = (
        'Values are median [25th–75th percentile] or n (%). Percentages use the number of '
        'participants in each column. Continuous summaries use available values; missing values '
        'were not imputed for this descriptive table. Recorded gender f and m reproduce the source '
        'categories. The analysis sample excludes hunt20 and includes 47 participants with disease '
        '(74.6%) and 16 controls (25.4%). It comprises 50 development and 13 previously examined '
        'test participants; Table I describes the full analysis sample, whereas the new '
        'cross-validation results describe development participants only. PD: Parkinson’s disease; '
        'HD: Huntington’s disease; ALS: amyotrophic lateral sclerosis. Source: PhysioNet Gait in '
        'Neurodegenerative Disease Database v1.0.0; retain the dataset citations used in the manuscript.'
    )
    # A single header row, suitable for copying as an editable table into Word.
    display = table.reset_index()
    html = '<html><head><meta charset="utf-8"><style>body{font-family:Arial;padding:24px}table{border-collapse:collapse}th,td{padding:8px;border:1px solid #ccc;text-align:left}th{background:#eaf1f5}p{max-width:1100px;line-height:1.4}</style></head><body><h2>Table I. Participant characteristics of the analysis sample</h2>'
    html += display.to_html(index=False) + '<p>' + note + '</p></body></html>'
    (DEST / (stem + '.html')).write_text(html, encoding='utf-8')
    (DEST / 'table_I_notes.txt').write_text(note, encoding='utf-8')
    print(table.to_string())
    print('\nSaved:', DEST)
    print('Original 64-person table preserved. No models or source data changed.')


if __name__ == '__main__':
    main()
