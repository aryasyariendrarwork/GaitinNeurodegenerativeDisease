"""Rebuild expanded participant data. Run: python build_participant_table.py
Requires pandas and numpy. Downloads public PhysioNet inputs to a local cache.
No modelling, imputation, filtering or exclusions are performed.
"""
from pathlib import Path
import concurrent.futures as cf
import urllib.request, hashlib, json, re, time
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'source_cache';OUT=ROOT/'outputs'
CACHE.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
BASE='https://physionet.org/files/gaitndd/1.0.0/'
SHA='f7e6242bb431b5590f8f4635d9ef2845a4798b93'
GITHUB=f'https://raw.githubusercontent.com/aryasyariendrarwork/GaitinNeurodegenerativeDisease/{SHA}/data/processed/gait_features.csv'
manifest=[]
def download(name,url):
 p=CACHE/name
 if not p.exists():
  for attempt in range(4):
   try:
    raw=urllib.request.urlopen(url,timeout=60).read();p.write_bytes(raw);break
   except Exception:
    if attempt==3:raise
    time.sleep(attempt+1)
 raw=p.read_bytes()
 return name,url,hashlib.sha256(raw).hexdigest()
def get(name,url):
 item=download(name,url);manifest.append(dict(zip(['file','url','sha256'],item)));return CACHE/name
text=get('subject-description.txt',BASE+'subject-description.txt').read_text()
# Match IDs at record starts so the wrapped hunt20 severity remains in its record.
blocks=re.split(r'(?m)^(?=(?:control|hunt|park|als)\d+\s)',text)[1:]
rows=[]
for block in blocks:
 fields=block.split()
 if len(fields)!=8:raise ValueError(f'Metadata record has {len(fields)} fields: {fields}')
 pid,source_group,age,height,weight,gender,speed,severity=fields
 group=re.match(r'[a-z]+',pid).group()
 def num(s):return np.nan if s=='MISSING' else float(s)
 rows.append(dict(participant_id=pid,diagnosis={'control':'Control','park':'PD','hunt':'HD','als':'ALS'}[group],disease=int(group!='control'),source_group=source_group,age_years=num(age),recorded_gender=gender,height_m=num(height),weight_kg=num(weight),walking_speed_m_s=num(speed),severity_duration_source_value=num(severity),severity_duration_measure={'control':'control placeholder not a severity score','park':'Hoehn and Yahr score','hunt':'total functional capacity score','als':'months since diagnosis'}[group]))
meta=pd.DataFrame(rows)
assert len(meta)==64 and meta.participant_id.is_unique
assert meta.diagnosis.value_counts().to_dict()=={'HD':20,'Control':16,'PD':15,'ALS':13}
# Exact PhysioNet .ts order; percentages retained as optional exploratory features.
cols=['elapsed_time_sec','left_stride_sec','right_stride_sec','left_swing_sec','right_swing_sec','left_swing_pct','right_swing_pct','left_stance_sec','right_stance_sec','left_stance_pct','right_stance_pct','double_support_sec','double_support_pct']
files=[f'{pid}.ts' for pid in meta.participant_id]
with cf.ThreadPoolExecutor(max_workers=8) as pool:
 for item in pool.map(lambda name:download(name,BASE+name),files):
  manifest.append(dict(zip(['file','url','sha256'],item)))
feature_rows=[];quality=[];dictionary=[]
for pid in meta.participant_id:
 df=pd.read_csv(CACHE/f'{pid}.ts',sep=r'\s+',header=None)
 assert df.shape[1]==13,(pid,df.shape)
 df.columns=cols
 df=df.apply(pd.to_numeric,errors='raise')
 row={'participant_id':pid,'recording_rows':len(df),'elapsed_time_span_sec':df.elapsed_time_sec.max()-df.elapsed_time_sec.min()}
 for col in cols[1:]:
  x=df[col];prefix=col.rsplit('_',1)[0];unit=col.rsplit('_',1)[1]
  stats={'mean':x.mean(),'sd':x.std(ddof=1),'median':x.median(),'iqr':x.quantile(.75)-x.quantile(.25)}
  for stat,value in stats.items():
   name=f'{prefix}_{stat}_{unit}';row[name]=value
   if pid==meta.participant_id.iloc[0]:dictionary.append({'column':name,'role':'gait predictor candidate','unit':'seconds' if unit=='sec' else 'percentage points','definition':f'{stat} of {col}; SD uses n-1; IQR uses pandas linear 75th minus 25th percentiles','feature_set':'expanded_gait_seconds' if unit=='sec' else 'optional_gait_percent'})
  quality.append({'participant_id':pid,'measurement':col,'rows':len(x),'missing_count':int(x.isna().sum()),'infinite_count':int(np.isinf(x).sum()),'nonpositive_count':int((x<=0).sum()),'negative_count':int((x<0).sum()),'minimum':x.min(),'maximum':x.max(),'median':x.median()})
 row['flag_hunt20_review']=pid=='hunt20';row['flag_als12_review']=pid=='als12'
 row['quality_note']={'hunt20':'Unusually large right stride durations; cause unknown; retained for review','als12':'Very long stride intervals affect mean and SD; retained for review'}.get(pid,'')
 feature_rows.append(row)
features=pd.DataFrame(feature_rows)
merged=meta.merge(features,on='participant_id',how='outer',validate='one_to_one',indicator=True)
assert (merged._merge=='both').all();merged=merged.drop(columns='_merge')
# Preserve source metadata as reported, including unexpected source group naming and gender values.
for c in ['age_years','height_m','weight_kg','walking_speed_m_s']:merged[c+'_missing']=merged[c].isna()
ref=pd.read_csv(get('trecey_gait_features.csv',GITHUB))
original=[c for c in ref if c.endswith('_sec')]
check=merged.merge(ref,on='participant_id',validate='one_to_one',suffixes=('_new','_old'))
diffs={c:float(np.max(np.abs(check[c+'_new']-check[c+'_old']))) for c in original}
assert len(check)==64 and all(v<1e-9 for v in diffs.values()),diffs
merged.to_csv(OUT/'expanded_participant_table.csv',index=False)
pd.DataFrame(quality).to_csv(OUT/'recording_quality_checks.csv',index=False)
# Dictionary includes labels and source metadata so they cannot accidentally be model inputs.
roles={'participant_id':'identifier never a predictor','diagnosis':'diagnosis for reporting never a predictor','disease':'target label never a predictor','source_group':'source label never a predictor','age_years':'participant characteristic predictor candidate','recorded_gender':'participant characteristic predictor candidate categorical source values','height_m':'participant characteristic predictor candidate','weight_kg':'participant characteristic predictor candidate','walking_speed_m_s':'participant characteristic predictor candidate','severity_duration_source_value':'descriptive within diagnosis only never a binary classifier predictor','severity_duration_measure':'descriptive measure definition never a predictor'}
existing={r['column'] for r in dictionary}
for c in merged:
 if c not in existing:dictionary.append({'column':c,'role':roles.get(c,'quality or missingness information not selected as predictor'),'unit':'','definition':'Source values preserved; see README for interpretation','feature_set':'participant_characteristics' if roles.get(c,'').startswith('participant characteristic') else 'not_predictor'})
pd.DataFrame(dictionary).to_csv(OUT/'column_dictionary.csv',index=False)
sets={'original_stride':[c for c in original], 'expanded_gait_seconds':[r['column'] for r in dictionary if r['feature_set']=='expanded_gait_seconds'], 'optional_gait_percent':[r['column'] for r in dictionary if r['feature_set']=='optional_gait_percent'], 'participant_characteristics':['age_years','recorded_gender','height_m','weight_kg','walking_speed_m_s']}
sets['combined']=sets['expanded_gait_seconds']+sets['participant_characteristics']
(OUT/'feature_sets.json').write_text(json.dumps(sets,indent=2))
summary=[]
for group,part in merged.groupby('diagnosis',sort=False):
 for c in sets['participant_characteristics']:
  x=part[c]
  summary.append({'diagnosis':group,'participants':len(part),'characteristic':c,'available':int(x.notna().sum()),'missing':int(x.isna().sum()),'median':x.median() if c!='recorded_gender' else np.nan,'q25':x.quantile(.25) if c!='recorded_gender' else np.nan,'q75':x.quantile(.75) if c!='recorded_gender' else np.nan,'recorded_categories':json.dumps(x.value_counts().to_dict()) if c=='recorded_gender' else ''})
pd.DataFrame(summary).to_csv(OUT/'participant_characteristics_by_diagnosis.csv',index=False)
report={'participants':len(merged),'diagnosis_counts':merged.diagnosis.value_counts().to_dict(),'gait_seconds_features':len(sets['expanded_gait_seconds']),'optional_percentage_features':len(sets['optional_gait_percent']),'participant_characteristics':len(sets['participant_characteristics']),'missing_characteristics':{c:merged.loc[merged[c].isna(),'participant_id'].tolist() for c in sets['participant_characteristics']},'original_stride_max_abs_differences':diffs,'nonfinite_gait_summary_count':int((~np.isfinite(merged[sets['expanded_gait_seconds']+sets['optional_gait_percent']])).sum().sum()),'source_commit':SHA}
(OUT/'validation_report.json').write_text(json.dumps(report,indent=2))
(OUT/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(report,indent=2))
