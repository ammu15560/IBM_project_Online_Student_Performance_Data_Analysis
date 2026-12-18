import pandas as pd
import numpy as np

df = pd.read_csv('data.csv')
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
df = df.drop_duplicates().dropna()
df = df.rename(columns={'race/ethnicity':'ethnicity','parental_level_of_education':'parent_edu','test_preparation_course':'test_prep'})
score_cols = ['math_score','reading_score','writing_score']
for c in score_cols: df[c] = pd.to_numeric(df[c], errors='coerce')
df = df.dropna(subset=score_cols)
df = df[~((df['math_score']<1)|(df['reading_score']<1)|(df['writing_score']<1))].reset_index(drop=True)
df['avg_score'] = df[score_cols].mean(axis=1).round(2)

print('=== SCORE CORRELATIONS ===')
corr = df[score_cols+['avg_score']].corr().round(4)
print(corr)

df['gender_n']    = (df['gender']=='female').astype(int)
df['lunch_n']     = (df['lunch']=='standard').astype(int)
df['test_prep_n'] = (df['test_prep']=='completed').astype(int)
edu_map = {'some high school':1,'high school':2,'some college':3,
           "associate's degree":4,"bachelor's degree":5,"master's degree":6}
df['parent_edu_n'] = df['parent_edu'].map(edu_map)
eth_map = {'group A':1,'group B':2,'group C':3,'group D':4,'group E':5}
df['ethnicity_n'] = df['ethnicity'].map(eth_map)

all_num = ['gender_n','ethnicity_n','parent_edu_n','lunch_n','test_prep_n',
           'math_score','reading_score','writing_score','avg_score']
print('\n=== FULL CORRELATION MATRIX ===')
full_corr = df[all_num].corr().round(4)
print(full_corr.to_string())

print('\n=== CATEGORICAL vs AVG_SCORE (Pearson r) ===')
for col in ['gender_n','ethnicity_n','parent_edu_n','lunch_n','test_prep_n']:
    r = df[col].corr(df['avg_score'])
    print(f'{col}: r={r:.4f}')

print('\n=== GENDER group means ===')
print(df.groupby('gender')[score_cols+['avg_score']].mean().round(2))
print('\n=== LUNCH group means ===')
print(df.groupby('lunch')[score_cols+['avg_score']].mean().round(2))
print('\n=== TEST PREP group means ===')
print(df.groupby('test_prep')[score_cols+['avg_score']].mean().round(2))

edu_order = ['some high school','high school','some college',"associate's degree","bachelor's degree","master's degree"]
print('\n=== PARENT EDU group means ===')
print(df.groupby('parent_edu')[['avg_score']].mean().reindex(edu_order).round(2))

print('\n=== ETHNICITY group means ===')
print(df.groupby('ethnicity')[['avg_score']].mean().sort_values('avg_score').round(2))
