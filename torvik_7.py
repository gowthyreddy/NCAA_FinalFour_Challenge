import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore')

# 1. LOAD DATA
train     = pd.read_csv('./data/NCAA_Seed_Training_Set2.0.csv')
test      = pd.read_csv('./data/NCAA_Seed_Test_Set2.0.csv')
template  = pd.read_csv('./data/submission_template2.0.csv')
live_2026 = pd.read_csv('./data/NCAA_Seed_Test_Set_2026_20260208.csv')

print(f"Train: {len(train)} rows | Test: {len(test)} rows | 2026 live: {len(live_2026)} rows")

# 2. FEATURE ENGINEERING
MONTH_MAP = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'Jun':6,
             'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}

def parse_wl(s):
    if pd.isna(s) or s == '':
        return 0, 0
    parts = str(s).strip().split('-')
    if len(parts) != 2:
        return 0, 0
    try:
        w = MONTH_MAP.get(parts[0], None) or int(parts[0])
        l = MONTH_MAP.get(parts[1], None) or int(parts[1])
        return int(w), int(l)
    except:
        return 0, 0

POWER_CONF = {'Big 12', 'SEC', 'Big Ten', 'ACC', 'Big East', 'Pac-12'}
MID_MAJOR  = {'American', 'Mountain West', 'Atlantic 10', 'Missouri Valley', 'WCC', 'MAC', 'CUSA'}

def feature_engineer(df):
    out = pd.DataFrame()
    out['RecordID'] = df['RecordID']
    out['Season']   = df['Season']

    out['is_AL']         = (df['Bid Type'] == 'AL').astype(float)
    out['is_AQ']         = (df['Bid Type'] == 'AQ').astype(float)
    out['in_tournament'] = df['Bid Type'].notna().astype(float)

    out['NET_Rank']      = df['NET Rank'].fillna(350)
    out['PrevNET']       = df['PrevNET'].fillna(350)
    out['NET_delta']     = out['PrevNET'] - out['NET_Rank']
    out['AvgOppNETRank'] = df['AvgOppNETRank'].fillna(200)
    out['AvgOppNET']     = df['AvgOppNET'].fillna(200)
    out['NETSOS']        = df['NETSOS'].fillna(200)
    out['NETNonConfSOS'] = df['NETNonConfSOS'].fillna(200)

    wl_cols = ['WL', 'Conf.Record', 'Non-ConferenceRecord', 'RoadWL',
               'Quadrant1', 'Quadrant2', 'Quadrant3', 'Quadrant4']
    for col in wl_cols:
        w, l  = zip(*df[col].map(parse_wl))
        w, l  = np.array(w), np.array(l)
        total = w + l
        safe  = col.replace('.','').replace('-','').replace(' ','_')
        out[f'{safe}_W']   = w
        out[f'{safe}_L']   = l
        out[f'{safe}_pct'] = np.where(total > 0, w / total, 0)

    out['Wins']       = out['WL_W']
    out['Losses']     = out['WL_L']
    out['WinPct']     = out['WL_pct']
    out['Q1_wins']    = out['Quadrant1_W']
    out['Q1_losses']  = out['Quadrant1_L']
    out['Q4_losses']  = out['Quadrant4_L']
    out['quad_score'] = (4*out['Quadrant1_pct'] + 3*out['Quadrant2_pct'] +
                         2*out['Quadrant3_pct'] + 1*out['Quadrant4_pct'])
    out['power_conf'] = df['Conference'].isin(POWER_CONF).astype(float)
    out['mid_major']  = df['Conference'].isin(MID_MAJOR).astype(float)

    return out

train_feat = feature_engineer(train)
test_feat  = feature_engineer(test)
live_feat  = feature_engineer(live_2026)

FEATURE_COLS = [c for c in train_feat.columns if c not in ['RecordID', 'Season']]

has_seed = train['Overall Seed'].notna()
X_train  = train_feat[has_seed][FEATURE_COLS].values
y_train  = train[has_seed]['Overall Seed'].values
X_test   = test_feat[FEATURE_COLS].values
X_live   = live_feat[FEATURE_COLS].values

print(f"Tournament training samples: {len(X_train)} | Features: {len(FEATURE_COLS)}")

# 3. MULTI-SEED OOF AVERAGING
N_FOLDS = 5
SEEDS   = [42, 7, 13, 99, 2025]

accumulated_test = np.zeros(len(X_test))
accumulated_live = np.zeros(len(X_live))
n_models = 0

for seed in SEEDS:
    kf       = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    seed_oof = np.zeros(len(X_train))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        m = GradientBoostingRegressor(
            n_estimators=600, max_depth=3, learning_rate=0.04,
            subsample=0.8, min_samples_leaf=3, random_state=seed
        )
        m.fit(X_train[tr_idx], y_train[tr_idx])

        seed_oof[val_idx]  = m.predict(X_train[val_idx])
        accumulated_test  += m.predict(X_test)
        accumulated_live  += m.predict(X_live)
        n_models          += 1

    seed_rmse = np.sqrt(np.mean((seed_oof - y_train)**2))
    print(f"  Seed {seed:4d} | OOF RMSE: {seed_rmse:.4f}")

final_test_preds = accumulated_test / n_models
final_live_preds = accumulated_live / n_models

print(f"\nTotal models averaged: {n_models} ({len(SEEDS)} seeds × {N_FOLDS} folds)")

# 4. RANK-MATCH SEED ASSIGNMENT
test_feat         = test_feat.copy()
test_feat['pred'] = final_test_preds

ALL_SEEDS     = set(range(1, 69))
train_tourney = train[train['Overall Seed'].notna()][['Season', 'Overall Seed']]
submission    = template.set_index('RecordID').copy()

print("\n── Historical Seed Assignment ──")
for season in sorted(test_feat['Season'].unique()):
    taken_seeds = set(train_tourney[train_tourney['Season']==season]['Overall Seed'].astype(int))
    avail_seeds = sorted(ALL_SEEDS - taken_seeds)

    mask      = (test_feat['Season']==season) & (test_feat['in_tournament']==1)
    season_df = test_feat[mask].copy()

    if len(season_df) == 0:
        continue

    if len(avail_seeds) == len(season_df):
        ranked = season_df.sort_values('pred')
        for i, (_, row) in enumerate(ranked.iterrows()):
            if row['RecordID'] in submission.index:
                submission.loc[row['RecordID'], 'Overall Seed'] = float(avail_seeds[i])
        print(f"  {season}: assigned {len(avail_seeds)} seeds")
    else:
        print(f"  {season}: WARNING size mismatch ({len(avail_seeds)} avail vs {len(season_df)} teams)")
        for _, row in season_df.iterrows():
            if row['RecordID'] in submission.index:
                pred = float(np.clip(round(row['pred']), 1, 68))
                submission.loc[row['RecordID'], 'Overall Seed'] = pred

for rid in test_feat[test_feat['in_tournament']==0]['RecordID']:
    if rid in submission.index:
        submission.loc[rid, 'Overall Seed'] = np.nan

submission = submission.reset_index()
submission['Overall Seed'] = submission['Overall Seed'].fillna(0)
submission.to_csv('submission_final.csv', index=False)

print(f"\nSaved submission_final.csv")
print(f"Seeds assigned: {(submission['Overall Seed'] > 0).sum()} | "
      f"Non-tournament (0): {(submission['Overall Seed'] == 0).sum()}")