import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
import os
import warnings
warnings.filterwarnings('ignore')

base_dir = r"C:\Users\fatemeh\OneDrive\Desktop\codes_tutorial_uni\nfl-2026-2027"
os.chdir(base_dir)
print(f"📂 Working Directory: {os.getcwd()}")

# --- TEAM NAME MAPPING ---
team_name_map = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LAR", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
    "St. Louis Rams": "LAR", "San Diego Chargers": "LAC", "Oakland Raiders": "LV"
}
def map_team(name):
    if pd.isna(name): return None
    if name in team_name_map: return team_name_map[name]
    for full, abbr in team_name_map.items():
        if full in name or name in full: return abbr
    return name

def week_to_number(week_str):
    if pd.isna(week_str): return 99
    week_str = str(week_str).upper()
    if 'PRESEASON' in week_str:
        try: return 0 - int(week_str.split('WEEK')[1].strip())
        except: return 0
    if 'HALL OF FAME' in week_str: return -5
    if 'WILD CARD' in week_str: return 20
    if 'DIVISIONAL' in week_str: return 21
    if 'CONFERENCE CHAMPIONSHIPS' in week_str: return 22
    if 'SUPER BOWL' in week_str: return 23
    if 'PRO BOWL' in week_str: return 99
    try: return int(week_str.split('WEEK')[1].strip())
    except: return 99

def extract_yards(desc):
    if pd.isna(desc): return 0
    match = re.search(r'for\s+(\d+)\s+yards?', desc)
    if match: return int(match.group(1))
    match = re.search(r'(\d+)\s+yard\s+', desc)
    if match: return int(match.group(1))
    return 0

# --- FUNCTION TO EXTRACT PER-GAME TEAM STATS (FROM PLAY-BY-PLAY) ---
def extract_game_stats(plays_df):
    """Return a DataFrame with one row per team per game, containing game-level stats."""
    plays_df['team_abbr'] = plays_df['TeamWithPossession'].apply(map_team)
    plays_df = plays_df.dropna(subset=['team_abbr'])
    grouped = plays_df.groupby(['Season', 'Week', 'team_abbr'])
    records = []
    for (season, week, team), group in grouped:
        if not team: continue
        total_plays = len(group)
        turnovers = group[group['PlayOutcome'].str.contains('INTERCEPTION|FUMBLE', na=False, case=False)].shape[0]
        red_zone_mask = group['PlayStart'].str.contains('RED ZONE', na=False, case=False)
        red_zone_attempts = red_zone_mask.sum()
        red_zone_scores = group[red_zone_mask & (group['IsScoringPlay'] == True)].shape[0]
        red_zone_eff = red_zone_scores / red_zone_attempts if red_zone_attempts > 0 else 0
        scoring_drives = group[group['IsScoringDrive'] == True]['DriveNumber'].nunique()
        total_drives = group['DriveNumber'].nunique()
        drive_score_rate = scoring_drives / total_drives if total_drives > 0 else 0
        group['yards'] = group['PlayDescription'].apply(extract_yards)
        avg_yards = group['yards'].mean()
        records.append({
            'Season': int(season),
            'Week': str(week),
            'team': team,
            'turnovers': turnovers,
            'red_zone_eff': red_zone_eff,
            'drive_score_rate': drive_score_rate,
            'avg_yards': avg_yards,
            'plays_run': total_plays
        })
    return pd.DataFrame(records)

# --- LOAD SCORES ---
print("\n1. Loading scores...")
scores = pd.read_csv('2010-2025_scores.csv')
scores['home_team_won'] = (scores['HomeScore'] > scores['AwayScore']).astype(int)
scores['Week'] = scores['Week'].astype(str)
scores['Season'] = scores['Season'].astype(int)
scores['week_num'] = scores['Week'].apply(week_to_number)
print(f"   Loaded {len(scores)} games")

# --- PROCESS ALL PLAYS TO GET PER-GAME TEAM STATS ---
print("\n2. Extracting game-level team stats from play-by-play...")
all_game_stats = []
for year in range(2010, 2026):
    file_name = f'{year}_plays.csv'
    if not os.path.exists(file_name): continue
    print(f"   Processing {year}...", end=' ')
    try:
        cols = ['Season', 'Week', 'TeamWithPossession', 'PlayOutcome', 'PlayStart',
                'IsScoringPlay', 'IsScoringDrive', 'DriveNumber', 'PlayDescription']
        plays = pd.read_csv(file_name, usecols=cols, low_memory=False)
        plays['Season'] = plays['Season'].astype(int)
        plays['Week'] = plays['Week'].astype(str)
        stats = extract_game_stats(plays)
        all_game_stats.append(stats)
        print(f"✅ {len(stats)} team-games")
    except Exception as e:
        print(f"❌ Error: {e}")

team_game_stats = pd.concat(all_game_stats, ignore_index=True)
print(f"   Total team-game stats: {len(team_game_stats)}")

# --- COMPUTE ROLLING AVERAGES (PAST 3 GAMES) FOR EACH TEAM ---
print("\n3. Computing rolling averages (last 3 games, excluding current)...")
team_game_stats['week_num'] = team_game_stats['Week'].apply(week_to_number)
team_game_stats = team_game_stats.sort_values(['team', 'Season', 'week_num'])

# For each team, compute rolling mean of each stat over last 3 games (shifted by 1 to exclude current)
def rolling_features(group):
    group = group.sort_values('week_num')
    for col in ['turnovers', 'red_zone_eff', 'drive_score_rate', 'avg_yards', 'plays_run']:
        group[f'rolling_{col}'] = group[col].shift(1).rolling(3, min_periods=1).mean()
    return group

team_game_stats = team_game_stats.groupby('team', group_keys=False).apply(rolling_features)

# Keep only the rolling features and the identifiers
rolling_cols = ['Season', 'Week', 'team', 'week_num',
                'rolling_turnovers', 'rolling_red_zone_eff', 'rolling_drive_score_rate',
                'rolling_avg_yards', 'rolling_plays_run']
team_rolling = team_game_stats[rolling_cols].copy()
team_rolling = team_rolling.rename(columns={
    'team': 'Team',
    'rolling_turnovers': 'turnovers_avg_3',
    'rolling_red_zone_eff': 'red_zone_eff_avg_3',
    'rolling_drive_score_rate': 'drive_score_rate_avg_3',
    'rolling_avg_yards': 'avg_yards_avg_3',
    'rolling_plays_run': 'plays_run_avg_3'
})

# --- MERGE ROLLING STATS TO SCORES (HOME AND AWAY SEPARATELY) ---
print("\n4. Merging rolling stats to scores...")
home_rolling = team_rolling.rename(columns={
    'Team': 'HomeTeam',
    'turnovers_avg_3': 'home_turnovers_avg',
    'red_zone_eff_avg_3': 'home_red_zone_eff_avg',
    'drive_score_rate_avg_3': 'home_drive_score_rate_avg',
    'avg_yards_avg_3': 'home_avg_yards_avg',
    'plays_run_avg_3': 'home_plays_run_avg'
})
away_rolling = team_rolling.rename(columns={
    'Team': 'AwayTeam',
    'turnovers_avg_3': 'away_turnovers_avg',
    'red_zone_eff_avg_3': 'away_red_zone_eff_avg',
    'drive_score_rate_avg_3': 'away_drive_score_rate_avg',
    'avg_yards_avg_3': 'away_avg_yards_avg',
    'plays_run_avg_3': 'away_plays_run_avg'
})

merged = scores.merge(home_rolling, on=['Season', 'Week', 'HomeTeam'], how='inner')
merged = merged.merge(away_rolling, on=['Season', 'Week', 'AwayTeam'], how='inner')
print(f"   Merged games with rolling stats: {len(merged)}")

if len(merged) == 0:
    print("❌ No matches. Check team abbreviations.")
    exit()

# --- ADD WIN PERCENTAGE ROLLING (also based on past games) ---
print("\n5. Adding rolling win percentages (last 3 games, excluding current)...")
# Build team game outcomes
team_outcomes = []
for team in merged['HomeTeam'].unique():
    df = merged[merged['HomeTeam'] == team][['Season', 'week_num', 'home_team_won']].copy()
    df['team'] = team
    df['won'] = df['home_team_won']
    team_outcomes.append(df)
for team in merged['AwayTeam'].unique():
    df = merged[merged['AwayTeam'] == team][['Season', 'week_num', 'home_team_won']].copy()
    df['team'] = team
    df['won'] = 1 - df['home_team_won']
    team_outcomes.append(df)

outcomes_df = pd.concat(team_outcomes, ignore_index=True).sort_values(['team', 'Season', 'week_num'])
outcomes_df['win_pct_last_3'] = outcomes_df.groupby('team')['won'].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean()
)
outcomes_df['win_pct_last_5'] = outcomes_df.groupby('team')['won'].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean()
)

# Merge back
home_win = outcomes_df[['Season', 'week_num', 'team', 'win_pct_last_3', 'win_pct_last_5']].rename(
    columns={'team': 'HomeTeam', 'win_pct_last_3': 'home_win_pct_last_3', 'win_pct_last_5': 'home_win_pct_last_5'}
)
away_win = outcomes_df[['Season', 'week_num', 'team', 'win_pct_last_3', 'win_pct_last_5']].rename(
    columns={'team': 'AwayTeam', 'win_pct_last_3': 'away_win_pct_last_3', 'win_pct_last_5': 'away_win_pct_last_5'}
)
merged = merged.merge(home_win, on=['Season', 'week_num', 'HomeTeam'], how='left')
merged = merged.merge(away_win, on=['Season', 'week_num', 'AwayTeam'], how='left')
merged.fillna(0.5, inplace=True)

# --- SELECT FEATURES ---
feature_cols = [
    'home_win_pct_last_3', 'away_win_pct_last_3',
    'home_win_pct_last_5', 'away_win_pct_last_5',
    'home_turnovers_avg', 'away_turnovers_avg',
    'home_red_zone_eff_avg', 'away_red_zone_eff_avg',
    'home_drive_score_rate_avg', 'away_drive_score_rate_avg',
    'home_avg_yards_avg', 'away_avg_yards_avg',
    'home_plays_run_avg', 'away_plays_run_avg'
]

X = merged[feature_cols]
y = merged['home_team_won']

# Train/Test split
train_mask = merged['Season'] <= 2022
test_mask = merged['Season'] >= 2023
X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]
print(f"\n6. Training set: {len(X_train)} games, Test set: {len(X_test)} games")

# --- TRAIN MODEL ---
print("\n7. Training Random Forest...")
model = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_split=8, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]
accuracy = accuracy_score(y_test, y_pred)
logloss = log_loss(y_test, y_pred_proba)

print(f"\n📊 RESULTS:")
print(f"   Accuracy: {accuracy:.2%}")
print(f"   Log Loss: {logloss:.4f}")

importance = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
print("\n📈 Top 10 Features:")
print(importance.head(10).to_string(index=False))

# --- BACKTEST (Threshold 60%) ---
print("\n💡 BACKTEST (Threshold 60%):")
test_data = merged[test_mask].copy()
test_data['model_prob'] = y_pred_proba
test_data['buy_signal'] = test_data['model_prob'] > 0.60
test_data['correct'] = test_data['home_team_won'] == 1
signal_games = test_data[test_data['buy_signal']]

if len(signal_games) > 0:
    win_rate = signal_games['correct'].mean()
    total = len(signal_games)
    net = signal_games['correct'].sum() - (total - signal_games['correct'].sum())
    print(f"   Signals: {total}, Win Rate: {win_rate:.2%}")
    print(f"   Net Profit ($100/bet): ${net*100:.2f}, ROI: {net/total:.2%}")
else:
    print("   No signals found.")

print("\n✅ Done!")