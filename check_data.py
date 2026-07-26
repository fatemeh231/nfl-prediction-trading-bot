import pandas as pd
import os

# Force the script to look in the correct folder
base_dir = r"C:\Users\fatemeh\OneDrive\Desktop\codes_tutorial_uni\nfl-2026-2027"
os.chdir(base_dir)
print(f"📂 Current Working Directory: {os.getcwd()}")
print("="*60)

# --- 1. CHECK THE MAIN COMBINED SCORES FILE ---
print("\n📁 1. MAIN SCORES: 2010-2025_scores.csv")
try:
    df = pd.read_csv('2010-2025_scores.csv', nrows=3)
    print(f"   ✅ Columns ({len(df.columns)} total):")
    print(f"   {df.columns.tolist()}")
    print("\n   First 3 rows:")
    print(df.to_string())
except Exception as e:
    print(f"   ❌ Error: {e}")

# --- 2. CHECK THE ROOT PLAY-BY-PLAY FILE (2010) ---
print("\n" + "="*60)
print("\n📁 2. ROOT PLAYS: 2010_plays.csv")
try:
    df = pd.read_csv('2010_plays.csv', nrows=3)
    print(f"   ✅ Columns ({len(df.columns)} total):")
    print(f"   {df.columns.tolist()}")
    print("\n   First 3 rows:")
    print(df.to_string())
except Exception as e:
    print(f"   ❌ Error: {e}")

# --- 3. CHECK THE PER-SEASON SCORES FILE (2010) ---
print("\n" + "="*60)
print("\n📁 3. PER-SEASON SCORES: Season_Scores/2010_scores.csv")
try:
    df = pd.read_csv('Season_Scores/2010_scores.csv', nrows=3)
    print(f"   ✅ Columns ({len(df.columns)} total):")
    print(f"   {df.columns.tolist()}")
    print("\n   First 3 rows:")
    print(df.to_string())
except Exception as e:
    print(f"   ❌ Error: {e}")

# --- 4. CHECK A SPECIFIC PLAY FILE FROM THE SUBFOLDER (to see if they are different) ---
print("\n" + "="*60)
print("\n📁 4. WEEKLY PLAYS: Season_plays/2010_plays_by_week/2010_WEEK 1_plays.csv")
try:
    file_path = r"Season_plays\2010_plays_by_week\2010_WEEK 1_plays.csv"
    df = pd.read_csv(file_path, nrows=3)
    print(f"   ✅ Columns ({len(df.columns)} total):")
    print(f"   {df.columns.tolist()}")
    print("\n   First 3 rows:")
    print(df.to_string())
except Exception as e:
    print(f"   ❌ Error: {e}")

print("\n" + "="*60)
print("✅ Inspection complete. Copy ALL the output above and paste it here.")