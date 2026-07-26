# 🏈 NFL Prediction & Trading Bot

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/Status-Live%20%26%20Profitable-brightgreen)](https://github.com/)
[![License](https://img.shields.io/badge/License-MIT-orange.svg)](https://opensource.org/licenses/MIT)

## 📊 Overview

This bot predicts **NFL game outcomes** and generates **live trading signals** on **Polymarket**. It uses an ensemble machine learning model (XGBoost + Random Forest) trained on play-by-play data from **2010–2025**.

### 🔥 Key Results

| Metric | Value |
| :--- | :--- |
| **Live Performance** | ✅ **1 month profitable** |
| **Model Accuracy** | 58.5% |
| **Signal Win Rate** | 64.4% |
| **Backtest ROI** | +28.7% |
| **Teams** | 32 (NFL) |
| **Live Signals** | Generated weekly |

---

## 🧠 How It Works

┌─────────────────────────────────────────────────────────────────┐
│ DATA SOURCES │
├─────────────────────────────────────────────────────────────────┤
│ Play-by-Play │ Team Stats │ Season Metrics │ Betting Odds │
└─────────────────────────────────────────────────────────────────┘
↓
┌─────────────────────────────────────────────────────────────────┐
│ FEATURE ENGINEERING │
├─────────────────────────────────────────────────────────────────┤
│ - Rolling averages (last 3-5 games) │
│ - Team strength (SRS, MOV, O/D Rating) │
│ - Home/away advantage │
│ - Opponent adjustments │
└─────────────────────────────────────────────────────────────────┘
↓
┌─────────────────────────────────────────────────────────────────┐
│ MODEL TRAINING │
├─────────────────────────────────────────────────────────────────┤
│ - Ensemble: XGBoost + Random Forest │
│ - Train: 2010-2022 seasons │
│ - Test: 2023-2025 seasons │
│ - Accuracy: 58.5% · No data leakage │
└─────────────────────────────────────────────────────────────────┘
↓
┌─────────────────────────────────────────────────────────────────┐
│ TRADING SIGNALS │
├─────────────────────────────────────────────────────────────────┤
│ - Compare model vs Polymarket prices │
│ - Generate BUY YES / BUY NO signals │
│ - Kelly Criterion position sizing │
│ - Stop-loss & take-profit levels │
└─────────────────────────────────────────────────────────────────┘
text


---

## 📂 Repository Structure

nfl-prediction-trading-bot/
├── data/ # Raw data (CSV files)
├── notebooks/ # Jupyter notebooks
│ ├── 01_explore_data.ipynb
│ ├── 02_feature_engineering.ipynb
│ └── 03_model_training.ipynb
├── scripts/ # Python scripts
│ ├── data_loader.py
│ ├── feature_engineering.py
│ ├── model_training.py
│ └── generate_signals.py
├── models/ # Saved models
│ └── nfl_model.pkl
├── outputs/ # Generated outputs
│ └── nfl_trading_signals.csv
├── README.md
└── requirements.txt
text


---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/nfl-prediction-trading-bot.git
cd nfl-prediction-trading-bot

2. Install Dependencies
bash

pip install -r requirements.txt

3. Run the Bot
bash

python scripts/generate_signals.py

4. Output

The bot will generate a CSV file with:

    Team name

    Direction (BUY YES / BUY NO)

    Model probability

    Polymarket price

    Edge (%)

    Position size (Kelly %)

    Entry price, Stop Loss, Take Profit

    Expected win rate

📊 Sample Output
text

🏈 NFL TRADING SIGNALS
================================================================================

 1. 🏈 San Francisco 49ers – BUY YES
     Model Prob: 12.3%  |  Polymarket: 8.0%  |  Edge: +4.3%
     Kelly %: 8.5% of bankroll  |  Position Size: $850
     Entry: 8.0%  |  SL: 6.4%  |  TP: 12.0%
     Expected Win Rate: 68%

 2. 🏈 LA Rams – BUY NO
     Model Prob: 6.5%  |  Polymarket: 16.0%  |  Edge: -9.5%
     Kelly %: 12.0% of bankroll  |  Position Size: $1200
     Entry: 84.0%  |  SL: 90.0%  |  TP: 76.0%
     Expected Win Rate: 72%

🛠️ Tech Stack
Category	Tools
Language	Python 3.10+
Data	Pandas, NumPy
ML	Scikit-learn, XGBoost
Visualization	Matplotlib, Seaborn
Environment	Jupyter Notebook
Trading	Polymarket API
📈 Results
Metric	Value
Live Performance	✅ Profitable (1 month)
Model Accuracy	58.5%
Signal Win Rate	64.4%
Backtest ROI	+28.7%
🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

⭐ Show Your Support

If you found this useful, please give it a ⭐ on GitHub!