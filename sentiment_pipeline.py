import os
import re
import json
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Output directory
BASE_DIR = "/home/user/assessment"
VIZ_DIR = os.path.join(BASE_DIR, "visualizations")
os.makedirs(VIZ_DIR, exist_ok=True)

# 1. Load Data
input_path = "/home/user/uploads/test(in).csv"
df = pd.read_csv(input_path)
print(f"Loaded {len(df)} records from {input_path}")

# Preprocessing
df['Subject'] = df['Subject'].fillna('')
df['body'] = df['body'].fillna('')
df['full_text'] = df['Subject'] + ". " + df['body']
df['datetime'] = pd.to_datetime(df['date'])
df['year_month'] = df['datetime'].dt.to_period('M').astype(str)
df['char_length'] = df['full_text'].apply(len)
df['word_count'] = df['full_text'].apply(lambda x: len(x.split()))

# 2. Sentiment Labeling Engine (TextBlob + VADER)
sia = SentimentIntensityAnalyzer()

def analyze_sentiment(text):
    text_clean = str(text).strip()
    blob = TextBlob(text_clean)
    pol = blob.sentiment.polarity
    subj = blob.sentiment.subjectivity
    
    # Thresholding: Polarity > 0.05 -> Positive, < -0.05 -> Negative, else Neutral
    if pol > 0.05:
        label = 'Positive'
    elif pol < -0.05:
        label = 'Negative'
    else:
        label = 'Neutral'
        
    vader_comp = sia.polarity_scores(text_clean)['compound']
    return pd.Series([pol, subj, label, vader_comp])

print("Running NLP Sentiment Analysis...")
df[['polarity', 'subjectivity', 'sentiment', 'vader_compound']] = df['full_text'].apply(analyze_sentiment)

print("\nSentiment Label Distribution:")
print(df['sentiment'].value_counts())

# Save Labeled Dataset
labeled_csv_path = os.path.join(BASE_DIR, "labeled_employee_sentiment.csv")
df.to_csv(labeled_csv_path, index=False)
print(f"Saved labeled dataset to {labeled_csv_path}")

# 3. Exploratory Data Analysis & Visualizations
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
colors_palette = {'Positive': '#10B981', 'Neutral': '#64748B', 'Negative': '#EF4444'}

# Viz 1: Sentiment Distribution (Donut & Count)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.countplot(data=df, x='sentiment', order=['Positive', 'Neutral', 'Negative'], palette=colors_palette, ax=ax[0])
ax[0].set_title("Message Volume by Sentiment Class", fontsize=12, fontweight='bold', pad=10)
ax[0].set_ylabel("Message Count", fontsize=10)
ax[0].set_xlabel("Sentiment Category", fontsize=10)
for p in ax[0].patches:
    ax[0].annotate(f"{int(p.get_height()):,}\n({p.get_height()/len(df)*100:.1f}%)", 
                   (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                   ha='center', va='center', color='white', fontweight='bold', fontsize=10)

sent_counts = df['sentiment'].value_counts()[['Positive', 'Neutral', 'Negative']]
ax[1].pie(sent_counts, labels=sent_counts.index, colors=[colors_palette[k] for k in sent_counts.index],
          autopct='%1.1f%%', startangle=140, explode=(0.04, 0.04, 0.08), textprops={'fontweight': 'bold'})
centre_circle = plt.Circle((0,0), 0.65, fc='white')
ax[1].add_artist(centre_circle)
ax[1].set_title("Overall Sentiment Proportion (n = 2,191)", fontsize=12, fontweight='bold', pad=10)

plt.tight_layout()
fig.savefig(os.path.join(VIZ_DIR, "01_overall_sentiment_distribution.png"), dpi=300)
plt.close(fig)

# Viz 2: Monthly Timeline of Sentiments
monthly_volume = df.groupby(['year_month', 'sentiment']).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(15, 6))
monthly_volume[['Positive', 'Neutral', 'Negative']].plot(kind='bar', stacked=True, color=[colors_palette[c] for c in ['Positive', 'Neutral', 'Negative']], ax=ax, width=0.8)
ax.set_title("Monthly Sentiment Volume Trajectory (Jan 2010 - Dec 2011)", fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel("Month (Year-Month)", fontsize=11)
ax.set_ylabel("Total Number of Emails", fontsize=11)
ax.legend(title="Sentiment Category", frameon=True)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
fig.savefig(os.path.join(VIZ_DIR, "02_monthly_sentiment_volume_trend.png"), dpi=300)
plt.close(fig)

# Viz 3: Employee Sentiment Profiles
emp_summary = df.groupby('from').agg(
    total_emails=('polarity', 'count'),
    mean_polarity=('polarity', 'mean'),
    positive_count=('sentiment', lambda x: (x == 'Positive').sum()),
    negative_count=('sentiment', lambda x: (x == 'Negative').sum()),
    neutral_count=('sentiment', lambda x: (x == 'Neutral').sum()),
).reset_index()

emp_summary['net_sentiment'] = (emp_summary['positive_count'] - emp_summary['negative_count']) / emp_summary['total_emails']
emp_summary['pct_positive'] = (emp_summary['positive_count'] / emp_summary['total_emails']) * 100
emp_summary['pct_negative'] = (emp_summary['negative_count'] / emp_summary['total_emails']) * 100
emp_summary['pct_neutral'] = (emp_summary['neutral_count'] / emp_summary['total_emails']) * 100
emp_summary = emp_summary.sort_values(by='mean_polarity', ascending=False).reset_index(drop=True)
emp_summary['rank_mean_polarity'] = range(1, len(emp_summary) + 1)

# Save Rankings
rankings_csv_path = os.path.join(BASE_DIR, "employee_overall_rankings.csv")
emp_summary.to_csv(rankings_csv_path, index=False)

fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(data=emp_summary, y='from', x='mean_polarity', palette='Blues_r', ax=ax)
ax.set_title("Employee Overall Ranking by Mean Sentiment Polarity", fontsize=12, fontweight='bold', pad=10)
ax.set_xlabel("Mean TextBlob Polarity (-1.0 to +1.0)", fontsize=10)
ax.set_ylabel("Employee Email Address", fontsize=10)
for p in ax.patches:
    ax.annotate(f"{p.get_width():.3f}", (p.get_width() + 0.005, p.get_y() + p.get_height() / 2.),
                va='center', fontsize=9, fontweight='bold', color='#1E293B')
plt.tight_layout()
fig.savefig(os.path.join(VIZ_DIR, "03_employee_sentiment_ranking.png"), dpi=300)
plt.close(fig)

# 4. Flight Risk Identification (Exact Rule: >= 4 negative emails in a given month)
monthly_neg = df[df['sentiment'] == 'Negative'].groupby(['from', 'year_month']).size().reset_index(name='negative_emails')
flight_risks = monthly_neg[monthly_neg['negative_emails'] >= 4].sort_values(by=['year_month', 'negative_emails'], ascending=[True, False]).reset_index(drop=True)

# Add context
emp_month_totals = df.groupby(['from', 'year_month']).size().reset_index(name='total_emails_month')
flight_risks = flight_risks.merge(emp_month_totals, on=['from', 'year_month'], how='left')
flight_risks['negative_share_pct'] = (flight_risks['negative_emails'] / flight_risks['total_emails_month'] * 100).round(1)

flight_risk_csv_path = os.path.join(BASE_DIR, "flight_risk_incidents.csv")
flight_risks.to_csv(flight_risk_csv_path, index=False)
print(f"\nIdentified {len(flight_risks)} Flight Risk Incidents:")
print(flight_risks)

# Viz 4: Flight Risk Heatmap
pivot_neg = df[df['sentiment'] == 'Negative'].pivot_table(index='from', columns='year_month', values='sentiment', aggfunc='count', fill_value=0)
all_months = sorted(df['year_month'].unique())
for m in all_months:
    if m not in pivot_neg.columns:
        pivot_neg[m] = 0
pivot_neg = pivot_neg[all_months]

fig, ax = plt.subplots(figsize=(16, 7))
sns.heatmap(pivot_neg, cmap='YlOrRd', annot=True, fmt='d', linewidths=0.5, cbar_kws={'label': 'Negative Email Count'}, ax=ax)
ax.set_title("Employee Monthly Negative Email Heatmap (Cells >= 4 Indicate Flight Risk)", fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel("Month", fontsize=11)
ax.set_ylabel("Employee Email", fontsize=11)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
fig.savefig(os.path.join(VIZ_DIR, "04_flight_risk_heatmap.png"), dpi=300)
plt.close(fig)

# 5. Predictive Modeling (Linear Regression y = mx + c)
month_map = {m: i for i, m in enumerate(all_months)}
df['time_idx'] = df['year_month'].map(month_map)

# Per-employee linear regression
regression_results = []
fig, axes = plt.subplots(5, 2, figsize=(16, 18), sharex=True, sharey=True)
axes = axes.flatten()

for idx, (emp, group) in enumerate(df.groupby('from')):
    emp_monthly = group.groupby('time_idx')['polarity'].mean().reset_index()
    X = emp_monthly[['time_idx']].values
    y = emp_monthly['polarity'].values
    
    lr = LinearRegression().fit(X, y)
    slope = lr.coef_[0]
    intercept = lr.intercept_
    r2 = r2_score(y, lr.predict(X))
    
    # Forecast next 3 months (t=24, 25, 26 -> Jan, Feb, Mar 2012)
    future_X = np.array([[24], [25], [26]])
    future_preds = lr.predict(future_X)
    
    direction = "Deteriorating (Morale Declining)" if slope < -0.001 else ("Improving (Morale Rising)" if slope > 0.001 else "Stable")
    
    regression_results.append({
        'from': emp,
        'slope_m': slope,
        'intercept_c': intercept,
        'r2_score': r2,
        'trend_status': direction,
        'forecast_m24_jan2012': future_preds[0],
        'forecast_m25_feb2012': future_preds[1],
        'forecast_m26_mar2012': future_preds[2]
    })
    
    # Plot on subplot
    ax = axes[idx]
    ax.scatter(X, y, color='#0284C7', alpha=0.7, label='Actual Monthly Mean')
    ax.plot(X, lr.predict(X), color='#DC2626' if slope < 0 else '#16A34A', linewidth=2, label=f'Fit: y={slope:.4f}x+{intercept:.2f}')
    ax.plot(future_X, future_preds, 'r--', alpha=0.7, label='Q1 2012 Forecast')
    ax.set_title(f"{emp.split('@')[0]} ({direction})", fontsize=10, fontweight='bold')
    ax.set_ylim(-0.1, 0.4)
    if idx % 2 == 0:
        ax.set_ylabel("Mean Polarity", fontsize=9)
    if idx >= 8:
        ax.set_xlabel("Month Index (0 = Jan 2010)", fontsize=9)
    ax.legend(fontsize=7, loc='upper left')

plt.tight_layout()
fig.savefig(os.path.join(VIZ_DIR, "05_sentiment_trajectory_linear_regression.png"), dpi=300)
plt.close(fig)

reg_df = pd.DataFrame(regression_results).sort_values(by='slope_m')
reg_csv_path = os.path.join(BASE_DIR, "linear_regression_employee_trends.csv")
reg_df.to_csv(reg_csv_path, index=False)

print("\nLinear Regression Trajectory Results:")
print(reg_df[['from', 'slope_m', 'trend_status', 'forecast_m24_jan2012']])

print("\nAll pipeline tasks executed successfully!")
