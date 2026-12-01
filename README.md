# Employee Sentiment & Flight Risk Analysis Pipeline
### Final LLM & Applied Machine Learning Assessment
**Author:** Praise Adegoju Oluwatomi  
**Submission Contact:** jbirch@glynac.ai | Manager: Aman  
**Date:** December 2026  

---

## 1. Project Overview & Architecture
This repository implements an enterprise Natural Language Processing (NLP) and predictive regression pipeline to analyze 2,191 organizational emails across a 24-month operational horizon (January 2010 to December 2011).

The pipeline addresses six core organizational questions:
1. **Automated Sentiment Classification:** Polarity labeling (Positive, Negative, Neutral) using TextBlob and VADER.
2. **Exploratory Data Analysis (EDA):** Quantifying message volume, character/word distributions, and monthly trends.
3. **Monthly Sentiment Scoring:** Aggregating temporal sentiment scores for each employee.
4. **Employee Ranking Matrix:** Evaluating overall morale, net sentiment, and positivity ratios.
5. **Flight Risk Detection:** Operationalizing the rule:
   `Flight Risk == True if Negative Emails sent in a single month >= 4`
6. **Predictive Trend Modeling:** Fitting Ordinary Least Squares (OLS) Linear Regression ($y = mx + c$) models to evaluate sentiment velocity and forecast Q1 2012 morale.

---

## 2. Directory Structure
```text
Praise_Adegoju_AI-project-submission/
├── Employee_Sentiment_Flight_Risk_Analysis.ipynb  # Primary annotated Jupyter Notebook
├── sentiment_pipeline.py                         # Standalone executable CLI pipeline
├── requirements.txt                              # Python environment dependencies
├── .env.example                                  # Environment template
├── README.md                                     # Full technical and business documentation
├── data/
│   ├── test.csv                                  # Original input dataset (2,191 emails)
│   └── labeled_employee_sentiment.csv            # Fully labeled output dataset
├── outputs/
│   ├── employee_overall_rankings.csv             # Ranked employee morale matrix
│   ├── flight_risk_incidents.csv                 # Detailed audit of all 13 flight risk events
│   └── linear_regression_employee_trends.csv     # Slopes, intercepts, and Q1 2012 forecasts
└── visualizations/
    ├── 01_overall_sentiment_distribution.png     # Distribution and pie charts
    ├── 02_monthly_sentiment_volume_trend.png     # 24-month stacked sentiment timeline
    ├── 03_employee_sentiment_ranking.png         # Mean polarity bar chart
    ├── 04_flight_risk_heatmap.png                # Heatmap of negative email counts
    └── 05_sentiment_trajectory_linear_regression.png # 10-panel linear regression fit & forecast
```

---

## 3. Installation & Quick Start

### Prerequisites
* Python 3.10, 3.11, or 3.13
* Virtual environment (recommended)

### Setup Instructions
```bash
# 1. Clone the repository
git clone https://github.com/OvoPraise/employee-sentiment-flight-risk.git
cd employee-sentiment-flight-risk

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download required NLTK lexicon (automated in script)
python -c "import nltk; nltk.download('vader_lexicon')"

# 5. Run the complete pipeline
python sentiment_pipeline.py
```

To run the interactive notebook:
```bash
jupyter notebook Employee_Sentiment_Flight_Risk_Analysis.ipynb
```

---

## 4. Key Empirical Findings

### A. Flight Risk Analysis (Rule: >= 4 Negative Emails in a Month)
Across 2,191 messages, **13 distinct flight risk incidents** were identified across 7 unique employees:
* **Lydia Delgado:** Triggered 3 flight risk alerts (Feb 2011: 4 emails, May 2011: 4 emails, Dec 2011: 6 emails). High urgency for retention intervention.
* **Johnny Palmer:** Triggered 2 alerts (Feb 2010: 5 emails, Feb 2011: 4 emails).
* **Bobette Riner:** Triggered 2 alerts (Nov 2010: 6 emails, Jul 2011: 5 emails).
* **Rhonda Denton:** Triggered 2 alerts (Nov 2010: 4 emails, Jun 2011: 4 emails).
* **Sally Beck:** Triggered 2 alerts (Jul 2010: 4 emails, Mar 2011: 5 emails).
* **John Arnold:** Triggered 1 alert (Jun 2010: 4 emails).
* **Eric Bass:** Triggered 1 alert (Sep 2010: 4 emails).

### B. Linear Regression Trajectory Analysis ($y = mx + c$)
* **Deteriorating Morale:** **Don Baughman** (slope $m = -0.00157$) and **Patti Thompson** (slope $m = -0.00141$) exhibit persistent negative sentiment trajectories.
* **Improving Morale:** **Kayne Coulter** (slope $m = +0.00642$) and **Sally Beck** (slope $m = +0.00596$) show strong positive sentiment acceleration.

---

## 5. Contact & Submission Details
* **Candidate:** Praise Adegoju Oluwatomi
* **Email:** ovopraise05@gmail.com
* **Portfolio:** ovopraise.framer.ai
* **Submission Recipient:** jbirch@glynac.ai
* **Teams / Management:** Aman (@Aman)
