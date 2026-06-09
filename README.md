# Modeling Movie Revenue & Rating Correlation using Multivariate Linear Regression (OLS)

A data-driven economic study on modeling global box office revenue and rating correlations using Ordinary Least Squares (OLS) regression. Developed as a statistical math project under the **Amrita School of Computing**, this project implements advanced feature engineering, logarithmic transformations, and Bayesian rating models to predict movie revenues and validate generalizability across different streaming/theatrical databases.

---

## 📌 Project Overview

Predicting box office revenue is one of the most volatile problems in the entertainment industry. Movie revenues follow a **Power Law distribution** rather than a normal curve—where a few blockbuster outliers make up the vast majority of global profits. 

This project addresses these statistical anomalies by applying rigorous mathematical transformations to raw metadata from **The Movie Database (TMDB)** and validating the resulting model on a blind test set from the **Internet Movie Database (IMDB)** to evaluate cross-platform generalizability.

### Key Objectives
* 📈 **Build an OLS Multivariate Regression Model** that maps budget, quality, and engagement indicators to global gross earnings.
* 📐 **Normalize Power Law Distributions** via log-log transformations to satisfy Gauss-Markov assumptions.
* 🧠 **Mitigate Small-Sample Bias** in audience ratings using a **Bayesian Shrinkage Estimator** (Weighted Rating).
* 🔄 **Perform Cross-Platform Validation** using a blind test on IMDB metadata to verify the robustness and portability of the feature engineering pipeline.

---

## 📂 Repository Structure

```directory
├── movie_analysis.py          # Primary data cleaning, feature engineering, and model training script
├── verify_on_imdb.py          # Cross-validation and blind testing script using the IMDB dataset
├── extract_ppt_content.py     # Script to extract project presentation content
├── .gitignore                 # Specifies intentionally untracked files to ignore (datasets, output assets)
├── README.md                  # Comprehensive project documentation
├── ieee_paper.tex             # LaTeX source code of the project paper
└── analysis_outputs/          # Directory where generated diagnostic plots and figures are saved
    ├── main_results/          # TMDB training and evaluation graphs
    └── verification_results/  # IMDB blind testing graphs
```

---

## 🧮 Mathematical Foundations & Feature Engineering

### 1. Log-Log Specification & Elasticity
Because raw revenue and budget span several orders of magnitude and follow a Power Law, we apply base-10 log transformations. This converts exponential relationships into linear ones:

$$\log_{10}(\text{Revenue}) = \beta_0 + \beta_1 \log_{10}(\text{Budget}) + \beta_2 \text{Rating} + \beta_3 \log_{10}(\text{Votes}) + \epsilon$$

Here, $\beta_1$ represents the **revenue elasticity of budget**. Our model yields a budget elasticity coefficient of **0.35**, meaning a **10% increase in budget results in a 3.5% increase in revenue**. This shows that movie budgets exhibit diminishing marginal returns (inelastic relationship).

---

### 2. Bayesian Shrinkage Estimator (Weighted Rating)
To prevent movies with very few ratings (e.g., a movie with 10 votes scoring a perfect 10/10) from biasing the model, we use the IMDB weighted rating formula. This shrinks low-vote ratings toward the global mean $C$:

$$W = \left(\frac{v}{v+m}\right) R + \left(\frac{m}{v+m}\right) C$$

Where:
* $v$ = individual movie vote count
* $R$ = average raw rating of the movie
* $C$ = mean rating across the entire dataset
* $m$ = threshold vote count (set at the 70th percentile of votes to ensure statistical relevance)

---

### 3. Interaction & Depth Features
* **Interaction Term (`budget_vote_interaction`)**: Measures the synergy between financial backing and public interest.
  $$\text{Interaction} = \log_{10}(\text{Budget}) \times \log_{10}(\text{Vote Count})$$
* **Genre Fixed Effects**: One-hot encoding of the top 20 main genres (with less frequent ones grouped under 'Other') to control for genre-based revenue baselines.
* **Production Depth**: Logarithmic representations of `genre_count`, `keyword_count`, and `runtime`.

---

## 📊 Evaluation & Performance Metrics

The model is evaluated using the Coefficient of Determination ($R^2$) and Root Mean Squared Error ($RMSE$) on both internal test sets and an entirely different data source (IMDB).

| Metric | TMDB 5000 Test Set | IMDB Blind Validation Set |
|:---|:---:|:---:|
| **Sample Size (N)** | 646 (from 3,229 total) | 3,756 (IMDB cleaned size) |
| **$R^2$ Score** | **0.5883** | **0.4012** |
| **RMSE (Log Scale)** | ~0.45 | ~0.59 |

### Diagnostics & Insights:
1. **Cross-Platform Portability**: An $R^2$ of **0.40** on the blind IMDB test validates that our engineered features (specifically the scaled popularity and Bayesian ratings) are robust even when applied to databases with different scale properties.
2. **Gauss-Markov Compliance**: The residuals (errors) show a normal distribution centered around zero, confirming that the Ordinary Least Squares estimator is the **Best Linear Unbiased Estimator (BLUE)** under our transformations.
3. **Extreme Outliers**: Viral sleeper hits (such as *Paranormal Activity* or *The Blair Witch Project*) exceed $\pm 4$ standard deviations in the residuals, showcasing the limits of metadata-only modeling on cultural phenomena.

---

## ⚙️ Installation & Usage

### Prerequisites
Make sure Python 3.8+ is installed. You will need the following libraries:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Running the Analysis
1. **Model Training & Local Evaluation (TMDB)**:
   Ensure you have the TMDB dataset placed in your path, then execute:
   ```bash
   python movie_analysis.py
   ```
   *This outputs performance metrics and saves diagnostic plots under `analysis_outputs/main_results/`.*

2. **Cross-Dataset Validation (IMDB)**:
   Run the verification pipeline to evaluate on the IMDB dataset:
   ```bash
   python verify_on_imdb.py
   ```
   *This saves the blind-testing charts under `analysis_outputs/verification_results/`.*

---

## 👥 Contributors

* **B J Kiranesh** (CH.SC.U4AIE24006)
* **Mannam Sumanth** (CH.SC.U4AIE24044)
* **Bellamkonda Lalith** (CH.SC.U4AIE24005)

*Amrita School of Computing, Amrita Vishwa Vidyapeetham, Chennai.*
