# Financial-Inclusion-in-Africa-ML-project
Unsupervised ML project identifying financial excluded people among 23,524 East Africans by grouping them into 5 demographic segments


# Financial Inclusion in Africa — Demographic Clustering

## Overview
Most machine learning projects on this dataset treat it as a classification problem such as predicting who has a bank account. I took a different approach. Instead of predicting a known outcome I wanted to let the data tell me who naturally groups together without giving the model any financial information at all.

As a Nigerian, financial exclusion is not an abstract concept. The barriers I see across West Africa women locked out of formal banking, rural communities with no access, informal traders doing business without financial infrastructure are the same patterns I was looking for in this East African data. The question I wanted to answer was simple: who are the financially excluded and what do they actually have in common?

To answer it I applied K-Means clustering with PCA dimensionality 
reduction to 23,524 individuals across Kenya, Rwanda, Tanzania 
and Uganda. I deliberately withheld the bank account column from 
the model, then checked it afterwards to see if the algorithm 
had discovered financially meaningful groups on its own. It had.

## Dataset
- Source: Zindi Africa — Financial Inclusion in Africa Competition
  Original purpose: Supervised classification (predict bank 
  account ownership)
- My purpose: Unsupervised clustering (discover natural 
  demographic segments)
- Size: 23,524 individuals, 13 features
- Countries: Kenya, Rwanda, Tanzania, Uganda
- Data period:2016-2018 Finscope surveys

## Tools & Libraries
- Python, Pandas, NumPy
- Scikit-learn (KMeans, PCA, StandardScaler, silhouette_score)
- Matplotlib, Seaborn

## Methodology

### 1. Exploratory Data Analysis
- Examined distribution of all 13 features across 23,524 individuals
- Confirmed no missing values
- Only 14.1% of respondents have bank accounts.This is severe financial 
  exclusion across the four countries
- 74.2% have cellphone access. This is significant digital infrastructure 
  already exists that fintech solutions could leverage

### 2. Feature Selection
I applied a principled framework for deciding what to keep and 
what to drop, not arbitrary decisions:

**Dropped:**
- `uniqueid`: just a row identifier
- `year`: survey admin year, not a demographic characteristic
- `bank_account`: the original supervised target. Keeping it 
  would cause K-Means to simply split people into "has account" 
  and "doesn't have account" , we already know that split exists. 
  The interesting question is what other patterns exist beneath it.

**Retained 10 features:**
location_type, cellphone_access, household_size, age_of_respondent,
gender_of_respondent, country, relationship_with_head, 
marital_status, education_level, job_type

I also checked every column's distribution before encoding — 
columns with near-zero variance (less than 0.5% of rows) were 
dropped after one-hot encoding since they contribute essentially 
nothing to distance calculations.

### 3. Preprocessing
- Binary columns encoded using label encoding
- Multi-category columns encoded using one-hot encoding
- Near-zero variance dummy columns removed
- All features scaled with StandardScaler , mandatory for 
  K-Means since it's distance-based

### 4. Dimensionality Reduction with PCA
This was the part that surprised me most. When I first ran 
K-Means on the raw encoded data (30+ features) the silhouette 
scores were terrible, around 0.10 to 0.15. I expected more 
features to give the model more information. Instead they added 
noise.

Adding PCA first felt counterintuitive — why would removing 
information help? But seeing the scores improve after reducing 
to 15 components made the Curse of Dimensionality click for me 
in a way that reading about it never did. When data has too many 
dimensions every point is far from every other point and distance 
stops being meaningful.

| Components | Variance Explained |
|---|---|
| 10 | 58.5% |
| 15 | 74.0% ← selected |
| 20 | 87.5% |
| 25 | 96.5% |

I tested both 15 and 20 components. Interestingly 20 components 
(more variance retained) gave worse silhouette scores than 15 which is confirming that keeping too many dimensions reintroduces the 
noise PCA was filtering out.

### 5. Finding Optimal K
I ran K-Means for K=2 to K=10 on the PCA-reduced data:

| K | Silhouette Score |
|---|---|
| 2 | 0.1365 |
| 3 | 0.1617 |
| 4 | 0.1474 |
| 5 | 0.1605 |
| 6 | 0.1625 |
| 7 | 0.1759 |
| 8 | 0.1827 |
| 9 | 0.1930 |
| 10 | 0.2048 |

Technically K=10 had the best silhouette score. But the 
difference between K=5 and K=10 was only 0.044, practically 
insignificant. More importantly a policy team cannot design 
meaningful interventions for 10 overlapping population groups. 
I chose K=5 because clustering is only useful if the segments 
are interpretable and actionable.

The silhouette scores are modest, between 0.16 and 0.20. Real 
human populations don't cluster as cleanly as textbook examples 
and I think that's okay. These are real people with complex 
lives, not synthetic data points.

### 6. Post-Clustering Validation
After clustering I checked the bank account column I had 
withheld. The segments showed a 2.5x difference in bank account 
rates between the most and least included groups — confirming 
the algorithm had found financially meaningful patterns without 
ever seeing financial data.

## Results

### Segment Profiles

| Segment | Count | Avg HH | % Female | % Banked |
|---|---|---|---|---|
| Widowed Rural Women | 2,934 | 2.8 | 89.0% | 8.9% |
| Married Rural Men | 6,307 | 4.3 | 20.4% | 22.3% |
| Educated Young Dependents | 3,021 | 5.1 | 54.9% | 9.3% |
| Self Employed Urban | 6,500 | 2.4 | 55.8% | 11.6% |
| Rural Farming Women | 4,762 | 4.9 | 98.6% | 12.8% |

### Segment Descriptions

**Widowed Rural Women (2,934 people — 8.9% banked)**
The most financially excluded group. Older widowed women with 
no formal education doing subsistence farming. In the African 
context widowed women frequently lose access to shared accounts 
after a spouse dies and have no independent financial identity. 
Only 8.9% have bank accounts which is the lowest of all five segments.

**Married Rural Men (6,307 people — 22.3% banked)**
The most financially included segment despite being 
predominantly rural farmers. 22.3% bank account rate, more 
than double any female-dominated segment. This confirms what 
research already shows: in African households men are more 
likely to be considered financial decision makers and hold 
formal accounts.

**Educated Young Dependents (3,021 people — 9.3% banked)**
Young and single with the highest education levels of all 
segments, but living on remittances and financially dependent. 
This was the most interesting finding to me. Education alone 
clearly does not drive financial inclusion. These people have 
the knowledge but not the economic independence or financial 
infrastructure to use it.

**Self Employed Urban (6,500 people — 11.6% banked)**
60% are self employed which is the highest concentration of any 
segment. Small business owners, market traders, artisans doing 
business entirely informally. Despite being economically active 
they have almost no formal financial infrastructure. This is 
the classic microfinance and mobile money target segment.

**Rural Farming Women (4,762 people — 12.8% banked)**
Almost entirely female (98.6%) married women in rural farming 
communities with large households. Slightly better off than 
Widowed Rural Women but still largely excluded. These are women 
who have a household and family structure but no independent 
financial access.

## Key Findings

The most striking finding was how consistently gender predicted 
financial exclusion. I never told the model anything about bank 
accounts but yet it naturally separated clusters dominated by 
women (89% and 98.6% female, 8.9% and 12.8% banked) from a 
cluster dominated by men (79.6% male, 22.3% banked). The 
algorithm found what researchers already know: gender is one 
of the biggest barriers to financial inclusion in Africa.

The Educated Young Dependents segment challenged my assumptions. 
Going in I expected education to correlate strongly with 
financial inclusion. Instead this segment had the best education 
but a 9.3% bank account rate which is almost as low as the least 
educated group. Employment type and economic independence matter 
more than education alone.

**Financial inclusion by segment:**
## Policy Recommendations

| Segment | Recommended Intervention |
|---|---|
| Widowed Rural Women | Widow-specific accounts, simplified KYC, mobile banking agents in rural areas |
| Married Rural Men | Extend existing rural banking, agricultural credit products |
| Educated Young Dependents | Digital wallets, mobile banking apps, youth savings products |
| Self Employed Urban | Microfinance, informal business accounts, mobile money |
| Rural Farming Women | Women's savings groups, household mobile money accounts |

## What I Learned

This project taught me three things I wouldn't have learned 
from a textbook:

First — feature selection in unsupervised learning requires 
more careful thinking than in supervised learning. There's no 
accuracy score to tell you if you made the right choice. You 
have to reason about it from first principles.

Second — PCA genuinely helps K-Means on high-dimensional data. 
I was skeptical but the score improvement was real and the 
reason made intuitive sense once I saw it.

Third — choosing K is a business decision as much as a 
statistical one. The math said K=10 but a policy maker cannot 
act on 10 overlapping population groups. K=5 was the right 
answer for this problem even if it wasn't the highest number 
on a score table.



## What I Would Do Next
- Apply DBSCAN as an alternative, it doesn't require 
  specifying K upfront and handles irregular cluster shapes
- Extend this analysis to West African countries including 
  Nigeria using similar Finscope survey data
- Build a Streamlit app where demographic inputs predict 
  which financial inclusion segment a person belongs to
- Combine clustering with supervised learning , use discovered 
  segments as features to improve bank account prediction
- Analyse whether these same segments appear in more recent 
  data or whether financial inclusion has shifted since 2018

## Author
Daniel Abifarin
Electrical Engineering Student | University of Lagos
Aspiring MLOps Engineer
GitHub: github.com/Daniel-Abifarin
