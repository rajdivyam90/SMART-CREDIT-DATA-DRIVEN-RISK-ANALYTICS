# SMART CREDIT: DATA-DRIVEN RISK \& ACCOUNT ANALYTICS





## Objectives:



The primary objective of this project is to analyze account behavior, customer RFM segments, standing orders, transaction flows, credit/debit card usage, and loan default risk for a relational banking dataset across multi-table historical records. The project aims to uncover key patterns in account balances, cash outflows, loan obligations, and delinquency risk across customer segments and time. By examining these factors from exploratory data analysis (EDA) through predictive modeling, the analysis seeks to identify early stress signals before default occurs and provide actionable, data-driven insights for credit risk monitoring and portfolio management.





## Business Context:



Retail and commercial banking institutions manage thousands of customer accounts across multiple relational touchpoints—including account profiles, dispositions, cards, standing orders, transactions, and loan contracts. As account activity and loan portfolios grow, monitoring credit risk solely after a loan turns delinquent limits intervention options. Using the multi-table Czech banking dataset, this project bridges relational exploratory analysis and machine learning by combining account-level default prediction with a rolling-window Early Warning System (EWS) inside an interactive, authentication-gated Streamlit application.





## Key Goals:



* Perform multi-table exploratory data analysis (EDA) across accounts, loans, transactions, standing orders, dispositions, and cards.
* Segment accounts and analyze loan exposure, repayment burdens, and standing order commitments.
* Examine transaction patterns, account balance trajectories, and card usage behavior.
* Build an account-level loan default classifier to estimate default probability from consolidated financial features.
* Develop a rolling-window Early Warning System (EWS) model using recent transaction and balance dynamics to flag emerging default risk.
* Deliver an interactive Streamlit dashboard with tab isolation and credential login protection for practical exploration and scoring.





## Key areas of analysis:



* Account Overview \& District Analysis: Account distribution, statement issuance frequency, and regional/account-level context.
* RFM Segmentation \& Loan Analysis: Account value/activity segmentation, loan amounts, durations, monthly payments, and default flag distributions.
* Standing orders Analysis: Recurring payment counts, amounts, and fixed obligation commitments per account.
* Transactions \& Credit cards Analysis: Transaction volumes, cash inflows/outflows, balance minimums/averages, and card ownership patterns.
* Default Predictor: Card-based 3-column input interface scoring account-level default probability with threshold-based classification.
* EWS Default Warning System: Rolling-window transaction feature engineering (configurable transaction window, default `15` transactions) capturing latest balance, rolling average/minimum balance, rolling balance percentage change, rolling transaction amount, and withdrawal ratio to flag early warning risk.





## Tools and technologies used



* Snowflake: Data Importing, Data Audit, Data Consistency Checks \& Analysis.
* Databricks for python: Descriptive, Diagnostic \& Predictive Analytics, Streamlit applications.
* Power BI Desktop: Visualization and Interactive Dashboard Development.
* Power BI Service: Publishing Dashboards for stakeholder access.
* PowerPoint: Presentation of findings, insights, and recommendations.



### 

### Key Insights \& Recommendations:



#### Account \& District Level



##### Insights:



* Most accounts operate on monthly statement issuance, while high-activity accounts disproportionately opt for weekly or post-transaction statements.
* Account distribution is concentrated in major urban districts (such as Prague and key regional centers), while smaller districts show lower account penetration and smaller deposit bases.
* Joint/shared accounts (accounts linked to multiple dispositions/users) demonstrate substantially stronger balance stability and lower delinquency incidence than single-owner accounts.
* Accounts that apply for loans shortly after account opening exhibit elevated default risk compared to seasoned accounts with established deposit histories.



##### Recommendations:



* Require minimum account seasoning (e.g., 6+ months of consistent cash inflows) or stricter underwriting checks for newly opened accounts requesting large loans.
* Target under-penetrated districts with localized digital onboarding and bundled savings-plus-card promotions to grow deposit volume.
* Encourage co-signer or joint-account structures on higher-ticket loan applications to reduce single-borrower default exposure.

#### 

#### 

#### RFM Segmentation \& Loan Level

#### 

##### Insights:



* RFM segmentation shows that high-frequency, high-monetary accounts maintain higher average liquidity buffers, whereas low-recency/low-monetary accounts experience sharper balance volatility.
* Across the 682 loan contracts (4,500 total accounts), defaults represent a minority class (\~11.1% of loan accounts; \~1.7% of all accounts), making class-weighted evaluation essential.
* Defaulted loans are strongly associated with higher total loan amounts, higher monthly payment burdens relative to average account balance, and longer repayment durations.
* Accounts with lower minimum balances and tighter payment-to-balance ratios cluster heavily in high-risk default segments.



##### Recommendations:



* Cap monthly loan installment-to-average-balance ratios during underwriting and require secondary credit review for loans exceeding portfolio median thresholds.
* Offer tailored tenure restructuring or step-up repayment plans for borrowers in lower-liquidity RFM tiers before missed payments occur.
* Track precision, recall, F1-score, and ROC-AUC rather than raw accuracy alone when evaluating credit risk models on imbalanced loan portfolios.





#### Standing Orders \& Transactions Level

##### 

##### Insights:



* Negative minimum account balances (overdraft dips) and sharp downward balance trajectories are the strongest behavioral separators between defaulted and performing loan accounts.
* Higher withdrawal-to-transaction ratios and irregular cash outflows correlate with liquidity stress, whereas accounts with structured, predictable standing orders (such as insurance and household bills) maintain steadier balances.
* Credit/debit card adoption remains concentrated among higher-activity, higher-balance accounts, representing a clear cross-sell opportunity across active non-cardholders.



##### Recommendations:



* Trigger automated account alerts whenever an account's running balance approaches zero or dips negative, pairing alerts with short-term liquidity or payment-rescheduling outreach.
* Promote automated standing orders for loan repayments so installments debit immediately after salary/credit inflows.
* Launch targeted card cross-sell campaigns for active, positive-balance accounts that do not yet hold a card.





#### Default Predictor \& Early Warning System (EWS) Level



##### Insights:



* Static account-level features (loan size, monthly payment, duration, overall balance mean/min, standing orders, card ownership) effectively separate baseline credit risk at origination or periodic review.
* Rolling-window transaction features (rolling average/minimum balance, rolling balance percentage drop, rolling transaction volume, and rolling withdrawal ratio over the last 15 transactions) capture sudden short-term liquidity deterioration before formal loan default occurs.



#### Recommendations:



* Deploy the Default Predictor at loan origination and quarterly portfolio reviews for baseline risk scoring, and run the Rolling-Window EWS continuously on active loan accounts to flag early balance drops for proactive relationship-manager intervention.
* Use calibrated probability thresholds (rather than a single fixed 0.50 cutoff) to route accounts into tiered watchlists (e.g., Green < 0.30, Amber 0.30–0.60, Red > 0.60) aligned with collections capacity.


## Analytics & Machine Learning Dashboard

An interactive, multi-tab Business Intelligence and credit risk web application built to analyze account behavior, district profiles, RFM segments, standing orders, transactions, and credit/debit card activity across Czech banking data. It also features a machine learning **Loan Default Predictor** and a rolling-window **Early Warning System (EWS)** powered by `CatBoostClassifier`.

#### Live App (Requires Login Credentials)

Explore the live application here: [View Streamlit App](https://smart-credit-data-driven-risk-analytics-divyamraj.streamlit.app/)

##### Login Credentials:

**username:** `admin`

**password:** `czechbank123`

#### Key Dashboards & Features

* **Account Overview & District Analysis:** Track account counts, statement frequency distributions, and regional/district patterns across the banking portfolio.
* **RFM Segmentation & Loan Analysis:** Explore account value and recency/frequency/monetary segments alongside loan amounts, durations, monthly payments, and default rates.
* **Standing Orders Analysis:** Monitor recurring payment obligations, standing order counts, and fixed outflow amounts per account.
* **Transactions & Credit Cards Analysis:** Inspect transaction volumes, balance trends, cash outflows, and card adoption across accounts.
* **Default Predictor (`CatBoostClassifier`):** Interactive 3-column parameter card to estimate account-level loan default probability (`predict_proba`) with threshold-based classification.
* **EWS Default Warning System (`CatBoostClassifier`):** Interactive 3-column rolling-window early warning scorer tracking recent balance drops, minimum balances, transaction amounts, and withdrawal ratios to flag emerging default risk.



