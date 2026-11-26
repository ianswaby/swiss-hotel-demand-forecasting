# Swiss Hotel Demand Forecasting

Capstone project for my MSBA at Franklin University (in progress).

## Question
Do more advanced models actually improve on a "same month last year" forecast of hotel demand, and in which markets?

## Data
Swiss Federal Statistical Office (FSO) hotel supply and demand data: monthly figures for 186 communes, January 2013 to September 2026.
Source: Swiss Federal Statistical Office (FSO), open data.

## Data cleaning
- Combined Moutier (BE) and Moutier (JU) into one series after a canton change
- Dropped 6 communes with under 96 months of history (179 communes kept)
- Interpolated short gaps (80 months) and flagged them

## Methods so far
- Time based train, validation, and test split (the test year is untouched until the end)
- Seasonal naive baseline
- Linear regression predicting the change from last year
- Metric: WAPE (error as a percentage of actual demand)

## Early findings
- Seasonal naive median WAPE: 9.65%
- Change regression median WAPE: 9.31%, better than the baseline in 126 of 179 communes
- Gains are uneven: strong in seasonal communes like Saas-Grund, weak where hotel capacity changed (Sierre, Horgen)

![Overnight stays and rooms available](capacity_vs_demand%20%282%29.png)

## Still to come
XGBoost, final test results, and a business recommendation.

## Tools
Python, pandas, scikit-learn, Google Colab
