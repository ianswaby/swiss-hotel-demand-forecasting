# Swiss Hotel Demand Forecasting

Capstone project for my MSBA at Franklin University.

**Full write-up: [Capstone Story](CAPSTONE_STORY.md)**

## Question
Do more advanced models actually improve on a "same month last year" forecast of hotel demand, and in which markets?

## Data
Swiss Federal Statistical Office (FSO) hotel supply and demand data: monthly figures for 186 communes, January 2013 to September 2026, plus the FSO table of arrivals and overnight stays by visitors' country of residence.
Source: Swiss Federal Statistical Office (FSO), open data.

## Data cleaning
- Combined Moutier (BE) and Moutier (JU) into one series after a canton change
- Dropped 6 communes with under 96 months of history (179 communes kept)
- Interpolated short gaps (80 months) and flagged them
- Checked that the visitors' country table's totals match the hotel file's overnight stays

## Methods
- Time based split: train through September 2024 (excluding March 2020 to March 2023), validation October 2024 to September 2025, test October 2025 to September 2026
- Seasonal naive baseline (same month last year)
- Linear regression and XGBoost, both predicting the change from last year
- Visitor mix features (share of stays from Switzerland, neighboring countries, and overseas), lagged 12 months
- Metric: WAPE (error as a percentage of actual demand)

## Results
| Model | Validation median WAPE | Test median WAPE | Communes beating baseline (test) |
|---|---|---|---|
| Seasonal naive | 9.65% | 9.98% | n/a |
| Linear regression | 9.31% | 9.90% | 109 of 179 |
| XGBoost | 9.22% | 9.54% | 117 of 179 |

![Median forecast error by model](model_comparison.png)

## Key findings
- The models beat the baseline, but only by a little (about 0.4 points of median error on the test year)
- Models helped small communes and hurt large ones; in the biggest markets the baseline was hard to beat. This pattern did not hold in the validation year, so it is a lead to follow up, not a settled result
- Hotel capacity changes explain some misses (Horgen) but not the overall pattern
- Adding visitors' country of residence did not improve the forecast

![Test year error by commune size](error_by_commune_size.png)

![Overnight stays and rooms available](capacity_vs_demand%20%282%29.png)

## Limits
One test year, models trained once and not refit, and September 2026 is the newest month and may be revised by the FSO.

## Files
- `CAPSTONE_STORY.md`: full write-up
- `swiss_hotel_models_final.ipynb`: models, charts, and final test results
- `swiss_hotel_forecasting.ipynb`: data exploration and baseline
- `build_visitor_features.py` and `visitors features.csv`: visitor mix features built from the FSO table

## Tools
Python, pandas, scikit-learn, XGBoost, matplotlib, Google Colab

Data source: Swiss Federal Statistical Office (FSO), open data.
