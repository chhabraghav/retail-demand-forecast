**# Data notes**



**## Decisions**

**1. Negative sales (1,285 rows, returns): keep the rows. Clip to 0 only for the training target. Score against the real values.**

**2. Series with under 52 weeks (340 of 3,331): keep them. LightGBM handles missing history. The baseline falls back to the last observed week.**

**3. Markdowns (empty before Nov 2011): fill empty values with 0 and add a `has\_markdown` column.**



**## Findings**

**- 143 weeks, 45 stores, 81 departments, no duplicate rows.**

**- The biggest sales weeks (pre-Christmas) are not flagged IsHoliday, so build our own holiday features.**


**## Findings**

fold	model	WMAE	MAE
holiday_season	last value	4,749	4,072
holiday_season	same week last year	2,229	2,056
summer_autumn	last value	2,176	2,130
summer_autumn	same week last year	1,688	1,661

Same week last year beats last value in both folds, by a lot (more than half the error) in the holiday season. That's the seasonality showing.
The holiday season is the harder test: the errors are larger because the spikes are big and the Christmas week isn't flagged as a holiday.


**## Stand-in model**

fold	model	WMAE	MAE
0	holiday_season	same week last year	2229.0	2056.0
1	holiday_season	LightGBM	2728.0	2345.0
2	holiday_season	blend 50/50	2192.0	1925.0
3	summer_autumn	same week last year	1688.0	1661.0
4	summer_autumn	LightGBM	1469.0	1457.0
5	summer_autumn	blend 50/50	1465.0	1446.0


- In the calm summer stretch the model clearly beats the baseline (about 14% better).
- In the holiday season the model loses to "same week last year". The reason is that the training data contains only one earlier Christmas (2010), so the model has barely one example of what   Christmas looks like. Last year's value is a better guide than anything it could learn from a single case. This is a real limit of three years of data
- Blending the two beats both baselines in the holiday fold and ties the model in summer, so we'll use the blend. I tried a few other ideas (predicting the ratio to recent level, predicting the change from last year) and neither helped, so I haven't included them.
- One caution: the 50/50 weight is a natural default and I didn't tune it on these folds. A different weight might look slightly better here, but that would be fitting to the test.

