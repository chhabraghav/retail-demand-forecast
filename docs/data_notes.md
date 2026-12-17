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

