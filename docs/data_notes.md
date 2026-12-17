**# Data notes**



**## Decisions**

**1. Negative sales (1,285 rows, returns): keep the rows. Clip to 0 only for the training target. Score against the real values.**

**2. Series with under 52 weeks (340 of 3,331): keep them. LightGBM handles missing history. The baseline falls back to the last observed week.**

**3. Markdowns (empty before Nov 2011): fill empty values with 0 and add a `has\_markdown` column.**



**## Findings**

**- 143 weeks, 45 stores, 81 departments, no duplicate rows.**

**- The biggest sales weeks (pre-Christmas) are not flagged IsHoliday, so build our own holiday features.**

