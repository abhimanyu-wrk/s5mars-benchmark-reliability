# Survey of reporting practice

- `screening.csv`: all 490 records found on 26 December 2026, with the queries that found them, the decision, and the reason.
- `survey.json`: query strings, hit counts, criteria, the 29 included studies with the extracted values, and the aggregate numbers in the paper.

The records were screened once, by an AI model, without a second screener. The values were extracted by the AI model and
compared with the 29 papers by one of the authors. 41 records without an abstract were excluded by title alone.
Papers that speak only of "terrain classification" are found only if they cite S5Mars or AI4MARS.

Addendum, 28 December 2026: one of the 51 records without accessible full text was opened later (RSU-Net, doi:10.1088/1742-6596/2762/1/012001;
rock segmentation, F1 67.71 against 66.90 for the best competitor, number of runs not stated). It is not included in `survey.json` or in the table of the paper.

Correction, 28 December 2026: Xiao et al. report McNemar's test (p < 0.05) for gains over the second-best method; the entry was "not stated" before.
