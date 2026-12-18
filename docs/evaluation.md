# Evaluation

```
uv run esgnews eval [--name RUN] [--threshold T] [--redo]   # every data set in one run; prints the tables and writes data/eval/report.json
```

One run over all the data, to show that the student and the cascade work. The cascade is the pipeline of the daily report: the student reads every article, and only what it lets through (a score at or above the threshold) goes on to the teacher's detailed labels.

## How it reads the data

- It reads the labels of `data/labels/`, `data/gold/` and the splits of `data/samples/`. Nothing is sent to the teacher: the teacher answers an article the same way whether or not the student was asked first, so the cascade is read from the two sets of answers. An article is taken by the cascade when the student lets it through and the teacher's answer is right.
- The threshold is the one in `data/models/<name>/check.json` (or `--threshold`), never set here.
- The student scores of the four sets it needs (FNSPID test, Alpaca test, ESG-FTSE, ML-ESG) are made on the GPU the first time and kept in `data/eval/scores/`. They are made again when the model file changes, or with `--redo`.
- The tables are printed as shares; the counts and the figures behind them are in `data/eval/report.json`. The evaluation never modifies the data; only `data/eval/` is written.

## The five tables

**1. Agreement of the student with the teacher.** The yes/no question "does the article carry ESG information", on the held-out test splits of the sample (FNSPID) and of the Alpaca sample: AUC, average precision, the share let through, the ESG articles found and the precision. On FNSPID also the detailed ESG events: how many of the teacher's detailed events the student lets through, and what share of the articles goes on to the teacher. The two numbers differ on purpose: the gate question is worded to let in doubtful articles, so the articles the student misses are mostly borderline ones, while almost no detailed event is missed.

**2. ESG articles found, against human experts (ESG-FTSE).** The student, the teacher's gate and the teacher's detailed labels (any issue, and company only, the strict reading in which an article counts only when it names a company). ESG-FTSE is 30% relevant because its ten companies were chosen for their ESG news, against 3% to 5% of the labeled sample: the recall can be compared with the other sets, the precision cannot.

**3. Hit rate on the expert's issue and pillar (ML-ESG).** Every paragraph has one expert key issue, so every one should pass the student; the table gives the student's pass rate, the random guess, and the hit rate of the teacher's answers with and without the student in front. A hit means the expert's label is among the teacher's answers (up to 3): for the issue, any listed issue is the expert's; for the pillar (E, S or G), any listed issue is of the expert's pillar. The agreement of rating agencies with each other (correlation 0.38 to 0.71, Berg et al., 2022, *Aggregate Confusion*) is quoted for context, not computed here; it is a different measure.

**4. Share of the corpus sent to the teacher.** The test split is half coverage sampling (rare topics over-represented), so its own pass rate is not the corpus's. This table uses the random part of the FNSPID test split, with each article weighted by the number of corpus bodies of its year divided by the number of test articles of that year, and gives the share the student lets through, the share the teacher's gate calls ESG, and the number of texts that would go to the teacher.

**5. Running cost.** Measured tokens at the batch price of `configs/label.toml`, not an estimate: the cost of labeling the corpus in detail with the teacher alone against the student first. The teacher is paid for the articles it reads: all of them when it works alone, only the passed ones when the student goes first (these are longer, and cost more per article). The one-off labels behind the student and the student's local GPU are not counted.

## Reading a gold set

- `mlesg1` is read against `issue`. The teacher's detailed labels are read as above.
- `esgftse` is read against `relevant`. The teacher says relevant when `issues` is not `["none"]` and `scope` is `company` (the strict reading), or, in the wider reading, whenever `issues` is not `["none"]`. A gate run is read directly: `esg` against `relevant`.
