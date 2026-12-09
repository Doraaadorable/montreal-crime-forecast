# When can monthly crime forecasts be trusted?

Between 2020 and 2023, vehicle thefts in Montréal more than doubled, then fell 43% in two
years. None of the seven methods tested caught either turn. This project replays six years of
forecasts on 365,000 police-recorded incidents to find where forecasts hold up and where they
break.

**Dora Zhuang** ·
[Interactive summary](https://doraaadorable.github.io/montreal-crime-forecast/) ·
[Full findings](docs/FINDINGS.md)

## Findings

Every model is refit at 77 points in time and forecasts 1 to 6 months ahead from the months
before that point.

**1. Models beat "same month last year" by 19%, mostly in the short run.**
One month ahead, ETS cuts the benchmark's error by 40%. Six months ahead the gain is 8%, and
since 2023 it is no longer clear.

**2. A structural break defeats every method tested.**
On 2021 forecast months, ETS errors on vehicle theft were 2.6 times the benchmark scale, and
only 40% of outcomes fell inside its 80% interval. Fitting on only the last two or three years
did not help, and raised errors on the other four categories by 25% to 45%.

![Vehicle theft forecasts](figures/fig4_vehicle_theft.png)

**3. The errors signalled the break long before the peak.**
A standard monitor on the forecast errors raised alarms in April and July 2021. By July thefts
had reached 652 a month, up from 392 in 2020. The peak of 1,205 came in August 2023.

**4. Uncertainty ranges fail when they matter.**
80% intervals covered 50% of outcomes in 2020 and 61% in 2021, then 78% to 81% from 2023 on.
Recalibration did not fix this. The standard method overcorrects to 91%. The adaptive one
averages 81% by swinging from 92% in 2022 to 73% in 2026, and the model's own interval scored
better in every year.

![Coverage by year](figures/fig3_coverage_by_year.png)

**5. For small districts, pooling beats separate models.**
A typical district series has 14 incidents a month. Splitting the citywide forecast by each
district's share of the last year beats a model per district by 5%. With the model and its
inputs held fixed, training on all 145 series at once cuts error by 7% against training each
alone.

**6. Plans built on these forecasts fall short more often than intended.**
A plan set at the 90th percentile, one month ahead, should be short in 10% of months. It was
short in 14.5%: 21% for vehicle theft, 10% for robbery and mischief. With shortfalls weighted
nine to one against spare capacity, it still costs half as much as planning on "last year plus
20%". Raising the plan automatically after an alarm helped in 2020-2021 but not on the four
alarms since, so it is not recommended. If each district plans to its own 90th percentile, the
city holds 28% more capacity than a city plan with the same target.

**7. Census features explain which districts are busy, not when.**
Five 2021 census features explain 58-71% of the difference in rates between districts, except
for vehicle theft (8%). But 85% of the month-adjusted variation is between districts, which a
district's own history already captures, so they add little to a forecast.

**8. No earlier warning was found elsewhere.**
Watching the 145 district series gave signals a month earlier for 4 of 13 city alarms, but 21
of 27 district signals were never confirmed. Toronto's auto thefts rose five months after
Montréal's, so they could not have warned of the surge.

## Which differences are real

Error ratios with 95% intervals from a block bootstrap over the 77 forecast origins. Below 1
favours the first method.

| Comparison | Error ratio | 95% interval |
|---|---|---|
| Citywide: ETS vs same month last year | 0.81 | 0.71 to 0.86 |
| Same, 1 month ahead | 0.60 | 0.51 to 0.66 |
| Same, 6 months ahead | 0.92 | 0.81 to 0.99 |
| Citywide: ARIMA vs ETS | 1.00 | 0.95 to 1.09 |
| Citywide: average of ETS, ARIMA, Theta vs ETS | 0.97 | 0.95 to 1.00 |
| District: top-down split vs separate ETS | 0.95 | 0.93 to 0.97 |
| District: pooled vs separate training, same model | 0.93 | 0.91 to 0.95 |
| District: pooled model vs top-down split | 0.99 | 0.98 to 1.00 |

The choice between ETS and ARIMA, or between a pooled model and the top-down split, makes no
clear difference. How far ahead the forecast is, and whether the series is stable, matter more.

All but the pooled-versus-separate test were rerun with other block lengths and on each half of
the test period. Three
readings are sensitive to those choices: the six-month gain, the forecast average against ETS,
and the pooled model against the top-down split.

## Method

- **Data.** 365,404 incidents recorded by the Service de police de la Ville de Montréal (SPVM),
  January 2015 to October 2026, in five categories and 29 police districts.
- **Backtest.** 77 rolling origins, horizons of 1 to 6 months, 80% and 95% intervals.
- **Models.** ETS, ARIMA, Theta, their average, a pooled LightGBM model with a Poisson loss,
  and two naive benchmarks. Hyperparameters were fixed in advance.
- **Uncertainty.** Coverage and interval scores; split and adaptive conformal calibration;
  Poisson and negative binomial intervals for small counts.
- **Hierarchy.** City, category, district and category by district (180 series), reconciled
  bottom-up, top-down, and by OLS and WLS projection, written out in `src/hierarchy.py`.
- **Significance.** Moving-block bootstrap on error ratios, in blocks of 12 origins.
- **Monitoring.** CUSUM on one-month-ahead errors with textbook settings.

The counts are incidents recorded by police, so they reflect reporting and recording practice
as well as crime. The backtest uses the data as published on 15 November 2026; earlier
versions of recent months may have differed.

## Reproduce

```bash
pip install -r requirements.txt
python src/run_all.py                   # downloads today's data, then runs every step
pytest                                  # method checks, no data needed
```

The district census table in `data/geo` is committed. Rebuilding it needs geopandas and the
Statistics Canada boundary file; see `src/district_census_prepare.py`.

The city replaces this file daily and keeps no earlier versions, so the 15 November 2026
download used here (`data/manifest.json`) can no longer be retrieved. The analysis only uses
each incident's month, category and district, and those counts are committed in
`data/snapshots/2026-11-15.csv.gz`. Without the raw file, the pipeline rebuilds the data from
that snapshot, so a fresh clone reproduces the committed results with the package versions in
`requirements.txt`. On a machine like the one in `results/environment.txt`, every output
matches byte for byte:

```bash
python src/run_all.py --skip-download   # about 22 minutes on 4 cores
python src/verify_outputs.py            # checks every committed output against recorded hashes
```

Rerunning without `--skip-download` downloads the current file, so recent numbers may differ
slightly from the committed results.

The `reproduce` workflow (Actions tab, "Run workflow") does this on a clean GitHub machine: it
deletes every committed output, reruns the study from the snapshot, and checks that each
table matches the committed one within numerical tolerance. Byte-for-byte identity is
reported as well; it is not required, because floating-point results can vary slightly
between machines. The figures use the Inter font bundled in `fonts/` (SIL Open Font
License), so they do not depend on the fonts installed on the machine. Figures are decoded
and compared pixel by pixel: one with up to 5% of pixels changed passes but is listed for
review by eye, and one with more changes or another size fails. Numbers in the summary page
are compared within the same tolerance as the tables. The log, the comparison report, the machine
details and the regenerated figures, next to the committed ones, are saved with each run.

On a [clean GitHub machine](https://github.com/Doraaadorable/montreal-crime-forecast/actions/runs/45144160590)
(23 November 2026, a different CPU from the one in `results/environment.txt`), all 39
outputs were regenerated and 37 matched byte for byte: all 30 result tables, the five
figures, the summary page and one of the three forecast files. The other two forecast files
had a largest absolute difference of about 0.00021. An earlier run had shown that the figures depended on a font
setting outside the repository; the font is now bundled.

## Data and license

Data: [Actes criminels](https://donnees.montreal.ca/dataset/actes-criminels), Service de police
de la Ville de Montréal, Ville de Montréal open data portal,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Also Toronto Police Service auto
theft counts (Open Government Licence - Toronto) and 2021 census variables by district; see
`docs/FINDINGS.md`. Code: [MIT](LICENSE).
