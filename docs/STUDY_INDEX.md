# PowerPulse Study Index

Compact index of every phase, commit title, key takeaway, main metric, and study guide.

| Phase | Commit Title | Key Takeaway | Main Metric | Doc Link |
| --- | --- | --- | --- | --- |
| 0 | `chore(setup): scaffold repo, config, readme attribution, and offline fixture` | Src-layout package, `.gitignore` safety rails, UCI CC BY 4.0 attribution, and 180-row offline fixture ready | 4/4 scaffold tests passing (no models trained) | [phase-00-setup.md](phase-00-setup.md) |
| 1 | `feat(data): add UCI dataset downloader, strict loader, and raw audit` | Real 126.80 MB file audited: 0 missing timestamps, all 25,979 NaNs are full-row outages, 1,050 minor negative `unmetered_wh` rows | 2,075,259 rows audited; 12/12 tests passing | [phase-01-ingestion-audit.md](phase-01-ingestion-audit.md) |
| 2 | `feat(data): add cleaning, validation, and hourly/daily resampling` | Coverage-gated mean-scaled resampling (`>=45/60` min, `>=18/24` h) and shared valid-row denominator fix | 34,151/34,589 valid hours (98.73%); 17/17 tests | [phase-02-cleaning-resampling.md](phase-02-cleaning-resampling.md) |
| 3 | `feat(eda): add seasonal profiles, saved plots, and VIF analysis` | 2.6× winter/summer swing; dropping `global_intensity_a` collapses max VIF from 1,968.99 to 1.20 | 4 plots saved; max VIF 1,968.99 -> 1.20; 20/20 tests | [phase-03-eda-vif.md](phase-03-eda-vif.md) |
| 4 | `feat(features): add chronological split and leak-free lag/rolling/cyclical features` | 23 shifted/cyclical features on regular 1h grid; perturbation check confirms zero leakage; val/test show real seasonal mean shift | 33,009 rows (23,106/4,951/4,952 split); 25/25 tests | [phase-04-features-split.md](phase-04-features-split.md) |
| 5 | `feat(models): add naive baselines, metrics helper, and simple linear regression` | SLR (`y = 0.305 + 0.719*lag_1h`) beats Naive on RMSE (+8.50%) & R² (+0.111) but loses slightly on MAE (-1.63%) due to overnight floor bias | Test RMSE 0.5845 -> 0.5348; R² 0.3191 -> 0.4300; 27/27 tests | [phase-05-baseline-slr.md](phase-05-baseline-slr.md) |
| 6 | `feat(models): add multiple linear regression and OLS residual assumption audit` | MLR beats Naive on both RMSE (+15.38%) & MAE (+8.55%), but exact lag-1 energy balance explodes coefs (`lag_1h = +75.43`, VIF = `81.96M`) | Test RMSE 0.4946, MAE 0.3530, R² 0.5125; DW 1.94; 29/29 tests | [phase-06-mlr-diagnostics.md](phase-06-mlr-diagnostics.md) |
| 7 | `feat(models): add Ridge regression with TimeSeriesSplit CV and shrinkage audit` | Ridge (`alpha=100`) collapses L2 norm 99.51% (`97.19 -> 0.48`), fixes sign-flipped energy-balance weights, and slightly edges OLS on test | Test RMSE 0.4945, MAE 0.3526, R² 0.5126; 30/30 tests | [phase-07-ridge-regression.md](phase-07-ridge-regression.md) |
