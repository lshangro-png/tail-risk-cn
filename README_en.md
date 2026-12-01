# Tail Risk in Chinese Multi-Asset Portfolios: Replications and Method Tests

[中文](README.md)

This project replicates sell-side research on tail-risk measurement, allocation and early-warning signals
(CICC, Guotai Junan, Industrial Securities, Northeast Securities, and AllianceBernstein's tail risk parity, and Lee 2025 on factor crowding).
For each study it asks the same question: **does the method pick up a real signal, or noise?**

The project is notebooks only. `00_data.ipynb` downloads all market data into a local SQLite database, and
`01_methods.ipynb` holds every shared function. Each study lives in its own folder under `studies/`; its first cell runs
`%run ../../01_methods.ipynb` and reads data from the database. The folder's README
follows a fixed template: original claim → differences in setup → replication results → verdict.
The notebooks and study READMEs are written in Chinese.

## Research note

[`paper/research_note.pdf`](paper/research_note.pdf) (11 pages): *Do Tail-Risk Models Add Value Beyond Volatility and Correlation?
Evidence from Multi-Asset Markets*. It combines the two strongest lines of this project: tail dependence tested against a
correlation-matched Gaussian-copula null (including a new six-asset weekly panel), and a decomposition of tail risk parity into
the ES effect and the GARCH-conditioning effect, net of realised turnover and transaction costs. In the panel, the cross-sectional ranking of
Clayton coefficients is largely explained by correlation, while their mean level shows a modest but statistically significant excess over the
matched Gaussian null. ES budgeting shows no statistically significant Sharpe-ratio improvement over volatility budgeting under the studied
sample and execution rules (which does not mean it fails its own risk-allocation objective); the ~0.11 gain from GARCH conditioning is a point
estimate whose interval includes zero and which disappears after costs. A Chinese translation is in
[`paper/research_note_zh.pdf`](paper/research_note_zh.pdf) (compiled with xelatex). All numbers and figures, in both languages, are produced
from the database by [`paper/research_note.ipynb`](paper/research_note.ipynb). It is a research note and has not been peer reviewed.

[`paper/estimation_note.pdf`](paper/estimation_note.pdf) (12 pages): *Structural Estimation under Distributional Misspecification:
Finite-Sample and Asymptotic Properties of Relative Tail-Risk Estimators*. It grows out of study 09: minimum-ES decisions are invariant to strictly
increasing transformations of the objective, and normalised Euler ES contributions to common positive rescaling. Under centred ellipticity
the ES ratio depends only on the shape of the scatter matrix, so the population scale error of a Gaussian plug-in cancels and the ratio can be
estimated consistently despite a misspecified radial distribution (small finite-sample bias is a simulation finding, not a proof of
unbiasedness). The note compares the sample-covariance plug-in, Tyler's shape estimator and historical simulation as estimators of the ES ratio
(probability limits, asymptotic distributions including a stable limit when fourth moments do not exist, finite-sample behaviour; Tyler's
asymptotics are for a known centre, the sample-mean-centred case is only argued heuristically) and shows, for one non-elliptical crash
mixture, what happens when the elliptical structure fails. It states which results are cited, which are derived, and which are simulation evidence only.
Chinese translation: [`paper/estimation_note_zh.pdf`](paper/estimation_note_zh.pdf) (compiled with xelatex). Tables and figures, in both
languages, are produced from study 09's cached results by [`paper/estimation_note.ipynb`](paper/estimation_note.ipynb).

## Studies

| Folder | Study | Verdict |
|---|---|---|
| [`01_single_asset_tail`](studies/01_single_asset_tail/) | Fat-tail facts; rolling out-of-sample backtests of six VaR/ES estimators on 7 assets | Fat-tail facts hold. **GARCH-EVT** (McNeil & Frey 2000) is the most reliable; the normal model underestimates ES by about 27%. The usual $Z_2<-0.70$ ES threshold (calibrated for 250 days) almost never rejects in multi-thousand-day backtests, so ES is tested with a self-normalised statistic and wild-bootstrap $p$-values |
| [`02_tail_dependence`](studies/02_tail_dependence/) | Infrastructure: data, PIT, copulas, noise baselines | — |
| [`03_cicc_stock_bond_warning`](studies/03_cicc_stock_bond_warning/) | CICC (2021): stock-bond "double-kill" warning from rolling Clayton/Gumbel tail dependence; stock/bond/gold extension | The computation replicates (3 of 5 warnings within ±1 day), but the **core evidence does not**. λ is essentially a monotone function of the rolling correlation (AUC 0.95). The multi-asset result rests almost entirely on 2008. The signal also fails out of sample |
| [`04_cib_single_asset_warning`](studies/04_cib_single_asset_warning/) | Industrial Securities (2025): single-asset tail warnings (VIX, real yields, OVX, PCA herding) | 6 of 7 assets replicate, but **each effect hinges on a single crisis**. Dropping the largest episode removes it (2015, 2020-03 or 2022). The gold signal has look-ahead bias from US/Asia close timing |
| [`05_tail_hierarchical_allocation`](studies/05_tail_hierarchical_allocation/) | Hierarchical clustering on lower-tail dependence (method as described for Northeast Securities; original not available) | Tail dependence adds **nothing** over plain correlation in clustering, risk aggregation or out-of-sample allocation |
| [`06_gtja_kde_simulation`](studies/06_gtja_kde_simulation/) | Guotai Junan (2018): KDE simulation and minimisation of an inner-/end-of-horizon risk measure | 2006–2017 results largely replicate. The Cholesky recursion distorts variances and marginals and depends on asset ordering, but has little effect on results here. Performance deteriorates after publication |
| [`07_tail_risk_parity`](studies/07_tail_risk_parity/) | Tail risk parity (ES-budgeting) vs. risk parity | Slightly better Sharpe point estimate, not significant. **The point gain comes mainly from GARCH volatility scaling, not from using ES**, and it disappears once trading costs of 25 bp or more are charged on realised turnover (whether ES budgeting meets its own risk-allocation target is not what is evaluated) |
| [`08_lee_factor_crowding`](studies/08_lee_factor_crowding/) | Lee (2025, arXiv 2512.11913 v1): factor crowding, hyperbolic alpha decay and crash risk on 8 US factors | The statistics replicate (momentum R² 0.64 vs 0.65), but **"crowding predicts crashes" does not hold**. The same-month effect is a timing artifact (pure-noise data give a ratio of about 1.8). Momentum's 0.38 comes from a stale threshold (279 of 288 test months are "crowded"). After controlling for volatility, crowding has no predictive power. These findings agree with the author's own v3 revision |
| [`09_estimation_vs_decision`](studies/09_estimation_vs_decision/) | Estimation accuracy vs. decision quality: a simulation with known truth, plus a real-data check on study 07 (not a replication) | **More accurate risk estimates do not imply better decisions.** What matters is the part of the error that changes the ranking of portfolios ("shape"), not its level: under t(4) the Gaussian plug-in misstates ES by ~9% yet gives 2–3× lower decision regret. ES parity needs about twice the data that min-ES does to beat its covariance plug-in. GARCH conditioning makes forecasts much sharper, but its net decision value is gone at 10–15 bp; a conservative partial-adjustment rule beats both full re-optimisation and a one-period oracle once costs are charged. Back on study 07's real data, partial adjustment keeps the full gross gain of conditioning at a quarter of the turnover and has the highest Sharpe at every cost of 10 bp or more; ES parity lowers realised ES by 5–7% but only by scaling risk down, leaving ES/vol unchanged |

## Cross-cutting findings

1. **Noise baselines must match the correlation level.** With 60-day windows, single-parameter Clayton/Gumbel tail coefficients
   are driven almost entirely by the ordinary correlation inside the window. Benchmark them against a Gaussian copula with the
   same correlation and zero tail dependence (`expected_under_gaussian`), not against independence. In the six-asset weekly panel the
   cross-sectional ranking of Clayton coefficients mirrors correlation, though their mean level is modestly but significantly above the null.
2. **Test tail dependence with models that have separate tail parameters**: t-copula vs. Gaussian likelihood-ratio tests
   (`t_vs_gaussian`) and the SJC copula (`asymmetry_test`).
   On CSI 300 × ChinaBond, there is no evidence that joint crashes are stronger than joint rallies.
3. **What actually helps is tracking current volatility and monitoring correlation.** Replacing volatility with ES, or
   correlation with tail dependence, adds little on these data.
4. **Count independent episodes.** Daily-averaged event studies often rest on one or two crises.
5. **Align time zones.** US data released after the Asian close must be lagged one day when it is used to signal Asian assets.
6. **Judge risk models by the decisions they produce, not by forecast accuracy alone.** In simulations with known truth (study 09), the
   estimator with the smaller ES error often gives the worse portfolio, and the value of conditioning depends on turnover and costs.

## Layout

```
00_data.ipynb      data download (ChinaBond, AkShare, FRED, Kenneth French) → data/tailrisk.db
01_methods.ipynb   shared methods in numbered sections, with regression self-tests at the end:
                     0  database readers, data quality checks
                     1  PIT; historical and GPD expected shortfall
                     2  Clayton / Gumbel / Gaussian, rolling tail dependence, noise baselines
                     3  t-copula vs. Gaussian LR test
                     4  symmetrised Joe-Clayton copula, asymmetry test
                     5  trend, warning state machine
                     6  daily backtests and performance statistics
                     7  HRP, min-variance, min-CVaR, risk parity and ES parity (convex risk budgeting), backtests
                     8  KDE marginals with three dependence schemes (GTJA recursion, Gaussian copula, Iman-Conover)
                     9  rolling VaR/ES (HS, normal, t, GPD, GARCH-FHS, GARCH-EVT); Kupiec, Christoffersen, Acerbi–Szekely tests
                    10  single-asset warnings, event studies, placebo and leave-one-episode-out tests
                    11  factor crowding: rolling Sharpe, decay fits, crowding residuals, crash tables, pure-noise null
studies/           one folder per study, replications and extensions (notebook + README)
paper/             research note: LaTeX source, notebook that builds its tables and figures, PDF
data/tailrisk.db   local SQLite database (not committed)
```

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook
```

1. Run `00_data.ipynb` once to fill `data/tailrisk.db`. Series already in the database are skipped; set `REFRESH = True` to re-download everything.
2. Open any study notebook and run it top to bottom.
3. After changing a method, run `01_methods.ipynb` directly; its last section runs the regression self-tests.

All default sources are free and need no account: ChinaBond, AkShare (Sina, Tencent and Eastmoney), FRED and the
Kenneth French Data Library.
**No data is committed**: vendor data (ChinaBond, Wind, JoinQuant) may not be redistributed, so the repository only contains
the code that fetches it.

## Ground rules

- Every "we found a signal" claim is checked against a noise baseline.
- Rolling statistics use only data available at the time. A signal formed at day-*t* close trades at *t+1* at the earliest.
- No tuning parameters to match the original paper. Unspecified details are listed in each study's README
  and tested for robustness.
