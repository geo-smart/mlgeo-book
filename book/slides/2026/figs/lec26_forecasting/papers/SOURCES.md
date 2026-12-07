# Figures reproduced from published papers (lecture 26, forecasting geoscience time series)

Licenses were read on 2026-12-06: in the Crossref license record of each DOI, in the license statement
of the article's full-text XML in Europe PMC (PubMed Central open-access copy), on page 1 or the last
page of the journal PDF, on the arXiv abstract page, or on the NOAA Global Monitoring Laboratory
disclaimer page. Only CC BY figures and US-government public-domain figures are reproduced. Papers
whose figures are not reusable are listed at the end with the figure to redraw as a cartoon
"after <authors> (<year>)". Changes made to each figure are listed with it. Full figures and derived
crops were made by a scratch script (not kept in the repository); the crop boxes are listed below so
they can be redone.

## Files removed from this folder (2026-12-06 review)

23 paper figures and crops written by a parallel task had no entry here (no recorded source version,
license or crop box) and no slide used them. They were moved out of the repository folder before any
commit (Bi 2023, Kochkov 2024, Kratzert 2018 and 2019, Lam 2023, Rasp 2020, Price 2025 Fig. 1,
Nearing 2024 Fig. 3ab and Rasp 2024 headline crops). If one is wanted later, restore it with an entry:
for Lam (2023) only the arXiv version (2212.12794) is CC BY 4.0, and for Kochkov (2024) only the Nature
version (the NeuralGCM arXiv 2311.07222 is not CC BY). klotz2022_fig10_hydrograph_quantile_ranges.png
was kept: it is Klotz et al. (2022) Fig. 10, entry below.

## Reproduced with credit

### The CO2 record

- noaagml2026_co2_data_mlo_full_record.png and noaagml2026_co2_trend_mlo_recent_monthly.png:
  NOAA Global Monitoring Laboratory, "Trends in Atmospheric Carbon Dioxide", Mauna Loa page,
  https://gml.noaa.gov/ccgg/trends/mlo.html (graphs dated 2026-November-19 in the lower right corner;
  PDF CreationDate 2026-11-19). Full record: monthly mean CO2 mole fraction (ppm) at Mauna Loa
  Observatory from 1958 (red) and the same values with the average seasonal cycle removed (black);
  Scripps Institution of Oceanography and NOAA GML measurements combined, with the Scripps, UC San
  Diego and NOAA logos in the plot. Recent: monthly means for 2021 to 2026 (red circles) and the
  seasonally corrected values with uncertainty bars (black squares).
  License: US-government work. GML disclaimer page (https://gml.noaa.gov/about/disclaimer.html):
  "The information on government servers are in the public domain, unless specifically annotated
  otherwise", with three conditions (do not claim it as your own, do not imply NOAA endorsement, do not
  modify it and present it as official). The Mauna Loa page itself carries no statement. The record
  before 1974 is Scripps data; the figure is a GML web product and is not annotated otherwise.
  File: the PDF versions (webdata/ccgg/trends/co2_data_mlo.pdf and co2_trend_mlo.pdf) rendered at
  2400 px wide with pdftoppm, white margin trimmed (2117 x 1516 and 2160 x 1516 px). No other change.
  Credit line (wording requested by GML): "Image provided by NOAA Global Monitoring Laboratory,
  Boulder, Colorado, USA (https://gml.noaa.gov); Mauna Loa CO2, Scripps and NOAA data, graph of
  2026-11-19. Public domain." For data used in code, cite the data product separately (GML asks for a
  separate data citation).

### Skill against lead time, persistence and climatology baselines (weather)

- rasp2024_fig4_rmse_vs_lead_time.png, rasp2024_fig6_crps_vs_lead_time.png and derived files:
  Rasp, S., Hoyer, S., Merose, A., Langmore, I., Battaglia, P., Russell, T., Sanchez-Gonzalez, A.,
  Yang, V., Carver, R., Agrawal, S., Chantry, M., Ben Bouallegue, Z., Dueben, P., Bromberg, C.,
  Sisk, J., Barrington, L., Bell, A., and Sha, F. (2024). WeatherBench 2: A benchmark for the next
  generation of data-driven global weather models. Journal of Advances in Modeling Earth Systems,
  16(6), e2023MS004019. https://doi.org/10.1029/2023MS004019 (arXiv:2308.15560).
  Fig. 4 (rmse_abs): global RMSE against lead time (0 to 10 days) for the year 2020 for eight headline
  variables (Z500, T850, Q700, WV850, T2M, MSLP, WS10, and 1 - SEEPS for TP24h); climatology (flat
  line) and persistence baselines, IFS HRES, IFS ENS mean, Pangu-Weather, GraphCast, NeuralGCM.
  Persistence error passes climatology within about 2 days for Z500; the deterministic models (IFS HRES,
  Pangu-Weather, GraphCast, NeuralGCM) approach the climatology error near day 10, while the IFS ENS mean
  stays well below it (read off the plot). Fig. 6 (crps_abs): global CRPS against lead
  time (0 to 15 days) for 2020, IFS ENS and NeuralGCM ENS against climatology; CRPS rises toward
  the climatology value with lead time.
  License: CC BY 4.0, Crossref record (vor); arXiv record is also CC BY 4.0 (abstract page).
  File: figures/rmse_abs.png and figures/crps_abs.png from the arXiv source (v2, 26 Jan 2024; v2 is the latest version, v3 does not exist),
  3000 x 3600 px, transparent background flattened onto white, white margin trimmed. Figure numbers
  are those of arXiv v2 (order of \includegraphics in body.tex); the journal numbering was not
  checked (Wiley refused the request).
  Credit line: "Rasp et al. (2024), JAMES 16:e2023MS004019, arXiv:2308.15560v2 Fig. 4, CC BY 4.0."
  (Fig. 6 for CRPS.)
  Derived files: rasp2024_fig4_z500_rmse_persistence_climatology.png (crop 0, 54, 1494, 882 of the
  source PNG: Z500 panel with the legend, 1439 x 812 px; this panel has no x-axis title, lead time in
  days, so put it on the slide) and rasp2024_fig6_z500_crps_climatology.png (same crop of crps_abs).
  Legend lettering is about 24 px tall at native size. Credit line says "Z500 panel cropped".

- price2025_fig3_crps_scorecard_spread_skill_rev.png, price2025_edfig8_crps_vs_lead_time.png and
  derived files: Price, I., Sanchez-Gonzalez, A., Alet, F., Andersson, T. R., El-Kadi, A., Masters,
  D., Ewalds, T., Stott, J., Mohamed, S., Battaglia, P., Lam, R., and Willson, M. (2025).
  Probabilistic weather forecasting with machine learning. Nature, 637, 84-90.
  https://doi.org/10.1038/s41586-024-08252-9 (published online 4 Dec 2024; issue 8044 of 2 Jan 2025,
  per Crossref).
  Fig. 3: (a) scorecard of CRPS of GenCast relative to ECMWF ENS for 2019 by variable, pressure level
  and lead time (1 to 15 days); caption: GenCast is better (P < 0.05) on 97.2% of the combinations;
  (b to f) spread/skill ratio against lead time for z500, q700, t850, 2t, 10u, both systems close to
  1; (g, h) relative economic value for 99.99th-percentile 2 m temperature and 10 m wind at 1, 5 and
  7 days. Extended Data Fig. 8: absolute CRPS and CRPS relative to ENS against lead time for ten
  variables, ENS, GenCast-Perturbed and GenCast.
  License: CC BY 4.0, Crossref record (vor) and license statement in the PMC copy (PMC11666454).
  File: Fig. 3 from media.springernature.com (41586_2024_8252_Fig3_HTML.png, 2161 x 1957 px),
  transparent background flattened onto white, white margin trimmed. Extended Data Fig. 8: embedded
  raster on page 20 of the PMC open-access PDF (4172 x 3154 px), extracted with pdfimages; the
  stand-alone JPEG in PMC is only 694 px wide.
  Credit line: "Price et al. (2025), Nature 637:84, Fig. 3, CC BY 4.0." (Extended Data Fig. 8 likewise.)
  Derived files: price2025_fig3a_crps_scorecard.png (rows 0 to 965, panel a with its colorbar);
  price2025_fig3bf_spread_skill.png (rows 995 to 1375, panels b to f, with the ENS / GenCast legend
  from the bottom of the figure pasted below); price2025_edfig8_surface_crps_2t_10u_msl.png (the 2t,
  10u and msl columns of the lower block, crop 1700, 1515, 4172, 3070, legend pasted below; top row
  absolute CRPS, bottom row CRPS relative to ENS; the y-axis titles were in the cut first column, so
  label the rows on the slide). Credit lines say "panels cropped, legend moved".

### Skill against lead time and intervals (hydrology)

- nearing2024_fig3_f1_vs_lead_time.png and nearing2024_fig3ab_f1_vs_lead_time_1yr_2yr.png:
  Nearing, G., Cohen, D., Dube, V., Gauch, M., Gilon, O., Harrigan, S., Hassidim, A., Klotz, D.,
  Kratzert, F., Metzger, A., Nevo, S., Pappenberger, F., Prudhomme, C., Shalev, G., Shenzis, S.,
  Tekalign, T. Y., Weitzner, D., and Matias, Y. (2024). Global prediction of extreme floods in
  ungauged watersheds. Nature, 627, 559-563. https://doi.org/10.1038/s41586-024-07145-1
  Fig. 3: distributions over gauges of the F1 score for flood events against lead time (0 to 7 days)
  for the LSTM-based AI model, with the GloFAS nowcast (0-day) as reference, for 1-, 2-, 5- and
  10-year return-period events (N = 2,406; 2,092; 1,068; 382 gauges, from the panel titles). The
  median F1 of the AI model decreases with lead time.
  License: CC BY 4.0, Crossref record (vor) and license statement in the PMC copy (PMC10954541).
  File: 41586_2024_7145_Fig3_HTML.png from media.springernature.com (2133 x 1055 px), no change.
  Derived: top row (rows 0 to 530, panels a and b with the legend). Credit line says "panels a, b cropped".
  Derived (2026-12-06, figscripts/lec26_forecasting_paper_crops.py): nearing2024_fig3b_f1_vs_lead_time_2yr.png,
  panel b (2-year return period events) with the legend stacked above it, 1032 x 511 px. Read off the plot:
  the median F1 of the AI model sits above the GloFAS nowcast median (dashed) at lead 0 to 4 days, about on
  it at 5 days, below it at 6 and 7 days. Credit line says "panel b cropped, legend moved".
  Credit line: "Nearing et al. (2024), Nature 627:559, Fig. 3, CC BY 4.0."

- klotz2022_fig8_probability_plot_reliability.png, klotz2022_fig10_hydrograph_intervals_weights.png
  and klotz2022_fig10a_hydrograph_intervals.png: Klotz, D., Kratzert, F., Gauch, M., Keefe Sampson,
  A., Brandstetter, J., Klambauer, G., Hochreiter, S., and Nearing, G. (2022). Uncertainty estimation
  with deep learning for rainfall-runoff modeling. Hydrology and Earth System Sciences, 26, 1673-1693.
  https://doi.org/10.5194/hess-26-1673-2022
  Fig. 8: probability plot (fraction of observations below each predicted quantile threshold against
  the threshold) and its deviation from the 1:1 line, for four LSTM-based uncertainty methods (CMAL,
  GMM, MCD, UMAL) over 531 CAMELS basins in the 10-year test period: a calibration (reliability)
  diagram for predictive distributions. Fig. 10: (a) daily streamflow of basin 14182500 with the
  5-95% and 25-75% ranges of the CMAL predictive distribution and the observation; (b) weights of the
  three mixture components. Basin 14182500 is USGS gauge "Little North Santiam River near Mehama, OR"
  (44.79 N, 122.58 W, USGS site service, read 2026-12-06). The streamflow axis has no unit in the figure.
  License: CC BY 4.0, article page ("This work is distributed under the Creative Commons Attribution
  4.0 License") and Crossref record.
  File: hess-26-1673-2022-f08-web.png (972 x 1344 px; the source allows no more) and f10-web.png
  (1391 x 1018 px), converted to RGB, white margin trimmed. Derived: Fig. 10 rows 0 to 500 (panel a
  with title). Credit line for the derived file says "panel a cropped".
  klotz2022_fig10_hydrograph_quantile_ranges.png is the same Fig. 10 (f10-web.png) with a tighter
  white-margin trim (1356 x 983 px); figscripts/lec26_forecasting_paper_crops.py derives
  klotz2022_fig10a_hydrograph_intervals.png from it (rows 0 to 47.8%).
  Derived (2026-12-06, figscripts/lec26_forecasting_paper_crops.py): klotz2022_fig8a_probability_plot.png,
  Fig. 8 rows 0 to 60% (title and panel a, without the deviation plot b and the bottom legend; the
  method names are written on the curves), 925 x 759 px. Credit line says "panel a cropped".
  Credit line: "Klotz et al. (2022), HESS 26:1673, Fig. 8, CC BY 4.0." (Fig. 10 likewise.)

### Trend plus seasonal models and an ML forecast (geodesy)

- bevis2014_fig1_pove_trajectory_model_seasonal.png and bevis2014_fig1_pove_up_seasonal.png:
  Bevis, M., and Brown, A. (2014). Trajectory models and reference frames for crustal motion geodesy.
  Journal of Geodesy, 88, 283-311. https://doi.org/10.1007/s00190-013-0685-5
  Fig. 1: daily east, north and up displacement (blue dots) at continuous GPS station POVE, Porto
  Velho, Brazil, about 2006 to 2012, and the best-fit standard linear trajectory model (red): linear
  trend plus a two-term Fourier series (annual and semiannual). The up component has an annual cycle
  of about 40 mm peak to peak, driven by seasonal water load in the Amazon Basin (caption); arrows mark
  a 50-year drought and wet seasons where the data depart from the fitted cycle. WRMS misfit 2.1, 2.2
  and 6.1 mm (E, N, U, from the figure).
  License: CC BY, "Open Access This article is distributed under the terms of the Creative Commons
  Attribution License" (last page of the journal PDF); Crossref gives creativecommons.org/licenses/by/2.0.
  File: vector figure on page 4 of the journal PDF rendered at 600 dpi with pdftoppm, cropped to the
  figure, caption removed (3021 x 1900 px). Derived: rows 1298 to 1900 (up component only, 3021 x 596).
  Derived (2026-12-06 review): bevis2014_fig1_pove_east_up_seasonal.png, rows 70 to 660 (east panel)
  and 1300 to 1890 (up panel) of the full file stacked with a 20 px white gap (3021 x 1200), north panel
  and the figure title row removed.
  Credit line: "Bevis & Brown (2014), J. Geod. 88:283, Fig. 1, CC BY 2.0." (Derived: "north panel removed"
  or "up panel cropped".)

- chen2023_fig6_sedr_lstm_predictions_errors.png and chen2023_fig6c_sedr_up_predictions.png:
  Chen, H., Lu, T., Huang, J., He, X., Yu, K., Sun, X., Ma, X., and Huang, Z. (2023). An improved
  VMD-LSTM model for time-varying GNSS time series prediction with temporally correlated noise.
  Remote Sensing, 15(14), 3694. https://doi.org/10.3390/rs15143694
  Fig. 6: test-period (2015.0 to 2022.9) predictions of daily E, N, U positions at station SEDR
  (122.22 W, 48.52 N, Table 1 of the paper; northwest Washington) by LSTM, VMD-LSTM and DVMD-LSTM
  against the observed series ("TURE" in the legend is the paper's spelling), and the prediction
  errors R. Data: ES3 (Extended Solid Earth Science ESDR System) combined GAMIT/GIPSY daily solutions.
  Split: training 2000.0 to 2011.9, validation 2012.0 to 2014.9, test 2015.0 to 2022.9 (Section 4.1).
  The forecast horizon and whether the VMD decomposition was fit before the split are not stated in
  the text read here; the predicted curves follow the day-to-day scatter, so check the setup before
  presenting this as a multi-day forecast.
  License: CC BY 4.0, page 1 of the journal PDF and Crossref record.
  File: remotesensing-15-03694-g006.png from mdpi-res.com (3094 x 2880 px), white margin trimmed.
  Derived: panel c (up) with the legend bar resized to the panel width and placed above it (1524 x 988);
  on 2026-12-06 rows 74 to 95 (between the legend labels and the panel, fragments of the tick labels of
  panels a and d) were set to white.
  Credit line: "Chen et al. (2023), Remote Sens. 15:3694, Fig. 6, CC BY 4.0." (Derived: "panel c
  cropped, legend resized".)

## Not reusable: redraw as a cartoon

| Paper | Figure | What it shows | Why not reusable |
|---|---|---|---|
| Hyndman, R. J., and Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22(4), 679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001 | Fig. 2 (numbering of the author preprint, robjhyndman.com/papers/mase.pdf; journal numbering not checked) | MASE against forecast horizon on the M3-competition series, one panel per data frequency (yearly, quarterly, monthly, other); the caption says five methods, the extracted legend text names Theta, Robust-Trend, ForecastPro and HKSG. Errors scaled by the in-sample one-step MAE of the naive (random walk) forecast, so values above 1 at long horizons are expected. Fig. 1: three example series with the hold-out start marked by a dashed line. Credit line: "After Hyndman & Koehler (2006), Int. J. Forecast. 22:679, Fig. 2." | Elsevier user license (Crossref); not open access |
| Gneiting, T., and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association, 102(477), 359-378. https://doi.org/10.1198/016214506000001437 | Figs. 3 and 4 (journal PDF hosted at sites.stat.washington.edu) | Fig. 3: scores of Gaussian predictive distributions for sea-level pressure over the Pacific Northwest, Jan to Jul 2000 (UW ensemble), against the inflation factor r of the ensemble spread; proper scores are optimized near the same r, improper ones are not. Fig. 4: nominal against actual coverage of central prediction intervals as r varies. Credit line: "After Gneiting & Raftery (2007), JASA 102:359, Fig. 4." | "© 2007 American Statistical Association" (journal PDF); no Crossref license |
| Gneiting, T., Balabdaoui, F., and Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. Journal of the Royal Statistical Society Series B, 69(2), 243-268. https://doi.org/10.1111/j.1467-9868.2007.00587.x | Fig. 1; Figs. 4 and 9 | Fig. 1: PIT histograms for an ideal, a climatological, an unfocused and Hamill's forecaster (a flat histogram is necessary but not sufficient). Fig. 4: PIT histogram and autocorrelation of PIT for persistence forecasts of hourly wind speed at the Stateline wind energy centre (Oregon-Washington border). Fig. 9: sharpness diagram, widths of central 50% and 90% prediction intervals for persistence, autoregressive and regime-switching (RST) forecasts. Credit line: "After Gneiting, Balabdaoui & Raftery (2007), J. R. Stat. Soc. B 69:243, Fig. 1." | "© 2007 Royal Statistical Society" (journal PDF); Crossref points to OUP's standard publication model; not open access |
| Hersbach, H. (2000). Decomposition of the continuous ranked probability score for ensemble prediction systems. Weather and Forecasting, 15(5), 559-570. https://doi.org/10.1175/1520-0434(2000)015<0559:DOTCRP>2.0.CO;2 | not read | Concept to redraw: CRPS as the integral of the squared difference between the forecast CDF (a step function for an ensemble) and the step function at the observation; Hersbach splits the ensemble CRPS into reliability, resolution and uncertainty, as for the Brier score. The figure number and content were not verified: journals.ametsoc.org and ametsoc.org refused automated requests. AMS copyright notices have granted use of figures in educational works with acknowledgment, but the current AMS reuse terms could not be read, so treat as not reusable until checked. Credit line: "After Hersbach (2000), Wea. Forecasting 15:559." | No Crossref license; AMS copyright; reuse terms not verified |
| Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. International Journal of Forecasting, 36(1), 54-74. https://doi.org/10.1016/j.ijforecast.2019.04.014 | not read | 100,000 series and 61 methods; point forecasts scored with sMAPE and MASE (combined as OWA) and, for the first time in the M series, prediction intervals scored. Figure numbers not read: ScienceDirect refused the request and no other full-text copy was found. Use for a text citation or redraw from the paper's tables after reading them. Credit line: "After Makridakis et al. (2020), Int. J. Forecast. 36:54." | CC BY-NC-ND 4.0 (Crossref, vor) |
| Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. International Journal of Forecasting, 38(4), 1346-1364. https://doi.org/10.1016/j.ijforecast.2021.11.013 | not read | Results of the M5 accuracy competition (Walmart unit sales). Figure numbers not read: ScienceDirect refused the request. Credit line: "After Makridakis et al. (2022), Int. J. Forecast. 38:1346." | CC BY-NC-ND 4.0 (Crossref, vor) |
