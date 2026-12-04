# Figures reproduced from published papers (lecture 23d, physics in a network)

Licenses were read on 2026-12-04: in the Crossref license record of each DOI, on the publisher's
article page or on page 1 of the journal PDF, or on the arXiv abstract page (license link under
"Access Paper"). Only CC BY 4.0 figures are reproduced. Papers whose figures are not reusable are
listed at the end with the figure to redraw as a cartoon "after <authors> (<year>)". Changes made to
each figure are listed with it.

## Physics in the loss and physics in the data (added 2026-12-04)

### Reproduced with credit

- cuomo2022_fig2_pinn_building_blocks.png: Cuomo, S., Schiano Di Cola, V., Giampaolo, F., Rozza, G.,
  Raissi, M., and Piccialli, F. (2022). Scientific machine learning through physics-informed neural
  networks: where we are and what's next. Journal of Scientific Computing, 92, 88, Figure 2
  (network N(x,t,θ) outputs u; automatic differentiation gives the derivatives; three loss terms:
  labeled data, boundary/initial conditions, PDE residual; weighted sum minimized).
  https://doi.org/10.1007/s10915-022-01939-z
  License: CC BY 4.0, "Open Access" statement on the last page of the journal PDF and Crossref record.
  (The arXiv version, 2201.05624, carries only the arXiv non-exclusive license; the figure is taken
  from the journal PDF.)
  File: embedded raster of Fig. 2 on page 7 of the journal PDF (1418 x 750 px), extracted with
  pdfimages, white margin trimmed. Formula lettering is about 14 px tall at native size.
  Credit line: "Cuomo et al. (2022), J. Sci. Comput. 92:88, Fig. 2, CC BY 4.0."
  Derived file (2026-12-04, recropped the same day): cuomo2022_fig2_loss_terms.png, the crop (330, 68, 1418, 506)
  of Fig. 2, the dashed "Physics Informed Network" box closed on all four sides: the output u, its derivatives by
  automatic differentiation and the three loss terms; the network N(x, t, theta), the AutoDiff icon and the feedback
  box cut, so the lettering is readable on the literature slide. Made by figscripts/lec23d_physics_in_networks_figs.py.
  Credit line says "cropped".
- harder2023_fig8_soft_vs_hard_constraint_tcw.png and harder2023_fig1_softmax_constraint_layer.png:
  Harder, P., Hernandez-Garcia, A., Ramesh, V., Yang, Q., Sattegeri, P., Szwarcman, D., Watson, C.,
  and Rolnick, D. (2023). Hard-constrained deep learning for climate downscaling. Journal of Machine
  Learning Research, 24(365), 1-40, Figures 8 and 1. https://jmlr.org/papers/v24/23-0158.html
  (arXiv:2208.05424). Fig. 8: one ERA5 total column water test sample (TCW4 data set, 4x upsampling):
  low-resolution input, CNN unconstrained, CNN soft-constrained (mass constraint as an extra loss
  term), four hard-constraint layers, high-resolution truth; the caption states that artifacts are
  amplified by soft constraining and decreased by hard constraining. Fig. 1: softmax constraint layer
  that makes the mean of each predicted 2x2 super-pixel equal the low-resolution pixel.
  License: CC BY 4.0, footer of page 1 of the JMLR PDF ("License: CC-BY 4.0"); the arXiv record is
  also CC BY 4.0.
  File: images/wc4.png (Fig. 8, 1152 x 576 px, saved at 970 x 477 px after trimming; the source
  allows no more) and images/contraining.PNG (Fig. 1, 1488 x 635 px after trimming) from the arXiv
  source (v3), transparent background flattened onto white, white margin trimmed. Numbering checked
  against the JMLR PDF. Fig. 8 colorbar tick labels are about 10 px tall at native size.
  Credit line: "Harder et al. (2023), JMLR 24(365), Fig. 8, CC BY 4.0." (Fig. 1 for the layer diagram.)
  Derived file (2026-12-04): harder2023_fig8_lr_hr_soft_smcl.png, four panels of Fig. 8 with their titles, rearranged
  2 x 2 (LR input and HR truth on top; CNN soft-constrained and SmCL CNN, the softmax constraint layer of Fig. 1,
  below); the other four panels and the colorbar cut. Made by figscripts/lec23d_physics_in_networks_figs.py. Credit
  line on the slide says "four panels cropped and rearranged, colorbar cut".
- rasp2018_fig5b_generalization_warmer_climate.png: Rasp, S., Pritchard, M. S., and Gentine, P.
  (2018). Deep learning to represent subgrid processes in climate models. arXiv:1806.04731 (v3),
  Figure 5B (global-mean mass-weighted absolute temperature difference to the cloud-resolving
  reference SPCAM versus SST increase 0 to 4 K; network trained on the reference climate only
  (NNCAM) drifts to about 2.4 K at +4 K, the network trained on reference and +4 K data
  (NNCAM-ref+4K) stays near 0.5 K at every increment; values read off the plot). Published in PNAS, 115, 9684-9689 (2018),
  https://doi.org/10.1073/pnas.1810286115, under CC BY-NC-ND 4.0 (Crossref and Europe PMC); the
  license below covers the arXiv version only.
  License: CC BY 4.0, arXiv abstract page.
  File: Fig5.pdf from the arXiv source rendered at 900 dpi with pdftoppm, cropped to panel B,
  panel letter removed, white margin trimmed (1631 x 1364 px).
  Credit line: "Rasp et al. (2018), arXiv:1806.04731, Fig. 5B, panel B cropped, panel letter removed, CC BY 4.0."
- yuval2020_fig1_precipitable_water_hires_coarse_rf.png and yuval2020_fig2_precipitation_vs_latitude.png:
  Yuval, J., and O'Gorman, P. A. (2020). Stable machine-learning parameterization of subgrid processes
  for climate modeling at a range of resolutions. Nature Communications, 11, 3295, Figures 1 and 2.
  https://doi.org/10.1038/s41467-020-17142-3
  Fig. 1: snapshots of column-integrated precipitable water from an idealized equatorial-beta-plane
  atmosphere model: high-resolution run, run at 8x coarser grid spacing, and the coarse run with a
  random forest parameterization trained on coarse-grained high-resolution output. Fig. 2: zonal-mean
  and 99.9th-percentile precipitation versus latitude for the same three runs.
  License: CC BY 4.0, article page ("Rights and permissions") and Crossref record.
  File: full-size images from the article page (Fig. 1, 1299 x 905 px; Fig. 2, 1381 x 568 px),
  saved as PNG with no other change.
  Credit line: "Yuval & O'Gorman (2020), Nat. Commun. 11:3295, Fig. 1, CC BY 4.0." (Fig. 2 likewise.)
  Derived files (2026-12-04): yuval2020_fig1abc_no_colorbar.png, panels a to c of Fig. 1 with their axes, the
  colorbar cut (crop 0, 0, 1162, 905; slide "2020: trained on coarse-grained high-resolution runs", credit says
  "colorbar cut"); yuval2020_fig1abc_tropics.png, the same cut at row 690, just below the 45S tick (literature
  slide thumbnail, credit says "cropped"). Both made by figscripts/lec23d_physics_in_networks_figs.py.
  Derived file (2026-12-04): yuval2020_fig2a_mean_precipitation.png, panel a of Fig. 2 (mean precipitation), the
  panel letter painted white, made by figscripts/lec23d_physics_in_networks_figs.py. Credit line on the slide says
  "panel a cropped, letter removed".

### Not reusable: redraw as a cartoon

- Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019). Physics-informed neural networks: a deep
  learning framework for solving forward and inverse problems involving nonlinear partial differential
  equations. Journal of Computational Physics, 378, 686-707. https://doi.org/10.1016/j.jcp.2018.10.045
  License: Elsevier user license (Crossref); arXiv preprints 1711.10561 and 1711.10566 carry the arXiv
  non-exclusive license. Not reusable.
  Figure to redraw: Fig. 1 of arXiv:1711.10561 (Part I), Burgers' equation: predicted u(t,x) with the
  initial and boundary training points (10,000 collocation points), and three time snapshots compared
  with the exact solution. The JCP numbering was not checked (ScienceDirect refused the request).
  The paper has no network schematic; Cuomo et al. (2022) Fig. 2 above serves that purpose.
  Credit line: "After Raissi et al. (2019), J. Comput. Phys. 378:686."
- Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., and Yang, L. (2021).
  Physics-informed machine learning. Nature Reviews Physics, 3, 422-440.
  https://doi.org/10.1038/s42254-021-00314-5
  License: Springer Nature, not open access (Crossref TDM license only). Not reusable.
  Figures to redraw: Box 2 figure, "Principles of physics-informed learning": observational bias
  (physics in the data), inductive bias (physics in the architecture), learning bias (physics in the
  loss). Box 1 figure: three regimes from "lots of physics, small data" to "no physics, big data".
  Box 3: PINN for the viscous Burgers' equation with L = w_data L_data + w_PDE L_PDE.
  (Read in the OSTI-hosted manuscript, https://www.osti.gov/servlets/purl/2282016.)
  Credit line: "After Karniadakis et al. (2021), Nat. Rev. Phys. 3:422, Box 2."
- Kashinath, K., Mustafa, M., Albert, A., Wu, J.-L., Jiang, C., Esmaeilzadeh, S., Azizzadenesheli, K.,
  Wang, R., Chattopadhyay, A., Singh, A., Manepalli, A., Chirila, D., Yu, R., Walters, R., White, B.,
  Xiao, H., Tchelepi, H. A., Marcus, P., Anandkumar, A., Hassanzadeh, P., and Prabhat (2021).
  Physics-informed machine learning: case studies for weather and climate modelling. Philosophical
  Transactions of the Royal Society A, 379, 20200093. https://doi.org/10.1098/rsta.2020.0093
  License: "Published by the Royal Society. All rights reserved." (page 1 of the journal PDF);
  Unpaywall lists it as closed. Not reusable.
  Figures to redraw: Fig. 1, constrained GAN, a standard GAN plus a loss term that matches high-order
  statistics; Fig. 2, turbulent kinetic energy fields and spectra of Rayleigh-Bénard convection: the
  constrained GAN follows the -5/3 spectrum except at the highest wavenumbers. Both are reproduced in
  the paper from Wu et al. (2020, J. Comput. Phys.).
  Credit line: "After Kashinath et al. (2021), Phil. Trans. R. Soc. A 379:20200093, Fig. 2 (from Wu et al. 2020)."
- Ham, Y.-G., Kim, J.-H., and Luo, J.-J. (2019). Deep learning for multi-year ENSO forecasts. Nature,
  573, 568-572. https://doi.org/10.1038/s41586-019-1559-7
  License: Springer Nature, not open access (Crossref; Unpaywall: closed). Not reusable.
  Figures to redraw: Fig. 1, "Architecture of the CNN model used for the ENSO forecasts"; Fig. 2,
  "ENSO correlation skill in the CNN model". Abstract: the CNN is trained first on CMIP5 historical
  simulations, then on reanalysis from 1871 to 1973, and validated from 1984 to 2017. Only the figure
  titles and the abstract were readable without a subscription.
  Credit line: "After Ham et al. (2019), Nature 573:568, Fig. 1."
- Reichstein, M., Camps-Valls, G., Stevens, B., Jung, M., Denzler, J., Carvalhais, N., and Prabhat
  (2019). Deep learning and process understanding for data-driven Earth system science. Nature, 566,
  195-204. https://doi.org/10.1038/s41586-019-0912-1
  License: Springer Nature, not open access (Crossref TDM license only). Not reusable.
  Figures to redraw: Fig. 3, "Linkages between physical models and machine learning"; Fig. 4, hybrid
  modelling as a deep network followed by one or several physical layers. Only figure titles were
  readable without a subscription.
  Credit line: "After Reichstein et al. (2019), Nature 566:195, Fig. 3."

## Physics in the inputs and physics in the architecture (added 2026-12-04)

Licenses read on 2026-12-04 in the Crossref record of each DOI, in the license statement of the
article's full-text XML in Europe PMC (PubMed Central open-access copy), and on the arXiv abstract
page. Journal figures were taken from the PubMed Central open-access copy (pmc-oa-opendata bucket);
science.org and royalsocietypublishing.org refused automated requests.

### Reproduced with credit

- beucler2024_fig1_climate_invariant_input_transforms.png: Beucler, T., Gentine, P., Yuval, J.,
  Gupta, A., Peng, L., Lin, J., Yu, S., Rasp, S., Ahmed, F., O'Gorman, P. A., Neelin, J. D.,
  Lutsko, N. J., and Pritchard, M. (2024). Climate-invariant machine learning. Science Advances,
  10(6), eadj7250, Figure 1. https://doi.org/10.1126/sciadv.adj7250 (arXiv:2112.08440)
  Fig. 1: distributions of raw inputs (latent heat flux, temperature, specific humidity) and outputs
  (subgrid heating and moistening) in a cold (blue) and a warm (red) climate do not overlap; after
  physical transformations of the inputs (relative humidity, plume buoyancy, latent heat flux scaled
  by a humidity difference) the two climates overlap, so one mapping holds in both climates.
  Physics in the inputs.
  License: CC BY ("Creative Commons Attribution license", license statement in the PMC copy,
  PMC10849594); the arXiv record is also CC BY 4.0. Crossref carries no license field.
  File: page 3 of the journal PDF (PMC open-access copy) rendered at 500 dpi with pdftoppm, cropped
  to the figure (caption and page header removed), resized to 2400 x 2059 px.
  Credit line: "Beucler et al. (2024), Sci. Adv. 10:eadj7250, Fig. 1, CC BY 4.0."
  Derived file (2026-12-04): beucler2024_fig1_q_rh_panels.png, the specific humidity panel (raw inputs) and the
  relative humidity panel (transformed inputs) cropped inside their frames and placed side by side (the bottom edge
  stops under the tick labels, above the frame line and the start of the arrow that leaves the q panel), made by
  figscripts/lec23d_physics_in_networks_figs.py. Credit line on the slide says "q and RH panels cropped and placed
  side by side".
- kochkov2024_fig1_neuralgcm_dynamical_core_learned_physics.png: Kochkov, D., Yuval, J., Langmore, I.,
  Norgaard, P., Smith, J., Mooers, G., Klöwer, M., Lottes, J., Rasp, S., Düben, P., Hatfield, S.,
  Battaglia, P., Sanchez-Gonzalez, A., Willson, M., Brenner, M. P., and Hoyer, S. (2024). Neural
  general circulation models for weather and climate. Nature, 632, 1060-1066, Figure 1.
  https://doi.org/10.1038/s41586-024-07744-y (arXiv:2311.07222)
  Fig. 1: (a) learned encoder, then a differentiable dynamical core (dynamic tendencies) and a learned
  physics module (physics tendencies) combined by an ODE solver, repeated n times, then a learned
  decoder; (b) the learned physics is a neural network acting column by column. Physics in the
  architecture.
  License: CC BY 4.0, article "Open Access" statement (PMC11357988) and Crossref record (vor). The
  arXiv record carries only the non-exclusive license, so the figure is taken from the journal.
  File: full-size image from media.springernature.com (41586_2024_7744_Fig1_HTML.png, 2107 x 963 px),
  transparent background flattened onto white, white margin trimmed.
  Credit line: "Kochkov et al. (2024), Nature 632:1060, Fig. 1, CC BY 4.0."
- williams2024_fig1a_shred_architecture.png and williams2024_fig3a_shred_sst_three_sensors.png:
  Williams, J. P., Zahn, O., and Kutz, J. N. (2024). Sensing with shallow recurrent decoder networks.
  Proceedings of the Royal Society A, 480(2298), 20240054. https://doi.org/10.1098/rspa.2024.0054
  (arXiv:2301.12011, v2 of 5 Jun 2024).
  Fig. 1A: time series at a few sensor locations, fed to stacked LSTM layers, then a shallow decoder
  network that maps the last hidden state to the full field. Fig. 3A: weekly sea-surface temperature
  (NOAA weekly means 1992-2019, Reynolds et al. 2002, per the paper) reconstructed from 3 sensors, ground truth vs SHRED vs QR/POD, two
  snapshots. The maps are SST with the mean field subtracted (an anomaly; arXiv v2 text: "The contour plots shown
  in panel A of Figure 3 show the ground truth and reconstructions with the mean field subtracted"); the colorbar
  has ticks from -4.0 to 4.0 and no units. Physics in the architecture (a recurrent encoder of
  sensor histories, small decoder).
  License: CC BY 4.0, Crossref record of the journal article (vor) and arXiv abstract page.
  File: Diagram.png (2172 x 698 px) and CbarSSTRecons.png (2048 x 2145 px) from the arXiv v2 source,
  transparent background flattened onto white, white margin trimmed. Figure numbers are those of
  arXiv v2; the journal numbering was not checked (publisher page refused the request).
  Credit line: "Williams, Zahn & Kutz (2024), arXiv:2301.12011v2, Fig. 3A; Proc. R. Soc. A 480:20240054, CC BY 4.0"
  (cite the arXiv version, whose numbering was used; "Fig. 1, panel A only" for the architecture: panels B to D of
  Fig. 1 are not in Diagram.png).
  Derived file (2026-12-04): williams2024_fig3a_truth_shred_rows.png, the "Ground Truth" and "SHRED (3 Sens.)" rows of
  Fig. 3A (both snapshots); the title, the QR/POD row and the colorbar cut. Made by
  figscripts/lec23d_physics_in_networks_figs.py for the literature slide, where the full figure was unreadable as a
  thumbnail, and again under Fig. 1A on the SHRED architecture slide. Credit line says "two rows cropped".
- gao2026_fig1_sindy_shred_sst_architecture.png: Gao, M. L., Williams, J. P., and Kutz, J. N. (2026).
  Sparse identification of nonlinear dynamics and Koopman operators with Shallow Recurrent Decoder
  Networks. Proceedings of the National Academy of Sciences, 123(16), e2508144123, Figure 1.
  https://doi.org/10.1073/pnas.2508144123 (arXiv:2501.13329)
  Fig. 1: (A) global SST maps sampled at three sensors, GRU encoder, latent states z whose time
  evolution is fit by a sparse SINDy model (three printed equations), shallow decoder back to the SST
  map; (B) loss = SHRED reconstruction + ensemble SINDy term + sparsity penalty; (C) loss surface.
  Physics in the architecture (interpretable latent dynamics), also uses a loss term.
  License: CC BY 4.0, Crossref record (vor) and license statement in the PMC copy (PMC13099575).
  The arXiv record carries only the non-exclusive license, so the figure is taken from the journal.
  File: pnas.2508144123fig01.jpg from the PMC open-access copy (4134 x 2697 px), resized to
  2400 x 1560 px. Panel A alone (top 2/3) is the method; crop it if the type reads too small.
  Credit line: "Gao, Williams & Kutz (2026), PNAS 123:e2508144123, Fig. 1, CC BY 4.0."
  Derived file (2026-12-04): gao2026_fig1a_sindy_shred.png, the top 70% of the figure (panel A), with the letter
  and the top of panel C painted white, made by figscripts/lec23d_physics_in_networks_figs.py. License confirmed
  again on 2026-12-04 in the Crossref record (creativecommons.org/licenses/by/4.0).
- champion2019_fig1_sindy_autoencoder.png: Champion, K., Lusch, B., Kutz, J. N., and Brunton, S. L.
  (2019). Data-driven discovery of coordinates and governing equations. Proceedings of the National
  Academy of Sciences, 116(45), 22445-22451, Figure 1. https://doi.org/10.1073/pnas.1906995116
  (arXiv:1904.02107)
  Fig. 1: (A) autoencoder x -> z -> x-hat; (B) SINDy on the latent coordinates, dz/dt = Theta(z) Xi
  with a sparse coefficient matrix Xi; inset: loss = reconstruction + SINDy loss in dx/dt + SINDy loss
  in dz/dt + L1 penalty on Xi. Physics in the architecture (latent space forced to follow a sparse
  ODE).
  License: CC BY 4.0, Crossref record (vor) and license statement in the PMC copy (PMC6842598). The
  arXiv record carries only the non-exclusive license.
  File: page 3 of the journal PDF (PMC open-access copy) rendered at 500 dpi, cropped to the figure
  (caption and body text removed), 2262 x 1241 px.
  Credit line: "Champion et al. (2019), PNAS 116:22445, Fig. 1, CC BY 4.0."

### Not reusable: redraw as a cartoon

| Paper | Figure | What it shows | Why not reusable |
|---|---|---|---|
| Brunton, S. L., Proctor, J. L., and Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. PNAS, 113(15), 3932-3937. https://doi.org/10.1073/pnas.1517384113 (arXiv:1509.03580) | Fig. 1 | SINDy on the Lorenz system: measure x(t) and dx/dt, build a library Theta(X) of candidate terms (1, x, y, z, x^2, xy, ...), sparse regression gives a coefficient matrix Xi with few nonzero entries, the identified system reproduces the attractor. Credit line: "After Brunton, Proctor & Kutz (2016), PNAS 113:3932, Fig. 1." | PNAS user license (Crossref), not in the PMC open-access subset; arXiv non-exclusive license |
| Rudy, S. H., Brunton, S. L., Proctor, J. L., and Kutz, J. N. (2017). Data-driven discovery of partial differential equations. Science Advances, 3(4), e1602614. https://doi.org/10.1126/sciadv.1602614 (arXiv:1609.06401) | Fig. 1 | PDE-FIND on vorticity snapshots of flow past a cylinder: (1a) snapshots, (1b) numerical derivatives compiled into a library matrix Theta, (2) sparse regression picks the active terms, recovering the vorticity equation. Credit line: "After Rudy et al. (2017), Sci. Adv. 3:e1602614, Fig. 1." | CC BY-NC (license statement in the PMC copy, PMC5406137); arXiv non-exclusive license |
| Beucler, T., Pritchard, M., Rasp, S., Ott, J., Baldi, P., and Gentine, P. (2021). Enforcing analytic constraints in neural networks emulating physical systems. Physical Review Letters, 126(9), 098302. https://doi.org/10.1103/PhysRevLett.126.098302 (arXiv:1909.00912) | Fig. 2 (ACnet); Fig. 1 (framework); Fig. 3 (result) | Fig. 2: a standard network predicts part of the outputs; the remaining outputs are computed by fixed constraint layers so that column energy and water budgets close exactly. Fig. 1: constraints written as C [x; y] = 0. Fig. 3: MSE and constraint residual for unconstrained, loss-constrained (weight alpha) and architecture-constrained networks of convective heating and moistening. Numbering from arXiv v5; PRL numbering not checked. Credit line: "After Beucler et al. (2021), Phys. Rev. Lett. 126:098302, Fig. 2." | APS default license (Crossref); arXiv non-exclusive license |
