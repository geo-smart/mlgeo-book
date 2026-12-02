# Figures reproduced from published papers (lecture 23c, encoder-decoders)

Licenses were read on 2026-12-02: on the publisher's article page (Nature
Communications, Nature), on the arXiv abstract page (license link under
"Access Paper"), or in the LaTeX source of the arXiv paper (Transformer
permission statement), or on page 1 of the journal PDF (JMLR, Switch Transformer). Changes made to each figure are listed with it.

## Reproduced with credit

- mousavi2020_fig1_eqtransformer_multitask_architecture.png: Mousavi, S. M., Ellsworth, W. L., Zhu, W.,
  Chuang, L. Y., and Beroza, G. C. (2020). Earthquake transformer: an attentive deep-learning model for
  simultaneous earthquake detection and phase picking. Nature Communications, 11, 3952, Figure 1.
  https://doi.org/10.1038/s41467-020-17591-w
  License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), article page.
  File: full-size image from the article page, white margin trimmed.
  Credit line: "Mousavi et al. (2020), Nat. Commun. 11:3952, Fig. 1, CC BY 4.0."
- he2021_fig1_masked_autoencoder.png: He, K., Chen, X., Xie, S., Li, Y., Dollár, P., and Girshick, R. (2021).
  Masked autoencoders are scalable vision learners. arXiv:2111.06377 (v3), Figure 1. Published in
  CVPR 2022, 15979-15988, https://doi.org/10.1109/CVPR52688.2022.01553 (IEEE copyright; the license
  below covers the arXiv version only).
  License: CC BY 4.0, arXiv abstract page.
  File: fig/arch.pdf from the arXiv source, rendered at 300 dpi, white margin trimmed.
  Credit line: "He et al. (2021), arXiv:2111.06377, Fig. 1, CC BY 4.0."
  Caveat (2026-12-02 review): the patches are cut from a photograph of a flamingo whose source the paper does not
  state. The captions of Figs. 2, 4 and 10 say "ImageNet validation images"; if this photograph has the same origin,
  its photographer holds the copyright and the authors' CC BY grant does not cover it. Not confirmed. Low risk for a
  scholarly slide; to remove all doubt, replace the slide by a redrawing "after He et al. (2022)".
- fedus2022_fig2_switch_expert_routing.png: Fedus, W., Zoph, B., and Shazeer, N. (2022). Switch Transformers:
  scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning
  Research, 23(120), 1-39, Figure 2. https://jmlr.org/papers/v23/21-0998.html (arXiv:2101.03961)
  License: CC BY 4.0, footer of page 1 of the JMLR PDF ("License: CC-BY 4.0, see
  https://creativecommons.org/licenses/by/4.0/"). The arXiv record carries only the non-exclusive
  license, so the figure is taken from the JMLR PDF.
  File: page 4 of the JMLR PDF rendered at 300 dpi, cropped to the diagram (caption removed).
  Credit line: "Fedus et al. (2022), JMLR 23(120), Fig. 2, CC BY 4.0."
- liu2024_fig1_seislm_masked_waveform_pretraining.png: Liu, T., Münchmeyer, J., Laurenti, L., Marone, C.,
  de Hoop, M. V., and Dokmanić, I. (2024). SeisLM: a foundation model for seismic waveforms.
  arXiv:2410.15765 (v1), Figure 1 (ConvNet encoder on 3-component waveforms, masked time steps,
  transformer, vector-quantized targets, contrastive loss). Not peer reviewed at the version used.
  License: CC BY 4.0, arXiv abstract page.
  File: page 3 of the arXiv PDF rendered at 300 dpi, cropped to the diagram (caption removed).
  Credit line: "Liu et al. (2024), arXiv:2410.15765, Fig. 1, CC BY 4.0." Shown as a thumbnail on the slide
  "This lecture in the literature" (refs/lec23c_refs.qmd).
- szwarcman2024_fig3_prithvi_eo2_masked_pretraining.png: Szwarcman, D., Roy, S., Fraccaro, P., Gíslason, Þ. E.,
  Blumenstiel, B., Ghosal, R., de Oliveira, P. H., Almeida, J. L. de S., Sedona, R., Kang, Y., Chakraborty, S.,
  Wang, S., Gomes, C., Kumar, A., Truong, M., Godwin, D., Lee, H., Hsu, C.-Y., Lal, R., Asanjan, A. A.,
  Mujeci, B., Shidham, D., Keenan, T., Arevalo, P., Li, W., Alemohammad, H., Olofsson, P., Hain, C.,
  Kennedy, R., Zadrozny, B., Bell, D., Cavallaro, G., Watson, C., Maskey, M., Ramachandran, R., and
  Bernabe Moreno, J. (2024). Prithvi-EO-2.0: a versatile multi-temporal foundation model for Earth
  observation applications. arXiv:2412.02732 (v3, 2026-03-06), Figure 3 (multi-temporal satellite input,
  3D patch embedding with lat/lon and date encodings, masking, transformer encoder, lighter decoder,
  reconstructed image).
  License: CC BY 4.0, arXiv abstract page.
  File: page 4 of the arXiv PDF rendered at 300 dpi, cropped to the diagram (caption removed).
  Credit line: "Szwarcman et al. (2024), arXiv:2412.02732, Fig. 3, CC BY 4.0."

## Not reusable: redraw as a cartoon "after <authors> (<year>)"

| Paper | Figure | What it shows | Why not reusable |
|---|---|---|---|
| Hinton, G. E., and Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. Science, 313, 504-507. https://doi.org/10.1126/science.1127647 | Fig. 1 | Pretraining a stack of RBMs (layers 2000-1000-500-30), unrolling them into an encoder and decoder that share weights, then fine-tuning with backpropagation | Science copyright, no open license (Crossref lists none) |
| Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015, Lecture Notes in Computer Science, 234-241. arXiv:1505.04597. https://doi.org/10.1007/978-3-319-24574-4_28 | Fig. 1 | The U: contracting path (3x3 conv, 2x2 max pool), expanding path (2x2 up-conv), copy-and-crop skip connections, channel counts and map sizes on each box | arXiv non-exclusive distribution license; Springer chapter not open access |
| Zhu, W., and Beroza, G. C. (2019). PhaseNet: a deep-neural-network-based seismic arrival-time picking method. Geophysical Journal International, 216(1), 261 (volume, issue and first page from the article URL). arXiv:1803.03211. https://doi.org/10.1093/gji/ggy423 | Fig. 5 | 1-D U-Net on 3-component seismograms (3 x 3001 samples in), four down and four up stages with skip connections, softmax output of P, S and noise probability | arXiv non-exclusive license; GJI page: OUP Standard Journals Publication Model, subscriber only |
| Zhu, W., Mousavi, S. M., and Beroza, G. C. (2019). Seismic signal denoising and decomposition using deep neural networks. IEEE Trans. Geosci. Remote Sens., 57(11), 9476-9488. arXiv:1811.02695. https://doi.org/10.1109/TGRS.2019.2926772 | Fig. 1 (architecture), Fig. 2 (data flow) | Fig. 1: U-Net style network on the real and imaginary STFT of noisy data, output two masks (signal, noise). Fig. 2: STFT, network, masks, inverse STFT to signal and noise waveforms | arXiv non-exclusive license; IEEE copyright |
| Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., and Dean, J. (2017). Outrageously large neural networks: the sparsely-gated mixture-of-experts layer. ICLR 2017. arXiv:1701.06538 | Fig. 1 | A gating network picks k of n expert networks per input and weights their outputs (the figure draws 2; the language-model and translation experiments use k = 4, or k = 2 at each level of the hierarchical layers; section 5 of arXiv:1701.06538, read 2026-12-02) | arXiv non-exclusive license, no permission statement |
| Jakubik, J., Roy, S., Phillips, C. E., Fraccaro, P., Godwin, D., Zadrozny, B., Szwarcman, D., Gomes, C., Nyirjesy, G., Edwards, B., and 22 others (2023). Foundation models for generalist geospatial artificial intelligence. arXiv:2310.18660 (v2) | Fig. 3; Fig. 4 | Fig. 3: masked autoencoder for multi-temporal, multi-spectral HLS (Harmonized Landsat Sentinel-2) images. Fig. 4: one pretrained encoder, then separate fine-tuning heads (segmentation or regression) for each downstream task | arXiv non-exclusive license (use Szwarcman et al. 2024 Fig. 3, CC BY, for the same idea) |
| Nguyen, T., Brandstetter, J., Kapoor, A., Gupta, J. K., and Grover, A. (2023). ClimaX: a foundation model for weather and climate. ICML 2023. arXiv:2301.10343 (v5) | Fig. 1; Fig. 2 | Fig. 1: one pretrained model, many weather and climate tasks (global and regional forecasting, projection, downscaling). Fig. 2: each variable tokenized separately, variable aggregation by cross-attention, position and lead-time embeddings, ViT backbone, prediction head | arXiv non-exclusive license; PMLR proceedings carry no open license |
| Dryden, N., and Hoefler, T. (2022). Spatial mixture-of-experts. NeurIPS 2022. arXiv:2211.13491 | Fig. 2 | A gate routes each location of a gridded input to a subset of experts; the gate is trained with a routing loss built from the error signal (caption of Fig. 2). Tested on heat diffusion (Fig. 3) and on medium-range weather prediction. The closest case found of experts inside a network on gridded geoscience fields; not a U-Net | arXiv non-exclusive license |

## Crops made for the slides

- mousavi2020_fig1_crop_encoder_end_three_decoders_shortened.png: made on 2026-12-02 with PIL for lecture 23c from
  mousavi2020_fig1_eqtransformer_multitask_architecture.png. First cropped to rows 1255 to 2480 (full width): the last LSTM
  and the two global-attention blocks of the encoder, then the three decoders and their outputs. Then the middle of each
  decoder is cut out: rows 0 to 605 of that crop (down to the second upsampling block of each decoder) and rows 965 to
  1225 (the sigmoid layer and the outputs), joined with an 80-pixel white band in which three dots mark the five
  upsampling blocks left out. This keeps the type at about 20 px on a 1600 x 900 slide. CC BY 4.0 allows the change;
  it is stated in the slide's credit line.
- fedus2022_fig2_crop_switching_layer.png: made on 2026-12-02 with PIL from fedus2022_fig2_switch_expert_routing.png,
  box (697, 149, 1610, 478) in pixels: the switching layer only (two routers, four experts FFN 1 to 4 for each of two
  tokens, router probabilities p = 0.65 and p = 0.8). The transformer block on the left and the token labels are cut,
  so that the expert labels show at about 26 px on a 1600 x 900 slide. The change is stated in the slide's credit line.

## Licensed, not used in the deck (link to the article instead)

These files are not in this folder: book/slides/2026 is copied whole into the public site (.github/workflows/build.yaml),
whose content is CC BY 4.0, and these licenses do not allow that. Kept here as records; the files were moved out of the
repository on 2026-12-02. The speaker notes of the slide "Foundation models for Earth observation" tell the instructor
to open Aurora's Fig. 1 on nature.com in class.

- bodnar2025_fig1_aurora_foundation_model.png: Bodnar, C., Bruinsma, W. P., Lucic, A., Stanley, M., Allen, A.,
  Brandstetter, J., Garvan, P., Riechert, M., Weyn, J. A., Dong, H., Gupta, J. K., Thambiratnam, K.,
  Archibald, A. T., Wu, C.-C., Heider, E., Welling, M., Turner, R. E., and Perdikaris, P. (2025).
  A foundation model for the Earth system. Nature, 641, 1180, Figure 1.
  https://doi.org/10.1038/s41586-025-09005-y
  License: CC BY-NC-ND 4.0 (https://creativecommons.org/licenses/by-nc-nd/4.0/), article page.
  Non-commercial use with credit is allowed; adapted material may not be shared, so the figure is kept
  whole and unchanged (only its transparent background flattened onto white). Do not crop or annotate it.
  Credit line: "Bodnar et al. (2025), Nature 641:1180, Fig. 1, CC BY-NC-ND 4.0, unchanged."
- bodnar2025_extfig3_aurora_encoder_decoder.png: same article as above, Extended Data Figure 3
  ("Aurora is an encoder-decoder model with a 3D latent representation"; a, encoder; b, decoder).
  License: CC BY-NC-ND 4.0, article page (same statement as Fig. 1).
  File: full-size image linked from the article's figure page (41586_2025_9005_Fig8_ESM.jpg, 2166 x 1597 px),
  saved as PNG with no other change. Do not crop or annotate it.
  Credit line: "Bodnar et al. (2025), Nature 641:1180, Extended Data Fig. 3, CC BY-NC-ND 4.0, unchanged."
- vaswani2017_fig1_transformer_encoder_decoder.png: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J.,
  Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I. (2017). Attention is all you need.
  Advances in Neural Information Processing Systems 30. arXiv:1706.03762 (v7), Figure 1.
  License: permission statement on page 1 of the arXiv paper (read in ms.tex of the arXiv source):
  "Provided proper attribution is provided, Google hereby grants permission to reproduce the tables
  and figures in this paper solely for use in journalistic or scholarly works." The arXiv record
  itself carries only the arXiv non-exclusive distribution license.
  File: Figures/ModalNet-21.png from the arXiv source, white margin trimmed.
  Credit line: "Vaswani et al. (2017), arXiv:1706.03762, Fig. 1. Reproduced with permission from Google for scholarly use."

## CC BY, not used in the deck (kept outside the published folder)

Moved out of book/slides/2026 on 2026-12-02 because no slide uses them; the two GraphCast files alone were 8.2 MB.
Their licenses allow reuse: fetch them again from the source given here if a slide needs them.

- lam2022_fig1_graphcast_schematic.png and lam2022_fig1defg_graphcast_encoder_processor_decoder.png:
  Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., Ravuri, S.,
  Ewalds, T., Eaton-Rosen, Z., Hu, W., Merose, A., Hoyer, S., Holland, G., Vinyals, O., Stott, J.,
  Pritzel, A., Mohamed, S., and Battaglia, P. (2022). GraphCast: Learning skillful medium-range global
  weather forecasting. arXiv:2212.12794 (v2), Figure 1. Published in Science, 382, 1416-1421 (2023),
  https://doi.org/10.1126/science.adi2336 (not open access; the license below covers the arXiv version only).
  License: CC BY 4.0, arXiv abstract page.
  File: figures/schematic.png from the arXiv source (5166 x 4916 px), resized to 2400 px wide; the second
  file is panels d to g only (encoder, processor, decoder, multi-mesh).
  Credit line: "Lam et al. (2022), arXiv:2212.12794, Fig. 1 (panels d-g), CC BY 4.0."
- jiang2024_fig1_mixture_of_experts_layer.png: Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B.,
  Bamford, C., Chaplot, D. S., de las Casas, D., Bou Hanna, E., Bressand, F., Lengyel, G., Bour, G., Lample, G.,
  Lavaud, L. R., Saulnier, L., Lachaux, M.-A., Stock, P., Subramanian, S., Yang, S., Antoniak, S., Le Scao, T.,
  Gervet, T., Lavril, T., Wang, T., Lacroix, T., and El Sayed, W. (2024). Mixtral of experts.
  arXiv:2401.04088 (v1), Figure 1 (router sends each input to 2 of 8 experts; output is the gate-weighted sum).
  License: CC BY 4.0, arXiv abstract page.
  File: page 2 of the arXiv PDF rendered at 600 dpi, cropped to the diagram (caption removed).
  Credit line: "Jiang et al. (2024), arXiv:2401.04088, Fig. 1, CC BY 4.0."
