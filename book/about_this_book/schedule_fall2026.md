# Course Schedule — Autumn 2026

ESS 469/569, University of Washington. Class meets **Monday and Wednesday, 10:00–11:20 in ECE 003, and Friday, 10:00–11:20 in JHN 175**. Bring a charged laptop to every class meeting; lab sessions run the full 80 minutes. Instruction runs September 30 – December 11, 2026; there is no class on **Wednesday November 11** (Veterans Day) or **Friday November 27** (Native American Heritage Day), and Thanksgiving is Thursday November 26. Final examination week is December 12–18.

This page is the course-delivery layer on top of the book: which sessions cover which sections, and when graded work is due. The slides for every session, in teaching order, are collected in [Lectures (Autumn 2026)](../Lectures/readme.md). The book carries the full depth; in-class delivery selects from it (see the 469/569 differentiation notes in each assignment).

Two design choices shape the quarter. First, **the agent thread runs through the whole course** rather than waiting for the end: what agents are and how we use them (week 2), turning your data skills on an AI's claims (week 4), and building eval sets for agents (week 7) — so the course's distinctive material is taught early and applied often, and the capstone gets a month of runway. Second, **December contains no new core material**: only application, clinics, one deliberate buffer session, and presentations, so nothing important is lost if a week slips.

**The paper-pulse rhythm.** From week 3 through week 10, most sessions open with two 4-minute student talks — one paper from the speaker's [reading-arc](../Chapter6-AgenticAI/6.5_reading_arc.md) literature review, dissected against the class's rubric-in-progress. Every student presents once (sign-ups open Mon Oct 5 on Canvas) and everyone in the room scores every talk through the standing peer-feedback survey: five rubric ratings plus one strength and one improvement, anonymized to the presenter, completion counted as participation. Pulse talks skip the two 4.7 lab days and check-in #1; the same survey instrument returns for the final presentations.

## Graded-work calendar at a glance

| Item | Opens | Due / window |
|---|---|---|
| HW1 — workbench setup ([1.9](../Chapter1-GettingStarted/1.9_workbench_setup_hw1.md)) | Sep 30 | Wed Oct 14 |
| Ch 1 quiz (Canvas, timed; [study guide](../Chapter1-GettingStarted/1.10_study_guide_part1.md)) | Wed Oct 14 | Wed Oct 14 |
| Session 7 lab files ([start page](../Chapter2-DataManipulation/lab_s07_start_here.md)), completion only | Wed Oct 14 | Fri Oct 16, 9:00 |
| Reading arc stage 1 — AI-assisted lit review ([6.5](../Chapter6-AgenticAI/6.5_reading_arc.md)) | Oct 5 | Wed Oct 21 |
| Ch 2 quiz | Mon Oct 26 | Wed Oct 28 |
| Final project proposal ([1.10](1.10_MLGEO_FinalProject.md)) | Oct 12 | Fri Oct 30 |
| Classification leaderboard ([3.5](../Chapter3-MachineLearning/3.5_multiclass_classification.ipynb)) | Wed Nov 4 | closes Tue Nov 24 |
| Reading arc stage 2 — anatomy of good papers | Oct 21 | Wed Nov 4 |
| Ch 3 quiz | Tue Nov 10 | Thu Nov 12 |
| Reading arc stage 3 — your quality rubric | Nov 4 | Fri Nov 13 |
| Project check-in #1 — data-audit studio | — | Mon Nov 16, in class |
| Ch 6 quiz | Mon Nov 16 | Wed Nov 18 |
| Homework: scoring clusters ([Homework_Clustering](../Chapter3-MachineLearning/Homework_Clustering.ipynb)) | Wed Nov 4 | Mon Nov 9 |
| Lab: robust training ([3.8](../Chapter3-MachineLearning/3.8_robust_training.ipynb)) | Mon Nov 9 | Mon Nov 16, 11:59 pm |
| HW-CML ([Homework_CML](../Chapter3-MachineLearning/Homework_CML.ipynb)) | Nov 4 | Fri Nov 20 |
| HW-DL ([Homework_DL](../Chapter4-DeepLearning/Homework_DL.ipynb)) | Nov 23 | Fri Dec 4 |
| Ch 5 quiz (checks the flipped Ch 5 reading) | Mon Nov 30 | Thu Dec 3 |
| Ch 4 quiz (after the forecasting session) | Thu Dec 3 | Mon Dec 7 |
| Forecasting leaderboard ([4.9](../Chapter4-DeepLearning/mlgeo_4.9_timeseriesforecast.ipynb)) | Wed Dec 2 | closes Wed Dec 9 |
| Project check-in #2 — dry-runs + agent clinic | — | Mon Dec 7, in class |
| Reading arc stage 4 — your pre-submission review agent | Nov 13 | Thu Dec 10 |
| Final presentations | — | Fri Dec 11 in class + assigned finals slot |
| Final report + repository | — | Wed Dec 16 |

Chapter 7 has no quiz: its outcomes (audience translation, downstream impact) are assessed directly by the final-project deliverables. Quizzes are timed, auto-graded on Canvas, open for the window listed, and drawn from scenario banks — they test judgment about situations, not recall.

## Week by week

**Week 1 — Open, reproducible science** (2 sessions)
- Wed Sep 30 — Course introduction; why ML in the geosciences; open reproducible science ([1.1](../Chapter1-GettingStarted/1.1_open_reproducible_science.md)); active paper-to-project sprint: discover a relevant ML paper with ChatGPT Search, verify its DOI and source, trace its data/code/environment/evaluation artifacts, and turn it into a class project-gallery entry. HW1 assigned; setup help continues in the week-1 install clinic (office hours), not in lecture. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec01_why_ml_geosciences.html)
- Fri Oct 2 — **Reproducible workbench studio:** finish the paper sprint; build class rubric v0.1 from observed evidence gaps; distinguish CPU, GPU, memory, storage, local computing, back-end servers, cloud, HPC, environments, containers, and sandboxes; then apply the rubric while setting up the version-controlled workbench ([1.1](../Chapter1-GettingStarted/1.1_open_reproducible_science.md) revisited, [1.2](../Chapter1-GettingStarted/1.2_jupyter_environment.md)–[1.5](../Chapter1-GettingStarted/1.5_version_control_git.md), with [1.9](../Chapter1-GettingStarted/1.9_workbench_setup_hw1.md) as the self-serve walkthrough). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec02_your_workbench.html)

**Week 2 — Agents, then data**
- Mon Oct 5 — **Reproducible work with agents** ([1.8](../Chapter1-GettingStarted/1.8_ai_in_your_workflow.md) + [6.1](../Chapter6-AgenticAI/6.1_llms_to_agents.md)): score the sprint paper with the class rubric; connect agents, tools, environments, sandboxes, and hardware; measure numeric and citation failures; peer-rerun a repository; publish rubric v0.2 for AI-assisted work. Reading arc stage 1 assigned; paper-pulse sign-ups open. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec03_working_with_agents.html)
- Wed Oct 7 — Data streams, formats, and the first real dataset ([2.1](../Chapter2-DataManipulation/2.1_Data_Definitions.md)–[2.2](../Chapter2-DataManipulation/2.2_data_formats_rendered.ipynb)), the data gallery, and a first real dataset ([1.6](../Chapter1-GettingStarted/1.6_data_gallery.md)–[1.7](../Chapter1-GettingStarted/1.7_get_geodetic_gnss.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec04_meet_the_data.html)
- Fri Oct 9 — Cleaning tabular data ([2.3](../Chapter2-DataManipulation/2.3_pandas_rendered.ipynb)–[2.4](../Chapter2-DataManipulation/2.4_dataframes_prep.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec05_tables_that_tell_the_truth.html)

**Week 3 — Signals** (HW1 due and Ch 1 quiz Wed)
- Mon Oct 12 — Arrays and gridded data ([2.5](../Chapter2-DataManipulation/2.5_Arrays.ipynb)); resampling and irregular data ([2.6](../Chapter2-DataManipulation/2.6_resampling.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec06_sampling_resampling.html)
- Wed Oct 14 — **Explore your system's data (self-guided lab):** the instructor is away and there is no TA; work through the notebook on your own or with your project team, starting from the [Session 7 start page](../Chapter2-DataManipulation/lab_s07_start_here.md). Choose the track of your project's domain (volcano, soil moisture, land-surface model, planets around other stars), pull the raw data yourself, hunt problems planted in a synthetic twin, and turn the data into a learning problem. Submit the notebook, your reproducibility rules, your pipeline instructions and the record of testing them with an AI tool to the Canvas assignment "Session 7: explore your system's data" by Fri Oct 16, 9:00 (completion only; a missing submission costs 10 points). · Reading: statistical considerations ([2.7](../Chapter2-DataManipulation/2.7_statistical_considerations.ipynb)); spectral transforms ([2.8](../Chapter2-DataManipulation/2.8_data_spectral_transforms.ipynb)) · [reading slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec07_statistics_spectra.html)
- Fri Oct 16 — **Manipulating real data streams (lab):** filters, gaps and clocks on one seismic record, each repair graded against the intact original ([2.9](../Chapter2-DataManipulation/2.9_filtering_data.ipynb)). Teams bring their Session 7 tracks and name which of the three problems (filter phase, a gap, a clock error) applies to their project data. Session 7 submission due at 9:00. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec08_repairing_records.html)

**Week 4 — AI-ready data, then interrogate the AI** (arc stage 1 due Wed)
- Mon Oct 19 — Synthetic data and the STA/LTA detection floor ([2.10](../Chapter2-DataManipulation/2.10_synthetic_noise.ipynb)); feature engineering ([2.11](../Chapter2-DataManipulation/2.11_feature_engineering.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec09_synthetic_truth.html)
- Wed Oct 21 — **Noise, signal and synthetic data:** what counts as noise depends on the question; ocean microseism, traffic, atmosphere, starspots and mislabeled classes as other sources' signals; colors and value distributions of noise in 1D, 2D and categorical data; team activity: build a synthetic version of your own data with known truth ([2.10](../Chapter2-DataManipulation/2.10_synthetic_noise.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec09_synthetic_truth.html)
- Fri Oct 23 — **AI readiness: building a rubric for AI-ready data, with agents** ([2.13](../Chapter2-DataManipulation/2.13_MLready_data.ipynb)). The critical-evaluation lab ([6.2](../Chapter6-AgenticAI/6.2_critical_evaluation.ipynb)) moves to a later date. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec10_ai_ready_data.html)

**Week 5 — Classic ML begins** (Ch 2 quiz Mon–Wed; proposals due Fri)
- Mon Oct 26 — Supervision concepts; classification vs regression ([3.1](../Chapter3-MachineLearning/3.1_concepts_supervision.md)–[3.2](../Chapter3-MachineLearning/3.2_classification_regression.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec12_supervision_concepts.html)
- Wed Oct 28 — **Regression: fitting a line, clustering: groups without labels**: least-squares regression and its uncertainty ([3.2](../Chapter3-MachineLearning/3.2_classification_regression.ipynb)), k-means clustering ([3.3](../Chapter3-MachineLearning/3.3_clustering.ipynb)) and principal components ([2.12](../Chapter2-DataManipulation/2.12_dimensionality_reduction.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13_classic_ml.html) · [notebook 3.3](../Chapter3-MachineLearning/3.3_clustering.ipynb) · reference slides: [12](https://geo-smart.github.io/mlgeo-book/slides/2026/lec12_supervision_concepts.html) · [13a](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13a_dimensionality_reduction.html) · [13](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13_clustering.html)
- Fri Oct 30 — **Project proposal talks. Project proposals due.**

**Week 6 — Classification** (arc stage 2 due Wed)
- Mon Nov 2 — End of clustering and classic ML ([3.3](../Chapter3-MachineLearning/3.3_clustering.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13_classic_ml.html)
- Wed Nov 4 — **Classification: binary, multiclass, logistic regression** ([3.4](../Chapter3-MachineLearning/3.4_binary_classification.ipynb), [3.5](../Chapter3-MachineLearning/3.5_multiclass_classification.ipynb), [3.6](../Chapter3-MachineLearning/3.6_logistic_regression.ipynb)): all the metrics, rare classes, thresholds, calibration, how the leaderboard and hidden test sets work. **Classification leaderboard opens.** HW-CML assigned. Suggested reading order: 3.6, 3.4, 3.5. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec16_classification.html)
- Fri Nov 6 — **Trees and forests: classification, then regression** ([3.7](../Chapter3-MachineLearning/3.7_randomForest_regression.ipynb), practice in [3.11](../Chapter3-MachineLearning/3.11_forests_practice.ipynb)): a ROC curve drawn by hand, one tree to many, thresholds across models, forest regression against climatology and persistence, importance, limits outside the training range, forests on maps, best practices for training. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec17_trees_forests_honestly.html)

**Week 7 — The two evaluation lectures** (short week — no class Wed Nov 11; Ch 3 quiz Tue–Thu; arc stage 3 due Fri)
- Mon Nov 9 — **Robust training, ensembles, AutoML** ([3.8](../Chapter3-MachineLearning/3.8_robust_training.ipynb), [3.9](../Chapter3-MachineLearning/3.9_ensemble_learning.ipynb), [3.10](../Chapter3-MachineLearning/3.10_autoML.ipynb)), full session: what a validation score answers (temporal, grouped and spatial splits, baselines); averaging, boosting and stacking; a small AutoML written with scikit-learn, and auditing a script written by an agent. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec18_robust_training.html)
- Fri Nov 13 — **Build an eval set** ([6.3](../Chapter6-AgenticAI/6.3_build_an_eval_set.ipynb)) + disclosure and norms ([6.4](../Chapter6-AgenticAI/6.4_disclosure_and_norms.md)): the same fair-evaluation move, applied to agents. Reading arc stage 4 assigned — four weeks of runway. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec19_eval_sets_for_agents.html)

**Week 8 — Check-in, then deep learning** (Ch 6 quiz Mon–Wed; HW-CML due Fri)
- Mon Nov 16 — **Project check-in #1: data-audit studio.** Each team, five minutes: your data against the 2.13 checklist, your baseline, your split design, fresh from 3.8. **Lab 3.8 due.**
- Wed Nov 18 — Perceptrons to MLPs ([4.0](../Chapter4-DeepLearning/mlgeo_4.0_perceptrons.ipynb)–[4.2](../Chapter4-DeepLearning/mlgeo_4.2_MLP.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec21_neuron_to_network.html)
- Fri Nov 20 — CNNs: images, waveforms, and the classical baseline ([4.3](../Chapter4-DeepLearning/mlgeo_4.3_CNN.ipynb)). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec22_convolution_detector.html)

**Week 9 — Sequence models and the training lab** (short week — Thanksgiving)
- Mon Nov 23 — Sequence models: RNN, LSTM, attention ([4.4](../Chapter4-DeepLearning/mlgeo_4.4_RNN.ipynb)). HW-DL assigned. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec23_networks_with_memory.html)
- Wed Nov 25 — Graph networks: stations as nodes ([4.5](../Chapter4-DeepLearning/mlgeo_4.5_GNN.ipynb)), short lecture · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec23b_graph_networks.html). Then model training lab, session I: data curation and label quality ([4.7](../Chapter4-DeepLearning/mlgeo_4.7_ModelTraining.ipynb) sections 1–3). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec24_three_pillars_lab_I.html)

**Week 10 — Uncertainty, forecasting, flipped workflows** (Ch 5 quiz Mon–Thu; classification leaderboard closed Nov 24)
- Mon Nov 30 — Model training lab, session II: a diagnosis game, five training runs with a hidden error ([4.7 game](../Chapter4-DeepLearning/mlgeo_4.7_whats_wrong.ipynb)), then uncertainty, calibration and out-of-range behavior (4.7 sections 4–7). Ch 5 ([5.1](../Chapter5-ModelWorkflows/5.1_reproducibility.md)–[5.5](../Chapter5-ModelWorkflows/5.5_data_at_scale.ipynb)) assigned as flipped reading. · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec25_three_pillars_lab_II.html)
- Wed Dec 2 — Time-series forecasting shootout, probabilistic forecasts, skill horizons ([4.9](../Chapter4-DeepLearning/mlgeo_4.9_timeseriesforecast.ipynb)). **Forecasting leaderboard opens.** Autoencoders and PINNs ([4.6](../Chapter4-DeepLearning/mlgeo_4.6_AutoEncoder.ipynb) and [4.8](../Chapter4-DeepLearning/mlgeo_4.8_PINN.ipynb)) as enrichment (569 required, 469 optional). · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec26_forecasting.html)
- Fri Dec 4 — Ch 5 discussion (30 min, from the flipped reading) + communicating your science: audiences and downstream impact ([7.1](../Chapter7-UseCases/7.1_audience_translation.md)–[7.2](../Chapter7-UseCases/7.2_downstream_impact.md)). **HW-DL due.** · [slides](https://geo-smart.github.io/mlgeo-book/slides/2026/lec27_ship_it_honestly.html)

**Week 11 — Clinics, buffer, presentations** (Ch 4 quiz closes Mon; forecasting leaderboard closes Wed; arc stage 4 due Thu)
- Mon Dec 7 — **Project check-in #2: presentation dry-runs + review-agent clinic.** Rehearse; run your stage-4 agent on another team's draft.
- Wed Dec 9 — **Buffer session.** Absorbs any slippage from the quarter; if nothing slipped, a synthesis discussion of the quarter's question — opportunities and challenges of AI for geoscience, argued from the class's own measurements (agent evals, peer-score agreement statistics) — or a deep dive by class vote (live agent-eval demo, PINNs, data-at-scale).
- Fri Dec 11 — **Final presentations, session I.**

**Finals week** — Presentations session II in the registrar-assigned exam slot (check the Time Schedule); **final report and repository due Wednesday December 16**.

## Notes on pacing

- The agent thread is deliberately early: verification culture (6.1/6.2) is installed before homework habits form, 6.3 lands the week after 3.8 so fair evaluation reads as one idea applied twice, and stage 4 of the [reading arc](../Chapter6-AgenticAI/6.5_reading_arc.md) has a month of runway. The Ch 6 quiz follows 6.3/6.4 in mid-November.
- Notebook 4.7 is split across two lab sessions at its marked checkpoint; do not attempt it in one sitting.
- The flipped chapter (Ch 5) is examinable through its quiz; the in-class time it would have used funds the check-ins and the buffer.
- Check-in #1 replaces a written midterm report: earlier feedback, at the moment it can still change the project.
- 469 students follow the diluted path noted in each assignment: Apply-level expectations on the uncertainty and agent outcomes, 4.6/4.8 optional, and assisting rather than leading final projects.
- Sections not lectured are not optional reading for 569 unless marked so; lectures select, the book carries the depth.
