# Calendrier du cours — automne 2026

ESS 469/569, University of Washington. Le cours a lieu **les lundi, mercredi et vendredi, de 10:00 à 11:20 en salle SIG 227** (Sieg Hall). Venez avec un portable chargé : la salle a des tablettes d'écriture et peu de prises, et les séances de TP durent les 80 minutes entières. L'enseignement court du 30 septembre au 11 décembre 2026 ; il n'y a pas cours le **mercredi 11 novembre** (Veterans Day) ni le **vendredi 27 novembre** (Native American Heritage Day), et Thanksgiving tombe le jeudi 26 novembre. La semaine d'examens finaux va du 12 au 18 décembre.

Cette page est la couche « mise en œuvre du cours » posée sur le livre : quelles séances couvrent quelles sections, et quand les travaux notés sont à rendre. Le livre porte toute la profondeur ; la séance en présentiel y sélectionne (voir les notes de différenciation 469/569 dans chaque devoir).

Deux choix de conception structurent le trimestre. D'abord, **le fil des agents traverse tout le cours** au lieu d'attendre la fin : ce qu'est un agent et comment nous l'utilisons (semaine 2), retourner vos compétences en données contre les affirmations d'une IA (semaine 4), et construire des jeux d'évaluation pour les agents (semaine 7) — ainsi le matériau distinctif du cours est enseigné tôt et appliqué souvent, et le projet de synthèse dispose d'un mois de marge. Ensuite, **décembre ne contient aucun contenu nouveau** : seulement de l'application, des cliniques, une séance tampon délibérée et les présentations, de sorte que rien d'important n'est perdu si une semaine glisse.

**Le rythme des exposés *paper-pulse*.** Le format garde son nom anglais, celui sous lequel il apparaît sur Canvas : prendre le pouls d'un article en quatre minutes. De la semaine 3 à la semaine 10, la plupart des séances s'ouvrent sur deux exposés étudiants de 4 minutes — un article tiré de la revue de littérature de l'[arc de lecture](../Chapter6-AgenticAI/6.5_reading_arc.md) de l'intervenant, disséqué à l'aune de la grille que la classe construit au fil du trimestre. Chaque étudiant présente une fois (les inscriptions ouvrent le lundi 5 octobre sur Canvas) et tout le monde dans la salle note chaque exposé via l'enquête permanente d'évaluation par les pairs : cinq notes de grille plus un point fort et un point à améliorer, anonymisés pour l'intervenant, la complétion comptant comme participation. Les exposés *paper-pulse* sautent les deux journées de TP 4.7 et le point d'étape n° 1 ; le même instrument d'enquête revient pour les présentations finales.

## Calendrier des travaux notés, en un coup d'œil

| Item | Opens | Due / window |
|---|---|---|
| HW1 — workbench setup ([1.9](../Chapter1-GettingStarted/1.9_workbench_setup_hw1.md)) | Sep 30 | Mon Oct 12 |
| Ch 1 quiz (Canvas, timed) | Tue Oct 6 | Thu Oct 8 |
| Reading arc stage 1 — AI-assisted lit review ([6.5](../Chapter6-AgenticAI/6.5_reading_arc.md)) | Oct 5 | Wed Oct 21 |
| Ch 2 quiz | Mon Oct 26 | Wed Oct 28 |
| Final project proposal ([1.10](1.10_MLGEO_FinalProject.md)) | Oct 12 | Fri Oct 30 |
| Classification leaderboard ([3.5](../Chapter3-MachineLearning/3.5_multiclass_classification.ipynb)) | Wed Nov 4 | closes Tue Nov 24 |
| Reading arc stage 2 — anatomy of good papers | Oct 21 | Wed Nov 4 |
| Ch 3 quiz | Tue Nov 10 | Thu Nov 12 |
| Reading arc stage 3 — your quality rubric | Nov 4 | Fri Nov 13 |
| Project check-in #1 — data-audit studio | — | Mon Nov 16, in class |
| Ch 6 quiz | Mon Nov 16 | Wed Nov 18 |
| Devoir : évaluer des clusters ([Homework_Clustering, en anglais](https://geo-smart.github.io/mlgeo-book/homework-clustering/)) | Wed Nov 4 | Mon Nov 9 |
| Labo : entraînement robuste ([3.8](../Chapter3-MachineLearning/3.8_robust_training.ipynb)) | lun. 9 nov. | lun. 16 nov., 23 h 59 |
| HW-CML ([Homework_CML](../Chapter3-MachineLearning/Homework_CML.ipynb)) | Nov 4 | Fri Nov 20 |
| HW-DL ([Homework_DL](../Chapter4-DeepLearning/Homework_DL.ipynb)) | Nov 23 | Fri Dec 4 |
| Ch 5 quiz (checks the flipped Ch 5 reading) | Mon Nov 30 | Thu Dec 3 |
| Ch 4 quiz (after the forecasting session) | Thu Dec 3 | Mon Dec 7 |
| Forecasting leaderboard ([4.9](../Chapter4-DeepLearning/mlgeo_4.9_timeseriesforecast.ipynb)) | Wed Dec 2 | closes Wed Dec 9 |
| Project check-in #2 — dry-runs + agent clinic | — | Mon Dec 7, in class |
| Reading arc stage 4 — your pre-submission review agent | Nov 13 | Thu Dec 10 |
| Final presentations | — | Fri Dec 11 in class + assigned finals slot |
| Final report + repository | — | Wed Dec 16 |

Les colonnes et intitulés du tableau ci-dessus restent en anglais pour rester alignés avec le site anglais et avec les noms de rendus sur Canvas. En clair : *HW1* est le devoir 1 (poste de travail), les *quiz* sont les quiz de chapitre sur Canvas, *reading arc stage N* désigne l'étape N de l'arc de lecture, *leaderboard* le classement, *project check-in* le point d'étape de projet, et *Opens* / *Due* les dates d'ouverture et de remise.

Le chapitre 7 n'a pas de quiz : ses résultats d'apprentissage (traduction pour les publics, conséquences en aval) sont évalués directement par les livrables du projet final. Les quiz sont chronométrés, corrigés automatiquement sur Canvas, ouverts pendant la fenêtre indiquée, et tirés de banques de scénarios : ils testent le jugement face à une situation, non la mémorisation.

## Semaine par semaine

**Semaine 1 — Science ouverte et reproductible** (2 séances)
- Mer. 30 sept. — Introduction au cours ; pourquoi le ML en géosciences ; science ouverte et reproductible ([1.1](../Chapter1-GettingStarted/1.1_open_reproducible_science.md)). Devoir HW1 donné ; l'aide à l'installation continue à la clinique d'installation de la semaine 1 (heures de permanence), pas en cours. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec01_why_ml_geosciences.html)
- Ven. 2 oct. — TP poste de travail : contrôle de version et environnements ([1.2](../Chapter1-GettingStarted/1.2_jupyter_environment.md)–[1.5](../Chapter1-GettingStarted/1.5_version_control_git.md), avec [1.9](../Chapter1-GettingStarted/1.9_workbench_setup_hw1.md) comme parcours en autonomie) ; répétition à blanc de la *pull request*. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec02_your_workbench.html)

**Semaine 2 — Les agents, puis les données** (quiz du ch. 1, mar.–jeu.)
- Lun. 5 oct. — **Travailler avec des agents : politique et mécanisme** ([1.8](../Chapter1-GettingStarted/1.8_ai_in_your_workflow.md) + [6.1](../Chapter6-AgenticAI/6.1_llms_to_agents.md)) : ce qu'est un agent, par où les erreurs entrent dans la boucle, le système de badges, la déclaration d'usage. Étape 1 de l'arc de lecture donnée (sujet : opportunités et défis de l'IA dans votre sous-discipline, avec les deux lectures d'ancrage) ; ouverture des inscriptions aux exposés *paper-pulse*. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec03_working_with_agents.html)
- Mer. 7 oct. — À la rencontre des données : définitions et formats ([2.1](../Chapter2-DataManipulation/2.1_Data_Definitions.md)–[2.2](../Chapter2-DataManipulation/2.2_data_formats_rendered.ipynb)), la galerie de données, et un premier vrai jeu de données ([1.6](../Chapter1-GettingStarted/1.6_data_gallery.md)–[1.7](../Chapter1-GettingStarted/1.7_get_geodetic_gnss.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec04_meet_the_data.html)
- Ven. 9 oct. — Tableaux : pandas et préparation des *dataframes* ([2.3](../Chapter2-DataManipulation/2.3_pandas_rendered.ipynb)–[2.4](../Chapter2-DataManipulation/2.4_dataframes_prep.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec05_tables_that_tell_the_truth.html)

**Semaine 3 — Signaux** (HW1 à rendre lundi)
- Lun. 12 oct. — Tableaux multidimensionnels et données maillées ([2.5](../Chapter2-DataManipulation/2.5_Arrays.ipynb)) ; rééchantillonnage et données irrégulières ([2.6](../Chapter2-DataManipulation/2.6_resampling.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec06_sampling_resampling.html)
- Mer. 14 oct. — Considérations statistiques ([2.7](../Chapter2-DataManipulation/2.7_statistical_considerations.ipynb)) ; transformées spectrales ([2.8](../Chapter2-DataManipulation/2.8_data_spectral_transforms.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec07_statistics_spectra.html)
- Ven. 16 oct. — Filtrage, lacunes, erreurs d'horodatage : réparer des enregistrements réels ([2.9](../Chapter2-DataManipulation/2.9_filtering_data.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec08_repairing_records.html)

**Semaine 4 — Données prêtes pour l'IA, puis interroger l'IA** (étape 1 de l'arc à rendre mercredi)
- Lun. 19 oct. — Données synthétiques et le plancher de détection STA/LTA ([2.10](../Chapter2-DataManipulation/2.10_synthetic_noise.ipynb)) ; ingénierie des caractéristiques ([2.11](../Chapter2-DataManipulation/2.11_feature_engineering.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec09_synthetic_truth.html)
- Mer. 21 oct. — Réduction de dimension ([2.12](../Chapter2-DataManipulation/2.12_dimensionality_reduction.ipynb)) ; la liste de contrôle « prêt pour l'IA » et les jointures raster-station ([2.13](../Chapter2-DataManipulation/2.13_MLready_data.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec10_ai_ready_data.html)
- Ven. 23 oct. — **TP d'évaluation critique** ([6.2](../Chapter6-AgenticAI/6.2_critical_evaluation.ipynb)) — le point d'orgue du chapitre 2 : retourner vos nouvelles compétences en données contre les affirmations d'une IA et vérifier contre les données, non contre la vraisemblance. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec11_verify_then_trust.html)

**Semaine 5 — Début du ML classique** (quiz du ch. 2, lun.–mer. ; propositions de projet à rendre vendredi)
- Lun. 26 oct. — Concepts de supervision ; classification et régression ([3.1](../Chapter3-MachineLearning/3.1_concepts_supervision.md)–[3.2](../Chapter3-MachineLearning/3.2_classification_regression.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec12_supervision_concepts.html)
- Mer. 28 oct. — Fin de la **régression hors du domaine d'entraînement** ([3.2](../Chapter3-MachineLearning/3.2_classification_regression.ipynb)) ; **dimension des données et composantes principales** ([2.12](../Chapter2-DataManipulation/2.12_dimensionality_reduction.ipynb)) ; début du **partitionnement** (*clustering*, [3.3](https://geo-smart.github.io/mlgeo-book/clustering)). · diapositives : [12](https://geo-smart.github.io/mlgeo-book/slides/2026/lec12_supervision_concepts.html) · [13a](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13a_dimensionality_reduction.html) · [13](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13_clustering.html)
- Ven. 30 oct. — **Présentations des propositions de projet. Propositions de projet à rendre.**

**Semaine 6 — La classification** (étape 2 de l'arc à rendre mercredi)
- Lun. 2 nov. — Fin du partitionnement (*clustering*) et du ML classique ([3.3](https://geo-smart.github.io/mlgeo-book/clustering)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13_classic_ml.html)
- Mer. 4 nov. — **Classification : binaire, multiclasse, régression logistique** ([3.4](../Chapter3-MachineLearning/3.4_binary_classification.ipynb), [3.5](../Chapter3-MachineLearning/3.5_multiclass_classification.ipynb), [3.6](../Chapter3-MachineLearning/3.6_logistic_regression.ipynb)) : toutes les métriques, classes rares, seuils, calibration, fonctionnement du classement (*leaderboard*) et des ensembles de test cachés. **Ouverture du classement de classification.** Devoir HW-CML donné. Ordre de lecture conseillé : 3.6, 3.4, 3.5. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec16_classification.html)
- Ven. 6 nov. — **Arbres et forêts : classification, puis régression** ([3.7](../Chapter3-MachineLearning/3.7_randomForest_regression.ipynb), exercices en [3.11, en anglais](https://geo-smart.github.io/mlgeo-book/forests-practice/)) : une courbe ROC tracée à la main, d'un arbre à plusieurs, seuils d'un modèle à l'autre, régression par forêt face à la climatologie et à la persistance, importance, limites hors du domaine d'entraînement, forêts sur des cartes, bonnes pratiques d'entraînement. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec17_trees_forests_honestly.html)

**Semaine 7 — Les deux cours sur l'évaluation** (semaine courte — pas cours le mer. 11 nov. ; quiz du ch. 3, mar.–jeu. ; étape 3 de l'arc à rendre vendredi)
- Lun. 9 nov. — **Entraînement robuste, ensembles, AutoML** ([3.8](../Chapter3-MachineLearning/3.8_robust_training.ipynb), [3.9](../Chapter3-MachineLearning/3.9_ensemble_learning.ipynb), [3.10](../Chapter3-MachineLearning/3.10_autoML.ipynb)), séance entière : ce à quoi répond un score de validation (découpages temporels, par groupes et spatiaux, modèles de référence) ; moyenne, *boosting* et *stacking* ; un petit AutoML écrit avec scikit-learn, et l'audit d'un script écrit par un agent. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec18_robust_training.html)
- Ven. 13 nov. — **Construire un jeu d'évaluation** ([6.3](../Chapter6-AgenticAI/6.3_build_an_eval_set.ipynb)) + déclaration et normes ([6.4](../Chapter6-AgenticAI/6.4_disclosure_and_norms.md)) : le même geste d'évaluation équitable, appliqué aux agents. Étape 4 de l'arc de lecture donnée — quatre semaines de marge. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec19_eval_sets_for_agents.html)

**Semaine 8 — Point d'étape, puis apprentissage profond** (quiz du ch. 6, lun.–mer. ; HW-CML à rendre vendredi)
- Lun. 16 nov. — **Point d'étape de projet n° 1 : atelier d'audit des données.** Chaque équipe, cinq minutes : vos données face à la liste de contrôle 2.13, votre modèle de référence, la conception de votre découpage — tout frais de la séance 3.8. **Labo 3.8 à rendre.**
- Mer. 18 nov. — Du perceptron aux MLP ([4.0](../Chapter4-DeepLearning/mlgeo_4.0_perceptrons.ipynb)–[4.2](../Chapter4-DeepLearning/mlgeo_4.2_MLP.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec21_neuron_to_network.html)
- Ven. 20 nov. — Les CNN : images, formes d'onde, et le modèle de référence classique ([4.3](../Chapter4-DeepLearning/mlgeo_4.3_CNN.ipynb)). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec22_convolution_detector.html)

**Semaine 9 — Modèles de séquences et TP d'entraînement** (semaine courte — Thanksgiving)
- Lun. 23 nov. — Modèles de séquences : RNN, LSTM, attention ([4.4](../Chapter4-DeepLearning/mlgeo_4.4_RNN.ipynb)). Devoir HW-DL donné. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec23_networks_with_memory.html)
- Mer. 25 nov. — Réseaux de graphes : les stations comme nœuds ([4.5](https://geo-smart.github.io/mlgeo-book/mlgeo-4-5-gnn/), en anglais), cours court · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec23b_graph_networks.html). Puis TP d'entraînement de modèles, séance I : curation des données et qualité des étiquettes ([4.7](../Chapter4-DeepLearning/mlgeo_4.7_ModelTraining.ipynb), sections 1 à 3). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec24_three_pillars_lab_I.html)

**Semaine 10 — Incertitude, prévision, chapitres inversés** (quiz du ch. 5, lun.–jeu. ; classement de classification fermé le 24 nov.)
- Lun. 30 nov. — TP d'entraînement de modèles, séance II : un jeu de diagnostic, cinq entraînements avec une erreur cachée ([4.7, le jeu](https://geo-smart.github.io/mlgeo-book/mlgeo-4-7-whats-wrong/), en anglais), puis incertitude, calibration et comportement hors plage (4.7, sections 4 à 7). Le chapitre 5 ([5.1](../Chapter5-ModelWorkflows/5.1_reproducibility.md)–[5.5](../Chapter5-ModelWorkflows/5.5_data_at_scale.ipynb)) est donné en lecture inversée. · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec25_three_pillars_lab_II.html)
- Mer. 2 déc. — Confrontation de méthodes de prévision de séries temporelles, prévisions probabilistes, horizons de *skill* (score de compétence) ([4.9](../Chapter4-DeepLearning/mlgeo_4.9_timeseriesforecast.ipynb)). **Ouverture du classement de prévision.** Auto-encodeurs et PINN ([4.6](../Chapter4-DeepLearning/mlgeo_4.6_AutoEncoder.ipynb) et [4.8](../Chapter4-DeepLearning/mlgeo_4.8_PINN.ipynb)) en approfondissement (obligatoire en 569, facultatif en 469). · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec26_forecasting.html)
- Ven. 4 déc. — Discussion du chapitre 5 (30 min, à partir de la lecture inversée) + communiquer sa science : publics et conséquences en aval ([7.1](../Chapter7-UseCases/7.1_audience_translation.md)–[7.2](../Chapter7-UseCases/7.2_downstream_impact.md)). **HW-DL à rendre.** · [diapositives](https://geo-smart.github.io/mlgeo-book/slides/2026/lec27_ship_it_honestly.html)

**Semaine 11 — Cliniques, tampon, présentations** (quiz du ch. 4 fermé lundi ; classement de prévision fermé mercredi ; étape 4 de l'arc à rendre jeudi)
- Lun. 7 déc. — **Point d'étape de projet n° 2 : répétitions de présentation + clinique agent de relecture.** Répétez ; faites tourner votre agent de l'étape 4 sur le brouillon d'une autre équipe.
- Mer. 9 déc. — **Séance tampon.** Elle absorbe les décalages du trimestre ; si rien n'a glissé, discussion de synthèse sur la question de l'année — opportunités et défis de l'IA pour les géosciences, argumentés à partir des mesures faites par la classe elle-même (évaluations d'agents, statistiques d'accord entre notes des pairs) — ou approfondissement choisi par vote de la classe (démonstration d'évaluation d'agent en direct, PINN, données à grande échelle).
- Ven. 11 déc. — **Présentations finales, séance I.**

**Semaine d'examens** — Présentations, séance II, dans le créneau d'examen attribué par le service de scolarité (voir le *Time Schedule*) ; **rapport final et dépôt à rendre le mercredi 16 décembre**.

## Notes sur le rythme

- Le fil des agents est délibérément placé tôt : la culture de vérification (6.1/6.2) est installée avant que les habitudes de travail ne se forment, 6.3 arrive la semaine suivant 3.8 pour que l'évaluation équitable se lise comme une seule idée appliquée deux fois, et l'étape 4 de l'[arc de lecture](../Chapter6-AgenticAI/6.5_reading_arc.md) dispose d'un mois de marge. Le quiz du chapitre 6 suit 6.3/6.4 à la mi-novembre.
- Le carnet 4.7 est réparti sur deux séances de TP, à son point de reprise signalé ; ne tentez pas de le faire d'une traite.
- Le chapitre inversé (ch. 5) est examinable via son quiz ; le temps de cours qu'il aurait occupé finance les points d'étape et la séance tampon.
- Le point d'étape n° 1 remplace un rapport de mi-parcours écrit : un retour plus tôt, au moment où il peut encore changer le projet.
- Les étudiants de 469 suivent le parcours allégé indiqué dans chaque devoir : attentes de niveau Appliquer sur les résultats d'apprentissage relatifs à l'incertitude et aux agents, 4.6/4.8 facultatifs, et un rôle d'appui plutôt que de pilotage dans les projets finaux.
- Les sections non traitées en cours ne sont pas des lectures facultatives pour les 569, sauf mention contraire ; le cours sélectionne, le livre porte la profondeur.
