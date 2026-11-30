# Calendario del curso — otoño 2026

ESS 469/569, Universidad de Washington. La clase se reúne **lunes, miércoles y viernes, de 10:00 a 11:20 en SIG 227** (Sieg Hall). Traiga la laptop cargada — el aula tiene pupitres de paleta y pocos enchufes; las sesiones de laboratorio ocupan los 80 minutos completos. Las clases van del 30 de septiembre al 11 de diciembre de 2026; no hay clase el **miércoles 11 de noviembre** (Día de los Veteranos) ni el **viernes 27 de noviembre** (Día de la Herencia Nativa Americana), y el Día de Acción de Gracias cae el jueves 26 de noviembre. La semana de exámenes finales va del 12 al 18 de diciembre.

Esta página es la capa de impartición del curso sobre el libro: qué sesiones cubren qué secciones, y cuándo se entrega el trabajo calificado. El libro lleva toda la profundidad; la clase presencial selecciona de él (vea las notas de diferenciación 469/569 en cada tarea).

Dos decisiones de diseño le dan forma al trimestre. Primero, **el hilo de los agentes atraviesa todo el curso** en lugar de esperar al final: qué son los agentes y cómo los usamos (semana 2), volcar sus habilidades de datos sobre las afirmaciones de una IA (semana 4) y construir conjuntos de evaluación para agentes (semana 7) — de modo que el material distintivo del curso se enseña temprano y se aplica seguido, y el proyecto integrador gana un mes de pista. Segundo, **diciembre no contiene material nuevo del núcleo**: solo aplicación, clínicas, una sesión de amortiguamiento deliberada y las presentaciones, así que no se pierde nada importante si una semana se atrasa.

**El ritmo del pulso de artículos.** De la semana 3 a la semana 10, la mayoría de las sesiones abren con dos charlas estudiantiles de 4 minutos — un artículo de la revisión de literatura del [arco de lecturas](../Chapter6-AgenticAI/6.5_reading_arc.md) de quien expone, diseccionado contra la rúbrica en construcción de la clase. Cada estudiante expone una vez (las inscripciones abren el lun 5 oct en Canvas) y todos en el aula califican todas las charlas mediante la encuesta permanente de retroalimentación entre pares: cinco calificaciones de rúbrica más una fortaleza y una mejora, anonimizadas frente a quien expone; completarla cuenta como participación. Las charlas de pulso se omiten en los dos días de laboratorio de 4.7 y en el avance de proyecto n.º 1; el mismo instrumento de encuesta regresa para las presentaciones finales.

## Calendario del trabajo calificado, de un vistazo

| Elemento | Abre | Entrega / ventana |
|---|---|---|
| Tarea 1 — montaje del banco de trabajo ([1.9](../Chapter1-GettingStarted/1.9_workbench_setup_hw1.md)) | 30 sep | lun 12 oct |
| Cuestionario del cap. 1 (Canvas, cronometrado) | mar 6 oct | jue 8 oct |
| Arco de lecturas, etapa 1 — revisión de literatura asistida por IA ([6.5](../Chapter6-AgenticAI/6.5_reading_arc.md)) | 5 oct | mié 21 oct |
| Cuestionario del cap. 2 | lun 26 oct | mié 28 oct |
| Propuesta del proyecto final ([1.10](1.10_MLGEO_FinalProject.md)) | 12 oct | vie 30 oct |
| Tabla de clasificación de clasificación ([3.5](../Chapter3-MachineLearning/3.5_multiclass_classification.ipynb)) | mié 4 nov | cierra el mar 24 nov |
| Arco de lecturas, etapa 2 — anatomía de los buenos artículos | 21 oct | mié 4 nov |
| Cuestionario del cap. 3 | mar 10 nov | jue 12 nov |
| Arco de lecturas, etapa 3 — su rúbrica de calidad | 4 nov | vie 13 nov |
| Avance de proyecto n.º 1 — taller de auditoría de datos | — | lun 16 nov, en clase |
| Cuestionario del cap. 6 | lun 16 nov | mié 18 nov |
| Tarea: evaluar clusters ([Homework_Clustering, en inglés](https://geo-smart.github.io/mlgeo-book/homework-clustering/)) | mié 4 nov | lun 9 nov |
| Laboratorio: entrenamiento robusto ([3.8](../Chapter3-MachineLearning/3.8_robust_training.ipynb)) | lun 9 nov | lun 16 nov, 23:59 |
| Tarea de ML clásico ([Homework_CML](../Chapter3-MachineLearning/Homework_CML.ipynb)) | 4 nov | vie 20 nov |
| Tarea de aprendizaje profundo ([Homework_DL](../Chapter4-DeepLearning/Homework_DL.ipynb)) | 23 nov | vie 4 dic |
| Cuestionario del cap. 5 (verifica la lectura invertida del cap. 5) | lun 30 nov | jue 3 dic |
| Cuestionario del cap. 4 (después de la sesión de pronóstico) | jue 3 dic | lun 7 dic |
| Tabla de clasificación de pronóstico ([4.9](../Chapter4-DeepLearning/mlgeo_4.9_timeseriesforecast.ipynb)) | mié 2 dic | cierra el mié 9 dic |
| Avance de proyecto n.º 2 — ensayos + clínica de agentes | — | lun 7 dic, en clase |
| Arco de lecturas, etapa 4 — su agente de revisión previa al envío | 13 nov | jue 10 dic |
| Presentaciones finales | — | vie 11 dic en clase + horario asignado de finales |
| Informe final + repositorio | — | mié 16 dic |

El capítulo 7 no tiene cuestionario: sus resultados de aprendizaje (traducción para cada público, impacto aguas abajo) se evalúan directamente con los entregables del proyecto final. Los cuestionarios son cronometrados, se califican automáticamente en Canvas, están abiertos durante la ventana indicada y se extraen de bancos de escenarios — evalúan el juicio sobre situaciones, no la memoria.

## Semana a semana

**Semana 1 — Ciencia abierta y reproducible** (2 sesiones)
- Mié 30 sep — Introducción al curso; por qué el ML en las geociencias; ciencia abierta y reproducible ([1.1](../Chapter1-GettingStarted/1.1_open_reproducible_science.md)). Se asigna la Tarea 1; la ayuda para la instalación continúa en la clínica de instalación de la semana 1 (horas de oficina), no en la clase. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec01_why_ml_geosciences.html)
- Vie 2 oct — Laboratorio del banco de trabajo: control de versiones y entornos ([1.2](../Chapter1-GettingStarted/1.2_jupyter_environment.md)–[1.5](../Chapter1-GettingStarted/1.5_version_control_git.md), con [1.9](../Chapter1-GettingStarted/1.9_workbench_setup_hw1.md) como guía autoservicio); el ensayo de *pull request*. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec02_your_workbench.html)

**Semana 2 — Agentes, luego datos** (cuestionario del cap. 1, mar–jue)
- Lun 5 oct — **Trabajar con agentes: política y mecanismo** ([1.8](../Chapter1-GettingStarted/1.8_ai_in_your_workflow.md) + [6.1](../Chapter6-AgenticAI/6.1_llms_to_agents.md)): qué es un agente, por dónde entran los errores en el ciclo, el sistema de insignias, la declaración de uso. Se asigna la etapa 1 del arco de lecturas (tema: oportunidades y desafíos de la IA en su subdisciplina, con las dos lecturas ancla); abren las inscripciones al pulso de artículos. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec03_working_with_agents.html)
- Mié 7 oct — Conozca los datos: definiciones y formatos ([2.1](../Chapter2-DataManipulation/2.1_Data_Definitions.md)–[2.2](../Chapter2-DataManipulation/2.2_data_formats_rendered.ipynb)), la galería de datos y un primer conjunto de datos real ([1.6](../Chapter1-GettingStarted/1.6_data_gallery.md)–[1.7](../Chapter1-GettingStarted/1.7_get_geodetic_gnss.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec04_meet_the_data.html)
- Vie 9 oct — Tablas: pandas y preparación de *dataframes* ([2.3](../Chapter2-DataManipulation/2.3_pandas_rendered.ipynb)–[2.4](../Chapter2-DataManipulation/2.4_dataframes_prep.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec05_tables_that_tell_the_truth.html)

**Semana 3 — Señales** (Tarea 1 se entrega el lunes)
- Lun 12 oct — Arreglos y datos en malla ([2.5](../Chapter2-DataManipulation/2.5_Arrays.ipynb)); remuestreo y datos irregulares ([2.6](../Chapter2-DataManipulation/2.6_resampling.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec06_sampling_resampling.html)
- Mié 14 oct — Consideraciones estadísticas ([2.7](../Chapter2-DataManipulation/2.7_statistical_considerations.ipynb)); transformadas espectrales ([2.8](../Chapter2-DataManipulation/2.8_data_spectral_transforms.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec07_statistics_spectra.html)
- Vie 16 oct — Filtrado, huecos y errores de tiempo: reparar registros reales ([2.9](../Chapter2-DataManipulation/2.9_filtering_data.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec08_repairing_records.html)

**Semana 4 — Datos listos para IA, luego interrogue a la IA** (etapa 1 del arco se entrega el miércoles)
- Lun 19 oct — Datos sintéticos y el piso de detección STA/LTA ([2.10](../Chapter2-DataManipulation/2.10_synthetic_noise.ipynb)); ingeniería de características ([2.11](../Chapter2-DataManipulation/2.11_feature_engineering.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec09_synthetic_truth.html)
- Mié 21 oct — Reducción de dimensionalidad ([2.12](../Chapter2-DataManipulation/2.12_dimensionality_reduction.ipynb)); la lista de verificación de datos listos para IA y los cruces ráster-estación ([2.13](../Chapter2-DataManipulation/2.13_MLready_data.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec10_ai_ready_data.html)
- Vie 23 oct — **Laboratorio de evaluación crítica** ([6.2](../Chapter6-AgenticAI/6.2_critical_evaluation.ipynb)) — el cierre del capítulo 2: vuelque sus nuevas habilidades de datos sobre las afirmaciones de una IA y verifique contra los datos, no contra la plausibilidad. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec11_verify_then_trust.html)

**Semana 5 — Empieza el ML clásico** (cuestionario del cap. 2, lun–mié; propuestas el viernes)
- Lun 26 oct — Conceptos de supervisión; clasificación frente a regresión ([3.1](../Chapter3-MachineLearning/3.1_concepts_supervision.md)–[3.2](../Chapter3-MachineLearning/3.2_classification_regression.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec12_supervision_concepts.html)
- Mié 28 oct — Final de la **regresión fuera del dominio de entrenamiento** ([3.2](../Chapter3-MachineLearning/3.2_classification_regression.ipynb)); **dimensión de los datos y componentes principales** ([2.12](../Chapter2-DataManipulation/2.12_dimensionality_reduction.ipynb)); inicio del **agrupamiento** ([3.3](https://geo-smart.github.io/mlgeo-book/clustering)). · diapositivas: [12](https://geo-smart.github.io/mlgeo-book/slides/2026/lec12_supervision_concepts.html) · [13a](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13a_dimensionality_reduction.html) · [13](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13_clustering.html)
- Vie 30 oct — **Presentaciones de las propuestas de proyecto. Se entregan las propuestas de proyecto.**

**Semana 6 — Clasificación** (etapa 2 del arco se entrega el miércoles)
- Lun 2 nov — Final del agrupamiento y del ML clásico ([3.3](https://geo-smart.github.io/mlgeo-book/clustering)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec13_classic_ml.html)
- Mié 4 nov — **Clasificación: binaria, multiclase, regresión logística** ([3.4](../Chapter3-MachineLearning/3.4_binary_classification.ipynb), [3.5](../Chapter3-MachineLearning/3.5_multiclass_classification.ipynb), [3.6](../Chapter3-MachineLearning/3.6_logistic_regression.ipynb)): todas las métricas, clases raras, umbrales, calibración, cómo funcionan la tabla de clasificación (*leaderboard*) y los conjuntos de prueba ocultos. **Abre la tabla de clasificación de clasificación.** Se asigna la tarea de ML clásico. Orden de lectura sugerido: 3.6, 3.4, 3.5. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec16_classification.html)
- Vie 6 nov — **Árboles y bosques: clasificación, luego regresión** ([3.7](../Chapter3-MachineLearning/3.7_randomForest_regression.ipynb), práctica en [3.11, en inglés](https://geo-smart.github.io/mlgeo-book/forests-practice/)): una curva ROC trazada a mano, de un árbol a muchos, umbrales entre modelos, regresión con bosques frente a la climatología y la persistencia, importancia, límites fuera del rango de entrenamiento, bosques sobre mapas, buenas prácticas de entrenamiento. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec17_trees_forests_honestly.html)

**Semana 7 — Las dos clases sobre evaluación** (semana corta — no hay clase el mié 11 nov; cuestionario del cap. 3, mar–jue; etapa 3 del arco se entrega el viernes)
- Lun 9 nov — **Entrenamiento robusto, ensambles, AutoML** ([3.8](../Chapter3-MachineLearning/3.8_robust_training.ipynb), [3.9](../Chapter3-MachineLearning/3.9_ensemble_learning.ipynb), [3.10](../Chapter3-MachineLearning/3.10_autoML.ipynb)), sesión completa: a qué responde una puntuación de validación (particiones temporales, por grupos y espaciales, modelos de referencia); promedio, *boosting* y *stacking*; un pequeño AutoML escrito con scikit-learn y la auditoría de un script escrito por un agente. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec18_robust_training.html)
- Vie 13 nov — **Construya un conjunto de evaluación** ([6.3](../Chapter6-AgenticAI/6.3_build_an_eval_set.ipynb)) + declaración de uso y normas ([6.4](../Chapter6-AgenticAI/6.4_disclosure_and_norms.md)): el mismo movimiento de evaluación justa, aplicado a los agentes. Se asigna la etapa 4 del arco de lecturas — cuatro semanas de pista. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec19_eval_sets_for_agents.html)

**Semana 8 — Avance de proyecto, luego aprendizaje profundo** (cuestionario del cap. 6, lun–mié; tarea de ML clásico se entrega el viernes)
- Lun 16 nov — **Avance de proyecto n.º 1: taller de auditoría de datos.** Cada equipo, cinco minutos: sus datos contra la lista de verificación de 2.13, su modelo de referencia, su diseño de partición — recién salido de 3.8. **Entrega del laboratorio 3.8.**
- Mié 18 nov — De los perceptrones a los MLP ([4.0](../Chapter4-DeepLearning/mlgeo_4.0_perceptrons.ipynb)–[4.2](../Chapter4-DeepLearning/mlgeo_4.2_MLP.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec21_neuron_to_network.html)
- Vie 20 nov — CNN: imágenes, formas de onda y el modelo de referencia clásico ([4.3](../Chapter4-DeepLearning/mlgeo_4.3_CNN.ipynb)). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec22_convolution_detector.html)

**Semana 9 — Modelos de secuencias y el laboratorio de entrenamiento** (semana corta — Acción de Gracias)
- Lun 23 nov — Modelos de secuencias: RNN, LSTM, atención ([4.4](../Chapter4-DeepLearning/mlgeo_4.4_RNN.ipynb)). Se asigna la tarea de aprendizaje profundo. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec23_networks_with_memory.html)
- Mié 25 nov — Redes de grafos: las estaciones como nodos ([4.5](https://geo-smart.github.io/mlgeo-book/mlgeo-4-5-gnn/), en inglés), clase corta · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec23b_graph_networks.html). Luego, laboratorio de entrenamiento de modelos, sesión I: curaduría de datos y calidad de las etiquetas ([4.7](../Chapter4-DeepLearning/mlgeo_4.7_ModelTraining.ipynb), secciones 1–3). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec24_three_pillars_lab_I.html)

**Semana 10 — Incertidumbre, pronóstico, flujos invertidos** (cuestionario del cap. 5, lun–jue; la tabla de clasificación de clasificación cerró el 24 de noviembre)
- Lun 30 nov — Laboratorio de entrenamiento de modelos, sesión II: un juego de diagnóstico, cinco entrenamientos con un error oculto ([4.7, el juego](https://geo-smart.github.io/mlgeo-book/mlgeo-4-7-whats-wrong/), en inglés), luego incertidumbre, calibración y comportamiento fuera de rango (4.7, secciones 4–7). Se asigna el capítulo 5 ([5.1](../Chapter5-ModelWorkflows/5.1_reproducibility.md)–[5.5](../Chapter5-ModelWorkflows/5.5_data_at_scale.ipynb)) como lectura invertida. · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec25_three_pillars_lab_II.html)
- Mié 2 dic — Duelo de pronóstico de series de tiempo, pronósticos probabilísticos, horizontes de habilidad predictiva ([4.9](../Chapter4-DeepLearning/mlgeo_4.9_timeseriesforecast.ipynb)). **Abre la tabla de clasificación de pronóstico.** Autocodificadores y PINN ([4.6](../Chapter4-DeepLearning/mlgeo_4.6_AutoEncoder.ipynb) y [4.8](../Chapter4-DeepLearning/mlgeo_4.8_PINN.ipynb)) como enriquecimiento (obligatorio para 569, opcional para 469). · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec26_forecasting.html)
- Vie 4 dic — Discusión del capítulo 5 (30 min, a partir de la lectura invertida) + comunicar su ciencia: públicos e impacto aguas abajo ([7.1](../Chapter7-UseCases/7.1_audience_translation.md)–[7.2](../Chapter7-UseCases/7.2_downstream_impact.md)). **Se entrega la tarea de aprendizaje profundo.** · [diapositivas](https://geo-smart.github.io/mlgeo-book/slides/2026/lec27_ship_it_honestly.html)

**Semana 11 — Clínicas, amortiguamiento, presentaciones** (el cuestionario del cap. 4 cierra el lunes; la tabla de clasificación de pronóstico cierra el miércoles; la etapa 4 del arco se entrega el jueves)
- Lun 7 dic — **Avance de proyecto n.º 2: ensayos de la presentación + clínica del agente de revisión.** Ensaye; corra su agente de la etapa 4 sobre el borrador de otro equipo.
- Mié 9 dic — **Sesión de amortiguamiento.** Absorbe cualquier atraso del trimestre; si nada se atrasó, una discusión de síntesis sobre la pregunta del trimestre — oportunidades y desafíos de la IA para las geociencias, argumentada a partir de las mediciones de la propia clase (evaluaciones de agentes, estadísticas de concordancia entre pares) — o una profundización elegida por voto de la clase (demostración en vivo de evaluación de agentes, PINN, datos a gran escala).
- Vie 11 dic — **Presentaciones finales, sesión I.**

**Semana de finales** — Presentaciones, sesión II, en el horario de examen asignado por la oficina de registro (consulte el Time Schedule); **el informe final y el repositorio se entregan el miércoles 16 de diciembre**.

## Notas sobre el ritmo

- El hilo de los agentes es deliberadamente temprano: la cultura de verificación (6.1/6.2) se instala antes de que se formen los hábitos de tarea, 6.3 llega la semana siguiente a 3.8 para que la evaluación justa se lea como una sola idea aplicada dos veces, y la etapa 4 del [arco de lecturas](../Chapter6-AgenticAI/6.5_reading_arc.md) tiene un mes de pista. El cuestionario del cap. 6 sigue a 6.3/6.4 a mediados de noviembre.
- El cuaderno 4.7 se reparte entre dos sesiones de laboratorio en el punto de control marcado; no intente hacerlo de una sentada.
- El capítulo invertido (cap. 5) es examinable mediante su cuestionario; el tiempo de clase que habría ocupado financia los avances de proyecto y la sesión de amortiguamiento.
- El avance n.º 1 sustituye un informe intermedio escrito: retroalimentación más temprana, en el momento en que todavía puede cambiar el proyecto.
- Los estudiantes de 469 siguen la ruta atenuada que se indica en cada tarea: expectativas de nivel Aplicar en los resultados de incertidumbre y de agentes, 4.6/4.8 opcionales, y asistir en lugar de liderar los proyectos finales.
- Las secciones que no se ven en clase no son lectura opcional para 569 salvo que se indique así; las clases seleccionan, el libro lleva la profundidad.
