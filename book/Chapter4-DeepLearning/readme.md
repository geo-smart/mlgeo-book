# Chapter Overview

## Chapter 4: Deep Learning

This chapter teaches deep learning by building it up one piece at a time, in PyTorch, on geoscience data. Every architecture is implemented, trained, and diagnosed in a notebook you can run on a laptop. The models are deliberately small; the ideas are not.

### Chapter map

1. **The perceptron** (4.0)
   - A single artificial neuron, implemented from scratch
   - Gradient descent one step at a time: random starting weights, errors, the loss of each sample and its mean, the chain rule, the gradient, the update, batches, the learning rate
   - The perceptron rule of 1958 and why a step activation cannot be trained by gradient descent
   - Backpropagation: the errors sent back through a small network

2. **Training a network for a classification** (4.1)
   - The five steps of every training script: dataset, model, loss, optimizer, training loop
   - Multi-class classification of seismic sources from tabular features
   - The loss of each sample and its mean over a batch; reading learning curves
   - Overfitting and two controls: dropout and batch normalization
   - Saving, checkpointing, and restoring models; PyTorch compared with scikit-learn's MLPClassifier

3. **Training a network for a regression** (4.2)
   - GNSS station P395: forecast the 30-day position from 60 days of history, split in time
   - Persistence and linear regression as baselines
   - Losses for regression: squared, absolute, Huber
   - Test samples outside the training range, and predicting the change instead

4. **Convolutional neural networks** (4.3)
   - Convolution and kernels on images
   - LeNet on MNIST, briefly
   - A 2-D CNN regressing warming trends from a synthetic climate field, read against least-squares baselines
   - A 1-D CNN earthquake detector and its detection floor, head-to-head with the classical STA/LTA trigger on the same traces
   - A reality check on real miniPNW waveforms: the synthetic-to-real gap measured, not tuned away
   - Reading and recoding a published network

5. **Sequence models** (4.4)
   - Context windows and forecast horizons
   - Vanilla RNNs and why gradients vanish
   - LSTMs, self-attention from scratch, and a small transformer encoder
   - All compared on the same forecasting task, against persistence and seasonal-naive baselines

6. **Graph networks** (4.5)
   - A synthetic seismic network as a graph: stations as nodes, the 6 nearest stations as edges, the adjacency matrix and its normalized form
   - Shaking at stations without a recording: a fully connected network, a graph convolution and message passing with distance and direction on the edges, ranked against inverse-distance weighting and floors from the known truth
   - Two tests a fully connected network fails: reorder the stations, add ten new stations; and why station terms need a recording history or Vs30

7. **Encoder-decoders: from autoencoders to foundation models** (4.6; enrichment, required for ESS 569)
   - One synthetic seismic station: an autoencoder through a bottleneck, then denoising with and without skip connections (the U-Net), ranked against a band-pass filter and two filters built from each record's clean signal
   - A U-Net phase picker on Gaussian probability traces against STA/LTA, alone and sharing its encoder with the denoiser (one encoder, two decoders, as in EQTransformer), read seed by seed
   - Pretraining an encoder without labels (masked records, or the denoiser), then fine-tuning or freezing it with 20 labeled records, repeated over 3 sets of labels and 3 seeds
   - Optional: a mixture of experts whose learned router finds the noise regime of each record, and why skip connections and multi-task decoders are not experts

8. **Training and evaluating a network: the lab, the clinic and the rubric** (4.7)
   - Pillar 1: training-data curation — label noise, structured label disagreement, class imbalance, sensor noise, heteroscedastic quality
   - Pillar 2: architecture — width, depth, baselines, deep ensembles and MC dropout for uncertainty, calibration vs discrimination, out-of-range behavior
   - Pillar 3: training strategies — learning rate, batch size, early stopping, schedulers
   - Diagnosing broken training runs from their loss curves
   - The training clinic (optional): one convolutional detector on real miniPNW seismograms, six decisions measured station by station
   - [What went wrong?](mlgeo_4.7_whats_wrong.ipynb): five training runs with one hidden error each, to diagnose, fix and check
   - [The rubric](mlgeo_4.7_dl_rubric.md): which network for which data structure (tables, grids, sequences, graphs), and checks with evidence for framing, design, training, evaluation and reporting, for students and AI assistants

9. **Where to put the physics** (4.8)
   - One synthetic system: a smoke plume carried east along 50°S by the jet and mixed by eddies, seen by six stations
   - Physics in the loss: a PINN, with its residual by automatic differentiation, recovers the wind speed and eddy diffusivity; the weight λ chosen on a validation station; the exact solver wins the forward problem
   - Physics in the data: a network trained on 3,000 simulations, and a rerun of the simulator that flags a jet outside the simulated range
   - Physics in the inputs: fog at an airport from relative humidity instead of temperature and vapor pressure, with few training mornings and in a climate 4 °C warmer
   - Physics in the architecture: periodic inputs, SHRED (a field from three sensor histories, compared with a plain network) and SINDy (an equation found by sparse regression), each written in a few lines

10. **Forecasting: skill, horizons and intervals** (4.9)
   - One synthetic GNSS station (velocity, seasons, white, flicker and random-walk noise) split in time; MAE, MASE and skill against persistence
   - Baselines first: persistence, seasonal naive, a least-squares trend + seasons, and the floor set by the noise; gradient boosting (recursive) and an LSTM (direct) over three seeds
   - A 90% interval from a quantile LSTM trained on the pinball loss, checked by coverage and CRPS, and used to flag injected events
   - Error against lead time and the skill horizon
   - The class forecasting leaderboard: Mauna Loa CO₂ (diagnostic) and a hidden synthetic station (graded)

11. **Final-project milestone** (4.20)
    - Architecture exploration, evaluation, and diagnostics requirements for the deep-learning milestone

Transfer learning appears where it is used: notebook 4.6 fine-tunes and freezes an encoder pretrained without labels, which is transfer learning in miniature. Large language models and AI agents are covered in Chapter 6.

### Learning outcomes

By the end of this chapter, you will be able to:
- Implement, train, and evaluate neural networks in PyTorch, from a single neuron to a transformer encoder.
- Diagnose training problems from learning curves and fix them.
- Quantify how data quality, architecture choices, and training strategy each affect model performance.
- Estimate prediction uncertainty with deep ensembles.
- Use self-supervised pretraining when labeled data is scarce.
- Choose and benchmark forecasting models with leakage-free temporal splits.
