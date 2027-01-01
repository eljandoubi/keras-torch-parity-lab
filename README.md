# keras-torch-parity-lab

Is a small decoder-only Transformer written in Keras 3 on the TensorFlow backend the same function, trained by the same recipe, as its PyTorch twin, and which library defaults make the two differ when nobody sets them by hand?

## Results

With every numeric choice taken from the spec, the Keras and PyTorch models give the same logits to within 1.4e-06 and the same gradients to within 2.6e-06 in relative terms. Left at their defaults, the final validation loss is 1.425 nats per symbol for Keras and 1.400 for PyTorch, a gap of 0.026 that is 7.9 times the PyTorch seed spread but smaller than the Keras one, 0.038. Setting the listed defaults removes 88% of the gap, and Keras trained from the PyTorch weights ends within 3.6e-05 of PyTorch, but the protocol's rule fails at step 100, so by that rule the defaults do not explain the difference.

### P1: one function, once the numeric choices are fixed

The aligned builds pass both tolerances for every seed and for both attention variants, `scratch` and `builtin`. With the Keras LayerNorm epsilon left at its default the logits differ by up to 8.5e-04, above the tolerance of 1.0e-04. Each cell of the next table is the largest value over the three seeds.

| Build | Variant | Logits | Within 1e-4 | Gradients | Within 1e-3 |
| --- | --- | --- | --- | --- | --- |
| aligned | `scratch` | 1.4e-06 | yes | 2.6e-06 | yes |
| aligned | `builtin` | 1.4e-06 | yes | 2.6e-06 | yes |
| Keras LayerNorm epsilon | `scratch` | 8.5e-04 | no | 7.2e-04 | yes |
| Keras LayerNorm epsilon | `builtin` | 8.5e-04 | no | 7.2e-04 | yes |

The cause search changes one setting at a time on the aligned `scratch` build. The library-default build differs from the aligned one only by the LayerNorm epsilon, since the default GELU of `keras.activations.gelu` is the exact form of the spec, so its logit difference is the effect of the epsilon. A scale of `1/sqrt(128)` in place of `1/sqrt(32)` would move them most, but both libraries use `1/sqrt(32)` when the head width is the key width. The tanh GELU also crosses the logit tolerance, but `nn.GELU` and `keras.activations.gelu`, which the two models call, default to the exact form; `keras.ops.gelu` defaults to tanh. The mask constant and the softmax precision do not move the logits at this scale.

| Change | Logits | Gradients | Logits move by more than 1e-4 |
| --- | --- | --- | --- |
| LayerNorm epsilon 1e-3 | 8.5e-04 | 7.2e-04 | yes |
| tanh GELU | 1.6e-04 | 2.4e-04 | yes |
| attention scale 1/sqrt(128) | 1.7e-01 | 2.1e-01 | yes |
| mask constant -1e9 | 1.4e-06 | 2.6e-06 | no |
| softmax in float64 | 1.4e-06 | 2.6e-06 | no |

![Largest logit difference of the aligned build and of each single change](results/figures/p1_causes.png)

### P2: where the defaults differ

Of the 20 items, 11 differ between the two libraries and 9 agree. Of the 11 that differ, the stages of P3 cover 9, and the others are D9 and D17. D9 is a difference in the formula of the Adam update and D17 a mask constant that only the Keras attention layers use. Each value comes from `inspect.signature` of the installed constructor, from the installed source or from a one-step measurement, and every initialisation was also sampled from layers of width `512` and compared with its closed form.

| Id | Item | PyTorch 2.16.0 | Keras 3.16.0 | Same | Stage |
| --- | --- | --- | --- | --- | --- |
| D1 | LayerNorm epsilon | 1e-05 | 0.001 | no | K1 |
| D2 | Dense or Linear kernel | U(-b, b), b = 1/sqrt(fan_in) (kaiming_uniform_) | U(-b, b), b = sqrt(6/(fan_in+fan_out)) (glorot_uniform) | no | K2 |
| D3 | Dense or Linear bias | U(-b, b), b = 1/sqrt(fan_in) (uniform_) | zeros | no | K2 |
| D4 | Attention projections | in U(-b, b), b = sqrt(6/(4d)) (xavier_uniform_); out as Linear, b = 1/sqrt(d); biases 0 (constant_) | all four U(-b, b), b = sqrt(6/(2d)) (glorot_uniform); biases zeros | no | K2 |
| D5 | Embedding | normal, mean 0, std 1 (normal_) | U(-0.05, 0.05) (uniform) | no | K3 |
| D6 | Output layer | as Linear, b = 1/sqrt(d) (kaiming_uniform_) | as Dense, b = sqrt(6/(d+vocab)) (glorot_uniform) | no | K4 |
| D7 | Adam epsilon | 1e-08 | 1e-07 | no | K5 |
| D8 | Adam betas | (0.9, 0.999) | (0.9, 0.999) | yes | none |
| D9 | Where epsilon enters | added after the bias correction of v | added to sqrt(v) before the step size correction | no | none |
| D10 | AdamW weight decay | 0.01 | 0.004 | no | K6 |
| D11 | Decay decoupled from the gradient | yes | yes | yes | none |
| D12 | Decay scaled by the learning rate | yes | yes | yes | none |
| D13 | Variables that decay | kernel, bias, LayerNorm scale, LayerNorm offset, embedding | kernel, bias, LayerNorm scale, LayerNorm offset, embedding | yes | none |
| D14 | GELU form of nn.GELU and keras.activations.gelu | exact (erf) | exact (erf); tanh in keras.ops.gelu | yes | none |
| D15 | Attention dropout rate | 0 | 0 | yes | none |
| D16 | Attention dropout placement | on the softmax output | on the softmax output | yes | none |
| D17 | Attention mask constant | -inf | -2.3727e+38 fused, -1e+09 Softmax layer | no | none |
| D18 | Softmax precision for float32 scores | float32 | float32 | yes | none |
| D19 | Learning rate | 0.001 | 0.001 | yes | none |
| D20 | First Adam step of an embedding row whose id occurs n times in a batch | lr, whatever n | lr times sqrt(n) | no | K7 |

Row D20 is the one that the protocol did not foresee, see Protocol changes. After one Adam step from zero with learning rate 0.1, an embedding row whose id occurs 1, 2 and 4 times in a batch sits at -0.1000, -0.1000, -0.1000 in PyTorch and at -0.1000, -0.1414, -0.2000 in Keras. Keras squares each slice of the gradient of an embedding lookup before it adds them, where PyTorch adds them first, so a frequent token gets a larger first step in Keras.

### P3: how much of the training difference the defaults explain

The split visited 22,024 of the 249,455 rows of the table and skipped 24 of them, 0.11%: 0 conversions failed and 24 molecules had more than 65 symbols. That gives a vocabulary of 81 symbols, and 0 validation symbols fall outside it. The model has 822,353 parameters. A run takes 200 steps of 64 molecules, which is 0.64 of one epoch over 20,000 training molecules, and is scored on 2,000 validation molecules. The 30 runs took 0.4 hours in total, on a laptop whose one-minute load average was between 5 and 14 while they ran. Stage T is PyTorch with its own defaults and K0 is Keras with its own. Stages K1 to K7 then set one default each to the PyTorch value, and KC starts K7 from the PyTorch initial weights of the same seed. The batch digests of the ten stages are equal for each seed.

| Stage | What it is | Mean | Std | Min | Max | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| T | PyTorch with its own defaults | 1.3997 | 0.0032 | 1.3972 | 1.4033 | 1.3972 to 1.4033 |
| K0 | Keras with its own defaults | 1.4252 | 0.0383 | 1.3810 | 1.4488 | 1.3810 to 1.4488 |
| K1 | LayerNorm epsilon | 1.4155 | 0.0274 | 1.3875 | 1.4424 | 1.3875 to 1.4424 |
| K2 | Dense and attention initialisation | 1.4657 | 0.0665 | 1.3890 | 1.5064 | 1.3890 to 1.5064 |
| K3 | embedding initialisation | 1.4150 | 0.0089 | 1.4084 | 1.4250 | 1.4084 to 1.4250 |
| K4 | output layer initialisation | 1.4033 | 0.0026 | 1.4004 | 1.4050 | 1.4004 to 1.4050 |
| K5 | Adam epsilon | 1.4030 | 0.0026 | 1.4000 | 1.4046 | 1.4000 to 1.4046 |
| K6 | AdamW weight decay | 1.4032 | 0.0025 | 1.4003 | 1.4049 | 1.4003 to 1.4049 |
| K7 | embedding gradient made dense | 1.4028 | 0.0027 | 1.3997 | 1.4046 | 1.3997 to 1.4046 |
| KC | PyTorch initial weights copied in | 1.3997 | 0.0032 | 1.3972 | 1.4034 | 1.3972 to 1.4034 |

Paired by seed, K0 minus T at step 200 has a mean of +0.0255 and a 95% interval from -0.0162 to +0.0503. With three seeds the gap is larger than the PyTorch spread, as the rule asks, but that interval contains zero: one K0 seed ends below every PyTorch run, so the gap is not separated from the spread of K0 itself. The stages that keep the Keras initialisers, K0 to K2, spread much more across seeds than PyTorch does, so their intervals are wide. From K4 on, the spread is of the size of the PyTorch one.

The next table gives, for each stage, the paired change from the stage before with its interval, the share of the gap that the stage removes, the paired difference to T, and the inside-the-spread check at steps `100`, `150` and `200`.

| Stage | Paired change from the stage before | Share of the gap | Mean minus T at step 200 | Inside the spread at 100, 150, 200 |
| --- | --- | --- | --- | --- |
| T | none | none | none | yes, yes, yes |
| K0 | none | none | +0.0255 | no, no, no |
| K1 | -0.0096 (-0.0290 to +0.0066) | 38% | +0.0159 | no, no, no |
| K2 | +0.0502 (+0.0015 to +0.0898) | -197% | +0.0661 | no, no, no |
| K3 | -0.0508 (-0.0933 to +0.0224) | 199% | +0.0153 | no, yes, no |
| K4 | -0.0116 (-0.0204 to -0.0064) | 46% | +0.0037 | no, yes, no |
| K5 | -0.0003 (-0.0004 to -0.0003) | 1% | +0.0033 | no, yes, no |
| K6 | +0.0002 (+0.0002 to +0.0003) | -1% | +0.0036 | no, yes, no |
| K7 | -0.0004 (-0.0006 to -0.0002) | 2% | +0.0032 | no, yes, yes |
| KC | none | none | +0.0000 | yes, yes, yes |

The stages are cumulative, so a share depends on the order in which they are applied. K2 and K3 show it. The Dense and attention initialisation of K2 alone raises the final loss, the embedding initialisation of K3 lowers it again, and the two together leave the mean within the yardstick of where K1 put it. The output layer initialisation of K4 closes most of what is left. K5, K6 and K7 each move the mean by less than the yardstick. The LayerNorm epsilon of K1 has a positive share, but its paired interval contains zero.

After K7 the rule of the protocol is not met, and the reason is narrow. The K7 curve lies outside the spread of PyTorch at step `100` only, where the three PyTorch seeds happen to lie closer together than at any other checkpoint, and inside it at steps `150` and `200`. What remains at step `200` is within one yardstick.

KC minus T at step 200, seed by seed, is +3.4e-06, +3.0e-05, +3.6e-05; the yardstick is 0.0032. Over all 200 steps of every seed, the training loss of KC differs from that of T by at most 1.9e-04. K7 and KC differ only in the initial weights, so what remains between K7 and PyTorch sits there. At step 0, stage K7 has for each of the 27 tensors of at least 8,000 entries a standard deviation within 1.8% of the PyTorch one, over the 3 seeds, and its 34 constant tensors equal the PyTorch ones. The distributions agree to that precision, so what is left is most likely the particular values that the two random generators draw. Three seeds cannot tell that from a small real shift.

![Final validation loss of each seed at every stage, with the spread of stage T](results/figures/p3_stages.png)

![Mean training loss of four stages, smoothed over ten steps](results/figures/p3_training_loss.png)

### P4: pipelines, export and serving

The `tf.data` pipeline and the `DataLoader` gave 1,872 of 1,872 batches equal to the reference over 3 seeds and two epochs. The table counts, for each seed, the batches of two epochs that each pipeline gives and how many equal the reference made from the seeded permutation.

| Seed | Reference batches | `tf.data` equal to reference | `DataLoader` equal to reference | Equal to each other |
| --- | --- | --- | --- | --- |
| 0 | 624 | 624 of 624 | 624 of 624 | 624 |
| 1 | 624 | 624 of 624 | 624 of 624 | 624 |
| 2 | 624 | 624 of 624 | 624 of 624 | 624 |

The native shuffles of the two libraries give different orders. Each cell below gives two counts for a pair of orders: the rows that sit at the same position in both, and the rows that the first batch of both has in common.

| Pair of orders | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| tf.data shuffle vs numpy permutation | 1 / 0 | 0 / 0 | 2 / 0 |
| tf.data shuffle vs torch RandomSampler | 2 / 0 | 1 / 0 | 1 / 0 |
| torch RandomSampler vs numpy permutation | 0 / 1 | 2 / 1 | 1 / 0 |

The SavedModel reloaded in a fresh process gives exactly the same outputs as the in-memory model on 64 validation sequences (tolerance 1.0e-05).

The timings are medians of single calls taken in turn, so that a change of load is shared by all the configurations. Each configuration got 3 warm-up calls and then 30 timed calls, on `macOS-27.3.1-arm64-arm-64bit` (arm64, 10 logical CPUs) with TensorFlow held to 4 intra-op and 2 inter-op threads and PyTorch to 4 threads. The last column is the load of the laptop. Relative to PyTorch eager, at batch size 1, Keras eager takes 21.4 times as long and the fastest TensorFlow configuration, `tf.function`, 1.45 times; at batch size 32, Keras eager takes 5.6 times as long and the fastest TensorFlow configuration, `tf.function jit_compile`, 1.76 times.

| Batch | Configuration | Median ms | Relative to PyTorch | Load |
| --- | --- | --- | --- | --- |
| 1 | Keras eager | 20.9 | 21.45 | 3.5 |
| 1 | PyTorch eager | 1.0 | 1.00 | 3.5 |
| 1 | SavedModel reloaded | 1.6 | 1.61 | 3.5 |
| 1 | tf.function | 1.4 | 1.45 | 3.5 |
| 1 | tf.function jit_compile | 1.4 | 1.45 | 3.5 |
| 32 | Keras eager | 50.5 | 5.62 | 3.6 |
| 32 | PyTorch eager | 9.0 | 1.00 | 3.6 |
| 32 | SavedModel reloaded | 22.7 | 2.53 | 3.6 |
| 32 | tf.function | 22.6 | 2.51 | 3.6 |
| 32 | tf.function jit_compile | 15.8 | 1.76 | 3.6 |

## What is in the repo

- `src/keras_torch_parity/` is the package. `spec.py` holds the architecture once, `torch_model.py` and `tf_model.py` the two implementations, and `mapping.py` the table that carries PyTorch weights into Keras. `parity.py` is P1 and `defaults.py` is P2. `recipe.py`, `stages.py` and `stats.py` hold the stages, the two training loops and the statistics of P3, and `initcheck.py` compares the initial weights of a Keras stage with the PyTorch ones. `pipelines.py`, `serving.py` and `reload_check.py` are P4. `data.py`, `fetch.py`, `results.py`, `tables.py` and `figures.py` load the data and write the reports.
- `scripts/` has one script per experiment: `run_parity.py`, `defaults_table.py`, `run_recipe.py` with `summarise_recipe.py` and `check_initialisation.py`, and `run_pipeline_export.py`. `fetch_data.py` and `prepare_data.py` build the data, `make_figures.py` draws the figures and `report.py` prints every table of this README from `results/`.
- `tests/` checks each module against hand calculations or a NumPy reference. One test compares the tables of this README with the output of `scripts/report.py`, and `tests/test_claims.py` checks on `results/` each sentence of the Results that is not generated and the timing conditions of the Limits.
- `results/` holds the JSON files that every number comes from, one file per training run under `results/runs/`, and the figures.

## Reproduce

```
pip install -c constraints.txt torch --index-url https://download.pytorch.org/whl/cpu
pip install -c constraints.txt -e ".[dev]"
python scripts/fetch_data.py
python scripts/prepare_data.py
python scripts/run_parity.py
python scripts/defaults_table.py
python scripts/run_recipe.py torch
python scripts/run_recipe.py keras
python scripts/summarise_recipe.py
python scripts/check_initialisation.py
python scripts/run_pipeline_export.py
python scripts/make_figures.py
python scripts/report.py
pytest -q
```

The numbers were measured on Python 3.12, and `constraints.txt` pins the Python packages behind them, among them torch 2.16.0, tensorflow 2.22.1 (`tensorflow-cpu` on Linux), keras 3.16.0 and numpy 2.5.5. Python 3.11 is not supported: numpy 2.5.5 needs Python 3.12, TensorFlow 2.22.1 needs a numpy below 2.6, and the numpy that would match on 3.11 was not tested. `run_recipe.py` trains only the stages of the framework it is given. It keeps a run file under `results/runs/` only when the file holds the same framework, stage, seed, steps, evaluation steps and library versions, and it stops on a file made otherwise or cut short unless `--overwrite` is given. `summarise_recipe.py` and `make_figures.py` stop on a run file that is cut short or whose stage and seed do not match its name, and `summarise_recipe.py` also stops when the run files disagree on the settings.

## Protocol

The protocol below was written and committed before any experiment script existed. Changes made afterwards are listed under "Protocol changes".

### Setting

Model. `ModelSpec` in `src/keras_torch_parity/spec.py` holds the architecture once, and both implementations read it. It has 4 blocks, width 128, 4 heads of width 32 and context 64. Each block has an MLP of width 512 with GELU. Position embeddings are learned and added to learned token embeddings. A LayerNorm sits in front of the attention and of the MLP of every block, and a final LayerNorm precedes an output projection from 128 to the vocabulary size. The output projection is not tied to the token embedding. Every linear layer has a bias, there is no dropout, arithmetic is float32, and the vocabulary size comes from the data. The spec also fixes the choices where the two libraries could differ: LayerNorm epsilon 1e-5, exact GELU, attention scores scaled by 1/sqrt(32), masked scores set to minus infinity.

PyTorch side. `torch.nn.Embedding`, `LayerNorm`, `MultiheadAttention` (batch first, boolean causal mask), `Linear` and `GELU`. `nn.TransformerDecoder` is not used.

TensorFlow side, two variants of the same spec. `scratch` uses the Keras 3 layers `Dense`, `Embedding` and `LayerNormalization`, an attention written with TensorFlow operations, and a training step written with `tf.GradientTape` inside `tf.function`. `builtin` is the same model with `keras.layers.MultiHeadAttention`. Keras is imported with `import keras`.

Data. ZINC250k, the file `models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv` of the chemical_vae repository, pinned by its sha256 in `scripts/fetch_data.py`. Every SMILES field ends with a newline, which is stripped. Rows are visited in the order of a numpy permutation with seed 0, and each SMILES is converted to SELFIES. A molecule is skipped when the conversion fails or when begin symbol, SELFIES symbols and end symbol make more than 65 symbols, so that the model sees at most 64 positions. Of the molecules kept, the first 20,000 form the training set and the next 2,000 the validation set. Reports give the share of visited molecules that was skipped. Padding, begin, end and unknown symbols are added to the SELFIES symbols of the training set to make the vocabulary. A validation symbol outside it maps to unknown and is counted. For next-symbol prediction the input is the sequence without its last symbol and the target is the sequence without its first symbol; padding targets are ignored.

Recipe. Training uses batches of 64 sequences in an order that depends only on the seed: a numpy permutation per epoch, shared by both frameworks. A run takes 200 steps (12,800 sequences, 0.64 epoch). AdamW updates the weights with learning rate 0.001, which is the default of both libraries, with no warm-up, no schedule and no gradient clipping. Loss is the mean cross entropy in nats over the target symbols that are not padding. Validation loss is the sum of the same cross entropy over all 2,000 validation molecules divided by their number of target symbols, measured at steps 0, 50, 100, 150 and 200. The final validation loss is the value at step 200.

Seeds. 0, 1 and 2. Seed s sets the initial weights through the random generator of each framework and the data order of both.

### Claims and what counts as failure

P1, forward and gradient parity. A PyTorch model is built from its own defaults with seed s in {0, 1, 2}, and its weights are copied into each TensorFlow variant through the table of names, shapes and transposes in `mapping.py`. On the first 64 validation sequences, the logits of the TensorFlow variant differ from the PyTorch logits by at most 1e-4 in absolute value over all positions. The gradients of the training loss with respect to every mapped parameter, brought back to the PyTorch layout, differ from the PyTorch gradients by at most 1e-3 in relative terms. For one parameter tensor the relative difference is max|g_tf - g_torch| / max|g_torch|, and it is 0 when both gradients are zero everywhere. The reported value is the largest over all parameter tensors. These tolerances were fixed before any measurement.

The TensorFlow variants take epsilon, GELU form and attention scale from the spec (aligned build). The measurement is repeated on a library-default build, where the TensorFlow side keeps the LayerNorm epsilon of Keras. Failure: any seed above either tolerance for an aligned build. When a build fails, the cause is searched one setting at a time on an aligned `scratch` build. The changes are LayerNorm epsilon 1e-3, tanh GELU, attention scale 1/sqrt(128) in place of 1/sqrt(32), mask constant -1e9 in place of minus infinity, and softmax in float64. A setting is a cause when that change alone moves the logits by more than 1e-4. `keras.layers.MultiHeadAttention` has no separate setting for the attention scale, the mask constant or the softmax precision, so those are measured on `scratch` only.

P2, defaults table. For the installed torch, tensorflow and keras, a table lists the value each library uses when a constructor is called without an argument for the item. The items are LayerNorm epsilon, and the initialisation of Dense or Linear kernels and biases, of attention projections, of embeddings and of the output layer. They also cover Adam epsilon, Adam betas and where epsilon enters the update. For AdamW they cover the weight decay value, whether it is decoupled from the gradient, whether it is scaled by the learning rate and which variables it covers. Last come the GELU form, the dropout rates and placement in the attention layers, and the mask constant and softmax precision of the attention layers. The last item is how Adam treats the gradient of an embedding lookup when one id occurs several times in a batch. Values come from `inspect.signature` of the installed constructors and from the installed source. Initialisations are also sampled from freshly built layers, and their minimum, maximum and standard deviation are compared with a closed form derived in this README. Failure: a row that disagrees with its signature, its source or its closed form. The test that asserts the row fails, and the row is corrected or dropped.

P3, recipe divergence. Stage T trains the PyTorch model with its own defaults. Stage K0 trains the `scratch` variant with the defaults of Keras. Both use the same data order, learning rate and number of steps, for seeds 0, 1 and 2. Stages K1 to K7 then change one default of the Keras side per stage to the PyTorch value. The changes are cumulative and follow the order of the defaults table. K1 is the LayerNorm epsilon, K2 the initialisation of the Dense layers inside the blocks, K3 the initialisation of the embeddings, K4 the initialisation of the output layer, K5 the Adam epsilon and K6 the AdamW weight decay. K7 converts the gradient of every variable to a dense tensor before the optimizer step, so that the slices of a repeated id are added up as PyTorch does. Table rows where the two libraries already agree (GELU form, Adam betas, decoupling and learning-rate scaling of the weight decay, dropout) are not stages. Stage KC repeats K7 with the PyTorch initial weights of the same seed copied into the Keras model, so that only arithmetic noise separates the two runs. Each run records a digest of the batches it saw, and runs of the same seed must have equal digests.

The spread s(t) is the sample standard deviation (n minus 1) of the three PyTorch validation losses at step t. The yardstick is s(200), and a difference smaller than the yardstick is not reported as an effect. Gap means mean K0 minus mean T at step 200. Share removed by a stage means the drop of the mean final loss from the previous stage divided by the gap. A stage puts the Keras mean curve inside the spread when |mean K(t) - mean T(t)| <= s(t) at steps 100, 150 and 200. Failure: the defaults do not explain the difference when the gap at K0 is not larger than the yardstick (nothing to explain). They also do not explain it when the curve is not inside the spread after K7, or when KC differs from T at step 200 by more than the yardstick for any seed (paired by seed).

P4, input pipeline, export and serving. With the same seed, the batches of a `tf.data` pipeline equal the batches of a PyTorch `DataLoader` exactly, for two epochs, on the training set and on a hand-made corpus in the tests. That pipeline tokenizes with TensorFlow string operations, pads, shuffles with the permutation of the seed, batches and prefetches. Native shuffles (the `tf.data` shuffle and `RandomSampler`) are compared for the same seed and reported, not assumed equal. Next comes the export: the `scratch` model is saved with `model.export` as a SavedModel and reloaded in a fresh process. Its outputs on the fixed batch of P1 must equal those of the in-memory model to at most 1e-5 in absolute value. Forward-pass time is measured for batch sizes 1 and 32 on PyTorch eager, Keras eager, `tf.function`, `tf.function` with `jit_compile=True` if this build supports it, and the reloaded SavedModel. `os.getloadavg()` is recorded next to each timing. Timings are relative and taken on a loaded laptop CPU. Failure: one differing batch, an output difference above 1e-5, or an export that does not reload.

### Statistics

Every stage has 3 seeds. Tables give the mean, the sample standard deviation, the smallest and largest value, and a 95 percent percentile bootstrap interval of the mean (10,000 resamples of the seeds, numpy generator with seed 0). A comparison between two stages is paired by seed and gets the same kind of interval on the mean of the three differences. With three seeds the intervals are coarse.

## Protocol changes

One change, made on 2027-01-01 before any P3 training run. While testing the Keras optimizer on an embedding gradient with repeated ids, `tests/test_optimizers.py` showed that Keras Adam builds the second moment from the square of each slice of a `tf.IndexedSlices` gradient and not from the sum of the slices. An id that occurs n times in a batch then moves about sqrt(n) times farther in the first step than under the dense gradient of PyTorch. This default was missing from the table. Row D20 was added to P2 and stage K7 to P3. Stage KC now repeats K7, and the inside-the-spread rule is read after K7 instead of K6. Nothing else in the protocol changed.

One implementation defect was found and fixed after the first pass of P3, and it is not a change of the protocol. The PyTorch-style initialisers of stages K2 to K7 were each built once and shared by several layers, and Keras repeats the values of a seeded initialiser. Query, key and value therefore started as one matrix, and the position embeddings started as the first rows of the token embeddings. KC, which copies the PyTorch weights and does not use those initialisers, ended far from K7, and this is how the defect showed. The 18 runs of K2 to K7 from that pass were discarded and repeated with the fixed code in commit 5a2fcdc. Stages K0, K1 and KC were kept, because the defect does not touch them.

## Method notes

Each claim below names its source and the exact form that was tested. A source marked "not re-read" was cited from memory and not opened in this study.

- Model layout (P1, P3): a decoder-only Transformer with learned positions and pre-normalisation, the layout of Radford, Wu, Child, Luan, Amodei and Sutskever, 2019, "Language Models are Unsupervised Multitask Learners", technical report, with the LayerNorm placement analysed by Xiong et al., 2020, "On Layer Normalization in the Transformer Architecture", ICML. Neither text was re-read. The form tested is the model of `spec.py`, `torch_model.py` and `tf_model.py`.
- Attention (P1): softmax(QK^T / sqrt(d_k))V with the future positions set to minus infinity before the softmax (Vaswani et al., 2017, "Attention Is All You Need", sections 3.2.1 and 3.2.3, both read). The form tested is the `scratch` and `builtin` Keras variants against `torch.nn.MultiheadAttention`, plus a two-position hand computation in `tests/test_tf_model.py`.
- GELU (P1, P2): Hendrycks and Gimpel, 2016, "Gaussian Error Linear Units (GELUs)", not re-read. The form tested is the exact erf version of `nn.GELU` and `keras.activations.gelu` and the tanh version as one of the single-setting changes. `keras.ops.gelu` defaults to the tanh version (row D14).
- Initialisers (P2, P3): Glorot and Bengio, 2010, "Understanding the difficulty of training deep feedforward neural networks" for Glorot uniform, and He, Zhang, Ren and Sun, 2015, "Delving Deep into Rectifiers" for the Kaiming uniform that PyTorch applies with a equal to sqrt(5). Neither was re-read. The form tested is the closed-form bound and standard deviation of each tensor against samples from layers of width 512, and the lines of the installed source that `source_checks` in `defaults.py` quotes.
- Adam and AdamW (P2, P3): Kingma and Ba, 2015, "Adam: A Method for Stochastic Optimization", and Loshchilov and Hutter, 2019, "Decoupled Weight Decay Regularization", neither re-read. I rely on them only for the idea that AdamW shrinks the weights directly, at a rate scaled by the learning rate. The form tested is each library's update on dense arrays against a NumPy reference written from the installed update lines, with epsilon, weight decay and repeated ids varied (`tests/test_optimizers.py`).
- Data (P3): ZINC250k as shipped in the chemical_vae repository (see "Data licence and citation" below) and SELFIES (Krenn, Häse, Nigam, Friederich and Aspuru-Guzik, 2020, "Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation", Machine Learning: Science and Technology 1, 045024), not re-read. The form tested is `selfies` 2.2.0 `encoder`; a molecule whose conversion fails is skipped and counted.
- Keras import: the code uses `import keras`. In this install `tensorflow.keras` resolves to `keras._tf_keras.keras` and gives the same classes (`tests/test_tf_model.py`).
- Export (P4): `keras.Model.export`, which writes a SavedModel with a `serve` endpoint. The form tested is `tests/test_serving.py`, which reloads a tiny export in a new process.

## Data licence and citation

The data file is `models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv` of the chemical_vae repository of the Aspuru-Guzik group, which is licensed under the Apache License 2.0 (its `LICENSE.txt`, read). It holds 249,455 molecules sampled from ZINC. The download is not stored here (`data/` is ignored), and `scripts/fetch_data.py` checks its sha256. The repository README cites R. Gómez-Bombarelli et al., "Automatic chemical design using a data-driven continuous representation of molecules", ACS Central Science 4 (2018) 268-276, doi:10.1021/acscentsci.7b00572. ZINC itself is described by Irwin and Shoichet, 2005, "ZINC: a free database of commercially available compounds for virtual screening", Journal of Chemical Information and Modeling 45, 177-182, which I cite from memory.

## Limits

- The model is small and a run is short, less than one epoch over one data set. A longer schedule, a larger model or another data set may change which default matters and by how much.
- Each stage has three seeds, so the 95 percent bootstrap interval of a mean is the range of the three values, and a share of the gap that is small against the seed spread cannot be told from noise.
- The stages are cumulative and follow the order of the defaults table. Another order would give other shares, and two defaults that interact, K2 and K3 here, cannot be separated by it.
- The papers marked "not re-read" in the method notes were not opened, and the ZINC terms of use were not read.
- The timings come from one laptop CPU (arm64, 10 logical CPUs) that other processes were using; the load is in the table. TensorFlow was held to 4 intra-op and 2 inter-op threads and PyTorch to 4 threads, and each configuration got 3 warm-up calls and 30 timed calls. The timings are relative to PyTorch eager and are not a benchmark; other thread limits or another machine would change them.
- The numbers and the pins of `constraints.txt` are for Python 3.12, and Python 3.11 is not supported because of the numpy pin. The CI file installs the pins, but the CI has not run, because nothing from this folder was pushed. The defaults table and its source checks describe torch 2.16.0, tensorflow 2.22.1 and keras 3.16.0, and they are meant to fail on a version that changes one of those defaults or moves a private module that a check reads.

## License

The code of this repository is under the Apache License 2.0, see `LICENSE`.
