# Fine-tuning MACE on your VASP calculations

vasp-mace can fine-tune a MACE foundation model on your own VASP OUTCARs and
then run the result like any other model. This guide covers the whole workflow
in depth. The [README](README.md#fine-tuning-ml_finetune) has the short version
and the tag reference, and [`examples/example13_finetuning`](examples/example13_finetuning)
has ready-to-edit input files.

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [How forgetting is avoided](#how-forgetting-is-avoided)
- [The training data](#the-training-data)
- [Train, validation and test sets](#train-validation-and-test-sets)
- [Dispersion](#dispersion)
- [How training runs](#how-training-runs)
- [More options: `ML_FT_SETTINGS`](#more-options-ml_ft_settings)
- [Running on a cluster: stages](#running-on-a-cluster-stages)
- [The YAML route: `vasp-mace-tuna`](#the-yaml-route-vasp-mace-tuna)
- [Outputs](#outputs)
- [Judging the result](#judging-the-result)
- [Cross-validation (`--cv`)](#cross-validation---cv)
- [Troubleshooting](#troubleshooting)

## Requirements

- `pip install "vasp-mace[tuna]"` (adds PyYAML and matplotlib). Training runs
  `mace_run_train`, which comes with mace-torch.
- **A CUDA GPU.** Training on the CPU works but is very slow; vasp-mace warns
  when no GPU is found.
- **Internet access the first time**, or a filled cache. The training stage
  downloads the replay dataset that matches the foundation model (MPtrj, about
  600 MB, for the MACE-MP models) into `~/.cache/mace/` (`$XDG_CACHE_HOME/mace`),
  and a foundation-model **name** in `ML_MODEL` is downloaded there too if it is
  missing. Both are reused afterwards. Compute nodes often have no internet:
  copy `~/.cache/mace/` from a machine that has run a fine-tuning once (the
  cache must be on a file system the nodes can read), or give `ML_MODEL` as a
  file path and `ML_FT_REPLAY` as a structure file. `--dry-run` downloads no
  replay data.
- Disk space for the replay data and a few hundred MB of output per run.

## Quick start

```
my_ft/
├── INCAR        ML_FINETUNE = .TRUE.
│                ML_MODEL    = medium-mpa-0
│                IVDW        = 12          # the dispersion production will use
└── ML_OUTCARS   the OUTCARs to learn from, one per line
```

```bash
cd my_ft
vasp-mace --dry-run      # read the OUTCARs, write the data, print the training command
vasp-mace                # prepare data → train → evaluate → parity plots
```

Read the `[note]` and `[warn]` lines of the dry run: they say how the data were
split, which dispersion baseline is subtracted, and which INCAR tags are ignored.
The result is `my_ft_finetuned.model` (plus `my_ft_finetuned.dispersion.json`
when a baseline was subtracted). Use it in later runs with

```
ML_MODEL = ../my_ft/my_ft_finetuned.model
IVDW     = 12      # or leave IVDW out: the baseline is added automatically
```

A fine-tuning run does not run a calculation: it needs no POSCAR, and
calculation tags such as `IBRION` or `NSW` are ignored with a note.

## How forgetting is avoided

Plain fine-tuning on a few hundred DFT frames quickly overwrites what the
foundation model learned about everything else. vasp-mace uses MACE's
**multihead replay fine-tuning** instead:

- **Two heads, one shared network.** A new output head learns your VASP data.
  A second head keeps training on part of the foundation model's own training
  data (the *replay* data). Both heads share the message-passing layers, so
  those layers keep their general chemistry. The finished model contains only
  your head.
- **Relevant replay data.** `ML_FT_REPLAY = auto` takes the dataset that
  matches the foundation model (`mp`, i.e. MPtrj, for the MACE-MP models such as
  `medium-mpa-0`, `omat` for the OMAT models, `matpes_pbe` / `matpes_r2scan`
  for MatPES), and keeps `ML_FT_REPLAY_SAMPLES` structures made only of your
  elements, chosen to be diverse (farthest-point sampling).
- **Gentle updates.** A small learning rate (`1e-4`), an exponential moving
  average of the weights, and isolated-atom energies (E0s) taken from the
  foundation model.

**The trade-off** is set by `ML_FT_REPLAY_WEIGHT` and `ML_FT_REPLAY_SAMPLES`.
Raise them if the model forgets too much; lower them if the fit to your data
stays poor. `ML_FT_REPLAY = none` switches replay off (plain fine-tuning, with
a warning).

**A file path in `ML_MODEL`** cannot tell vasp-mace which dataset the model was
trained on, so it then needs `ML_FT_REPLAY` (`mp`, `omat`, `matpes_pbe`,
`matpes_r2scan`, or a structure file). The names `small`, `medium` and `large`
always replay MPtrj.

**Level of theory of the replay data.** MPtrj (and OMAT) is PBE, with PBE+U for
oxides and fluorides of Co, Cr, Fe, Mn, Mo, Ni, V and W, and **no dispersion
correction**; MatPES offers PBE and r2SCAN. So:

- If your labels contain dispersion, subtract a D3/D4 baseline (set `IVDW`, see
  [Dispersion](#dispersion)) so both heads see dispersion-free targets.
- Your PBE settings differ from Materials Project's (cutoff, PAW choices,
  k-points). That is mostly a constant energy shift per element plus small force
  and stress differences, which the separate heads absorb; it is no reason to
  change your DFT settings. Other functionals (r2SCAN, HSE, +U) work the same
  way, but the shared layers then have to bridge a larger gap between the heads.

## The training data

### `ML_OUTCARS`

One OUTCAR per line, with optional `key=value` options. `#` and `!` start a
comment, and quotes protect spaces in paths. Paths are relative to `ML_OUTCARS`;
`~` and `$VAR` are expanded, a directory means `<dir>/OUTCAR`, and a glob gives
one entry per match (sorted).

```
relax_01/OUTCAR
relax_02                       label=relax          # a directory means relax_02/OUTCAR
md_300K/OUTCAR                 frames=::5           # every 5th ionic step
md_600K/OUTCAR                 split=test           # held out, used only for testing
anchors/*/OUTCAR               weight=5             # one entry per match
coarse_kmesh/OUTCAR            eweight=0            # fit forces only
```

| Option | Default | Description |
|--------|---------|-------------|
| `split=` | `auto` | `train`, `valid` or `test` sends the whole OUTCAR to that set |
| `weight=` | `1.0` | Loss weight of all frames of this OUTCAR |
| `eweight=` | `1.0` | Extra weight on the energy term only (`0`: forces only, e.g. for an unconverged k-mesh) |
| `label=` | the OUTCAR's directory name | Group name in MACE's error tables |
| `frames=` | `:` (all) | Ionic steps to use, as an ASE index: `-1` (last), `::5`, `0:500` |

The same OUTCAR may be listed on several lines with different `frames=` ranges,
for example to hold out the second half of a long MD run.

### What is read from each frame

- **Energy:** TOTEN, the free energy, which is the energy consistent with
  VASP's forces (not the σ→0 value). `data.energy: energy` in
  [`ML_FT_SETTINGS`](#more-options-ml_ft_settings) selects σ→0 instead.
- **Forces:** always.
- **Stress:** only if **every** frame has it (runs with `ISIF ≥ 1`). If one
  OUTCAR lacks stress, stress is dropped for all of them, with a warning in the
  log. Stress needs a converged `ENCUT` to be free of Pulay stress.
- **Outliers** are kept unless you set `data.max_force` (eV/Å) in
  `ML_FT_SETTINGS`, which drops frames with a larger force component.

### One DFT setup

All OUTCARs should come from one DFT setup: functional, PAW potentials, `ENCUT`
and smearing. Mixing setups (e.g. two different PAW potentials for one element)
shifts the energies and spoils the fit. vasp-mace checks only that all OUTCARs
use the same dispersion correction; the rest is up to you.

## Train, validation and test sets

Frames of one relaxation or MD run are strongly correlated. If some end up in
training and others in test, the test error is misleadingly low. So by default
**whole OUTCARs** are divided into train, validation and test (10 % / 10 %, at
least one OUTCAR each):

- An OUTCAR marked `split=train/valid/test` goes entirely to that set.
- The other (`auto`) OUTCARs are divided at random, by file. A validation (test)
  share is taken from them only if no OUTCAR is marked `split=valid`
  (`split=test`).
- With too few `auto` OUTCARs for that (fewer than three when none is marked),
  frames are split at random instead, with a warning.

**Recommendation:** mark one or two OUTCARs that represent how you will use the
model (another temperature, strain, defect or composition) as `split=test`.
That gives the most honest test error. The validation set chooses when to stop
and which epoch to keep, so it is not an independent test.

The fractions can be changed with `data.valid_fraction` and
`data.test_fraction`, and `data.split: random` splits frames instead of files
(see [`ML_FT_SETTINGS`](#more-options-ml_ft_settings)).

## Dispersion

`IVDW` in the fine-tuning INCAR is **the dispersion correction you will use in
production**, not a description of the OUTCARs. vasp-mace subtracts exactly that
D3 or D4 from the DFT labels, trains MACE on the remainder, and stores the
baseline in the model's `.dispersion.json`. Production runs add it back
automatically, so MACE + D3/D4 reproduces your labels **whatever method
produced them**: PBE-D3, RPA, optB88-vdW, rVV10, …

Why subtract at all: MACE sees about 12 Å around each atom, while dispersion
reaches further; it is smooth and long-ranged, a poor target for a short-range
model; and the replay data contain none, so dispersion in your labels would pull
the shared layers away from the replay head.

| Fine-tuning INCAR | Subtracted from the labels |
|---|---|
| `IVDW = 0` | nothing |
| `IVDW = 11/12/13`, OUTCARs computed with the same `IVDW` | VASP's own D3/D4 with the parameters (`VDW_S6`, `VDW_A1`, …) and cutoffs (`VDW_RADIUS`, `VDW_CNRADIUS`) from the OUTCARs, so MACE learns exactly the bare functional |
| `IVDW = 11/12/13`, any other OUTCARs | that D3/D4 with default parameters; MACE learns the difference |

vasp-mace explains its choice in a note before training. Some consequences:

- **Plain-DFT labels with `IVDW > 0`:** MACE + D3 reproduces the plain-DFT
  labels (the D3 is part of them, not added on top). For *DFT + D3* instead,
  fine-tune with `IVDW = 0` and set `IVDW` only in production.
- **Labels with dispersion and `IVDW = 0`:** allowed, with a warning, because
  MACE then has to learn the dispersion itself.
- **OUTCARs with different dispersion setups** are an error: the labels would
  mix levels of theory.
- When the OUTCARs used the same D3/D4, vasp-mace compares its dispersion
  energy with VASP's printed value on every frame and warns above 1 meV/atom.
- For non-D3/D4 labels (vdW-DF, RPA, …) the part of *DFT − baseline* that
  reaches beyond MACE's range cannot be learned. It is much smaller than the
  full dispersion.
- D3 (torch-dftd) runs on the GPU; D4 (dftd4) runs on the CPU and can be slow
  in large MD cells.

`ML_FT_SETTINGS` may refine the baseline (`cutoff`, `cn_cutoff`, `params`,
`xc`, …, and `from_vasp: false` to use default parameters even when the OUTCARs
used the same correction), but not contradict `IVDW`.

A model with a `.dispersion.json` cannot be fine-tuned again yet: start from the
foundation model.

## How training runs

- **Precision:** float64 throughout; `--dtype` is ignored.
- **Device:** `--device auto` (the default) uses CUDA if available, else the CPU.
- **Loss weights:** energy `ML_FT_EWEIGHT` (1), forces 10, stress 10 (when
  stress is used), times the per-OUTCAR `weight=` and `eweight=`.
- **Two stages:** at 75 % of `ML_FT_EPOCHS`, training switches to a final stage
  with a ten times smaller learning rate and ten times the energy weight.
- **Early stopping:** after 30 epochs without improvement of the validation
  loss, training moves on to the final stage early (or stops, in the final
  stage). A checkpoint is saved only when the validation loss improves, so the
  model kept is the best one.

All of these can be changed in [`ML_FT_SETTINGS`](#more-options-ml_ft_settings).

## More options: `ML_FT_SETTINGS`

Options without an INCAR tag go in a YAML file named by `ML_FT_SETTINGS`:
learning rate, stress weight, valid/test fractions, energy type, `max_force`,
dispersion cutoffs and parameters, pseudolabelled replay, benchmark files, and
any other `mace_run_train` option (`training.extra_args`).
[`examples/example13_finetuning/settings_reference.yaml`](examples/example13_finetuning/settings_reference.yaml)
lists every option with its default; copy only the lines you change.

```yaml
# settings_extra.yaml  (INCAR: ML_FT_SETTINGS = settings_extra.yaml)
training:
  lr: 5.0e-5
data:
  max_force: 20.0
evaluation:
  benchmark_files: [bench/other_phases.xyz]
```

- INCAR tags override the file.
- The file may not set `data.outcars`, `foundation.model` or `work_dir`
  (they come from `ML_OUTCARS`, `ML_MODEL` and the run directory).
- Paths in it are relative to the YAML file.

Every run writes `finetune_settings.yaml`: the settings vasp-mace derived from
the INCAR, `ML_OUTCARS` and `ML_FT_SETTINGS`. Settings left at their defaults
are not written; see `settings_reference.yaml` for those, and
`train_command.sh` for the exact `mace_run_train` command.

## Running on a cluster: stages

A run has three stages, which `--stage` runs one at a time:

| Stage | Does | Needs |
|---|---|---|
| `prepare` | reads the OUTCARs, subtracts the baseline, writes `data/` | the OUTCARs; CPU |
| `train` | runs `mace_run_train` on `data/` | a GPU; the replay data (downloaded on first use, see [Requirements](#requirements)) |
| `evaluate` | extracts the fine-tuned model, evaluates, plots | GPU or CPU |

`--stage train` and `--stage evaluate` use only the prepared `data/` and the
`finetune_settings.yaml` that `prepare` wrote: they do not read `ML_OUTCARS` or
the OUTCARs again, and they keep the model name chosen at `prepare`. So you can
prepare next to your VASP data, copy the run directory to a GPU machine (the
OUTCARs need not come along), and train there:

```bash
vasp-mace --stage prepare                     # where the OUTCARs are
rsync -a my_ft/ gpu:work/my_ft/
ssh gpu 'cd work/my_ft && vasp-mace --stage train && vasp-mace --stage evaluate'
```

Training tags (`ML_FT_EPOCHS`, …) can still be changed before `--stage train`.
Changing `IVDW` after `prepare` is an error: prepare again.

A full run (`vasp-mace` without `--stage`) stops if `<name>_finetuned.model`
already exists, so a finished model is never overwritten by accident. Delete it
or set another `ML_FT_NAME`.

## The YAML route: `vasp-mace-tuna`

The INCAR route translates the INCAR and `ML_OUTCARS` into a settings file and
runs the fine-tuning tool on it. The tool can also be run directly on a settings
file written by hand, with no INCAR:

```bash
vasp-mace-tuna settings.yaml                 # prepare + train + evaluate
vasp-mace-tuna settings.yaml --stage prepare # or train, evaluate
vasp-mace-tuna settings.yaml --dry-run       # prepare + print the training command
vasp-mace-tuna settings.yaml --cv            # cross-validation
vasp-mace-tuna finetune_settings.yaml        # rerun what an INCAR run did
```

`settings_reference.yaml` documents the format. Differences from the INCAR
route: relative paths are relative to the settings file; the split default is
`random` (set `data.split: by_file`); dispersion follows `dispersion.subtract`
and `from_vasp` as written, without the `IVDW` rules above; and the output goes
to `work_dir`.

## Outputs

| File | Content |
|------|---------|
| `<name>_finetuned.model` | The fine-tuned single-head model: **use this one** |
| `<name>_finetuned.dispersion.json` | The subtracted D3/D4 baseline (only with `IVDW > 0`); keep it next to the model |
| `evaluation.txt`, `evaluation.json` | Foundation vs fine-tuned errors on train/valid/test and benchmarks |
| `plots/parity_<set>.png` | Parity plots |
| `predictions/<set>.npz` | DFT and predicted values behind the plots |
| `data/` | `train.xyz`, `valid.xyz`, `test.xyz` and `meta.json` |
| `finetune_settings.yaml` | Settings derived from the INCAR (see above) |
| `train_command.sh` | The exact `mace_run_train` command |
| `mace_run_train.out` | Full training log |
| `<name>.model`, `<name>_stagetwo.model`, `*_compiled.model` | MACE's raw two-head models: not for production |
| `logs/`, `checkpoints/`, `results/` | MACE's logs, checkpoints and learning curves |
| `*_finetuning-*.xyz`, `*_descriptors.npy` | The selected replay structures and their descriptors |
| `cv/`, `cv_summary.txt`, `cv_summary.json`, `plots/parity_cv.png` | With `--cv` only |

## Judging the result

### Metrics

`evaluation.txt` lists, for each set, the errors of the foundation model and of
the fine-tuned model side by side. With a subtracted baseline both are evaluated
as MACE + baseline against the raw DFT labels, which is what production runs.

| Metric | Unit | Notes |
|---|---|---|
| `E_MAE`, `E_RMSE` | meV/atom | energy per atom |
| `E_RMSE_shifted` | meV/atom | after removing the mean offset: the error in energy *differences* |
| `F_MAE`, `F_RMSE` | meV/Å | over all force components |
| `S_RMSE` | GPa | over the 6 stress components |

What to look for:

- **The test set** (and the validation set) is what counts; low training errors
  alone only show the model can memorise.
- **Fine-tuned vs foundation.** The fine-tuned errors should be clearly lower on
  your data. What is good enough depends on the property you need: compare the
  force errors with the forces that matter in your application, and energy
  errors with the energy differences you want to resolve.
- **Energies:** the foundation model's absolute energies are often off by a
  constant per atom (a different DFT setup); `E_RMSE_shifted` removes that.
- **A set with one structure** (e.g. a single test frame) has `E_RMSE_shifted`
  = 0 by construction; judge it by the force errors.

### Parity plots

One panel per quantity (energy per atom, force components, stress
components), DFT on the x axis and MACE on the y axis, for the foundation model
(orange triangles) and the fine-tuned model (blue circles), with MAE and RMSE in
each panel. Look for points far off the diagonal: frames the model cannot
describe, or bad DFT frames (then use `frames=` or `data.max_force`).

### Checking for forgetting

Errors on your own data show how well the model learned your system, not
whether it forgot the rest. For that, list labelled structures that are **not**
in your training data (other phases, surfaces, compositions; extxyz with
`REF_energy`/`REF_forces`, optionally `REF_stress`, or files with a
single-point calculator) in `ML_FT_SETTINGS`:

```yaml
evaluation:
  benchmark_files: [bench/other_phases.xyz]
```

With a subtracted baseline, benchmark labels are assumed to include the same
dispersion; mark plain-DFT ones with
`{path: bench/pbe.xyz, includes_dispersion: false}`. The fine-tuned model should
stay about as accurate as the foundation model on these. Compare forces and
`E_RMSE_shifted` rather than absolute energies if the benchmark used another
DFT setup.

## Cross-validation (`--cv`)

With few OUTCARs, holding whole files out for testing costs scarce training
data. `vasp-mace --cv` estimates the error honestly instead: it trains one
model per OUTCAR, each time holding that OUTCAR out as the test set.

- OUTCARs marked `split=train` or `split=valid` keep that role in every fold.
- List one long trajectory several times with different `frames=` ranges to get
  more folds from it.
- N folds mean N full trainings. Finished folds are skipped, so rerunning the
  command resumes an interrupted run.
- Results: `cv_summary.txt` (held-out errors per fold, mean and spread) and
  `plots/parity_cv.png` (all held-out data pooled).

Cross-validation estimates how well the settings generalise; it does not
produce the model you use. Train that with a normal run afterwards.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ML_MODEL is a file path, so the replay data cannot be chosen automatically` | Use a foundation name, or set `ML_FT_REPLAY` |
| `ML_OUTCARS not found` / `OUTCAR not found` | Paths in `ML_OUTCARS` are relative to `ML_OUTCARS`; a directory needs an `OUTCAR` inside |
| `splitting frames at random instead of by file` | Add OUTCARs, mark one `split=test`, or list `frames=` ranges of one OUTCAR on separate lines |
| `The OUTCARs were computed with different dispersion setups` | Fine-tune on one setup only |
| `... already exists` | A finished model is not overwritten: delete it or set `ML_FT_NAME` |
| `--stage train` says the data are missing | Run `vasp-mace --stage prepare` first, in the same directory (or copy `data/` and `finetune_settings.yaml` along) |
| `IVDW = ... but the data in data/ were prepared with a different dispersion baseline` | Rerun `--stage prepare` after changing `IVDW` |
| Download errors on a compute node | See [Requirements](#requirements): no internet there |
| Training runs out of GPU memory | Lower `ML_FT_BATCH`, or `training.valid_batch_size` in `ML_FT_SETTINGS` |
| Training is slow on the CPU | No CUDA GPU was found (see the warning); train on a GPU |
| Stress is not trained | Some OUTCAR has no stress (`ISIF = 0`); see the log |
| Fine-tuned model worse than the foundation on benchmarks | Raise `ML_FT_REPLAY_WEIGHT` / `ML_FT_REPLAY_SAMPLES`; lower `training.lr` or `ML_FT_EPOCHS` |
| Fit to your data stays poor | More epochs, lower `ML_FT_REPLAY_WEIGHT`, check that all OUTCARs share one DFT setup |
| Any other `mace_run_train` option | `training.extra_args: {option: value}` in `ML_FT_SETTINGS` |
