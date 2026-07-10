# RASP-Analogy

This repository contains the RASP-L implementations and evaluation scripts used to compare symbolic RASP programs with a trained transformer on letter-string analogy tasks. It also includes the interpretability analyses used to study encoder attention heads and layers.

## Repository structure

### `Datasets/`
Contains all evaluation datasets used throughout the experiments.

Typical files include:
- `eval_all_rasp.csv` – complete evaluation set.
- `eval_pred_succ_shift.csv` – evaluation set for predecessor, successor, and shift.
- `fix_eval_100_seen_unseen.csv` – evaluation set for the fix task.

---

### `Scripts/`
Contains the RASP-L implementations of each task.

These scripts generate symbolic predictions for:
- predecessor
- successor
- shift
- fix
- reverse
- sort

as well as a unified implementation supporting multiple tasks.

---

### `Test/`
Contains all scripts used to evaluate and analyse the transformer.

This includes:
- comparison of transformer and RASP performance
- encoder head ablations
- encoder layer ablations
- attention/RASP alignment analyses
- visualisation utilities for manually comparing RASP selectors and transformer attention

---

### `Results/`
All results are printed as outputs in the individual scripts but also stored here.
---

## Requirements

The scripts assume the surrounding **MLC-letter-string-visualizer** project is available, since they rely on:

- `checkpoint.py`
- `extractor.py`
- the trained model checkpoint in `models/`

Scripts locate the project automatically using relative paths.

## Usage

Each script can be run independently from the root of the `MLC-letter-string-visualizer` project.

The RASP implementations in `Scripts/` generate symbolic predictions, while the scripts in `Test/` reproduce the experiments and analyses presented in the thesis.