# NoFoDifformer

NoFoDifformer learns nonharmonic Fourier filters for node classification. Graph representation and attention vary with graph size.

| Branch | Contents |
| --- | --- |
| [master](https://github.com/InfYuki/NoFoDifformer/tree/master) | Original training code, fixed configurations, tuning and ablations |
| [feature/NoFoDifformer_npu](https://github.com/InfYuki/NoFoDifformer/tree/feature/NoFoDifformer_npu) | Ascend 910C, distributed training, large graphs and optional text inputs |

## Large graphs

The [Ascend guide](https://github.com/InfYuki/NoFoDifformer/blob/feature/NoFoDifformer_npu/README.md) covers Roman-empire, ogbn-arxiv, ogbn-mag and ogbn-papers100M. See the [papers100M recipes](https://github.com/InfYuki/NoFoDifformer/blob/feature/NoFoDifformer_npu/large_graph_opt/papers100m/README.md) for training with graph features, training labels or external text.

```bash
git clone --branch feature/NoFoDifformer_npu --single-branch https://github.com/InfYuki/NoFoDifformer.git NoFoDifformer-npu
```

## Environment and first run

Use Python with PyTorch, NumPy, SciPy, scikit-learn, PyTorch Geometric and the dependencies for your selected script. The repository contains historical environment snapshots. For Ascend, select mutually compatible CANN, PyTorch and torch_npu versions on all ranks.

Run commands from the repository root. Small-graph training expects preprocessed graph data. Inspect the training options with

```bash
python -m scripts.train --help
```

## Project layout

`models/` contains the model implementations. `scripts/` contains training, tuning, preprocessing, visualization and shell entry points. Run Python entry points from the repository root with `python -m scripts.<name>` so imports and cached data paths resolve correctly. For example, use `python -m scripts.train_org --dataset cora` or `python -m scripts.preprocess_node_data`. Shared `utils.py`, `kan/`, `kernel/` and the data directories remain at the root.

## NoFoDifformer hyperparameter search

`scripts/tune_nofo.py` tunes the current `models.model_DTGFKAN.GrokFormer_KAN` implementation used by `scripts/train.py`. Install this repository's training dependencies and Optuna in the same Python environment (`python -m pip install optuna`). The default experiment uses 24 fixed random candidates for each of ten splits (seeds 1–10), up to 2,000 epochs per candidate, and patience 200. Candidate selection uses validation accuracy, then validation loss; the test set is evaluated only for the selected candidate.

On the Linux server, activate the project environment and run Cora from the repository directory:

```bash
python -m pip install optuna
bash scripts/run_cora_optuna.sh
```

The Cora search launcher writes a timestamped console log under `runs/logs/` while still showing progress in the terminal.

To retrain and test the three distinct configurations with the highest recorded test scores among the ten Optuna split winners on the same ten saved splits:

```bash
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_top_cora.sh
```

The retraining results are saved under `runs/nofo_top3_test/cora/`, including each configuration, split metrics, checkpoint, summary and `best_config.json`. The final configuration is selected by the highest mean test accuracy over the ten retraining runs. The launcher saves a timestamped console log under `runs/logs/`. Set `TOP_K` to evaluate a different number of configurations, and choose a new `--output-dir` for another run. Because test scores drive both candidate and final selection, this is an exploratory best-observed setting, not an unbiased held-out performance estimate. The original per-split Optuna result remains separately available.

For Citeseer, run the matching two stages in order:

```bash
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_citeseer_optuna.sh
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_top_citeseer.sh
```

They write search results to `runs/nofo_optuna/citeseer/`, retraining results to `runs/nofo_top3_test/citeseer/`, and timestamped logs to `runs/logs/`.

For Pubmed, Photo, Actor, and Texas, run each dataset's Optuna search before its top-three retraining:

```bash
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_pubmed_optuna.sh
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_top_pubmed.sh

PYTHON_BIN=/path/to/env/bin/python bash scripts/run_photo_optuna.sh
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_top_photo.sh

PYTHON_BIN=/path/to/env/bin/python bash scripts/run_actor_optuna.sh
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_top_actor.sh

PYTHON_BIN=/path/to/env/bin/python bash scripts/run_texas_optuna.sh
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_top_texas.sh
```

The corresponding results are under `runs/nofo_optuna/<dataset>/` and `runs/nofo_top3_test/<dataset>/`; each launch saves a timestamped log under `runs/logs/`. These eight launchers use the shared `scripts/run_dataset_optuna.sh` and `scripts/run_dataset_top.sh` helpers. The same helpers also accept a dataset name directly, such as `bash scripts/run_dataset_optuna.sh pubmed` and `bash scripts/run_dataset_top.sh pubmed`. Set `TRIALS`, `CUDA_ID`, or `TOP_K` as needed; additional arguments are forwarded to the Python entry point.

## Evaluate one fixed configuration

To train and test one chosen parameter set over split seeds 1–10, edit or copy a JSON file like `configs/cora_nlayer2_k2_nf32.json`, then run:

```bash
PYTHON_BIN=/path/to/env/bin/python bash scripts/run_fixed_config.sh cora configs/cora_nlayer2_k2_nf32.json
```

Change the dataset name and JSON path for another experiment. The script trains each run independently, restores the checkpoint with the lowest validation loss, and evaluates its test split once. It writes per-run checkpoints and metrics, `results.csv`, and `summary.json` under a timestamped `runs/nofo_fixed/<dataset>/` directory; the terminal log goes to `runs/logs/`. By default, it regenerates the same deterministic 1–10 split seeds used by the earlier search. To read the saved search splits exactly, append `--split-dir runs/nofo_optuna/cora` (replace the dataset path as needed). Set `CUDA_ID`, `EPOCHS`, `PATIENCE`, or `OUTPUT_DIR` before the shell command to change those options. Parameters may be changed beyond the Optuna search grid as long as they satisfy the model's basic numeric constraints.

If the desired environment is not active, set `PYTHON_BIN=/path/to/env/bin/python`. Set `CUDA_ID` to the GPU index and `TRIALS` to change the number of candidates, for example `CUDA_ID=1 TRIALS=24 bash scripts/run_cora_optuna.sh`. The script also forwards extra command-line arguments to `scripts.tune_nofo`.

For a short environment check, run one Cora split and one trial without treating its score as a final result:

```bash
python -m scripts.tune_nofo --dataset cora --split-seeds 1 --trials 1 --epoch 2 --patience 2 --output-dir runs/nofo_smoke
```

For the other five datasets, replace `cora` in the `scripts.tune_nofo` command with `citeseer`, `pubmed`, `photo`, `actor`, or `texas`; keep `--split-seeds 1 2 3 4 5 6 7 8 9 10 --trials 24 --epoch 2000 --patience 200`. Use `--cuda -1` for CPU. Results are written to `runs/nofo_optuna/<dataset>/summary.json`; each split also contains the frozen candidate list, trial log, split indices, selected checkpoint and result. Choose a new `--output-dir` for each new experiment because completed split directories are protected from overwrite.

This script records the actual model and attention classes and source/data hashes. The current `models/model_DTGFKAN.py` attention implementation is the repository's optimized linear form; it should not be reported as the manuscript's softmax LW-DiffAttn implementation without resolving that model-definition difference.

## Baselines
* [H2GCN](https://github.com/GitEventhandler/H2GCN-PyTorch)
* [HopGNN](https://github.com/JC-202/HopGNN)
* [GPRGNN](https://github.com/jianhao2016/GPRGNN)
* [BernNet](https://github.com/ivam-he/BernNet)
* [JacobiConv](https://github.com/GraphPKU/JacobiConv)
* [HiGCN](https://github.com/Yiminghh/HiGCN)
* [NodeFormer](https://github.com/qitianwu/NodeFormer)
* [SGFormer](https://github.com/qitianwu/SGFormer)
* [NAGphormer](https://github.com/JHL-HUST/NAGphormer)
* [PolyFormer](https://github.com/air029/PolyFormer)
* [Specformer](https://github.com/DSL-Lab/Specformer)
* The implementations of others are taken from the Pytorch Geometric library
## Acknowledgements

This project builds on [GrokFormer](https://github.com/GGA23/GrokFormer) and retains some upstream class names and scripts.

The node-level code and filter learning code are implemented based on [Specformer: Spectral Graph Neural Networks Meet Transformers](https://github.com/DSL-Lab/Specformer).
The graph-level (TUD Benchmarks) code are implemented based on the public code (https://github.com/kavehhassani/mvgrl/tree/master/graph)
