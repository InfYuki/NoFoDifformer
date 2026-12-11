# GrokFormer
A PyTorch implementation of GrokFormer "GrokFormer: Graph Fourier Kolmogorov-Arnold Transformer". <br>
# Environment Settings
This implementation is based on Python3. To run the code, you need the following dependencies: <br>
* torch==1.8.1
* torch-geometric==1.7.2
* scipy==1.2.1
* numpy==1.19.5
* tqdm==4.59.0
* seaborn==0.11.2
* scikit-learn==0.24.2
# Node Classification Datasets
The data folder contains five homophilic benchmark datasets(Cora, Citeseer, Pubmed, Photo, Physics), and five heterophilic datasets(Penn94, Chameleon, Squirrel, Actor, Texas) from [BernNet](https://github.com/ivam-he/BernNet). We use the same experimental setting (60\%/20\%/20\% random splits for train/validation/test with the same epochs, run ten times, early stopping) as [BernNet](https://github.com/ivam-he/BernNet).  
# Graph Classification Datasets
The graph classification data folder contains five benchmark datasets from [HiGCN](https://github.com/Yiminghh/HiGCN).
# Run node classification experiment:
    $ python -m scripts.train --dataset physics

## Ascend 910C training

Run from the repository root in the training container. The single-device trainer accepts `--device npu:0`, `--device cuda:0` and `--device cpu`. The numeric suffix is a logical device ID visible to the container. The existing `--cuda N` option still selects a CUDA device when `--device` is omitted. Each training process uses one chip.

A two-epoch smoke run, for use **after the NPU is released**, exercises the band-residual backbone and its optimizer on the cached Cora graph:

```bash
cd /data/tiankuan/hzj/NoFoDifformer
python -m scripts.train --device npu:0 --dataset cora --architecture band_residual --seed 42 --runs 1 --epoch 2 --patience 2
```

The same arguments work with `python train.py`. The six cached datasets use CPU splits and FP32 graph tensors. This path uses the installed PyTorch and matching `torch_npu` extension. Optuna is an additional dependency for hyperparameter searches.

The December 8 paired experiment uses its own archived source tree, splits and validation selections. Its NPU protocol records the device, precision policy and allocator statistics. To run the full protocol once the device is available:

```bash
cd /data/tiankuan/hzj/NoFoDifformer/runs/paired_20261208/repro
python -m experiments_20261208.run all --device npu:0 --workers 1 --output ../results_npu
```

The historical CUDA artifacts are under `../results`. To replay those artifacts, use the original source revision recorded in their protocol. The controlled ablation runner also accepts `--device npu:0` via `python -m ablations.run_all` from the repository root.

## Roman-empire and ogbn-arxiv

The main node classifier reads these two datasets from a shared CPU-prepared cache. On 195, prepare the official download and split files once:

```bash
cd /data/tiankuan/hzj/NoFoDifformer
root=/data/tiankuan/hzj/NoFoDifformer_Dataset
for dataset in roman-empire ogbn-arxiv; do
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.prepare_large_graphs --dataset "$dataset" --raw-root "$root" --output-root "$root/nofo_cache" --rank 32
done
```

The cached basis has shape `[num_nodes, rank]`. Rank 32 retains low frequencies of the symmetric normalized Laplacian and changes the spectral budget relative to full-spectrum experiments. For ogbn-arxiv the preprocessing uses a symmetrized citation graph; train, validation and test membership follows the original temporal split. Roman-empire uses the ten published masks. Training seeds control model randomness independently of the official split.

After device release, use `python -m scripts.train --dataset roman-empire --device npu:0 --runs 10` to traverse the ten splits, or `python -m scripts.train --dataset ogbn-arxiv --device npu:0 --runs 1` for the temporal split. Use `--split-id` to hold the split fixed and `--cache-root` for another cache location. To compare spectral ranks, prepare them under separate output roots.

## Two-host training with torchrun

Start a command on each host in a host-networked training container. Both hosts need the same checkout, official graph caches, Python/PyTorch/TorchNPU versions, and the same rendezvous address and port. Set `HOST_IF_IP` to the local address on each host. If using Gloo, set `GLOO_SOCKET_IFNAME` to the corresponding host interface. Substitute node rank 0 on the first host and 1 on the second.

```bash
export MASTER_ADDR=<first-host-IP> HOST_IF_IP=<this-host-IP> MASTER_PORT=29500
bash scripts/launch_two_hosts.sh <node-rank> check-cpu
# When the devices have been released, check HCCL with one rank per host first.
bash scripts/launch_two_hosts.sh <node-rank> check-hccl
# Use the same number of free logical devices on each host.
NPROC_PER_NODE=2 bash scripts/launch_two_hosts.sh <node-rank> check-hccl
NPROC_PER_NODE=2 bash scripts/launch_two_hosts.sh <node-rank> train --dataset roman-empire --runs 1 --epoch 2
```

The training entry supports the prepared Roman-empire and ogbn-arxiv caches. Each rank stores the entire graph, runs full-graph propagation and uses a disjoint subset of the training labels. DDP reduces gradients across ranks. This arrangement requires the graph and model to fit on each individual device; adding hosts does not pool activation memory. CPU communication checks verify the host network only. The HCCL check exercises the device link on the hardware and software configuration actually used.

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
# Examples
 Training a model on the default dataset.  
![image](https://github.com/GGA23/GrokFormer/blob/main/GrokFormer_demo.gif)
# Baselines links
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
# Acknowledgements
The node-level code and filter learning code are implemented based on [Specformer: Spectral Graph Neural Networks Meet Transformers](https://github.com/DSL-Lab/Specformer).
The graph-level (TUD Benchmarks) code are implemented based on the public code (https://github.com/kavehhassani/mvgrl/tree/master/graph)

## ogbn-papers100M

[Training code, locked configurations and reproducibility instructions for both NoFoDifformer candidates](large_graph_opt/papers100m/candidates/README.md).
