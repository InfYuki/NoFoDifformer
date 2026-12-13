# NoFoDifformer on ogbn-papers100M

The [OGB temporal split](https://ogb.stanford.edu/docs/nodeprop/#ogbn-papers100M) has 1,207,179 training, 125,265 validation and 214,338 test papers. Preprocessing propagates features over the full symmetrized graph. Training projects learned nonharmonic responses onto a degree-12 Chebyshev basis and attends over spectral views within each paper. No dense 111M-node eigenbasis is needed.

## Choose a configuration

| Entry point | Purpose | Test accuracy (%) |
| --- | --- | ---: |
| [feature](candidates/README.md) | Graph features, no propagated labels | 67.406 ± 0.246 |
| [label](candidates/README.md) | Graph and leave-one-out label features | 67.419 ± 0.050 |
| [extreme_train.py](extreme_train.py) | Capacity sweep from S to XXL, S result shown | 67.782 ± 0.155 |
| [frontier_train.py](frontier_train.py) | Shared experts (`llm` recipe, no language model) | 67.811 ± 0.105 |
| [frontier_train.py](frontier_train.py) | S with titles, abstracts and fine-tuned SciBERT | 69.317 ± 0.299 |

These are three-seed means ± sample standard deviations. Development uses seeds 41 and 43 with validation only. Formal runs use 0, 1 and 2 and restore the best validation checkpoint before test scoring. The final row uses external data and a different optimization schedule. The other rows use official inputs. All rows use training-period class priors.

## Prepare once

Use a Linux Ascend environment with matching CANN, PyTorch and torch_npu, plus NumPy and SciPy. Run from the repository root. Place the official `papers100M-bin.zip` in `DATA_ROOT`. Full preprocessing requires substantial CPU memory and scratch storage. The label preparation also builds the graph caches used by the other recipes.

```bash
export DATA_ROOT="$PWD/data/ogbn-papers100M"
export OUT="$PWD/results/ogbn-papers100M"
P=large_graph_opt/papers100m
python "$P/candidates/reproduce.py" prepare label
```

For the two original eight-rank recipes, follow the [candidate instructions](candidates/README.md). The newer launcher runs inside the training environment and defaults to 16 local ranks. Preview commands without data or hardware by setting `DRY_RUN=1`.

```bash
DRY_RUN=1 bash "$P/frontier_run.sh" dev 41 llm experts
# Run the shared-expert configuration after preparation
bash "$P/frontier_run.sh" dev 41 llm experts
```

Each run creates a fresh directory beneath `OUT`. Choose a new tag for retries. The training command writes `best.pt` and `result.json`. The launcher records the selected checkpoint hash. For two-host graph runs, set `NNODES=2`, `NODE_RANK` (0 or 1), `MASTER_ADDR` and `MASTER_PORT` on both hosts, with the same prepared input paths and HCCL networking configured. Keep the SciBERT recipe on one host for checkpoint restoration.

## External text recipe

Install `requests`, `tokenizers` and `safetensors`. Place `vocab.txt`, `config.json` and the model weights from the [pinned SciBERT revision](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1) in `$DATA_ROOT/frontier_scibert_20261212`. The loader accepts `model.safetensors` or `pytorch_model.bin`. The first command downloads Stanford paper metadata and extracts aligned text. Allow extra disk space for temporary ranges.

```bash
ids="$DATA_ROOT/papers100m_selected_cheb12/ids.npy"
python "$P/frontier_text.py" --root "$DATA_ROOT/paperinfo" --ids "$ids"
python "$P/frontier_tokenize.py" --root "$DATA_ROOT/paperinfo" --ids "$ids" \
  --vocab "$DATA_ROOT/frontier_scibert_20261212/vocab.txt" --length 320 --abstract \
  --out "$DATA_ROOT/frontier_wp320_20261212"

# Formal evaluation of the locked recipe
for seed in 0 1 2; do
  bash "$P/frontier_run.sh" formal "$seed" base text320 \
    --text-cache frontier_wp320_20261212 --language-model scibert \
    --text-lr 0.00003 --epochs 5 --patience 2 --warmup-epochs 1 \
    --batch-size 32 --lr 0.00035 --dropout 0.25
done
```

For a validation-only run, replace `formal "$seed"` with `dev 41` in a single invocation. The analysis scripts expect the corresponding run archives. Raw graphs, text, logs and weights are excluded from this release.
