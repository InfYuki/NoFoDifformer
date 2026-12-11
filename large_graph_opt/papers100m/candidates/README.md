# ogbn-papers100M 两套锁定配置

两套模型均使用 OGB 官方时间划分、官方节点特征及训练标签。开发阶段用种子 41、43 选定配置，正式评估用 0、1、2，表中为这三个种子的准确率均值 ± 样本标准差，单位为 %。

| 配置 | 模型输入与编码 | 可训练参数 | 验证 | 测试 |
|---|---|---:|---:|---:|
| [feature](feature.json) | 原始节点特征与 8 个非谐谱视图，共享谱特征编码器 | 1,429,780 | 71.208 ± 0.037 | 67.406 ± 0.246 |
| [label](label.json) | 在相同谱视图中加入一、二阶训练标签传播项，每组使用独立编码器 | 1,707,028 | 71.753 ± 0.040 | 67.419 ± 0.050 |

两套配置均用四年半衰期、下限 0.25 的训练样本权重，并在验证和测试时使用训练标签估计的类别先验。标签辅助版在聚合前移除每个训练节点自身的标签贡献。该配置同时改变了标签输入和编码器，因此两者的测试差不能单独归因于其中一项。

## 运行

在仓库根目录使用 Bash。准备环境需要 Python、NumPy、SciPy 和可容纳官方图预处理的内存及临时磁盘。正式训练需要相互兼容的 PyTorch、torch_npu、CANN 与八个可见的逻辑 NPU。将 OGB 官方的 `papers100M-bin.zip` 放到自选数据目录。[OGB 数据集介绍](https://ogb.stanford.edu/docs/nodeprop/#ogbn-papers100M)

```bash
export DATA_ROOT=./data/ogbn-papers100M
export OUT=./results/ogbn-papers100M
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=large_graph_opt/papers100m/candidates/reproduce.py
python "$RUN" prepare label
python "$RUN" train feature --dry-run
python "$RUN" train feature
python "$RUN" train label
```

`prepare label` 生成两套配置所需的全部缓存。只运行纯特征版时可执行 `prepare feature`。也可以用 `--archive` 指定现有 ZIP 的位置。预处理先校验归档 SHA256，生成全图基础特征、官方划分和最高 12 阶的选定节点传播项，再提取与官方训练 ID 顺序一致的年份。标签版另从官方引用边与训练标签生成移除自身标签的谱项。已备妥的同名缓存可直接供 `train` 读取。

每次 `train` 顺序运行三个种子，指定 `--seed 1` 可单独复现一个种子。八个 rank 使用 FP32、每 rank 目标批量 1,024、AdamW、恒定学习率 0.001 和权重衰减 0.0002。训练至多 120 个 epoch，验证命中数严格增加才更新最佳检查点，连续 35 个 epoch 无改善时停止。随后恢复该检查点评估全部 214,338 个测试节点。脚本在 `$OUT/{feature,label}/seed_{0,1,2}` 下写入 `config.json`、`events.jsonl`、`best.pt` 和 `result.json`。重新运行同一配置和种子需指定新输出目录。

## 核对六个已保留权重

两份 JSON 的 `reference` 数组分别记录了三个原始检查点的 SHA256、选模轮次和验证、测试命中数。本地归档保留六份原始 `best.pt`。将检查命令指向它们的共同上级目录，脚本会按内容核验并打印每份权重相对该目录的位置。原始权重无需额外复制到配置目录。重新训练产生的检查点用指标和样本数核对，SHA256 用于识别原始归档文件。

```bash
python "$RUN" verify-weights "$WEIGHTS_ROOT"
```

运行前脚本会核验 `scaled_model.py`、`scaled_train.py`、`year_weights.py` 和 `temporal_prior.py` 的锁定版本，统一换行后计算 SHA256。参考验证集有 125,265 个节点，训练集有 1,207,179 个节点。逐种子的验证和测试准确率分别等于 JSON 中的命中数除以相应节点数。
