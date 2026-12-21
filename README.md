# VARIUM 推荐实验

复现选题 59《VARIUM: Variational Autoencoder for Multi-Interest Representation with Inter-User Memory》（WSDM 2025），并在 ReChorus 上和 BPRMF、NeuMF 比较。以作者公开实现的 VALID 编码器为依据，复现论文中的 VARIUM-V。实验使用 ReChorus 2.0 默认分支，起始提交为 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`，作者实现的参考提交为 `3270dd9b099730945e6ec70a39ed67eeac4ca21a`。

- [论文](https://doi.org/10.1145/3701551.3703558)
- [VARIUM 作者实现](https://github.com/PreferredAI/VARIUM/tree/3270dd9b099730945e6ec70a39ed67eeac4ca21a)
- [ReChorus 官方仓库](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)

## 实验设置

| 数据集 | 用户数 | 物品数 | 训练交互 | 验证交互 | 测试交互 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amazon Grocery | 14,681 | 8,713 | 121,892 | 14,681 | 14,681 |
| MovieLens 1M | 6,040 | 3,706 | 988,129 | 6,040 | 6,040 |

Amazon Grocery 沿用 ReChorus 提供的正例划分。MovieLens 1M 将每条评分视为一次隐式交互，按用户时间留一法划分，最后一次交互用于测试、倒数第二次用于验证。两个数据集都从用户未交互的物品中无放回抽 99 个负例。验证和测试的负采样种子分别为 1 和 2，训练前一次生成并固定。Grocery 的上游候选列表含重复物品，因此用独立的 `Grocery_LOO` 目录存放重采样结果。

三个模型都使用 64 维嵌入，用验证集 NDCG@10 选取检查点，汇报测试集 HR 和 NDCG，K 取 5、10、20。BPRMF 和 NeuMF 使用 ReChorus 的通用推荐模型及其 BPR 训练流程。VARIUM 使用二值训练交互向量，逐用户重建物品分布，损失中包含随训练步数逐步增加权重的 KL 项。验证和测试阶段的 VAE 输入也只包含训练交互。

实验使用训练种子 0、1、2，每次最多训练 60 轮，早停参数为 10。优化器均为 Adam，参数按模型分别设定。

| 模型 | 学习率 | 训练批大小 | 权重衰减 | Dropout |
| --- | ---: | ---: | ---: | ---: |
| VARIUM-V | 0.001 | 256 用户 | 0 | 0.5 |
| BPRMF | 0.003 | 2048 条交互 | 0.000001 | 0 |
| NeuMF | 0.002 | 2048 条交互 | 0.0000001 | 0.2 |

VARIUM 原论文使用 Yelp、Gowalla 和 Amazon Music Instruments，并按用户随机划分后做全量排序。此处采用课程指定框架的数据和评测口径，测试指标应和本项目的两条基线比较。

## 代码与运行方式

`src/models/general/VARIUM.py` 实现多兴趣 VAE 编码器、共享记忆和重建损失。`src/helpers/VARIUMRunner.py` 负责按用户训练，排序评测和早停沿用 ReChorus 的 `BaseRunner`。`--use_memory 0` 可关闭共享记忆，用同一个 VAE 骨干做消融。

在仓库根目录操作。依赖可以用 `python -m pip install -r requirements.txt` 安装。环境需要 PyTorch、NumPy、pandas、SciPy、scikit-learn、PyYAML、tqdm 和 certifi。CUDA 实验需要支持 CUDA 的 PyTorch。也可以从项目下的 `.runtime` 加载 CUDA 版 PyTorch，同时继续使用 Conda 环境的 Python 解释器。CPU 环境使用 `--device cpu`，并为结果指定另一个 `--name`。

```powershell
conda activate machine_learning
python scripts/prepare_datasets.py
python scripts/run_varium_experiments.py --name comparison --device cuda --models VARIUM BPRMF NeuMF --seeds 0 1 2 --epochs 60 --patience 10
```

缺少 Grocery 数据时，脚本从上面固定的 ReChorus 提交下载三个源表，并核对 SHA-256。首次下载的 MovieLens 压缩包缓存在 `data/MovieLens_1M_LOO/`。如已有压缩包，可给数据脚本传入 `--archive <文件路径>`。脚本会核对 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 发布的校验值。

实验目录保存每次运行的命令、训练日志、验证最优检查点、逐次结果 `runs.csv` 和测试汇总 `summary.csv`。多种子运行时，汇总给出均值和样本标准差。同名实验会复用配置相同且已跑完的组合。更改模型实现或数据后，可用一个新的 `--name` 生成独立结果。`--models VARIUM VARIUM_without_memory` 可以单独跑记忆模块消融。
