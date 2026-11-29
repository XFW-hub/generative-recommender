# GenRec-Qwen：基于大语言模型的生成式推荐系统

## 项目简介

本项目旨在从零构建一个基于 Qwen 大语言模型的生成式电影推荐系统，以 MovieLens 1M 为实验数据集，探索传统推荐算法与大语言模型相结合的推荐方案，并进一步实现基于 Semantic ID 的生成式推荐架构。

项目覆盖数据处理、用户兴趣建模、多路召回、排序、重排、离线评估、模型微调及在线推荐服务等完整流程。

## 项目目标

- 实现热门召回、TF-IDF 召回与 ItemCF 协同过滤召回。
- 利用 Qwen 大模型实现基于用户历史行为的生成式召回。
- 构建多路召回融合与 LightGBM 排序模型。
- 实现基于 RQ-VAE 的物品语义编码。
- 通过 LoRA 微调实现基于 Semantic ID 的生成式推荐。
- 构建完整的推荐效果评估体系。
- 实现推荐系统的在线服务与容器化部署。

## 技术栈

| 模块 | 技术选型 |
|---|---|
| 开发语言 | Python |
| 实验数据 | MovieLens 1M |
| 数据处理 | Pandas、NumPy |
| 推荐算法 | ItemCF、TF-IDF、LightGBM、SASRec |
| 大语言模型 | Qwen、Ollama |
| 生成式推荐 | RQ-VAE、Semantic ID、LoRA |
| 服务框架 | FastAPI |
| 数据存储与缓存 | PostgreSQL、Redis |
| 工程化 | Docker、GitHub Actions、pytest |

## 快速开始

创建虚拟环境：

```bash
conda create -n genrec python=3.11 -y
conda activate genrec
```

安装项目依赖：

```bash
pip install -r requirements.txt
```

## 开发进度

- [x] 项目初始化与环境配置
- [ ] 数据加载与预处理
- [ ] 用户画像与特征工程
- [ ] 传统推荐算法
- [ ] Qwen 生成式召回
- [ ] 多路召回融合
- [ ] LightGBM 排序
- [ ] 推荐系统离线评估
- [ ] Semantic ID 构建
- [ ] 大语言模型微调
- [ ] 在线推荐服务
- [ ] Docker 容器化部署
- [ ] CI/CD 自动化测试


## 参考项目

- GenRecWithQwen：https://github.com/ZHAOoops/GenRecWithQwen
- Qwen：https://github.com/QwenLM/Qwen
- MovieLens：https://grouplens.org/datasets/movielens/

本项目参考上述开源项目的技术思路，并进行独立实现与功能扩展。

## 数据准备

### 数据集

本项目使用 GroupLens 发布的 MovieLens 1M 数据集。

下载地址：https://grouplens.org/datasets/movielens/1m/

原始数据集不包含在本仓库中，请遵循数据集使用许可自行下载。

### 数据集概况

| 指标 | 数值 |
|---|---:|
| 用户数量 | 6,040 |
| 电影库数量 | 3,883 |
| 有评分的电影数量 | 3,706 |
| 评分记录数量 | 1,000,209 |
| 平均评分 | 3.58 |
| 交互矩阵稀疏度 | 95.53% |

数据集包含用户信息表、电影信息表和用户评分行为表。

### 数据探索

运行数据探索脚本：

```bash
python -m scripts.explore_data
```

生成评分分布、用户活跃度及电影热度长尾分布图：

```bash
python -m scripts.visualize_data
```

图表保存在 `outputs/eda/` 目录下。


## 数据预处理

本项目对 MovieLens 1M 原始评分数据进行统一清洗、反馈标签构建和全局时间切分，为后续推荐模型提供可复现的实验数据。

### 数据清洗策略

- 删除缺失值、非整数数值及无效评分记录。
- 删除无法关联用户表或电影表的交互记录。
- 删除完全重复的评分记录。
- 检查用户与电影组合的唯一性。
- 按照交互时间进行排序。

### 反馈标签定义

| 评分范围 | 反馈类型 | is_positive |
|---|---|---|
| 4～5 分 | 正反馈 | 1 |
| 3 分 | 中性反馈 | 0 |
| 1～2 分 | 显式负反馈 | 0 |
| 未评分 | 未知反馈 | 不适用 |

保留全部有效评分记录，后续根据不同模型的训练需求构建正负样本。

### 数据集划分

采用全局时间切分（Global Temporal Split），目标比例为：

- 训练集：80%
- 验证集：10%
- 测试集：10%

相同时间戳的交互记录划分至同一数据集，因此实际比例可能略有偏差。

通过严格的时间边界检查、数据量校验及重复交互检查，降低数据划分过程中的数据泄漏风险。

同时统计各评估阶段的冷启动用户及冷启动电影，不直接删除冷启动数据。

### 运行数据预处理

```bash
python -m scripts.prepare_data
```

处理结果保存在：

```text
data/processed/
├── train.csv
├── val.csv
├── test.csv
└── metadata.json
```

### 加载处理后的数据

```python
from genrec.data import load_processed_data

train, val, test = load_processed_data()
```

