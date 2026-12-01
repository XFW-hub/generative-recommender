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
- [x] 数据加载与预处理
- [x] 用户画像与特征工程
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

## 特征工程

本项目基于历史用户行为与 MovieLens 用户、电影维度信息，构建可复用的推荐系统特征层，为传统推荐、序列推荐及生成式推荐提供统一输入。

### 用户特征

- 历史交互次数
- 平均评分及评分标准差
- 最高评分与最低评分
- 正反馈次数及正反馈比例
- 首次及最近一次交互时间
- 用户年龄区间、性别及职业
- 冷启动用户标记

### 电影特征

- 电影名称与上映年份
- 电影类型及类型数量
- 电影文本描述
- 历史交互次数与独立用户数量
- 平均评分及评分标准差
- 正反馈次数及正反馈比例
- 冷启动电影标记

### 用户兴趣画像

基于用户评分大于等于 4 分的正反馈行为，统计用户对不同电影类型的偏好程度。

同时构建按时间排序的全部反馈序列和正反馈序列，默认保留每个用户最近 50 条符合条件的历史行为。

将用户历史行为、类型偏好及最近喜欢的电影转换为自然语言描述，为后续 Qwen 生成式召回提供输入。

### 特征快照与数据泄漏控制

分别构建两套特征快照：

| 评估阶段 | 历史数据来源 |
|---|---|
| 验证阶段 | Train |
| 测试阶段 | Train + Val |

所有动态特征仅使用对应时间截点之前的交互数据，并在特征构建入口进行时间边界检查。

MovieLens 不具备完整的历史维度快照及物品上架记录，静态元数据的历史可用性存在一定局限。

### 运行特征工程

```bash
python -m scripts.build_features
```

生成的特征文件保存在：

```text
data/processed/features/
├── val/
└── test/
```

每个目录包含：

- user_features.csv：用户特征
- movie_features.csv：电影特征
- genre_preferences.csv：用户类型偏好
- all_sequences.json：全部反馈序列
- positive_sequences.json：正反馈序列
- text_profiles.json：文本化用户画像
- metadata.json：特征快照配置

### 加载特征快照

```python
from genrec.data import load_feature_snapshot

features = load_feature_snapshot(stage="val")

user_features = features["user_features"]
movie_features = features["movie_features"]
profiles = features["text_profiles"]
```

## 推荐系统评估框架

本项目实现统一的 Top-K 推荐系统离线评估框架，用于公平比较传统推荐算法、大语言模型增强推荐算法以及基于 Semantic ID 的生成式推荐算法。

### 评估指标

| 指标 | 说明 |
|---|---|
| Precision@K | 前 K 个推荐位置中相关物品的比例 |
| Recall@K | 真实相关物品中被成功推荐的比例 |
| HitRate@K | 至少命中一个相关物品的用户比例 |
| NDCG@K | 考虑推荐位置折损的归一化累计增益 |
| MRR@K | 第一个相关物品排名倒数的平均值 |
| Coverage@K | 推荐结果在候选物品库中的覆盖比例 |

所有核心准确性指标均采用用户级宏平均方式进行计算。

### 统一评估规范

- 将评分大于等于 4 分的电影定义为真实相关物品。
- 验证阶段仅使用训练集构建推荐模型。
- 最终测试阶段使用训练集与验证集构建推荐模型。
- 候选电影集合由历史时间窗口内出现过交互的电影组成。
- 过滤用户全部历史已评分电影。
- 禁止重复推荐及推荐候选库以外的电影。
- 无真实正反馈的用户不参与宏平均。
- 无推荐结果的有效评估用户仍参与计算，其指标为 0。
- 保留冷启动用户和冷启动电影对应的真实正反馈。
- 推荐数量不足 K 时，Precision 的分母仍为 K。
- NDCG 采用二元相关性计算。

MovieLens 缺少完整的历史物品上架信息，因此历史交互候选库是一种保守的近似策略，可能限制内容模型对新电影的推荐能力。

### 推荐结果格式

所有推荐模型统一输出用户 ID 到有序电影 ID 列表的映射。

```json
{
    "1": [101, 102, 103],
    "2": [201, 202, 203]
}
```

### 运行离线评估

```bash
python -m scripts.evaluate \
    --stage val \
    --predictions outputs/predictions.json \
    --ks 10 50 100 \
    --output outputs/metrics.json
```

评估报告包含各项推荐指标、评估用户数量、冷启动用户数量、候选电影数量以及真实标签的候选库覆盖情况。




