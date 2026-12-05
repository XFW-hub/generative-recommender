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



## 热门召回（Hot Recall）

本项目实现基于历史交互行为的热门召回模型，作为传统推荐算法、大语言模型增强推荐算法及生成式推荐算法的基础对照模型（Popularity Baseline）。

### 1. 热度计算策略

| 策略 | 说明 |
|---|---|
| Interaction Count | 根据电影历史交互次数进行排序 |
| Positive Count | 根据电影历史正反馈次数进行排序 |
| Bayesian Average | 基于全局平均评分和样本数量进行贝叶斯平滑 |
| Time Decay | 对历史正反馈施加指数时间衰减权重 |

### 2. 模型功能

- 支持四种热门召回策略。
- 支持贝叶斯平滑参数及时间衰减半衰期配置。
- 基于历史交互数据预计算全局热度排行榜。
- 过滤用户全部历史已评分电影。
- 支持冷启动用户热门推荐。
- 支持单用户推荐与批量用户推荐。
- 支持不同 Top-K 截断位置的离线评估。
- 接入统一推荐系统评估框架。

### 3. 模型使用

```python
from genrec.data import load_processed_data
from genrec.recall.hot import HotRecall

train, val, test = load_processed_data()

model = HotRecall(
    strategy="time_decay",
    half_life_days=30,
).fit(train)

recommendations = model.recommend(
    user_id=1,
    k=100,
)
```

### 4. 运行实验

运行四种热门召回策略的对比实验：

```bash
python -m scripts.run_hot \
    --strategy all \
    --ks 10 50 100 200
```

单独运行时间衰减热门召回：

```bash
python -m scripts.run_hot \
    --strategy time_decay \
    --half-life-days 30 \
    --ks 10 50 100 200
```

### 5. 实验设置

- 数据集：MovieLens 1M
- 数据划分：全局时间切分（80% / 10% / 10%）
- 正反馈定义：评分大于等于 4 分
- 训练数据：Train
- 评估数据：Validation
- 候选物品库：历史时间窗口内出现过交互的电影
- 指标聚合方式：用户级宏平均，Coverage 除外
- 贝叶斯平滑参数：20（默认）
- 时间衰减半衰期：30 天（默认）
- 已看过滤：过滤用户全部历史评分电影

### 6. 实验结果

#### Top-10

| 模型 | Recall@10 | NDCG@10 | MRR@10 | Coverage@10 |
|---|---:|---:|---:|---:|
| Interaction Count | 0.0581 | 0.2538 | 0.4340 | **0.0355** |
| Positive Count | 0.0607 | **0.2604** | **0.4375** | 0.0330 |
| Bayesian Average | 0.0284 | 0.1349 | 0.2763 | 0.0172 |
| Time Decay | **0.0633** | 0.2598 | 0.4348 | 0.0319 |

#### Top-50

| 模型 | Recall@50 | NDCG@50 | MRR@50 | Coverage@50 |
|---|---:|---:|---:|---:|
| Interaction Count | 0.2015 | 0.2372 | 0.4429 | **0.0978** |
| Positive Count | 0.2082 | 0.2426 | **0.4463** | 0.0964 |
| Bayesian Average | 0.1136 | 0.1330 | 0.2880 | 0.0576 |
| Time Decay | **0.2271** | **0.2473** | 0.4451 | 0.0931 |

#### Top-100

| 模型 | Recall@100 | NDCG@100 | MRR@100 | Coverage@100 |
|---|---:|---:|---:|---:|
| Interaction Count | 0.3042 | 0.2556 | 0.4435 | **0.1518** |
| Positive Count | 0.3118 | 0.2609 | **0.4468** | 0.1488 |
| Bayesian Average | 0.1852 | 0.1496 | 0.2888 | 0.1070 |
| Time Decay | **0.3330** | **0.2665** | 0.4456 | 0.1420 |

#### Top-200

| 模型 | Recall@200 | NDCG@200 | MRR@200 | Coverage@200 |
|---|---:|---:|---:|---:|
| Interaction Count | 0.4334 | 0.2986 | 0.4438 | **0.2250** |
| Positive Count | 0.4493 | 0.3069 | **0.4471** | 0.2220 |
| Bayesian Average | 0.2961 | 0.1865 | 0.2893 | 0.1827 |
| Time Decay | **0.4693** | **0.3121** | 0.4458 | 0.2152 |

### 7. 实验分析

#### 正反馈次数与交互次数

Positive Count 在所有 K 值下的 Recall 和 NDCG
均优于 Interaction Count。

这表明，相比单纯统计历史交互次数，利用正反馈行为
计算电影热度更加符合本项目的推荐目标。

#### 时间衰减策略

Time Decay 在所有 K 值下均取得最高的 Recall，
并在 Top-50、Top-100 和 Top-200 下取得最高的 NDCG。

相比 Positive Count：

- Recall@50 从 0.2082 提升至 0.2271，相对提升 9.08%。
- Recall@100 从 0.3118 提升至 0.3330，相对提升 6.80%。
- Recall@200 从 0.4493 提升至 0.4693，相对提升 4.45%。

实验结果表明，在当前数据划分和参数设置下，
近期正反馈行为具有更强的召回预测价值。

#### 贝叶斯平滑策略

Bayesian Average 的 Recall、NDCG 和 MRR
均低于其他三种策略。

贝叶斯平滑主要估计电影的评分质量，而非电影的受欢迎
程度。高评分电影不一定能够覆盖更多用户的未来兴趣，
因此在当前 Top-K 召回任务中表现相对较弱。

#### 推荐覆盖率与热门偏差

Interaction Count 在所有 K 值下均取得最高的 Coverage。

Time Decay 虽然提升了召回准确性，但推荐覆盖率略低，
说明在提高近期热门电影召回能力的同时，推荐结果可能
进一步集中于部分热门物品。

后续将引入 TF-IDF、ItemCF 和 Qwen 生成式召回，
探索个性化推荐及长尾物品召回能力。

### 8. Baseline 选择

保留 Positive Count 作为基础热门召回基线，并将
Time Decay 作为优化后的热门召回基线。

在后续多路召回实验中，优先使用 Time Decay 作为
热门召回通道及冷启动兜底策略。

最终模型效果将在参数确定后通过独立测试集进行评估。

### 9. 实验产物

实验输出保存在 `outputs/hot/` 目录：

- `item_scores.json`：电影热度排行榜。
- `val_predictions.json`：验证集推荐结果。
- `val_metrics.json`：单个策略评估报告。
- `val_all_metrics.json`：多策略实验汇总报告。

原始数据、处理后数据及本地实验产物不直接提交至 GitHub。

### 10. 单元测试

```bash
python -m pytest tests/test_hot.py -v
```

测试覆盖：

- 四种热度计算策略
- 贝叶斯平滑及时间衰减计算
- 已看电影过滤
- 冷启动用户推荐
- 批量推荐接口
- 异常参数处理
- 与统一离线评估框架的集成
```





