# PhoenixKV-MVP-Sim 冒烟实验

验证在 **delayed-reference** 场景中，**Cold metadata retrieval + rehydration simulation**
能否恢复被 **sliding window** 裁掉的早期信息。

> 这是一个**模拟**冒烟实验。**不**实现真实底层 KV cache 插入、**不**实现 vLLM、
> **不**实现 H2O / SnapKV / KIVI。详见仓库根目录的 `CLAUDE.md`。

## 实验设计（一句话）

每个样本在上下文**早期**埋一个事实，中间塞入大量 filler，最后才**提问**该事实。
`sliding_window` 只看尾部，会把早期事实裁掉；我们看四个方法各自能否答出。

## 四个方法

第一版**只构造 prompt，不调用模型**。每个方法接收一条样本，返回构造好的 prompt 字符串。
`full_conversation` 的最后一轮是 `recall_question`，其之前的内容称为 history。

| 方法 | prompt 构造 | 预期 |
| --- | --- | --- |
| `full_context` | 完整 history + recall_question | 上界，含早期 anchor |
| `sliding_window` | 完整 prompt 截取末尾 `window_tokens` 个 token | 窗口够小则裁掉早期 anchor |
| `phoenix_no_rehydrate` | 与 `sliding_window` 完全相同（ablation 对照） | 同上 |
| `phoenix_rehydrate_sim` | turn-level chunk → 检索 top_k → `[Recovered Memory]` / `[Recent Context]` / `[Question]` 三段式 | 把窗口裁掉的 anchor 检索回来 |

- **tokenizer**：第一版用 whitespace 近似（`tokenization.WhitespaceTokenizer`），也可换字符近似；
  所有方法只依赖 `Tokenizer` 接口，以后可无缝替换为真实 tokenizer。
- **检索**：`retrieval.retrieve_top_k(query, chunks, k)` 用 sklearn 的 TfidfVectorizer +
  cosine_similarity 模拟 cold metadata retrieval，返回 `RetrievedChunk(chunk_id, text, score)`。
  自定义 analyzer 让中英文都可用（中文按字 unigram + 邻接 bigram，英文按词）。

> ⚠️ 默认 `window_tokens=1024`，而合成对话仅约 140 个 token，**因此默认窗口下
> `sliding_window` 不会发生截断**，四个方法的 prompt 都含 answer。截断/恢复效果在
> 单元测试里用小窗口（如 15）显式验证。要在 100 条数据上观察到差异，需调小
> `window_tokens` 或加长对话（更多/更长 distractor）。

## 目录结构

```
phoenixkv-smoke/
├── configs/smoke.yaml        # seed 与超参（集中管理）
├── data/raw/                 # 预留
├── data/processed/           # 生成的合成数据 smoke_100.jsonl
├── outputs/predictions/      # 各方法构造出的 prompt CSV
├── outputs/metrics/          # 汇总 CSV（结构性指标）
├── outputs/figures/          # 预留
├── src/phoenixkv_smoke/      # 核心包（见各模块 docstring）
├── scripts/                  # 命令行入口
└── tests/                    # 单元测试
```

## 环境

- Python 3.10+
- 安装依赖：`pip install -r requirements.txt`

## 运行

### 1. 生成 synthetic delayed-reference 数据

```bash
python scripts/generate_data.py
# -> data/processed/smoke_100.jsonl （100 条；5 类 anchor 各 20 条；每条 8 轮 distractor）
```

可选参数：`--seed`（默认 42）、`--per-type`（默认 20）、`--distractor-turns`、`--long-context`、`--out`。

每条样本字段：`sample_id`、`anchor_type`、`anchor_text`、`answer`、`distractor_turns`、
`recall_question`、`full_conversation`。其中 `answer` 一定是 `anchor_text` 的子串。

#### 长上下文变体 `--long-context`

短数据集（~140 token）不足以触发 sliding window 截断。用 `--long-context` 生成长版本：

```bash
python scripts/generate_data.py --long-context
# -> data/processed/smoke_100_long.jsonl
```

- 仍是 100 条 / 5 类 / 每类 20 条；但每条 **24 轮 distractor**，每轮 **70–100 词**，
  `full_conversation` 近似 **2000–4000 token**，使 `sliding_window(1024)` 真会裁掉早期 anchor。
- distractor 词汇与 recall/answer **不相交**，保证 `answer` 只出现在 `anchor_text` 中，
  且 retrieval 一定能命中 anchor chunk。
- 额外字段：`gold_chunk_id`、`anchor_turn_id`、`answer_normalized`、`full_tokens_approx`、
  `sliding_1024_contains_answer`、`sliding_512_contains_answer`。
- **逐条自动验证**（生成时强制，失败即重新生成该样本）：full_context 含 answer、
  sliding_1024 不含 answer、retrieval top-3 命中 anchor chunk、token 数 2000–4000、
  answer 仅在 anchor_text 中。

在该数据集上跑流水线即可看到 sliding window forgetting 与 rehydrate 恢复的对比（见下节）。

### 2. 跑实验：构造 prompt -> 调用 backend -> 写预测与指标

```bash
python scripts/run_smoke.py
# -> outputs/predictions/smoke_predictions.csv  （逐样本预测）
# -> outputs/metrics/smoke_metrics.csv          （按方法聚合）
```

- **默认后端 `echo`**：`EchoOracleBackend`——prompt 含 answer 就答出，否则 `UNKNOWN`。
  仅用于打通 pipeline，**不是正式模型结果**。
- **真实模型**：`--backend hf --model-name <本地模型>`（可加 `--device/--max-new-tokens/`
  `--temperature/--trust-remote-code`）。
- 默认数据是短数据集；要看 forgetting/recovery 的差异请指向长数据集：

```bash
python scripts/run_smoke.py --data data/processed/smoke_100_long.jsonl \
  --predictions outputs/predictions/smoke_predictions_long.csv \
  --metrics     outputs/metrics/smoke_metrics_long.csv
```

预测 CSV 列：`sample_id, anchor_type, method, prediction, answer, exact_match,
retrieval_hit, prompt_tokens_approx, extra_tokens`。
（`retrieval_hit` 仅 `phoenix_rehydrate_sim` 有值；`extra_tokens` = 该方法 prompt 相比
同一样本 `sliding_window` prompt 多出的近似 token。）

指标 CSV 列：`method, n, exact_match_rate, retrieval_hit_rate, avg_prompt_tokens_approx,
avg_extra_tokens`。

长数据集 + echo 后端的实际结果（真实运行，非虚构）：

```
full_context           exact_match_rate=1.0  retrieval_hit_rate=     avg_extra_tokens=1186.0
sliding_window         exact_match_rate=0.0  retrieval_hit_rate=     avg_extra_tokens=0.0
phoenix_no_rehydrate   exact_match_rate=0.0  retrieval_hit_rate=     avg_extra_tokens=0.0
phoenix_rehydrate_sim  exact_match_rate=1.0  retrieval_hit_rate=1.0  avg_extra_tokens=115.9
```

> echo 后端只是把"prompt 是否含 answer"转成可答对/答不出；要得到真正的模型准确率，
> 用 `--backend hf` 接入本地模型。

## 测试

```bash
pytest tests/
```

## 复现性

所有随机性来自 `configs/smoke.yaml` 的 `seed`，由 `config_io.set_seed` 统一固定。
相同配置必得相同的数据与 CSV。

## 当前状态

已可端到端跑通：生成数据 → 为四个方法构造 prompt → 汇总结构性指标。
**尚未接入模型**，因此 CSV 中没有任何预测/准确率数字。后续工作：接入模型后端、
补充真正的 recall 准确率汇总与图表。**未跑通的部分不会在 CSV 里填占位数字。**
