# CLAUDE.md — PhoenixKV-MVP-Sim

本文件定义 **PhoenixKV-MVP-Sim** 冒烟实验的实现规则。所有代码贡献都必须遵守这里的约定。

## 项目目标

实现 PhoenixKV-MVP-Sim 冒烟实验（smoke test），用于验证在 **delayed-reference** 场景中：

> **Cold metadata retrieval + rehydration simulation** 是否能恢复被 **sliding window** 裁掉的早期信息。

这是一个**模拟（simulation）**实验，目的是验证思路是否成立，而非生产实现。

## 范围边界（必须遵守）

**不要做以下事情：**

- ❌ 不要实现真正的底层 KV cache 插入
- ❌ 不要实现 vLLM
- ❌ 不要实现 H2O、SnapKV、KIVI

**第一版只实现以下四个方法：**

1. `full_context` —— 完整上下文（baseline 上界）
2. `sliding_window` —— 滑动窗口裁剪（baseline 下界，会丢失早期信息）
3. `phoenix_no_rehydrate` —— 仅 cold metadata retrieval，不做 rehydration
4. `phoenix_rehydrate_sim` —— cold metadata retrieval + rehydration simulation（核心验证目标）

## 代码要求

- **语言**：Python 3.10+
- **结构**：模块化。每个方法、数据生成、评测、I/O 各自独立成模块
- **实验结果**：每个实验结果保存为 **CSV**
- **可复现**：所有随机数固定 seed（统一从配置读取，不在代码里散落 magic seed）
- **优先级**：优先可跑通，不追求性能
- **文档**：每一步都要有 README 说明（每个模块/阶段都要能讲清楚做了什么、怎么跑、输出是什么）

## 诚信要求（最重要）

- ❌ **不要虚构实验结果**
- 所有 CSV 中的数字必须来自真实运行的代码
- 如果某个方法还没跑通，就如实标注，不要填占位/想象的指标
- README 中描述的结论必须与实际产出的 CSV 一致

## 建议的模块划分（参考，可调整）

```
phoenixkv_sim/
├── README.md              # 总览：实验目标、如何运行、结果在哪
├── config.py              # 全局配置：seed、窗口大小、路径等
├── data/                  # delayed-reference 场景数据生成
│   └── README.md
├── methods/               # 四个方法各自一个文件
│   ├── full_context.py
│   ├── sliding_window.py
│   ├── phoenix_no_rehydrate.py
│   ├── phoenix_rehydrate_sim.py
│   └── README.md
├── eval/                  # 评测：是否恢复早期信息
│   └── README.md
├── results/               # 输出的 CSV
└── run_experiment.py      # 入口：跑全部方法并写 CSV
```

## 验收标准（冒烟）

实验能端到端跑通，并且产出的 CSV 能清楚回答：

- `sliding_window` 是否确实丢失了早期信息？
- `phoenix_rehydrate_sim` 是否相对 `phoenix_no_rehydrate` / `sliding_window` 恢复了这些信息？
- 与 `full_context` 上界相比差距多少？
