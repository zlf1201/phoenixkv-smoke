"""PhoenixKV-MVP-Sim 冒烟实验包。

模块概览：
- config_io     : 读取 YAML 配置、固定 seed
- data_gen      : 生成 delayed-reference 场景样本
- chunking      : 将上下文切分为 chunk
- retrieval     : cold metadata retrieval 模拟
- prompting     : 根据上下文构造 prompt
- model_backend : 模拟模型后端（不实现真实 KV cache / vLLM）
- methods       : 四个对比方法
- metrics       : 评测指标
"""

__version__ = "0.0.1"
