# 代码注释规范（L1 / L2 / L3 分级）

## 1. 基本原则
- 默认使用中文注释，技术术语保留英文。
- 模块顶部、核心类与函数必须提供清晰的 Docstring。
- 注释解释**设计意图、业务口径、数据流向与潜在坑点**，不复述显而易见的 Python 语法。
- 修改代码时同步更新对应注释，防止注释过期。

## 2. 分级标准
- **L1（普通级）**：简单工具函数、配置读写、轻量数据结构。要求：简明 Docstring + 必要边界说明。
- **L2（业务级）**：ETL 数据清洗、DuckDB/Parquet 读写、格式转换、API 路由。要求：说明职责、输入输出、关键参数、数据流向与容错/防 OOM 策略。
- **L3（核心级）**：Embedding 编码、Milvus Hybrid Search + RRF、Reranker、Schema-Aware Text-to-SQL、LangGraph Agent 状态机与反思校验。要求：完整 Docstring + 算法原理 + 重要参数影响 + 关键步骤中文注释 + 设计权衡与易错点提示。
