# Phase 2 深度教学笔记：多提供商模型工厂、BGE-M3 混合检索与首轮消融实验（面向初学者）

> **阅读目标**：读完本文档后，你不仅会用 BGE-M3 + Milvus + Reranker，还能从底层数学讲清 **Dense vs Sparse vs Cross-Encoder** 的区别、看懂真实的**消融实验数据为什么会出现“单用 RRF 反而微降，加上 Rerank 暴涨 +30%”**，并掌握我们实测踩过的 3 个最新库（`transformers 5.x` / `pymilvus 3.0` / `milvus-lite 3.2`）工程深坑。

---

## 1. Phase 2 整体数据流：从原始文档到二阶段精排

```mermaid
flowchart TD
    subgraph Offline["离线入库管道（scripts/run_phase2_index.py --stage ingest）"]
        A1["20家年报 chunks.jsonl<br>5,558条（严禁读取评测集）"] --> C1["Raw 原始文本"]
        A1 -->|5步轻度清洗<br>数字100%零篡改| C2["Cleaned 清洗文本"]
        A2["方法论知识库<br>3篇顶刊 + 5份框架"] -->|滑动窗口切片 800/120| C3["197条方法论块"]
        A3["国泰安财务指标字典<br>950条公式口径"] --> C4["950条指标描述"]

        C1 & C2 & C3 & C4 --> EMB["本地 RTX 5060 Ti FP16<br>BGEM3LocalEmbedder<br>Dense(1024) + Sparse(词法权重)"]
        EMB --> M1["Milvus: annual_reports_raw (5,558)"]
        EMB --> M2["Milvus: annual_reports_cleaned (5,558)"]
        EMB --> M3["Milvus: methodology_kb (197)"]
        EMB --> M4["Milvus: financial_metrics_dict (950)"]
    end

    subgraph Online["在线二阶段检索管道（HybridRetriever）"]
        Q["用户问题 Query"] --> QEMB["BGE-M3 编码<br>Dense + Sparse"]
        QEMB --> S1["一阶段粗召回（Milvus Hybrid）<br>Dense(Top-20) + Sparse(Top-20)<br>→ RRF(k=60) 融合 + 标量过滤"]
        S1 -->|Top-20 候选| S2["二阶段精排（Cross-Encoder）<br>bge-reranker-v2-m3 FP16<br>Query+Doc 全注意力交叉打分"]
        S2 -->|Sigmoid 归一化 Top-5| OUT["RetrievedDoc 列表<br>（含原文 + 页码 Citation + 双分数）"]
    end
```

---

## 2. 核心技术原理解析（通俗讲透底层）

### 2.1 为什么设计“多提供商可插拔模型工厂”（`src/company_agent/models/`）？
很多 Demo 代码把 `OpenAI(api_key=...)` 和 `SentenceTransformer(...)` 散落在业务代码各个角落。一旦你想把 DeepSeek 换成 Qwen，或者把本地 Embedding 切换到云端 SiliconFlow API，就要改十几个文件。

我们用经典的 **抽象基类 + 工厂模式（Abstract Base Class + Factory Pattern）**：
- `LLMClient`（`models/llm.py`）：统一封装 OpenAI-Compatible 协议，默认直读 `~/.bashrc` 里的 `DEEPSEEK_API_KEY`；换提供商只需改 `configs/settings.yaml` 或环境变量 `LLM_PROVIDER=qwen`，业务代码**一行不用改**。同时内置 `prompt_tokens` / `completion_tokens` / `latency_ms` 埋点。
- `BaseEmbedder`（`models/embedder.py`）：统一 `encode(texts) -> EmbeddingOutput(dense, sparse)` 接口；默认 `BGEM3LocalEmbedder` 跑在本地 RTX 5060 Ti 上，切 `EMBEDDING_BACKEND=api` 自动走 `APIEmbedder`（无 Sparse 时 Milvus 自动优雅降级为 Dense 检索）。
- `BaseReranker`（`models/reranker.py`）：统一 `rerank(query, docs, top_n)` 接口；支持 `local`（本地 GPU）、`api`（云端 Rerank）和 `disabled`（`NoOpReranker` 原序透传，专门方便跑消融实验！）。

### 2.2 BGE-M3 的底层数学：为什么我们绕开 `FlagEmbedding` 手写原生推理？
这是 Phase 2 最值得写进简历和面试里吹爆的工程决策：
- **踩坑预警**：社区常用的 `FlagEmbedding` 依赖链极重，在 `transformers 5.x` 环境下极易出现内部 API 导入崩溃；而我们本地安装的是最新的 `PyTorch 2.15 (CUDA 13.2) + transformers 5.26`。
- **底层真相**：`BAAI/bge-m3` 本质上就是一个标准 `XLM-RoBERTa` 骨干网络 + 一个仅几 KB 大的官方线性权重文件 `sparse_linear.pt`（形状 `1024 → 1`）：
  1. **Dense（稠密语义向量，1024 维）**：取最后一层隐藏状态的第 0 位 `[CLS]` 向量，做 **L2 归一化**（使向量长度等于 1）。归一化后，Milvus 算**内积（IP）**就严格等于**余弦相似度**，速度极快。
  2. **Sparse（稀疏词法权重，`dict[token_id, weight]`）**：把序列中每个 token 的 1024 维隐藏向量喂给 `sparse_linear.pt`，再过一个 `ReLU` 砍掉负值；过滤掉 `[CLS]/[SEP]/[PAD]/[UNK]` 等无意义符号后，对同一句里重复出现的 token 取最大权重（Max Pooling）。
     - **通俗理解**：它就是**“由神经网络学出来的超级 BM25”**——能给 `300496`（股票代码）、`宏达电子`、`流动比率` 赋予极高的精确词法权重，同时自动压低“的、了、请问”等停用词权重！
- **收益**：手写约 80 行清晰透明的推理代码，数学结果与官方 `FlagEmbedding` 100% 等价，零依赖冲突，还能通过 `fp16` + `torch.inference_mode()` + `unload()` 精准管控 RTX 5060 Ti 的 8GB 显存（BGE-M3 仅占约 1.1 GB！）。

### 2.3 Bi-Encoder（粗召回）vs Cross-Encoder（精排）的本质区别
| 对比维度 | 一阶段召回：Bi-Encoder（`BGE-M3`） | 二阶段精排：Cross-Encoder（`bge-reranker-v2-m3`） |
| :--- | :--- | :--- |
| **编码方式** | Query 和 Document **分开独立编码**，最后只做一次点积 | 把 `[Query, Document]` **拼成一对**送入 Transformer，逐字逐词做全注意力交叉交互（Cross-Attention） |
| **速度** | 极快（5,558 条全库扫完仅 ~15–45 ms） | 较慢（对 20 条候选逐对打分约 250–300 ms） |
| **精度** | 容易受表面词汇重合误导（例如同公司其他页也提到“证券代码”） | 能精准分辨哪一段真正回答了问题，排序精度极高 |
| **工业界用法** | 先在海量库里**粗筛 Top-20**（保 Recall） | 再对这 20 条**精细排序取 Top-5**（飙 Precision@1 & MRR） |

### 2.4 RRF（Reciprocal Rank Fusion，倒数排名融合）为什么比直接分数相加好？
- Dense 内积分数范围一般在 `[0.3, 0.9]`，Sparse 词法点积分数范围可能在 `[0.05, 5.0]`，两者量纲完全不同，直接相加会被某一路彻底淹没。
- **RRF 只看排名，不看原始分数**：
  $$\text{RRF\_Score}(d) = \frac{1}{k + \text{rank}_{\text{dense}}(d)} + \frac{1}{k + \text{rank}_{\text{sparse}}(d)} \quad (\text{默认 } k = 60)$$
- 凡是在 Dense 和 Sparse 两路都排靠前的文档，得分叠加跃升到最前面。

### 2.5 Milvus Schema 设计中的中文 UTF-8 字节坑
- 在 Milvus 中，`DataType.VARCHAR` 的 `max_length` 限制的是 **UTF-8 字节数**，而不是 Python 的 `len(text)` 字符数！
- 1 个中文汉字在 UTF-8 下占 **3 个字节**！1,000 个汉字的年报 Chunk 实际占近 **3,000 字节**。我们在 `milvus_store.py` 中统一留足 `max_length=8192` 并提供 `truncate_utf8_bytes()` 安全截断兜底，彻底杜绝写入崩溃。

---

## 3. 首轮受控消融实验结果深度解读（100% 真实实测！）

完整报告见 [phase2_retrieval_ablation.md](file:///home/pc-9700x/projects/CompanyAgent/data/reports/phase2_retrieval_ablation.md)（评测集：`evaluation_seed.jsonl` 10 题，严格隔离未入库；全部在 5,558 条年报库上运行）：

| 实验配置 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | 平均耗时 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Global: Raw + Dense | 60.00% | 80.00% | 100.00% | 0.7500 | 1389.7* |
| Global: Raw + Sparse | 20.00% | 60.00% | 70.00% | 0.3867 | 118.7 |
| Global: Cleaned + Dense | 60.00% | 80.00% | 100.00% | 0.7400 | 128.4 |
| Global: Cleaned + Sparse | **40.00%** | 50.00% | 60.00% | **0.4700** | 82.8 |
| Global: Cleaned + Hybrid(RRF) | 50.00% | 70.00% | 90.00% | 0.6450 | 41.7 |
| **Global: Cleaned + Hybrid + Rerank** | **90.00%** | **100.00%** | **100.00%** | **0.9333** | 360.6 |
| Filtered: Cleaned + Dense | 60.00% | 80.00% | 100.00% | 0.7400 | 17.1 |
| Filtered: Cleaned + Hybrid(RRF) | 50.00% | 70.00% | 90.00% | 0.6450 | 15.7 |
| **Filtered: Cleaned + Hybrid + Rerank** | **90.00%** | **100.00%** | **100.00%** | **0.9333** | **267.5** |

*\*注：第一组 `Global: Raw + Dense` 包含 Milvus Collection 首次冷加载进内存的开销，加载完成后常态检索仅 15~50 ms。*

### 这组真实数据教会我们的 4 个极其宝贵的洞察（面试加分神料！）：
1. **文本清洗对词法检索立竿见影**：`Raw + Sparse` → `Cleaned + Sparse`，**Recall@1 直接翻倍（20% → 40%）**，MRR@5 相对提升 **+21.5%**！原因正是 5 步清洗消除了 PDF 提取造成的“汉字间孤立空格”（如 `证 券 简 称`），让 Tokenizer 恢复了完整的中文词元。
2. **打破“Hybrid RRF 一定吊打单路 Dense”的迷信**：在无精排时，等权 `Hybrid(RRF)`（MRR@5 = 0.645）反而略低于纯 `Dense`（0.740）！为什么？因为在简单事实查找题上，单路 Sparse 噪音偏大，等权 RRF 会把 Sparse 排靠前的弱相关页拉进 Top-5，挤占真正答案的排名。
3. **“宽召回（Hybrid Top-20）+ Cross-Encoder 精排”威力惊人**：一旦在 Hybrid Top-20 之后接上 `bge-reranker-v2-m3`，**Recall@1 从 60% 暴涨至 90%（+30 个百分点）**，**Recall@3 达到 100%**，**MRR@5 从 0.740 跃升至 0.9333（+26.1%）**！证明了工业界“双阶段检索（高召回粗排 + Cross-Encoder 精排）”的决定性价值。
4. **提前发现 Phase 3 的关键优化点**：在抽检 `financial_metrics_dict`（950 指标字典）时，输入多意图查询 `"杜邦分析净资产收益率与偿债能力流动比率"`，单次检索返回的 Top-5 全部集中在“偿债能力”簇（流动比率、速动比率等），漏掉了 ROE！这直接证明：**Phase 3 做 Schema-Aware Text-to-SQL 时，必须先让 LLM/规则把复合问题拆解成“单个指标子查询”（如 `["净资产收益率", "流动比率"]`）再分别召回合并列清单！**

---

## 4. Phase 2 真实工程踩坑记录

1. **Milvus Lite 3.2 跨进程重连处于 `released` 状态**：
   - 现象：离线入库进程结束后，在评测进程里重新打开 `company_agent_milvus.db` 并执行 `search()`，报错 `code=101: Collection is in state 'released'; call load() before search`。
   - 解决：在 `MilvusStore` 中维护 `_loaded_collections` 集合，检索前自动调用 `ensure_loaded(collection_name)`（幂等加载一次）。
2. **`pymilvus 3.0.4` 破坏性 API 变更（非常隐蔽！）**：
   - 现象：第一次跑评测全组 Recall 都是 `0.00`，但肉眼看召回内容明明全中了！
   - 根因：`pymilvus 2.x` 的 `search()` 返回字典里主键固定叫 `"id"`；升级到 `pymilvus 3.0.4` 后，返回字典里的主键名改成了 **Schema 里定义的真实主键字段名**（如 `"chunk_id"`、`"metric_id"`），导致 `hit.get("id")` 返回 `None`！
   - 解决：统一兼容读取 `hit.get("id") or hit.get("chunk_id") or hit.get("metric_id") or entity.get(...)`，并在 `tests/test_phase2_rag.py` 补上了主键前缀强断言，永久防回归。
3. **`transformers 5.x` 参数废弃**：
   - `AutoModel.from_pretrained(..., torch_dtype=...)` 在 `transformers 5.26` 中提示废弃，已统一替换为 `dtype=...` 实现零警告加载。

---

## 5. 面试高频追问（Phase 2 专属高分话术）

### Q1：你的消融实验里，为什么单独用 Hybrid(RRF) 有时候反而比纯 Dense 差，加上 Rerank 之后却暴涨？
> **高分回答**：
> “我在真实消融实验中确实观察到了这个现象（MRR@5：Dense 0.740 vs 等权 RRF 0.645 vs Hybrid+Rerank 0.933）。核心原因是 RRF 是无参数等权倒数融合，当某类问题上 Sparse 词法召回的精确度显著弱于 Dense 时，等权融合会把 Sparse 的误召回拉高到 Top-1~3。但这恰恰说明 Hybrid 的真正定位是**一阶段扩大召回覆盖面（Recall@20）**，保证精确专有名词/代码不漏召；真正决定 Top-1~5 排序精度的是**二阶段 Cross-Encoder（`bge-reranker-v2-m3`）**，通过 Query 与 Document 的全注意力细粒度交互，直接把 Recall@1 从 60% 拉升到了 90%。”

### Q2：你在 8GB 显存的消费级显卡上同时跑 BGE-M3 和 bge-reranker-v2-m3，怎么避免 OOM？
> **高分回答**：
> “做了四层显存管控：① 推理全程使用 `torch.inference_mode()` + `FP16` 半精度，单个 568M 模型显存从 ~2.3GB 降至 ~1.1GB，双模型常驻也仅占 ~2.2GB；② 离线入库时采用两层分批（外层 512 条落盘释放内存，内层 GPU `batch_size=16` 防激活值峰值 OOM）；③ 绕开重依赖封装，直接用 `transformers` + 官方 `sparse_linear.pt` 推理，减少冗余对象常驻；④ 暴露显式 `unload()` 接口触发 `gc.collect() + torch.cuda.empty_cache()`，支持按需卸载。”

### Q3：你项目中为什么在开发期用 Milvus Lite，而不是全程常驻 Docker Milvus Standalone？
> **工程权衡解析**：
> - Docker Milvus Standalone（etcd + MinIO + standalone 三件套）空载即占用 1.5–2.5 GB 内存，在 7.3 GB 内存开发机上与 DuckDB、PyTorch 本地模型并行调试容易引发内存抖动；而 Milvus Lite 为零运维单文件模式，但单进程文件锁不适合线上多 Worker 并发。
> - **核心简历话术**：**“基于统一 `MilvusClient` 抽象，开发与离线 CI 采用 Milvus Lite 轻量化验证，服务化部署通过 `MILVUS_URI` 无缝切换至 Docker Milvus Standalone，兼顾低资源开发效率与生产级并发扩展。”**
> - 一键迁移命令示例：`MILVUS_URI=http://localhost:19530 uv run python scripts/run_phase2_index.py --stage all`
