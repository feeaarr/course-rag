# Day 5 失败案例记录（v0）

评测集：`data/eval/questions_v0.jsonl`
结果文件：`data/eval/results_v0.jsonl`
汇总：`data/eval/eval_report.json`

## 当前评测基线

2026-12-20 重跑（补 chunk 级 gold、修正 Recall 口径、修正 q005 图片页 gold 后）：

| 指标 | 数值 |
|---|---|
| total_questions | 10 |
| answerable | 8 |
| unanswerable | 2 |
| hit_rate_at_5 | 0.75 |
| recall_at_5 | 0.5833 |
| gold_coverage_at_5 | 0.60 |
| mrr_at_5 | 0.6042 |
| answerable_refused | [q002, q005] |
| unanswerable_refusal_accuracy | 1.0 |
| hallucinated_on_unanswerable | [] |
| invalid_citation_questions | [] |
| llm_errors | [] |

> 口径：`hit_rate_at_5` 是至少命中一个 gold chunk 的可回答问题比例；`recall_at_5`
> 是每题 gold chunk 召回率的宏平均；`gold_coverage_at_5` 是全部 gold chunk 上的微平均；
> `mrr_at_5` 中未命中问题按 0 计入。

## 真实失败案例

### 案例 1：q005 —— 术语级检索失败，Top-5 全是字面相近的页

- **问题**：MoE（混合专家）层里稀疏门控和负载均衡损失分别解决什么问题？
- **gold**：`cs336_lecture_04_moes.pdf#p24`（sparse gating 不可微 → 需要 balancing losses）、
  `#p28`（heuristic balancing losses 让专家被均匀使用）
- **图片页修正**：原 gold 含 `#p31`，但该页正文是图片，PDF 文本层仅有 49 字符标题
  “What happens when removing load balancing losses?”；不能作为文本 RAG 证据，已从 gold 排除。
  如后续要覆盖该页，应增加 OCR 或将图片内容转写为文本。
- **实际 Top-5**：p23、p42、p41、p37、p35，没有一页落在 p24/p28
- **回答**：拒答并说明 Top-5 只包含路由配置和均衡损失做法，未说明稀疏门控与负载均衡损失
  各自要解决的问题；无幻觉，引用均合法
- **失败分类**：检索没召回正确内容 + PDF 图片页文本缺失（已显式标注）
- **归因**：检索层。PDF 单页很短（中位数 201 字符），p41/p42/p23 同样含
  routing / balancing / experts 字样，BGE-M3 区分不了字面重叠和真正解释“为什么”的页
- **下一步**：引入 BM25 关键词召回 + RRF 融合，或加 reranker；图片页另做 OCR 路线评估

### 案例 2：q002 —— 命中正确章节，但关键解释 chunk 未进 Top-5

- **问题**：缩放点积注意力里为什么要除以 sqrt(d_k)？
- **gold chunk**：`d2l_attention_scoring_functions:s003:c002`（点积方差为 d）、
  `s003:c003`（除以 sqrt(d) 使方差保持 1）
- **实际 Top-5**：s003:c004、s007:c002、s007:c001、s003:c001、s008:c001 —— 全是公式或概述
- **回答**：拒答（开头即“根据提供的资料无法回答该问题”），理由是只看到公式、没看到原因
- **失败分类**：检索没召回正确内容；section 级 gold 曾掩盖该失败（chunk recall@5 = 0）
- **归因**：检索层 + 切分层。s003 被切成 c001–c004，解释性段落与公式段落语义接近，
  “为什么”的查询更偏向公式块
- **下一步**：检索侧用 reranker 重排，或对纯公式块降权

### 案例 3：q010 —— 引用提取把 `X.shape[0]` 误判为 [0]（引用解析层 bug，已修复）

- **问题**：Transformer 里多头注意力的 h 个头之间是怎么并行计算的？输出如何合并？
- **现象**：回答正确，但 `invalid_citation_questions` 出现 q010，`invalid_citation_ids=[0]`
- **根因**：回答含行内代码 `(X.shape[0], X.shape[1], -1)`，
  `CITATION_RE = \[(\d+)\]` 把数组下标 `[0]`、`[1]` 当成引用编号提取
- **失败分类**：引用解析误判（引用层 bug，不是模型编造引用）
- **修复**：`extract_citation_indices` 先移除 fenced code block 与行内代码再匹配；
  重跑后 q010 的 `cited_ids` 应为 `[5, 4, 2, 1]`，`invalid_citation_ids=[]`
- **验证**：对重跑前 10 条回答离线重放，9 条提取结果不变，
  仅 q010 从 `[5,4,0,1,2]` 变为 `[5,4,2,1]`

## 已修复的问题（保留记录，不计入当前失败）

### q004 —— is_refusal 全文匹配误报（评测层，已修复）

- **问题**：自注意力里为什么需要位置编码？正弦与可学习位置编码有什么区别？
- **现象**：回答先完整作答，末尾补了一句“进一步差异无法从资料回答”，
  旧 `is_refusal` 全文匹配判为拒答
- **修复**：`is_refusal` 只看回答开头 80 字（`REFUSAL_HEAD_CHARS`）；
  gold 补 `Positional Encoding` / `Summary`
- **重跑结果**：gold 命中 rank 1，`is_refusal=False`

### q006 —— 问题超出语料范围 + 拒答误判（题目设计 + 评测层，已修复）

- **问题（旧）**：缩放定律里损失随模型参数量、数据量、计算量的幂律关系大致是什么？
- **现象**：语料只有 p15（数据量幂律）、p40（模型-数据联合缩放），没有“计算量 C 的幂律”，
  模型对计算量部分声明无法回答
- **修复**：问题收窄为“参数量、数据量”；`is_refusal` 只看开头；gold 改为 `p15` / `p40`
- **重跑结果**：命中 rank 1，正常回答，`is_refusal=False`
