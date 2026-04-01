# EMR-QC-Contrast-Generator

病历质控反向生成对比器

## 项目简介

输入质控规则文本，LLM 生成符合规则的「完美模板病历」，然后对比真实病历与模板的语义偏离度，输出偏离段落标记、偏离原因解释和改进建议，帮助质控科发现规则引擎无法表达的深层缺陷。

## 核心功能

- **规则驱动的模板生成**：根据质控规则生成「完美病历模板」
- **语义偏离检测**：对比真实病历与模板病历的语义相似度
- **偏离原因解释**：LLM 智能解释偏离原因并给出改进建议
- **多格式报告输出**：HTML 可视化报告 + CLI 摘要 + JSON 结构化导出

## 技术栈

- Python CLI
- OpenAI GPT-4o-mini（模板生成、原因解释）
- text-embedding-3-small（语义向量）
- scikit-learn（相似度计算）
- Jinja2（HTML 报告模板）
- pandas + openpyxl（数据处理）

## 输入输出

**输入**：
- 质控规则文件（JSON/YAML）
- 病历数据（CSV/Excel/JSON）

**输出**：
- HTML 偏离报告（含可视化图表）
- CLI 彩色摘要
- JSON 结构化结果（便于第三方集成）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入您的 OPENAI_API_KEY
```

### 3. 准备数据

将质控规则文件和病历数据放入 `data/` 目录，或使用示例数据：

```bash
# 示例数据已内置于 data/ 目录
data/sample_rules.json   # 示例质控规则
data/sample_records.csv # 示例病历数据
```

### 4. 运行分析

```bash
# 完整流程（生成报告）
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --output output/

# 使用 mock 模式（无需 API Key）
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --no-llm

# 查看帮助
python -m src.main --help
```

### 5. 查看报告

报告输出到 `output/` 目录：

- `report.html` - HTML 可视化报告
- `comparison_results_YYYYMMDD_HHMMSS.json` - JSON 结构化结果（带时间戳）
- 控制台同时输出 CLI 摘要

---

## 使用示例

### 基础用法

```bash
# 标准流程（需要 API Key）
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv

# 指定输出目录
python -m src.main -r data/sample_rules.json -i data/sample_records.csv -o my_output/
```

### 批量处理

```bash
# 处理整个目录下的所有病历文件
python -m src.main --rules data/sample_rules.json --input-dir data/batch_records/

# 限制处理数量（用于测试）
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --limit 10

# 控制并发数（默认 3，防止 API 限流）
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --parallel 5
```

### 自动阈值

```bash
# 让系统自动分析数据分布，推荐合适的阈值
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --threshold auto
```

### 环境诊断

```bash
# 检查配置是否正确（无需准备数据文件）
python -m src.main --doctor

# 详细模式
python -m src.main --doctor --verbose
```

### Mock 模式（无需 API Key）

```bash
# 使用内置模拟数据完成全流程测试
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --no-llm

# 静默模式，只输出关键数字
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --no-llm --quiet
```

### JSON 导出

```bash
# 导出完整结果为 JSON（用于第三方系统集成）
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --json
```

---

## 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--rules`, `-r` | 质控规则文件路径（JSON/YAML） | 必需 |
| `--records`, `-i` | 病历数据文件路径（CSV/Excel/JSON） | 必需* |
| `--input-dir` | 病历数据目录路径（批量处理） | 可选 |
| `--output`, `-o` | 输出目录 | `output/` |
| `--model`, `-m` | LLM 模型名称（如 gpt-4o-mini） | `.env` 配置 |
| `--embedding-model`, `-e` | Embedding 模型名称 | `.env` 配置 |
| `--threshold`, `-t` | 偏离度阈值（0-1 或 `auto`） | `0.7` |
| `--limit`, `-l` | 限制处理的病历数量 | 全部 |
| `--parallel`, `-p` | 并发处理数量 | `3` |
| `--no-llm` | 使用 mock 模式 | False |
| `--quiet`, `-q` | 静默模式，只输出关键数字 | False |
| `--json` | 导出 JSON 格式结果 | False |
| `--doctor` | 环境健康检查和诊断 | False |
| `--verbose`, `-v` | 详细输出模式 | False |

> *`--records` 与 `--input-dir` 二选一

---

## 输出格式

### HTML 报告结构

生成的 `report.html` 包含以下可视化组件：

| 区域 | 说明 |
|------|------|
| **概览卡片** | 总病历数、成功/失败/跳过数、高偏离病历数、平均偏离度 |
| **科室分布图** | 各科室的病历数量与平均偏离度柱状图 |
| **偏离度散点图** | 每条病历的偏离度分布，快速定位异常点 |
| **规则类型统计** | 各规则触发偏离的频次分布 |
| **详细偏离列表** | 可折叠卡片，点击展开查看偏离段落、模板参考与改进建议 |

**示例截图描述**：
- 顶部彩色统计卡片（绿色正常、黄色警告、红色高偏离）
- ECharts 交互图表（支持缩放、悬停提示）
- 每个偏离段落卡片显示：病历ID、病历类型、偏离度分数（红/黄/绿着色）、偏离原文片段、模板参考片段、LLM 生成的改进建议

### JSON 导出字段说明

```json
{
  "summary": {
    "total": 100,            // 总病历数
    "completed": 95,         // 成功处理
    "failed": 3,            // 处理失败
    "skipped": 2            // 跳过（无适用规则）
  },
  "results": [
    {
      "record_id": "MR001",         // 病历ID
      "record_type": "入院记录",     // 病历类型
      "status": "completed",        // 处理状态
      "overall_score": 0.72,        // 综合偏离度（越高偏离越大）
      "comparisons": [
        {
          "rule_id": "R001",         // 触发的规则ID
          "rule_description": "入院记录需包含主诉",  // 规则描述
          "vector_similarity": 0.65, // 向量相似度
          "keyword_score": 0.78,     // 关键词匹配分
          "deviation_segments": [    // 偏离段落列表
            {
              "start_pos": 0,
              "end_pos": 50,
              "real_text": "患者诉头痛3天...",
              "template_text": "患者诉头痛3天，伴恶心呕吐...",
              "similarity": 0.58,
              "missing_keywords": ["恶心", "呕吐"]
            }
          ]
        }
      ],
      "explanations": [
        {
          "segment": "患者诉头痛3天...",
          "reason": "缺少伴随症状描述",
          "suggestion": "建议补充：伴随症状（恶心/呕吐/发热）、症状变化趋势"
        }
      ]
    }
  ]
}
```

### CLI 摘要输出示例

```
==================================================
病历质控反向生成对比报告
==================================================

总病历数: 100
  成功: 95
  失败: 3
  跳过: 2

平均偏离度: 68.50%
高偏离度病历 (≥70%): 12

高偏离度病历 Top 10:
  1. [91%] MR023 (入院记录)
  2. [87%] MR056 (病程记录)
  3. [85%] MR012 (手术记录)
  ...
```

---

## 项目结构

```
emr-qc-contrast-generator/
├── .gitignore
├── .env.example
├── requirements.txt
├── README.md
├── buymeacoffee.png
├── data/
│   ├── sample_rules.json       # 示例质控规则（5条）
│   ├── sample_records.csv      # 示例病历数据
│   ├── rules_config.yaml       # 规则与病历类型映射
│   └── custom_rules.yaml       # 自定义规则示例
├── src/
│   ├── __init__.py
│   ├── main.py                # CLI 主入口
│   ├── rules/                 # 规则引擎
│   │   ├── rule_parser.py     # 规则解析器
│   │   ├── rule_engine.py     # 规则匹配器
│   │   └── rule_dsl.py        # 自定义规则 DSL
│   ├── data/
│   │   └── medical_record_reader.py  # 病历读取
│   ├── llm/
│   │   ├── client.py          # LLM API 封装
│   │   └── template_generator.py    # 模板生成器
│   ├── comparison/
│   │   ├── similarity_engine.py      # 语义相似度
│   │   └── deviation_explainer.py    # 偏离原因解释
│   ├── reports/
│   │   ├── html_reporter.py   # HTML 报告生成
│   │   ├── console_reporter.py # CLI 彩色输出
│   │   └── json_exporter.py   # JSON 导出
│   └── analysis/
│       └── threshold_recommender.py  # 阈值自动推荐
└── tests/
    ├── test_rules.py
    ├── test_reader.py
    ├── test_similarity.py
    └── test_end_to_end.py
```

---

## 常见问题

### API Key 配置

**Q: API Key 如何获取？**
A: 访问 [OpenAI Platform](https://platform.openai.com/) 注册账号并获取 API Key。

**Q: 如何配置国内镜像或代理？**
A: 在 `.env` 文件中设置 `OPENAI_BASE_URL` 为您的中转地址，例如：
```
OPENAI_BASE_URL=https://api.openai.com/v1
```

**Q: `--no-llm` 模式和真实调用有什么区别？**
A: mock 模式使用内置示例模板和预设偏离度计算，无需 API Key，适合功能测试和数据格式验证。

### 阈值调节

**Q: `--threshold` 参数如何调节？**
A: 建议从默认值 `0.7` 开始：
- 高偏离病历过多 → 调低（如 `0.6`），降低敏感度
- 漏报过多 → 调高（如 `0.8`），提高敏感度
- 不确定时使用 `--threshold auto`，系统会自动分析数据分布推荐

**Q: 偏离度分数的含义？**
A: 偏离度分数越高表示与模板差距越大（0=完全一致，1=完全偏离）。综合分数 = 向量相似度(70%) + 关键词匹配(30%)。

### 质控规则

**Q: 如何自定义质控规则？**
A: 参考 `data/sample_rules.json` 格式编写规则：
```json
{
  "id": "R006",
  "type": " completeness",
  "description": "出院小结需包含随访计划",
  "record_types": ["出院记录"],
  "keywords": ["随访", "复诊", "复查"],
  "severity": "medium"
}
```

**Q: 支持哪些规则格式？**
A: 支持 JSON（`.json`）和 YAML（`.yaml`/`.yml`）格式。

**Q: 如何编写自定义 DSL 规则？**
A: 参考 `data/custom_rules.yaml`，支持 `FIELD_EXISTS`、`CONTAINS`、`REGEX_MATCH` 等条件表达式。

### 数据格式

**Q: 病历数据支持哪些格式？**
A: 支持 CSV、Excel（`.xlsx`/`.xls`）、JSON 三种格式。必需字段：`id`、`content`（病历文本）。

**Q: 病历类型如何识别？**
A: 系统支持三种方式：
1. CSV/Excel 中 `type` 列显式指定
2. 根据内容关键词自动推断（可配置）
3. 规则配置中的 `record_types` 映射

### 批量处理

**Q: 如何处理大量数据？**
A: 使用 `--input-dir` 批量处理，支持增量模式（`.last_run.json` 记录已处理病历）。

**Q: 如何避免 API 限流？**
A: 使用 `--parallel` 参数控制并发数（默认 3），或使用 `--no-llm` mock 模式。

---

## 输出示例截图描述

### HTML 报告预览

```
┌─────────────────────────────────────────────────────────┐
│  📊 概览                                                │
├───────────────┬───────────────┬───────────────┬────────┤
│ 总病历数       │ 成功处理       │ 高偏离病历     │ 平均偏离│
│    100        │      95       │      12       │ 68.5%  │
└───────────────┴───────────────┴───────────────┴────────┘

┌─────────────────────────────────────────────────────────┐
│  📈 科室偏离度分布                                      │
│  ████████████████████                                   │
│  ████████████████                                       │
│  ██████████████                                         │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  ⚠️ 高偏离病历详情                    [展开]            │
│  ─────────────────────────────────────────────────────  │
│  MR023 | 入院记录 | 偏离度 91% ████████████████░░░░      │
│  [偏离段落]  "患者诉头痛3天..."                         │
│  [模板参考]  "患者诉头痛3天，伴恶心呕吐..."             │
│  [改进建议]  建议补充伴随症状：恶心/呕吐/发热           │
└─────────────────────────────────────────────────────────┘
```

### CLI 彩色输出

```
==================================================
病历质控反向生成对比报告
==================================================

总病历数: 100
  成功: 95
  失败: 3
  跳过: 2

平均偏离度: 68.50%
高偏离度病历 (≥70%): 12

高偏离度病历 Top 10:
  1. [91m] MR023 (入院记录)
  2. [87m] MR056 (病程记录)
  3. [85m] MR012 (手术记录)
  ...
==================================================
```

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
