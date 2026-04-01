# EMR-QC-Contrast-Generator

Medical Record Quality Control Reverse Generation Comparator

## Project Overview

Input quality control rule text, LLM generates a "perfect template medical record" that conforms to the rules, then compares the semantic deviation between the real medical record and the template, outputting deviation paragraph markers, deviation reason explanations, and improvement suggestions, helping the quality control department discover deep-seated defects that rule engines cannot express.

## Core Features

- **Rule-driven template generation**: Generate "perfect medical record templates" based on quality control rules
- **Semantic deviation detection**: Compare semantic similarity between real and template medical records
- **Deviation reason explanation**: LLM intelligently explains deviation reasons and provides improvement suggestions
- **Multi-format report output**: HTML visualization report + CLI summary + JSON structured export

## Tech Stack

- Python CLI
- OpenAI GPT-4o-mini (template generation, reason explanation)
- text-embedding-3-small (semantic vectors)
- scikit-learn (similarity calculation)
- Jinja2 (HTML report templates)
- pandas + openpyxl (data processing)

## Input & Output

**Input**:
- Quality control rule files (JSON/YAML)
- Medical record data (CSV/Excel/JSON)

**Output**:
- HTML deviation report (with visualization charts)
- CLI colored summary
- JSON structured results (for third-party integration)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and fill in your OPENAI_API_KEY
```

### 3. Prepare Data

Place quality control rule files and medical record data into the `data/` directory, or use sample data:

```bash
# Sample data is built into the data/ directory
data/sample_rules.json   # Sample quality control rules
data/sample_records.csv  # Sample medical record data
```

### 4. Run Analysis

```bash
# Full workflow (generate report)
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --output output/

# Use mock mode (no API Key required)
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --no-llm

# View help
python -m src.main --help
```

### 5. View Reports

Reports are output to the `output/` directory:

- `report.html` - HTML visualization report
- `comparison_results_YYYYMMDD_HHMMSS.json` - JSON structured results (with timestamp)
- CLI summary is also printed to the console

---

## Usage Examples

### Basic Usage

```bash
# Standard workflow (API Key required)
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv

# Specify output directory
python -m src.main -r data/sample_rules.json -i data/sample_records.csv -o my_output/
```

### Batch Processing

```bash
# Process all medical record files in a directory
python -m src.main --rules data/sample_rules.json --input-dir data/batch_records/

# Limit number of records (for testing)
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --limit 10

# Control concurrency (default 3, to prevent API rate limiting)
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --parallel 5
```

### Auto Threshold

```bash
# Let the system automatically analyze data distribution and recommend suitable threshold
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --threshold auto
```

### Environment Diagnosis

```bash
# Check if configuration is correct (no data file preparation required)
python -m src.main --doctor

# Verbose mode
python -m src.main --doctor --verbose
```

### Mock Mode (No API Key Required)

```bash
# Use built-in mock data to complete full workflow test
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --no-llm

# Quiet mode, only output key numbers
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --no-llm --quiet
```

### JSON Export

```bash
# Export complete results as JSON (for third-party system integration)
python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --json
```

---

## Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--rules`, `-r` | Quality control rule file path (JSON/YAML) | Required |
| `--records`, `-i` | Medical record data file path (CSV/Excel/JSON) | Required* |
| `--input-dir` | Medical record data directory path (batch processing) | Optional |
| `--output`, `-o` | Output directory | `output/` |
| `--model`, `-m` | LLM model name (e.g., gpt-4o-mini) | `.env` config |
| `--embedding-model`, `-e` | Embedding model name | `.env` config |
| `--threshold`, `-t` | Deviation threshold (0-1 or `auto`) | `0.7` |
| `--limit`, `-l` | Limit number of medical records to process | All |
| `--parallel`, `-p` | Number of concurrent processes | `3` |
| `--no-llm` | Use mock mode | False |
| `--quiet`, `-q` | Quiet mode, only output key numbers | False |
| `--json` | Export JSON format results | False |
| `--doctor` | Environment health check and diagnosis | False |
| `--verbose`, `-v` | Verbose output mode | False |

> *`--records` and `--input-dir` are mutually exclusive

---

## Output Format

### HTML Report Structure

The generated `report.html` contains the following visualization components:

| Section | Description |
|---------|-------------|
| **Overview Cards** | Total records, success/fail/skip counts, high-deviation record count, average deviation |
| **Department Distribution Chart** | Bar chart of record counts and average deviation by department |
| **Deviation Scatter Plot** | Deviation distribution of each medical record, quickly locate outliers |
| **Rule Type Statistics** | Frequency distribution of rule-triggered deviations |
| **Detailed Deviation List** | Collapsible cards, click to expand and view deviation paragraphs, template reference, and improvement suggestions |

**Example screenshot description**:
- Top colored statistics cards (green normal, yellow warning, red high deviation)
- ECharts interactive charts (support zoom, hover tooltips)
- Each deviation paragraph card displays: record ID, record type, deviation score (red/yellow/green color-coded), original deviation text snippet, template reference snippet, LLM-generated improvement suggestions

### JSON Export Field Description

```json
{
  "summary": {
    "total": 100,            // Total medical records
    "completed": 95,        // Successfully processed
    "failed": 3,             // Processing failed
    "skipped": 2            // Skipped (no applicable rules)
  },
  "results": [
    {
      "record_id": "MR001",         // Medical record ID
      "record_type": "Admission Record",  // Medical record type
      "status": "completed",        // Processing status
      "overall_score": 0.72,         // Overall deviation (higher = more deviated)
      "comparisons": [
        {
          "rule_id": "R001",          // Triggered rule ID
          "rule_description": "Admission record must include chief complaint",  // Rule description
          "vector_similarity": 0.65, // Vector similarity
          "keyword_score": 0.78,      // Keyword match score
          "deviation_segments": [     // Deviation paragraph list
            {
              "start_pos": 0,
              "end_pos": 50,
              "real_text": "Patient complains of headache for 3 days...",
              "template_text": "Patient complains of headache for 3 days, accompanied by nausea and vomiting...",
              "similarity": 0.58,
              "missing_keywords": ["nausea", "vomiting"]
            }
          ]
        }
      ],
      "explanations": [
        {
          "segment": "Patient complains of headache for 3 days...",
          "reason": "Missing accompanying symptom description",
          "suggestion": "Suggested supplement: accompanying symptoms (nausea/vomiting/fever), symptom change trends"
        }
      ]
    }
  ]
}
```

### CLI Summary Output Example

```
==================================================
Medical Record Quality Control Reverse Generation Report
==================================================

Total records: 100
  Success: 95
  Failed: 3
  Skipped: 2

Average deviation: 68.50%
High deviation records (≥70%): 12

High deviation records Top 10:
  1. [91%] MR023 (Admission Record)
  2. [87%] MR056 (Progress Note)
  3. [85%] MR012 (Surgery Record)
  ...
```

---

## Project Structure

```
emr-qc-contrast-generator/
├── .gitignore
├── .env.example
├── requirements.txt
├── README.md
├── README_EN.md
├── buymeacoffee.png
├── data/
│   ├── sample_rules.json       # Sample quality control rules (5 rules)
│   ├── sample_records.csv      # Sample medical record data
│   ├── rules_config.yaml       # Rules and medical record type mapping
│   └── custom_rules.yaml       # Custom rules example
├── src/
│   ├── __init__.py
│   ├── main.py                # CLI main entry
│   ├── rules/                 # Rule engine
│   │   ├── rule_parser.py     # Rule parser
│   │   ├── rule_engine.py     # Rule matcher
│   │   └── rule_dsl.py        # Custom rule DSL
│   ├── data/
│   │   └── medical_record_reader.py  # Medical record reader
│   ├── llm/
│   │   ├── client.py          # LLM API wrapper
│   │   └── template_generator.py    # Template generator
│   ├── comparison/
│   │   ├── similarity_engine.py      # Semantic similarity
│   │   └── deviation_explainer.py    # Deviation reason explainer
│   ├── reports/
│   │   ├── html_reporter.py   # HTML report generator
│   │   ├── console_reporter.py # CLI colored output
│   │   └── json_exporter.py   # JSON exporter
│   └── analysis/
│       └── threshold_recommender.py  # Auto threshold recommender
└── tests/
    ├── test_rules.py
    ├── test_reader.py
    ├── test_similarity.py
    └── test_end_to_end.py
```

---

## FAQ

### API Key Configuration

**Q: How to obtain an API Key?**
A: Visit [OpenAI Platform](https://platform.openai.com/) to register an account and get an API Key.

**Q: How to configure a domestic mirror or proxy?**
A: Set `OPENAI_BASE_URL` in the `.env` file to your relay address, for example:
```
OPENAI_BASE_URL=https://api.openai.com/v1
```

**Q: What is the difference between `--no-llm` mode and real API calls?**
A: Mock mode uses built-in sample templates and preset deviation calculations, no API Key required, suitable for feature testing and data format validation.

### Threshold Adjustment

**Q: How to adjust the `--threshold` parameter?**
A: Starting from the default value of `0.7`:
- Too many high-deviation records → lower it (e.g., `0.6`), reduce sensitivity
- Too many missed reports → raise it (e.g., `0.8`), increase sensitivity
- When unsure, use `--threshold auto`, the system will automatically analyze data distribution and recommend

**Q: What does the deviation score mean?**
A: Higher deviation score indicates greater deviation from the template (0 = identical, 1 = completely deviated). Overall score = vector similarity (70%) + keyword match (30%).

### Quality Control Rules

**Q: How to customize quality control rules?**
A: Refer to `data/sample_rules.json` format to write rules:
```json
{
  "id": "R006",
  "type": "completeness",
  "description": "Discharge summary must include follow-up plan",
  "record_types": ["Discharge Record"],
  "keywords": ["follow-up", "return visit", "recheck"],
  "severity": "medium"
}
```

**Q: What rule formats are supported?**
A: Supports JSON (`.json`) and YAML (`.yaml`/`.yml`) formats.

**Q: How to write custom DSL rules?**
A: Refer to `data/custom_rules.yaml`, supports `FIELD_EXISTS`, `CONTAINS`, `REGEX_MATCH` and other conditional expressions.

### Data Format

**Q: What formats are supported for medical record data?**
A: Supports CSV, Excel (`.xlsx`/`.xls`), and JSON formats. Required fields: `id`, `content` (medical record text).

**Q: How are medical record types identified?**
A: The system supports three methods:
1. Explicitly specified in `type` column in CSV/Excel
2. Automatically inferred from content keywords (configurable)
3. `record_types` mapping in rule configuration

### Batch Processing

**Q: How to process large amounts of data?**
A: Use `--input-dir` for batch processing, supports incremental mode (`.last_run.json` records processed medical records).

**Q: How to avoid API rate limiting?**
A: Use `--parallel` parameter to control concurrency (default 3), or use `--no-llm` mock mode.

---

## Output Example Screenshot Description

### HTML Report Preview

```
┌─────────────────────────────────────────────────────────┐
│  📊 Overview                                             │
├───────────────┬───────────────┬───────────────┬────────┤
│ Total Records │ Success       │ High Dev.     │ Avg Dev│
│    100        │      95       │      12       │ 68.5%  │
└───────────────┴───────────────┴───────────────┴────────┘

┌─────────────────────────────────────────────────────────┐
│  📈 Department Deviation Distribution                    │
│  ████████████████████                                   │
│  ████████████████                                       │
│  ██████████████                                         │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  ⚠️ High Deviation Record Details      [Expand]         │
│  ─────────────────────────────────────────────────────  │
│  MR023 | Admission | Deviation 91% ████████████████░░░  │
│  [Deviation]   "Patient complains of headache for 3d.."│
│  [Template]    "Patient c/o headache 3d, w/ nausea/vom"│
│  [Suggestion]  Add accompanying symptoms: nausea/vomit/fever│
└─────────────────────────────────────────────────────────┘
```

### CLI Colored Output

```
==================================================
Medical Record Quality Control Reverse Generation Report
==================================================

Total records: 100
  Success: 95
  Failed: 3
  Skipped: 2

Average deviation: 68.50%
High deviation records (≥70%): 12

High deviation records Top 10:
  1. [91m] MR023 (Admission Record)
  2. [87m] MR056 (Progress Note)
  3. [85m] MR012 (Surgery Record)
  ...
==================================================
```

---
