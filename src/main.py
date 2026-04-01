"""CLI 主入口：病历质控反向生成对比器

用法示例：
    python -m src.main --rules data/sample_rules.json --records data/sample_records.csv
    python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --output output/
    python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --no-llm
    python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --threshold 0.75
"""

import argparse
import logging
import os
import sys
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rules.rule_parser import RuleParser, Rule
from src.rules.rule_engine import RuleEngine
from src.data.medical_record_reader import read_records, MedicalRecord
from src.llm.client import LLMClient
from src.llm.template_generator import TemplateGenerator
from src.comparison.similarity_engine import SimilarityEngine, ComparisonResult
from src.comparison.deviation_explainer import DeviationExplainer, ExplanationResult
from src.reports.json_exporter import JSONExporter
from src.reports.html_reporter import HTMLReporter
from src.analysis.threshold_recommender import ThresholdRecommender

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="病历质控反向生成对比器 - 输入质控规则文本，LLM生成符合规则的「完美模板病历」，"
                    "然后对比真实病历与模板的语义偏离度，输出偏离段落标记、偏离原因解释和改进建议。",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # doctor 模式不需要这些参数，所以不设为 required
    parser.add_argument(
        "--rules", "-r",
        help="质控规则文件路径（支持 JSON/YAML 格式）"
    )

    parser.add_argument(
        "--records", "-i",
        help="病历数据文件路径（支持 CSV/Excel/JSON 格式）"
    )

    parser.add_argument(
        "--input-dir",
        help="病历数据目录路径（批量处理目录下所有 CSV/Excel/JSON 文件）"
    )

    parser.add_argument(
        "--output", "-o",
        default="output/",
        help="输出目录路径（默认为 output/）"
    )

    parser.add_argument(
        "--model", "-m",
        default=None,
        help="LLM 模型名称（如 gpt-4o-mini，覆盖 .env 配置）"
    )

    parser.add_argument(
        "--embedding-model", "-e",
        default=None,
        help="Embedding 模型名称（如 text-embedding-3-small，覆盖 .env 配置）"
    )

    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="使用 mock 模式，不调用真实 LLM API"
    )

    parser.add_argument(
        "--threshold", "-t",
        default="0.7",
        help="偏离度阈值（0-1，或 'auto' 由系统自动推荐，默认 0.7）"
    )

    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=None,
        help="限制处理的病历数量（用于测试）"
    )

    parser.add_argument(
        "--parallel", "-p",
        type=int,
        default=3,
        help="并发处理数量（默认 3）"
    )

    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="静默模式，只输出关键数字"
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="导出 JSON 格式结果"
    )

    parser.add_argument(
        "--doctor",
        action="store_true",
        help="运行环境诊断，检查配置是否正确"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="详细输出模式"
    )

    return parser.parse_args()


def check_environment() -> bool:
    """检查运行环境配置

    Returns:
        是否所有检查都通过
    """
    from dotenv import load_dotenv
    load_dotenv()

    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RESET = "\033[0m"
    BOLD = "\033[1m"

    def print_check(passed: bool, msg: str, fix_hint: str = ""):
        """打印带颜色的检查结果"""
        status = f"{GREEN}PASS{RESET}" if passed else f"{RED}FAIL{RESET}"
        print(f"[{status}] {msg}")
        if fix_hint:
            print(f"       {YELLOW}修复建议: {fix_hint}{RESET}")

    print()
    print(f"{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  病历质控反向生成对比器 - 环境诊断报告{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")
    print()

    all_passed = True

    # ========== 1. Python 版本 ==========
    py_passed = sys.version_info >= (3, 8)
    print_check(py_passed, f"Python 版本: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                "请使用 Python 3.8 或更高版本" if not py_passed else "")
    if not py_passed:
        all_passed = False

    # ========== 2. 依赖包检查 ==========
    print()
    print(f"{BOLD}依赖包检查:{RESET}")
    # 包名到 import 名的映射（有些包名与 import 名不同）
    package_import_map = {
        "openai": "openai",
        "pandas": "pandas",
        "openpyxl": "openpyxl",
        "jinja2": "jinja2",
        "pyyaml": "yaml",  # pyyaml 包提供 yaml 模块
        "python-dotenv": "dotenv",  # python-dotenv 包提供 dotenv 模块
        "scikit-learn": "sklearn",  # scikit-learn 包提供 sklearn 模块
        "numpy": "numpy",
        "tqdm": "tqdm",
        "tiktoken": "tiktoken",
    }
    required_packages = [
        ("openai", "OpenAI SDK"),
        ("pandas", "数据处理"),
        ("openpyxl", "Excel 支持"),
        ("jinja2", "模板引擎"),
        ("pyyaml", "YAML 解析"),
        ("python-dotenv", "环境变量"),
        ("scikit-learn", "机器学习"),
        ("numpy", "数值计算"),
        ("tqdm", "进度条"),
    ]
    for pkg, desc in required_packages:
        import_name = package_import_map.get(pkg, pkg.replace("-", "_"))
        try:
            __import__(import_name)
            print_check(True, f"{pkg} ({desc})")
        except ImportError:
            print_check(False, f"{pkg} ({desc})", f"pip install {pkg}")
            all_passed = False

    # ========== 3. API Key 检查 ==========
    print()
    print(f"{BOLD}API 配置检查:{RESET}")
    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    if api_key and api_key != "sk-your-key-here":
        print_check(True, f"OPENAI_API_KEY 已配置 (长度: {len(api_key)})")

        # API Key 有效性测试
        print()
        print(f"{BOLD}  API 连接测试:{RESET}")
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=base_url if base_url else None)
            # 发送简单 ping 请求测试 key 是否有效
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5
            )
            print_check(True, "API Key 有效性测试通过", "")
        except Exception as e:
            error_msg = str(e)
            if "Incorrect API key" in error_msg or "invalid_api_key" in error_msg:
                print_check(False, "API Key 无效或已过期", "请检查 OPENAI_API_KEY 是否正确，或前往 https://platform.openai.com 获取新 key")
                all_passed = False
            elif "connection" in error_msg.lower() or "timeout" in error_msg.lower():
                print_check(False, f"API 连接失败: {error_msg[:80]}", "请检查网络连接或 OPENAI_BASE_URL 配置是否正确")
                all_passed = False
            else:
                print_check(False, f"API 测试失败: {error_msg[:80]}", "请检查 API 配置")
                all_passed = False
    else:
        print_check(False, "OPENAI_API_KEY 未配置或为占位符", "请在 .env 文件中设置有效的 OPENAI_API_KEY，或使用 --no-llm 运行 mock 模式")
        all_passed = False

    # ========== 4. 环境变量信息 ==========
    print()
    print(f"{BOLD}配置信息:{RESET}")
    model = os.getenv("MODEL", "")
    embedding_model = os.getenv("EMBEDDING_MODEL", "")
    print(f"  OPENAI_BASE_URL: {base_url or 'https://api.openai.com/v1 (默认)'}")
    print(f"  MODEL: {model or 'gpt-4o-mini (默认)'}")
    print(f"  EMBEDDING_MODEL: {embedding_model or 'text-embedding-3-small (默认)'}")

    # ========== 5. 目录权限检查 ==========
    print()
    print(f"{BOLD}目录权限检查:{RESET}")
    # 检查项目目录
    project_dir = Path(__file__).parent.parent
    output_dir = project_dir / "output"
    data_dir = project_dir / "data"

    dirs_to_check = [
        (project_dir, "项目根目录"),
        (output_dir, "输出目录 (output/)"),
        (data_dir, "数据目录 (data/)"),
    ]

    for dir_path, desc in dirs_to_check:
        if dir_path.exists():
            is_writable = os.access(dir_path, os.W_OK)
            print_check(is_writable, f"{desc}: {dir_path}", "请检查目录权限" if not is_writable else "")
            if not is_writable:
                all_passed = False
        else:
            # 目录不存在，尝试创建
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
                print_check(True, f"{desc} (自动创建): {dir_path}")
            except Exception as e:
                print_check(False, f"{desc}: {dir_path}", f"无法创建目录: {e}")
                all_passed = False

    # ========== 6. 示例数据检查 ==========
    print()
    print(f"{BOLD}示例数据检查:{RESET}")
    sample_rules = project_dir / "data" / "sample_rules.json"
    sample_records = project_dir / "data" / "sample_records.csv"

    if sample_rules.exists():
        print_check(True, f"示例规则文件存在: {sample_rules.name}")
    else:
        print_check(False, f"示例规则文件不存在: sample_rules.json", "请确保 data/sample_rules.json 存在")

    if sample_records.exists():
        print_check(True, f"示例病历文件存在: {sample_records.name}")
    else:
        print_check(False, f"示例病历文件不存在: sample_records.csv", "请确保 data/sample_records.csv 存在")

    # ========== 总结 ==========
    print()
    print(f"{BOLD}{'='*60}{RESET}")
    if all_passed:
        print(f"{GREEN}{BOLD}环境检查完成，所有检查均已通过！{RESET}")
    else:
        print(f"{YELLOW}{BOLD}环境检查完成，存在需要修复的问题。{RESET}")
        print(f"{YELLOW}请根据上述建议修复问题后重新运行。{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")
    print()

    # 打印使用建议
    if not api_key or api_key == "sk-your-key-here":
        print(f"{BOLD}快速开始 (mock 模式，无需 API key):{RESET}")
        print(f"  python -m src.main --rules data/sample_rules.json --records data/sample_records.csv --no-llm")
        print()

    return all_passed


def load_rules(rules_path: str) -> List[Rule]:
    """加载质控规则

    Args:
        rules_path: 规则文件路径

    Returns:
        规则列表
    """
    path = Path(rules_path)
    suffix = path.suffix.lower()

    logger.info(f"加载质控规则: {rules_path}")

    if suffix == ".json":
        rules = RuleParser.from_json(rules_path)
    elif suffix in [".yaml", ".yml"]:
        rules = RuleParser.from_yaml(rules_path)
    else:
        raise ValueError(f"不支持的规则文件格式: {suffix}，支持的格式: .json, .yaml, .yml")

    logger.info(f"成功加载 {len(rules)} 条规则")
    return rules


def load_records(records_path: str) -> List[MedicalRecord]:
    """加载病历数据

    Args:
        records_path: 病历文件路径

    Returns:
        病历列表
    """
    logger.info(f"加载病历数据: {records_path}")
    records = read_records(records_path)
    logger.info(f"成功加载 {len(records)} 条病历")
    return records


def load_records_from_dir(input_dir: str) -> List[MedicalRecord]:
    """从目录批量加载病历数据

    Args:
        input_dir: 病历数据目录路径

    Returns:
        所有文件的病历列表
    """
    dir_path = Path(input_dir)
    if not dir_path.exists() or not dir_path.is_dir():
        raise ValueError(f"目录不存在或不是有效目录: {input_dir}")

    supported_extensions = {".csv", ".xlsx", ".xls", ".json"}
    all_records = []

    # 查找所有支持的文件
    files = []
    for ext in supported_extensions:
        files.extend(dir_path.glob(f"*{ext}"))
        files.extend(dir_path.glob(f"*{ext.upper()}"))

    if not files:
        raise ValueError(f"目录中没有找到支持的病历文件: {input_dir} (支持 .csv, .xlsx, .xls, .json)")

    logger.info(f"在目录 {input_dir} 中找到 {len(files)} 个文件")

    for file_path in sorted(files):
        try:
            logger.info(f"加载文件: {file_path.name}")
            records = read_records(str(file_path))
            all_records.extend(records)
            logger.info(f"  - 成功加载 {len(records)} 条病历")
        except Exception as e:
            logger.warning(f"  - 加载文件失败 {file_path.name}: {e}")

    logger.info(f"共加载 {len(all_records)} 条病历")
    return all_records


def get_last_run_ids(last_run_path: Path) -> set:
    """获取上次运行的病历 ID 集合（用于增量模式）

    Args:
        last_run_path: .last_run.json 文件路径

    Returns:
        已处理病历 ID 集合
    """
    if not last_run_path.exists():
        return set()

    try:
        import json
        with open(last_run_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # 从结果中提取 record_id
            processed_ids = set()
            for record in data.get("results", []):
                if "record_id" in record:
                    processed_ids.add(record["record_id"])
            logger.info(f"增量模式: 发现 {len(processed_ids)} 条已处理记录")
            return processed_ids
    except Exception as e:
        logger.warning(f"读取增量状态文件失败: {e}")
        return set()


def save_last_run(output_dir: Path, results: List[Dict[str, Any]]) -> None:
    """保存当前运行状态（用于增量模式）

    Args:
        output_dir: 输出目录
        results: 处理结果
    """
    import json
    last_run_path = output_dir / ".last_run.json"

    data = {
        "results": results
    }

    with open(last_run_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.debug(f"增量状态已保存: {last_run_path}")


def process_records(
    records: List[MedicalRecord],
    rule_engine: RuleEngine,
    template_generator: TemplateGenerator,
    similarity_engine: SimilarityEngine,
    deviation_explainer: DeviationExplainer,
    threshold: float,
    use_llm: bool,
    limit: Optional[int] = None,
    show_progress: bool = True,
    output_dir: Optional[Path] = None,
    enable_streaming: bool = True
) -> List[Dict[str, Any]]:
    """处理病历列表

    Args:
        records: 病历列表
        rule_engine: 规则引擎
        template_generator: 模板生成器
        similarity_engine: 相似度引擎
        deviation_explainer: 偏离解释器
        threshold: 偏离度阈值
        use_llm: 是否使用 LLM
        limit: 处理数量限制
        show_progress: 是否显示进度条
        output_dir: 输出目录（用于流式写入）
        enable_streaming: 是否启用流式写入

    Returns:
        处理结果列表
    """
    if limit:
        records = records[:limit]

    total = len(records)
    results = []

    # 流式写入时的输出文件
    streaming_output_file = None
    processing_state_file = None

    if enable_streaming and output_dir:
        streaming_output_file = output_dir / f"results_streaming_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        processing_state_file = output_dir / ".processing_in_progress.json"
        logger.info(f"流式写入已启用: {streaming_output_file}")

    # 初始化处理状态文件
    if processing_state_file:
        _save_processing_state(processing_state_file, {
            "total": total,
            "processed": 0,
            "completed": 0,
            "failed": 0,
            "skipped": 0,
            "start_time": datetime.now().isoformat(),
            "status": "running"
        })

    # 进度条
    if show_progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(records, desc="处理病历", unit="条")
        except ImportError:
            iterator = records
            logger.warning("tqdm 未安装，不显示进度条")
    else:
        iterator = records

    for i, record in enumerate(iterator):
        try:
            result = process_single_record(
                record=record,
                rule_engine=rule_engine,
                template_generator=template_generator,
                similarity_engine=similarity_engine,
                deviation_explainer=deviation_explainer,
                threshold=threshold,
                use_llm=use_llm
            )
            results.append(result)

            # 流式写入每条结果
            if enable_streaming and streaming_output_file:
                _write_streaming_result(streaming_output_file, result)

            # 更新处理状态
            if processing_state_file:
                state = _load_processing_state(processing_state_file)
                state["processed"] = i + 1
                if result.get("status") == "completed":
                    state["completed"] += 1
                elif result.get("status") == "failed":
                    state["failed"] += 1
                elif result.get("status") == "skipped":
                    state["skipped"] += 1
                _save_processing_state(processing_state_file, state)

            # 定期保存 embedding 缓存
            if (i + 1) % 10 == 0 and hasattr(similarity_engine, '_save_cache_to_disk'):
                similarity_engine._save_cache_to_disk()

        except Exception as e:
            logger.error(f"处理病历 {record.id} 时出错: {e}")
            error_result = {
                "record_id": record.id,
                "record_type": record.record_type,
                "error": str(e),
                "status": "failed"
            }
            results.append(error_result)

            # 流式写入错误结果
            if enable_streaming and streaming_output_file:
                _write_streaming_result(streaming_output_file, error_result)

            if processing_state_file:
                state = _load_processing_state(processing_state_file)
                state["processed"] = i + 1
                state["failed"] += 1
                _save_processing_state(processing_state_file, state)

    # 完成处理，保存最终缓存并更新状态
    if hasattr(similarity_engine, '_save_cache_to_disk'):
        similarity_engine._save_cache_to_disk()

    if processing_state_file:
        state = _load_processing_state(processing_state_file)
        state["status"] = "completed"
        state["end_time"] = datetime.now().isoformat()
        _save_processing_state(processing_state_file, state)

    return results


def _save_processing_state(state_file: Path, state: Dict[str, Any]) -> None:
    """保存处理状态到文件

    Args:
        state_file: 状态文件路径
        state: 状态字典
    """
    try:
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"保存处理状态失败: {e}")


def _load_processing_state(state_file: Path) -> Dict[str, Any]:
    """加载处理状态文件

    Args:
        state_file: 状态文件路径

    Returns:
        状态字典
    """
    try:
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"加载处理状态失败: {e}")

    return {}


def _write_streaming_result(output_file: Path, result: Dict[str, Any]) -> None:
    """流式写入单条结果到 JSONL 文件

    Args:
        output_file: 输出文件路径
        result: 单条处理结果
    """
    try:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.warning(f"流式写入失败: {e}")


def process_single_record(
    record: MedicalRecord,
    rule_engine: RuleEngine,
    template_generator: TemplateGenerator,
    similarity_engine: SimilarityEngine,
    deviation_explainer: DeviationExplainer,
    threshold: float,
    use_llm: bool
) -> Dict[str, Any]:
    """处理单条病历

    Args:
        record: 病历对象
        rule_engine: 规则引擎
        template_generator: 模板生成器
        similarity_engine: 相似度引擎
        deviation_explainer: 偏离解释器
        threshold: 偏离度阈值
        use_llm: 是否使用 LLM

    Returns:
        处理结果字典
    """
    # 获取适用的规则
    record_type = record.inferred_type or record.record_type
    applicable_rules = rule_engine.get_applicable_rules(record_type)

    if not applicable_rules:
        logger.debug(f"病历 {record.id} 没有适用的规则")
        return {
            "record_id": record.id,
            "record_type": record_type,
            "status": "skipped",
            "reason": "没有适用的规则"
        }

    comparisons = []
    explanations = []

    for rule in applicable_rules:
        # 生成模板病历
        template = template_generator.generate_template(rule, record_type)

        # 计算相似度
        comparison = similarity_engine.compare(
            record_id=record.id,
            record_type=record_type,
            real_text=record.content,
            template_text=template,
            rule_keywords=rule.keywords,
            rule_id=rule.id,
            rule_description=rule.description,
            deviation_threshold=threshold
        )
        comparisons.append(comparison)

        # 如果有偏离段落，生成解释
        if comparison.deviation_segments and use_llm:
            for seg in comparison.deviation_segments:
                explanation = deviation_explainer.explain_deviation(
                    real_segment=seg.real_text,
                    template_segment=seg.template_text,
                    rule_description=rule.description,
                    segment_start=seg.start_pos,
                    segment_end=seg.end_pos
                )
                explanations.append(explanation)

    # 汇总结果
    overall_score = sum(c.overall_score for c in comparisons) / len(comparisons) if comparisons else 0.0

    return {
        "record_id": record.id,
        "record_type": record_type,
        "status": "completed",
        "overall_score": overall_score,
        "comparisons": [c.to_dict() for c in comparisons],
        "explanations": [e.to_dict() for e in explanations] if explanations else [],
        "template_generated": template if 'template' in locals() else None
    }


def print_summary(results: List[Dict[str, Any]], threshold: float, quiet: bool = False) -> None:
    """打印摘要报告

    Args:
        results: 处理结果列表
        threshold: 偏离度阈值
        quiet: 静默模式
    """
    total = len(results)
    completed = sum(1 for r in results if r.get("status") == "completed")
    failed = sum(1 for r in results if r.get("status") == "failed")
    skipped = sum(1 for r in results if r.get("status") == "skipped")

    # 计算高偏离度病历
    high_deviation = [
        r for r in results
        if r.get("status") == "completed" and r.get("overall_score", 0) >= threshold
    ]

    # 计算平均偏离度
    completed_results = [r for r in results if r.get("status") == "completed" and "overall_score" in r]
    avg_score = sum(r["overall_score"] for r in completed_results) / len(completed_results) if completed_results else 0.0

    if quiet:
        # 静默模式：只输出关键数字
        print(f"{completed}/{total} {avg_score:.2%}")
        return

    # 彩色输出
    RED = "\033[91m"
    YELLOW = "\033[93m"
    GREEN = "\033[92m"
    RESET = "\033[0m"
    BOLD = "\033[1m"

    print()
    print(f"{BOLD}{'=' * 50}{RESET}")
    print(f"{BOLD}病历质控反向生成对比报告{RESET}")
    print(f"{BOLD}{'=' * 50}{RESET}")
    print()

    print(f"总病历数: {total}")
    print(f"  {GREEN}成功{RESET}: {completed}")
    print(f"  {RED}失败{RESET}: {failed}")
    print(f"  {YELLOW}跳过{RESET}: {skipped}")
    print()

    print(f"平均偏离度: {avg_score:.2%}")
    print(f"高偏离度病历 (≥{threshold:.0%}): {len(high_deviation)}")
    print()

    if high_deviation:
        print(f"{BOLD}高偏离度病历 Top 10:{RESET}")
        sorted_devs = sorted(high_deviation, key=lambda x: x["overall_score"], reverse=True)[:10]
        for i, r in enumerate(sorted_devs, 1):
            score = r["overall_score"]
            if score >= 0.7:
                color = RED
            elif score >= 0.5:
                color = YELLOW
            else:
                color = GREEN

            print(f"  {i}. [{color}{score:.2%}{RESET}] {r['record_id']} ({r['record_type']})")

    print()
    print(f"{BOLD}{'=' * 50}{RESET}")


def export_json(results: List[Dict[str, Any]], output_path: str) -> None:
    """导出 JSON 格式结果

    Args:
        results: 处理结果列表
        output_path: 输出文件路径
    """
    import json

    # 转换为可 JSON 序列化的格式
    export_data = {
        "summary": {
            "total": len(results),
            "completed": sum(1 for r in results if r.get("status") == "completed"),
            "failed": sum(1 for r in results if r.get("status") == "failed"),
            "skipped": sum(1 for r in results if r.get("status") == "skipped"),
        },
        "records": results
    }

    # 确保输出目录存在
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)

    logger.info(f"JSON 结果已导出: {output_path}")


def main() -> int:
    """主入口函数"""
    args = parse_args()

    # 设置日志级别
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # 诊断模式（不需要其他参数）
    if args.doctor:
        check_environment()
        return 0

    # 验证必需参数
    if not args.rules:
        logger.error("错误: --rules 参数是必需的（除非使用 --doctor）")
        return 1

    if not args.records and not args.input_dir:
        logger.error("错误: --records 或 --input-dir 参数至少需要指定一个（除非使用 --doctor）")
        return 1

    try:
        # 1. 加载质控规则
        rules = load_rules(args.rules)
        rule_engine = RuleEngine(rules)

        # 2. 加载病历数据
        if args.input_dir:
            records = load_records_from_dir(args.input_dir)
        else:
            records = load_records(args.records)

        # 3. 增量模式：获取已处理记录 ID 列表
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        last_run_path = output_dir / ".last_run.json"
        processed_ids = get_last_run_ids(last_run_path)

        # 4. 如果是增量模式且有已处理记录，则跳过
        if processed_ids:
            original_count = len(records)
            records = [r for r in records if r.id not in processed_ids]
            skipped_count = original_count - len(records)
            if skipped_count > 0:
                logger.info(f"增量模式: 跳过 {skipped_count} 条已处理的记录")

        # 5. 初始化组件
        llm_client = LLMClient(model=args.model) if not args.no_llm else None
        if args.no_llm:
            logger.info("使用 mock 模式，不调用真实 LLM API")

        template_generator = TemplateGenerator(client=llm_client) if llm_client else TemplateGenerator(client=LLMClient())
        similarity_engine = SimilarityEngine(
            api_key=llm_client.api_key if llm_client else None,
            embedding_model=args.embedding_model,
            cache_dir=str(output_dir / ".cache")  # 使用 output 目录下的缓存
        )
        deviation_explainer = DeviationExplainer(llm_client=llm_client) if llm_client else DeviationExplainer()

        # 6. 处理病历
        logger.info("开始处理病历...")

        # 处理阈值参数
        threshold_value = args.threshold
        threshold_recommender = ThresholdRecommender()
        auto_threshold_value = None

        if str(threshold_value).lower() == "auto":
            # 自动阈值模式：先处理样本计算阈值，再全量处理
            logger.info("使用自动阈值模式，正在分析数据分布...")

            # 先用默认阈值处理少量样本估算阈值
            sample_size = min(10, len(records)) if args.limit is None else min(5, args.limit)
            sample_results = process_records(
                records=records,
                rule_engine=rule_engine,
                template_generator=template_generator,
                similarity_engine=similarity_engine,
                deviation_explainer=deviation_explainer,
                threshold=0.7,
                use_llm=not args.no_llm,
                limit=sample_size,
                show_progress=False,  # 不显示进度
                output_dir=output_dir,
                enable_streaming=False  # 样本处理不启用流式写入
            )

            # 从样本结果提取分数计算推荐阈值
            sample_scores = threshold_recommender.extract_comparison_scores(sample_results)
            if sample_scores:
                auto_threshold_value = threshold_recommender.compute_recommended_threshold(sample_scores, "balanced")
                logger.info(f"自动计算阈值: {auto_threshold_value:.4f}")
                print(threshold_recommender.format_recommendation_report())
            else:
                auto_threshold_value = 0.7
                logger.warning("无法从样本计算阈值，使用默认值 0.7")

            # 用计算出的阈值处理全部数据
            threshold_float = auto_threshold_value
        else:
            threshold_float = float(threshold_value)

        # 处理病历
        results = process_records(
            records=records,
            rule_engine=rule_engine,
            template_generator=template_generator,
            similarity_engine=similarity_engine,
            deviation_explainer=deviation_explainer,
            threshold=threshold_float,
            use_llm=not args.no_llm,
            limit=args.limit,
            show_progress=not args.quiet,
            output_dir=output_dir,
            enable_streaming=True
        )

        # 如果是自动阈值模式，显示推荐详情
        if auto_threshold_value is not None:
            all_scores = threshold_recommender.extract_comparison_scores(results)
            if all_scores:
                final_recommender = ThresholdRecommender()
                final_recommender.compute_recommended_threshold(all_scores, "balanced")
                print(final_recommender.format_recommendation_report())

        # 5. 打印摘要
        display_threshold = auto_threshold_value if auto_threshold_value is not None else threshold_float
        print_summary(results, display_threshold, args.quiet)

        # 6. 导出 JSON
        if args.json:
            json_exporter = JSONExporter(output_dir=args.output)
            json_exporter.export(results)

        # 7. 保存结果到 output 目录
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 每次运行生成带时间戳的结果文件
        import json
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = output_dir / f"comparison_results_{timestamp}.json"

        with open(result_file, "w", encoding="utf-8") as f:
            json.dump({
                "summary": {
                    "total": len(results),
                    "completed": sum(1 for r in results if r.get("status") == "completed"),
                    "failed": sum(1 for r in results if r.get("status") == "failed"),
                },
                "results": results
            }, f, ensure_ascii=False, indent=2)

        logger.info(f"结果已保存: {result_file}")

        # 8. 保存增量状态（用于后续跳过已处理记录）
        save_last_run(output_dir, results)

        # 9. 生成 HTML 报告
        try:
            html_reporter = HTMLReporter()
            html_output_path = str(output_dir / "report.html")
            html_reporter.generate_report(
                comparison_results=results,
                output_path=html_output_path,
                threshold=display_threshold
            )
            logger.info(f"HTML 报告已生成: {html_output_path}")
        except Exception as e:
            logger.warning(f"生成 HTML 报告失败: {e}")

        logger.info("处理完成！")
        return 0

    except FileNotFoundError as e:
        logger.error(f"文件不存在: {e}")
        return 1
    except ValueError as e:
        logger.error(f"数据格式错误: {e}")
        return 1
    except Exception as e:
        logger.error(f"处理过程中发生错误: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())