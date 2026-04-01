"""JSON 结构化结果导出模块

将完整比较结果导出为 JSON 文件，便于第三方系统集成。
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class JSONExporter:
    """JSON 格式结果导出器"""

    def __init__(self, output_dir: str = "output/"):
        """初始化 JSONExporter

        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(
        self,
        comparison_results: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        include_metadata: bool = True
    ) -> str:
        """导出 JSON 格式结果

        Args:
            comparison_results: 处理结果列表
            output_path: 输出文件路径，若为 None 则自动生成
            include_metadata: 是否包含元数据（版本、导出时间等）

        Returns:
            导出文件路径
        """
        if output_path is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.output_dir / f"qc_results_{timestamp}.json"
        else:
            output_path = Path(output_path)

        # 构建导出数据结构
        export_data = self._build_export_structure(comparison_results, include_metadata)

        # 确保输出目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 写入文件
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        logger.info(f"JSON 结果已导出: {output_path}")
        return str(output_path)

    def _build_export_structure(
        self,
        comparison_results: List[Dict[str, Any]],
        include_metadata: bool
    ) -> Dict[str, Any]:
        """构建导出数据结构

        Args:
            comparison_results: 处理结果列表
            include_metadata: 是否包含元数据

        Returns:
            导出数据结构
        """
        # 计算汇总统计
        total = len(comparison_results)
        completed = sum(1 for r in comparison_results if r.get("status") == "completed")
        failed = sum(1 for r in comparison_results if r.get("status") == "failed")
        skipped = sum(1 for r in comparison_results if r.get("status") == "skipped")

        # 计算平均偏离度
        completed_results = [
            r for r in comparison_results
            if r.get("status") == "completed" and "overall_score" in r
        ]
        avg_score = (
            sum(r["overall_score"] for r in completed_results) / len(completed_results)
            if completed_results else 0.0
        )

        # 构建基础结构
        export_data: Dict[str, Any] = {
            "summary": {
                "total": total,
                "completed": completed,
                "failed": failed,
                "skipped": skipped,
                "average_deviation_score": round(avg_score, 4)
            },
            "records": []
        }

        # 添加元数据
        if include_metadata:
            from datetime import datetime
            export_data["metadata"] = {
                "export_time": datetime.now().isoformat(),
                "exporter": "EMR-QC-Contrast-Generator",
                "version": "1.0.0"
            }

        # 构建记录列表
        for result in comparison_results:
            record_entry = self._build_record_entry(result)
            export_data["records"].append(record_entry)

        return export_data

    def _build_record_entry(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """构建单条病历记录条目

        Args:
            result: 单条处理结果

        Returns:
            病历记录条目
        """
        record_id = result.get("record_id", "unknown")
        record_type = result.get("record_type", "未知类型")
        status = result.get("status", "unknown")
        overall_score = result.get("overall_score", 0.0)

        entry: Dict[str, Any] = {
            "id": record_id,
            "type": record_type,
            "status": status,
            "deviation_score": round(overall_score, 4) if status == "completed" else None
        }

        # 如果状态为 completed，添加偏离详情
        if status == "completed":
            deviations = self._build_deviations(result)
            if deviations:
                entry["deviations"] = deviations

            # 如果有解释建议
            if result.get("explanations"):
                entry["suggestions"] = [
                    {
                        "rule_id": exp.get("rule_id"),
                        "segment": exp.get("segment"),
                        "suggestion": exp.get("suggestion")
                    }
                    for exp in result.get("explanations", [])
                    if exp.get("suggestion")
                ]

        # 如果有错误信息
        if status == "failed" and result.get("error"):
            entry["error"] = result.get("error")

        # 如果被跳过，添加原因
        if status == "skipped" and result.get("reason"):
            entry["reason"] = result.get("reason")

        return entry

    def _build_deviations(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """构建偏离详情列表

        Args:
            result: 处理结果

        Returns:
            偏离详情列表
        """
        deviations = []
        comparisons = result.get("comparisons", [])

        for comp in comparisons:
            rule_id = comp.get("rule_id", "N/A")
            rule_desc = comp.get("rule_description", "")

            # 检查是否有偏离段落
            dev_segments = comp.get("deviation_segments", [])
            if dev_segments:
                for seg in dev_segments:
                    deviations.append({
                        "rule_id": rule_id,
                        "rule_description": rule_desc,
                        "segment": seg.get("real_text", ""),
                        "template_segment": seg.get("template_text", ""),
                        "segment_score": seg.get("segment_score", 0.0),
                        "deviation_type": seg.get("deviation_type", "semantic_deviation")
                    })
            else:
                # 如果没有偏离段落但 overall_score 较高，也记录
                if comp.get("overall_score", 0) >= 0.5:
                    deviations.append({
                        "rule_id": rule_id,
                        "rule_description": rule_desc,
                        "segment": None,
                        "template_segment": None,
                        "segment_score": comp.get("overall_score", 0),
                        "deviation_type": "overall_low_similarity"
                    })

        return deviations

    def export_summary_only(
        self,
        comparison_results: List[Dict[str, Any]],
        output_path: str
    ) -> str:
        """仅导出汇总数据（不含详细记录）

        Args:
            comparison_results: 处理结果列表
            output_path: 输出文件路径

        Returns:
            导出文件路径
        """
        total = len(comparison_results)
        completed = sum(1 for r in comparison_results if r.get("status") == "completed")
        failed = sum(1 for r in comparison_results if r.get("status") == "failed")
        skipped = sum(1 for r in comparison_results if r.get("status") == "skipped")

        completed_results = [
            r for r in comparison_results
            if r.get("status") == "completed" and "overall_score" in r
        ]
        avg_score = (
            sum(r["overall_score"] for r in completed_results) / len(completed_results)
            if completed_results else 0.0
        )

        export_data = {
            "summary": {
                "total": total,
                "completed": completed,
                "failed": failed,
                "skipped": skipped,
                "average_deviation_score": round(avg_score, 4)
            }
        }

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        logger.info(f"JSON 汇总已导出: {output_path}")
        return str(output_path)


def export_json_results(
    comparison_results: List[Dict[str, Any]],
    output_path: str
) -> str:
    """便捷函数：导出 JSON 格式结果

    Args:
        comparison_results: 处理结果列表
        output_path: 输出文件路径

    Returns:
        导出文件路径
    """
    exporter = JSONExporter(output_dir=str(Path(output_path).parent))
    return exporter.export(comparison_results, output_path)