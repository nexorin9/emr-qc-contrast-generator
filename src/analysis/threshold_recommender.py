"""偏离度阈值自动推荐模块

根据输入数据的偏离度分布，自动推荐合适的阈值。
使用百分位数（P25/P50/P75）作为推荐依据。
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple


class ThresholdRecommender:
    """偏离度阈值推荐器

    根据历史或当前数据的偏离度分布，自动计算推荐阈值。

    推荐策略：
    - P25（25%分位数）：宽松阈值，标记较少病历为高偏离
    - P50（50%分位数）：中等阈值，平衡灵敏度与特异度
    - P75（75%分位数）：严格阈值，只标记明显偏离的病历
    """

    def __init__(self):
        self._percentiles = [25, 50, 75]
        self._last_recommendation: Optional[Dict[str, Any]] = None

    def compute_recommended_threshold(
        self,
        deviation_scores: List[float],
        strategy: str = "balanced"
    ) -> float:
        """计算推荐阈值

        Args:
            deviation_scores: 偏离度分数列表（0-1，越高越偏离）
            strategy: 推荐策略
                - "lenient": 使用 P25，宽松策略
                - "balanced": 使用 P50，平衡策略（默认）
                - "strict": 使用 P75，严格策略

        Returns:
            推荐的阈值（0-1）
        """
        if not deviation_scores:
            return 0.7  # 默认阈值

        scores = np.array(deviation_scores)
        p_values = np.percentile(scores, self._percentiles)

        # 存储推荐详情
        self._last_recommendation = {
            "p25": float(p_values[0]),
            "p50": float(p_values[1]),
            "p75": float(p_values[2]),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "count": len(scores),
            "strategy": strategy
        }

        # 根据策略选择阈值
        if strategy == "lenient":
            return float(p_values[0])
        elif strategy == "balanced":
            return float(p_values[1])
        elif strategy == "strict":
            return float(p_values[2])
        else:
            return float(p_values[1])  # 默认平衡策略

    def get_recommendation_details(self) -> Optional[Dict[str, Any]]:
        """获取最近一次推荐的详细信息

        Returns:
            推荐详情字典，包含各百分位数和统计数据
        """
        return self._last_recommendation

    def get_threshold_with_percentile(
        self,
        deviation_scores: List[float],
        percentile: int
    ) -> float:
        """获取指定百分位数对应的阈值

        Args:
            deviation_scores: 偏离度分数列表
            percentile: 百分位数（0-100）

        Returns:
            指定百分位数对应的阈值
        """
        if not deviation_scores:
            return 0.7

        scores = np.array(deviation_scores)
        return float(np.percentile(scores, percentile))

    def get_distribution_summary(
        self,
        deviation_scores: List[float]
    ) -> Dict[str, Any]:
        """获取偏离度分布摘要

        Args:
            deviation_scores: 偏离度分数列表

        Returns:
            分布摘要信息
        """
        if not deviation_scores:
            return {}

        scores = np.array(deviation_scores)
        p_values = np.percentile(scores, self._percentiles)

        return {
            "count": len(scores),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "mean": float(scores.mean()),
            "median": float(np.median(scores)),
            "std": float(scores.std()),
            "p25": float(p_values[0]),
            "p50": float(p_values[1]),
            "p75": float(p_values[2]),
        }

    def format_recommendation_report(self) -> str:
        """格式化推荐报告，用于控制台输出

        Returns:
            格式化的报告字符串
        """
        if not self._last_recommendation:
            return "无推荐数据"

        r = self._last_recommendation
        strategy_names = {
            "lenient": "宽松（P25）",
            "balanced": "平衡（P50）",
            "strict": "严格（P75）"
        }

        report_lines = [
            "",
            "=" * 50,
            "阈值自动推荐报告",
            "=" * 50,
            f"样本数量:     {r['count']}",
            f"平均偏离度:  {r['mean']:.2%}",
            f"标准差:      {r['std']:.4f}",
            "",
            f"P25 (宽松):  {r['p25']:.2%}",
            f"P50 (平衡):  {r['p50']:.2%}",
            f"P75 (严格):  {r['p75']:.2%}",
            "",
            f"最小值:      {r['min']:.2%}",
            f"最大值:      {r['max']:.2%}",
            "",
            f"推荐策略:    {strategy_names.get(r['strategy'], r['strategy'])}",
            "=" * 50,
            ""
        ]

        return "\n".join(report_lines)

    @staticmethod
    def extract_scores_from_results(results: List[Dict[str, Any]]) -> List[float]:
        """从处理结果中提取偏离度分数

        Args:
            results: process_records 的返回结果

        Returns:
            偏离度分数列表
        """
        scores = []
        for r in results:
            if r.get("status") == "completed" and "overall_score" in r:
                scores.append(r["overall_score"])
        return scores

    @staticmethod
    def extract_comparison_scores(results: List[Dict[str, Any]]) -> List[float]:
        """从处理结果的详细比较中提取所有偏离度分数

        Args:
            results: process_records 的返回结果

        Returns:
            所有比较的偏离度分数列表（去重）
        """
        seen = set()
        scores = []

        for r in results:
            if r.get("status") == "completed":
                record_id = r.get("record_id")
                if record_id and record_id not in seen:
                    seen.add(record_id)
                    if "overall_score" in r:
                        scores.append(r["overall_score"])

        return scores


def auto_threshold(
    deviation_scores: List[float],
    strategy: str = "balanced"
) -> Tuple[float, Dict[str, Any]]:
    """便捷函数：计算推荐阈值

    Args:
        deviation_scores: 偏离度分数列表
        strategy: 推荐策略

    Returns:
        (推荐阈值, 推荐详情) 元组
    """
    recommender = ThresholdRecommender()
    threshold = recommender.compute_recommended_threshold(deviation_scores, strategy)
    details = recommender.get_recommendation_details()
    return threshold, details
