"""CLI 彩色摘要输出模块

在终端输出简洁的偏离报告摘要，支持 ANSI 颜色高亮。
"""

import sys
from typing import List, Dict, Any, Optional


class ConsoleReporter:
    """CLI 彩色摘要输出器"""

    # ANSI 颜色码
    RED = "\033[91m"
    YELLOW = "\033[93m"
    GREEN = "\033[92m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    MAGENTA = "\033[95m"
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    def __init__(self, quiet: bool = False):
        """初始化 ConsoleReporter

        Args:
            quiet: 静默模式，只输出关键数字
        """
        self.quiet = quiet

    def print_summary(
        self,
        comparison_results: List[Dict[str, Any]],
        threshold: float = 0.7
    ) -> None:
        """打印摘要报告

        Args:
            comparison_results: 处理结果列表
            threshold: 偏离度阈值
        """
        if self.quiet:
            self._print_quiet(comparison_results)
            return

        self._print_full(comparison_results, threshold)

    def _print_quiet(self, comparison_results: List[Dict[str, Any]]) -> None:
        """静默模式：只输出关键数字

        格式: completed/total avg_score
        """
        total = len(comparison_results)
        completed = sum(1 for r in comparison_results if r.get("status") == "completed")

        completed_results = [
            r for r in comparison_results
            if r.get("status") == "completed" and "overall_score" in r
        ]
        avg_score = (
            sum(r["overall_score"] for r in completed_results) / len(completed_results)
            if completed_results else 0.0
        )

        print(f"{completed}/{total} {avg_score:.2%}")

    def _print_full(
        self,
        comparison_results: List[Dict[str, Any]],
        threshold: float
    ) -> None:
        """完整模式：输出详细摘要"""
        # 计算基本统计
        total = len(comparison_results)
        completed = sum(1 for r in comparison_results if r.get("status") == "completed")
        failed = sum(1 for r in comparison_results if r.get("status") == "failed")
        skipped = sum(1 for r in comparison_results if r.get("status") == "skipped")

        # 计算高偏离度病历
        high_deviation = [
            r for r in comparison_results
            if r.get("status") == "completed" and r.get("overall_score", 0) >= threshold
        ]

        # 计算平均偏离度
        completed_results = [
            r for r in comparison_results
            if r.get("status") == "completed" and "overall_score" in r
        ]
        avg_score = (
            sum(r["overall_score"] for r in completed_results) / len(completed_results)
            if completed_results else 0.0
        )

        # 计算规则类型分布
        rule_distribution = self._compute_rule_distribution(comparison_results)

        # 打印报告头
        print()
        print(f"{self.BOLD}{'=' * 56}{self.RESET}")
        print(f"{self.BOLD}  病历质控反向生成对比报告{self.RESET}")
        print(f"{self.BOLD}{'=' * 56}{self.RESET}")
        print()

        # 总览统计
        print(f"{self.BOLD}【总览统计】{self.RESET}")
        print(f"  总病历数: {self.BOLD}{total}{self.RESET}")
        print(f"    {self.GREEN}成功{self.RESET}: {completed}  {self.RED}失败{self.RESET}: {failed}  {self.YELLOW}跳过{self.RESET}: {skipped}")
        print()

        # 偏离度统计
        print(f"{self.BOLD}【偏离度分析】{self.RESET}")
        print(f"  平均偏离度: {self._colorize_score(avg_score)} ({avg_score:.2%})")
        print(f"  高偏离病历 (≥{threshold:.0%}): {self._colorize_count(len(high_deviation), threshold)}")
        print()

        # 高偏离病历 Top 10
        if high_deviation:
            print(f"{self.BOLD}【高偏离病历 Top 10】{self.RESET}")
            sorted_devs = sorted(high_deviation, key=lambda x: x["overall_score"], reverse=True)[:10]
            for i, r in enumerate(sorted_devs, 1):
                score = r["overall_score"]
                record_id = r.get("record_id", "unknown")
                record_type = r.get("record_type", "未知类型")
                status_color = self._get_score_color(score)

                # 获取该病历关联的规则
                comparisons = r.get("comparisons", [])
                rule_ids = list(set(c.get("rule_id", "N/A") for c in comparisons if c.get("rule_id")))

                print(
                    f"  {i:2}. {status_color}[{score:.2%}]{self.RESET} "
                    f"{self.BOLD}{record_id}{self.RESET} "
                    f"({self.CYAN}{record_type}{self.RESET})"
                )

                # 显示缺失关键词（最多3个）
                all_missing = []
                for c in comparisons:
                    all_missing.extend(c.get("missing_keywords", []))
                unique_missing = list(set(all_missing))[:3]
                if unique_missing:
                    kw_display = " ".join(f"{self.RED}{kw}{self.RESET}" for kw in unique_missing)
                    print(f"      缺失: {kw_display}")

                if rule_ids:
                    rules_display = ", ".join(rule_ids)
                    print(f"      规则: {self.DIM}{rules_display}{self.RESET}")
            print()

        # 规则类型分布
        if rule_distribution:
            print(f"{self.BOLD}【规则类型分布】{self.RESET}")
            sorted_rules = sorted(rule_distribution.items(), key=lambda x: -x[1])
            for rule_desc, count in sorted_rules[:5]:
                bar = "█" * min(count, 20)
                rule_display = rule_desc[:30] + "..." if len(rule_desc) > 30 else rule_desc
                print(f"  {self.MAGENTA}{bar}{self.RESET} {count:3d}  {rule_display}")
            if len(sorted_rules) > 5:
                remaining = sum(count for _, count in sorted_rules[5:])
                print(f"  {self.DIM}... 还有 {remaining} 条规则未显示{self.RESET}")
            print()

        # 报告尾
        print(f"{self.BOLD}{'=' * 56}{self.RESET}")
        print(f"{self.DIM}  提示: 使用 --quiet 参数可只输出关键数字{self.RESET}")
        print(f"{self.DIM}  提示: 使用 --json 参数可导出完整 JSON 结果{self.RESET}")
        print()

    def _compute_rule_distribution(
        self,
        comparison_results: List[Dict[str, Any]]
    ) -> Dict[str, int]:
        """计算规则类型分布

        Args:
            comparison_results: 处理结果列表

        Returns:
            规则描述 -> 出现次数的字典
        """
        rule_count: Dict[str, int] = {}
        for r in comparison_results:
            if r.get("status") != "completed":
                continue
            for comp in r.get("comparisons", []):
                rule_desc = comp.get("rule_description", "未知规则")
                rule_count[rule_desc] = rule_count.get(rule_desc, 0) + 1
        return rule_count

    def _colorize_score(self, score: float) -> str:
        """根据分数返回颜色化的字符串

        Args:
            score: 偏离度分数 (0-1)

        Returns:
            颜色化的字符串
        """
        color = self._get_score_color(score)
        return f"{color}{score:.2%}{self.RESET}"

    def _get_score_color(self, score: float) -> str:
        """根据分数返回颜色

        Args:
            score: 偏离度分数 (0-1)

        Returns:
            ANSI 颜色码
        """
        if score >= 0.7:
            return self.RED
        elif score >= 0.4:
            return self.YELLOW
        else:
            return self.GREEN

    def _colorize_count(self, count: int, threshold: float = 0.7) -> str:
        """根据数量返回颜色（数量越多越红）

        Args:
            count: 数量
            threshold: 参考阈值

        Returns:
            颜色化的字符串
        """
        # 假设平均偏离病历占比约30%为正常
        if count >= 5:
            return f"{self.RED}{count}{self.RESET}"
        elif count >= 2:
            return f"{self.YELLOW}{count}{self.RESET}"
        else:
            return f"{self.GREEN}{count}{self.RESET}"


def print_summary(
    comparison_results: List[Dict[str, Any]],
    threshold: float = 0.7,
    quiet: bool = False
) -> None:
    """便捷函数：打印摘要报告

    Args:
        comparison_results: 处理结果列表
        threshold: 偏离度阈值
        quiet: 静默模式
    """
    reporter = ConsoleReporter(quiet=quiet)
    reporter.print_summary(comparison_results, threshold)


if __name__ == "__main__":
    # 测试代码
    import json
    from pathlib import Path

    # 尝试读取示例结果
    output_dir = Path(__file__).parent.parent.parent.parent / "output"
    result_files = list(output_dir.glob("comparison_results_*.json"))

    if result_files:
        latest_file = max(result_files, key=lambda p: p.stat().st_mtime)
        with open(latest_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        results = data.get("results", data)
        print(f"读取测试数据: {latest_file}")
        print()

        # 测试完整模式
        reporter = ConsoleReporter(quiet=False)
        reporter.print_summary(results, threshold=0.7)

        print("\n" + "-" * 40 + "\n")

        # 测试静默模式
        reporter_quiet = ConsoleReporter(quiet=True)
        reporter_quiet.print_summary(results, threshold=0.7)
    else:
        print("未找到测试数据文件")
        sys.exit(1)