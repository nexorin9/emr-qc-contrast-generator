"""HTML 报告生成器

使用 Jinja2 模板生成可视化 HTML 报告，
含偏离概览、科室/病历类型分布、偏离段落详情。
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

from jinja2 import Environment, FileSystemLoader, select_autoescape, TemplateNotFound

logger = logging.getLogger(__name__)


@dataclass
class ReportSummary:
    """报告摘要数据"""
    total_records: int
    high_deviation_count: int      # 高偏离病历数（偏离度 > 0.7）
    medium_deviation_count: int    # 中偏离病历数（0.4 < 偏离度 <= 0.7）
    low_deviation_count: int       # 低偏离病历数（偏离度 <= 0.4）
    avg_deviation_score: float     # 平均偏离度
    generated_at: str               # 生成时间
    threshold: float               # 使用的偏离度阈值

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_records": self.total_records,
            "high_deviation_count": self.high_deviation_count,
            "medium_deviation_count": self.medium_deviation_count,
            "low_deviation_count": self.low_deviation_count,
            "avg_deviation_score": round(self.avg_deviation_score, 4),
            "generated_at": self.generated_at,
            "threshold": self.threshold
        }


@dataclass
class RecordDeviation:
    """病历偏离详情"""
    record_id: str
    record_type: str
    deviation_score: float
    vector_similarity: float
    keyword_score: float
    rule_id: Optional[str]
    rule_description: Optional[str]
    deviation_segments: List[Dict[str, Any]]
    explanations: List[Dict[str, Any]]
    severity: str  # high / medium / low

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "record_type": self.record_type,
            "deviation_score": round(self.deviation_score, 4),
            "vector_similarity": round(self.vector_similarity, 4),
            "keyword_score": round(self.keyword_score, 4),
            "rule_id": self.rule_id,
            "rule_description": self.rule_description,
            "deviation_segments": self.deviation_segments,
            "explanations": self.explanations,
            "severity": self.severity
        }


class HTMLReporter:
    """HTML 报告生成器"""

    def __init__(self, template_dir: Optional[str] = None):
        """初始化 HTML 报告生成器

        Args:
            template_dir: 模板目录路径（默认为 src/reports/templates/）
        """
        if template_dir is None:
            # 默认使用相对于 src/reports 的 templates 目录
            template_dir = str(Path(__file__).parent / "templates")

        self._template_dir = template_dir
        self._env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=select_autoescape(['html', 'xml'])
        )

    def generate_report(
        self,
        comparison_results: List[Dict[str, Any]],
        output_path: str,
        threshold: float = 0.7,
        explanations: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """生成 HTML 报告

        Args:
            comparison_results: 比较结果列表
            output_path: 输出文件路径
            threshold: 偏离度阈值
            explanations: 偏离解释列表（可选）

        Returns:
            生成的报告文件路径
        """
        # 构建解释结果映射
        explanation_map: Dict[str, List[Dict[str, Any]]] = {}
        if explanations:
            for exp in explanations:
                record_id = exp.get("record_id", "")
                if record_id not in explanation_map:
                    explanation_map[record_id] = []
                explanation_map[record_id].append(exp)

        # 解析比较结果，构建报告数据
        records = self._build_record_deviations(comparison_results, explanation_map)

        # 计算摘要统计
        summary = self._compute_summary(comparison_results, threshold)

        # 计算分布数据
        type_distribution = self._compute_type_distribution(comparison_results)
        severity_distribution = self._compute_severity_distribution(comparison_results, threshold)
        score_histogram = self._compute_score_histogram(comparison_results)

        # 渲染模板
        template = self._get_template()
        html_content = template.render(
            summary=summary.to_dict(),
            records=[r.to_dict() for r in records],
            type_distribution=type_distribution,
            severity_distribution=severity_distribution,
            score_histogram=score_histogram,
            threshold=threshold,
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        # 写入文件
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path_obj, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"HTML 报告已生成: {output_path}")
        return str(output_path)

    def _get_template(self):
        """获取 Jinja2 模板"""
        try:
            return self._env.get_template("report.html")
        except TemplateNotFound:
            logger.warning("模板文件未找到，使用内置模板")
            return self._get_embedded_template()

    def _get_embedded_template(self):
        """获取内置模板（当模板文件不存在时）"""
        from jinja2 import Template
        return Template(self._EMBEDDED_HTML_TEMPLATE)

    def _build_record_deviations(
        self,
        comparison_results: List[Dict[str, Any]],
        explanation_map: Dict[str, List[Dict[str, Any]]]
    ) -> List[RecordDeviation]:
        """构建病历偏离详情列表"""
        records = []

        for comp in comparison_results:
            record_id = comp.get("record_id", "unknown")
            deviation_score = comp.get("overall_score", 0.0)

            # 确定严重级别
            if deviation_score > 0.7:
                severity = "high"
            elif deviation_score > 0.4:
                severity = "medium"
            else:
                severity = "low"

            # 获取该病历的解释
            explanations = explanation_map.get(record_id, [])
            all_explanations = []
            for exp in explanations:
                all_explanations.extend(exp.get("explanations", []))

            records.append(RecordDeviation(
                record_id=record_id,
                record_type=comp.get("record_type", "未知类型"),
                deviation_score=deviation_score,
                vector_similarity=comp.get("vector_similarity", 0.0),
                keyword_score=comp.get("keyword_score", 0.0),
                rule_id=comp.get("rule_id"),
                rule_description=comp.get("rule_description"),
                deviation_segments=comp.get("deviation_segments", []),
                explanations=all_explanations,
                severity=severity
            ))

        # 按偏离度降序排序
        records.sort(key=lambda x: -x.deviation_score)
        return records

    def _compute_summary(
        self,
        comparison_results: List[Dict[str, Any]],
        threshold: float
    ) -> ReportSummary:
        """计算报告摘要"""
        total = len(comparison_results)
        if total == 0:
            return ReportSummary(
                total_records=0,
                high_deviation_count=0,
                medium_deviation_count=0,
                low_deviation_count=0,
                avg_deviation_score=0.0,
                generated_at=datetime.now().isoformat(),
                threshold=threshold
            )

        high_count = 0
        medium_count = 0
        low_count = 0
        total_score = 0.0

        for comp in comparison_results:
            score = comp.get("overall_score", 0.0)
            total_score += score
            if score > 0.7:
                high_count += 1
            elif score > 0.4:
                medium_count += 1
            else:
                low_count += 1

        return ReportSummary(
            total_records=total,
            high_deviation_count=high_count,
            medium_deviation_count=medium_count,
            low_deviation_count=low_count,
            avg_deviation_score=total_score / total,
            generated_at=datetime.now().isoformat(),
            threshold=threshold
        )

    def _compute_type_distribution(
        self,
        comparison_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """计算病历类型分布"""
        type_count: Dict[str, int] = {}
        for comp in comparison_results:
            record_type = comp.get("record_type", "未知类型")
            type_count[record_type] = type_count.get(record_type, 0) + 1

        return [
            {"type": t, "count": c}
            for t, c in sorted(type_count.items(), key=lambda x: -x[1])
        ]

    def _compute_severity_distribution(
        self,
        comparison_results: List[Dict[str, Any]],
        threshold: float
    ) -> Dict[str, int]:
        """计算严重级别分布"""
        distribution = {"high": 0, "medium": 0, "low": 0}
        for comp in comparison_results:
            score = comp.get("overall_score", 0.0)
            if score > 0.7:
                distribution["high"] += 1
            elif score > 0.4:
                distribution["medium"] += 1
            else:
                distribution["low"] += 1
        return distribution

    def _compute_score_histogram(
        self,
        comparison_results: List[Dict[str, Any]],
        bins: int = 10
    ) -> List[Dict[str, Any]]:
        """计算偏离度直方图数据"""
        if not comparison_results:
            return []

        scores = [comp.get("overall_score", 0.0) for comp in comparison_results]
        min_score = min(scores)
        max_score = max(scores)

        if max_score - min_score < 0.01:
            # 所有分数相近，合并到一个桶
            return [{"range": f"{min_score:.2f}-{max_score:.2f}", "count": len(scores)}]

        bin_width = (max_score - min_score) / bins
        histogram = []

        for i in range(bins):
            bin_start = min_score + i * bin_width
            bin_end = bin_start + bin_width
            count = sum(1 for s in scores if bin_start <= s < bin_end or (i == bins - 1 and s == max_score))
            histogram.append({
                "range": f"{bin_start:.2f}-{bin_end:.2f}",
                "count": count
            })

        return histogram

    # 内置 HTML 模板（当模板文件不存在时使用）
    _EMBEDDED_HTML_TEMPLATE = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>病历质控偏离报告</title>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: #f5f7fa;
            color: #333;
            line-height: 1.6;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 12px;
            margin-bottom: 24px;
        }
        .header h1 {
            font-size: 28px;
            margin-bottom: 8px;
        }
        .header .subtitle {
            opacity: 0.9;
            font-size: 14px;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        .stat-card {
            background: white;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        .stat-card .label {
            font-size: 13px;
            color: #666;
            margin-bottom: 8px;
        }
        .stat-card .value {
            font-size: 32px;
            font-weight: 700;
        }
        .stat-card .value.high { color: #ef4444; }
        .stat-card .value.medium { color: #f59e0b; }
        .stat-card .value.low { color: #22c55e; }
        .stat-card .value.total { color: #3b82f6; }
        .charts-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        .chart-card {
            background: white;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        .chart-card h3 {
            font-size: 16px;
            margin-bottom: 16px;
            color: #333;
        }
        .chart-container {
            height: 300px;
        }
        .severity-legend {
            display: flex;
            gap: 20px;
            justify-content: center;
            margin-top: 12px;
        }
        .severity-legend span {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 13px;
        }
        .severity-dot {
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }
        .severity-dot.high { background: #ef4444; }
        .severity-dot.medium { background: #f59e0b; }
        .severity-dot.low { background: #22c55e; }
        .records-section {
            background: white;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        .records-section h3 {
            font-size: 16px;
            margin-bottom: 16px;
        }
        .record-item {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            margin-bottom: 12px;
            overflow: hidden;
        }
        .record-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 16px;
            background: #f9fafb;
            cursor: pointer;
        }
        .record-header:hover {
            background: #f3f4f6;
        }
        .record-info {
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .record-id {
            font-weight: 600;
            color: #333;
        }
        .record-type {
            background: #e0e7ff;
            color: #4338ca;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 12px;
        }
        .severity-badge {
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 600;
        }
        .severity-badge.high {
            background: #fee2e2;
            color: #dc2626;
        }
        .severity-badge.medium {
            background: #fef3c7;
            color: #d97706;
        }
        .severity-badge.low {
            background: #d1fae5;
            color: #059669;
        }
        .score-display {
            font-size: 20px;
            font-weight: 700;
        }
        .record-details {
            display: none;
            padding: 16px;
            border-top: 1px solid #e5e7eb;
        }
        .record-details.active {
            display: block;
        }
        .detail-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }
        .detail-item {
            background: #f9fafb;
            padding: 12px;
            border-radius: 6px;
        }
        .detail-item .label {
            font-size: 12px;
            color: #666;
            margin-bottom: 4px;
        }
        .detail-item .value {
            font-size: 14px;
            font-weight: 500;
        }
        .segment-list {
            margin-top: 16px;
        }
        .segment-item {
            background: #fef3c7;
            border-left: 4px solid #f59e0b;
            padding: 12px;
            margin-bottom: 12px;
            border-radius: 0 6px 6px 0;
        }
        .segment-item.high-severity {
            background: #fee2e2;
            border-left-color: #ef4444;
        }
        .segment-item h5 {
            font-size: 13px;
            color: #666;
            margin-bottom: 8px;
        }
        .segment-text {
            background: white;
            padding: 10px;
            border-radius: 4px;
            margin-bottom: 8px;
            font-size: 13px;
        }
        .segment-text.real {
            border-left: 3px solid #ef4444;
        }
        .segment-text.template {
            border-left: 3px solid #22c55e;
        }
        .explanation-box {
            background: #f0f9ff;
            border: 1px solid #bae6fd;
            border-radius: 6px;
            padding: 12px;
            margin-top: 12px;
        }
        .explanation-box h5 {
            font-size: 13px;
            color: #0369a1;
            margin-bottom: 8px;
        }
        .explanation-box p {
            font-size: 13px;
            color: #374151;
            margin-bottom: 6px;
        }
        .explanation-box .suggestion {
            color: #059669;
        }
        .keyword-tag {
            display: inline-block;
            background: #fee2e2;
            color: #dc2626;
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 11px;
            margin-right: 4px;
            margin-bottom: 4px;
        }
        .filter-bar {
            display: flex;
            gap: 12px;
            margin-bottom: 16px;
            flex-wrap: wrap;
        }
        .filter-btn {
            padding: 8px 16px;
            border: 1px solid #e5e7eb;
            border-radius: 20px;
            background: white;
            cursor: pointer;
            font-size: 13px;
            transition: all 0.2s;
        }
        .filter-btn:hover {
            border-color: #667eea;
            color: #667eea;
        }
        .filter-btn.active {
            background: #667eea;
            color: white;
            border-color: #667eea;
        }
        .empty-state {
            text-align: center;
            padding: 60px 20px;
            color: #666;
        }
        .empty-state h3 {
            margin-bottom: 8px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>病历质控偏离报告</h1>
            <div class="subtitle">生成时间: {{ generated_at }} | 阈值: {{ threshold }}</div>
        </div>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="label">总病历数</div>
                <div class="value total">{{ summary.total_records }}</div>
            </div>
            <div class="stat-card">
                <div class="label">高偏离 ({{ threshold }}+)</div>
                <div class="value high">{{ summary.high_deviation_count }}</div>
            </div>
            <div class="stat-card">
                <div class="label">中偏离 (0.4-{{ threshold }})</div>
                <div class="value medium">{{ summary.medium_deviation_count }}</div>
            </div>
            <div class="stat-card">
                <div class="label">低偏离 (0-0.4)</div>
                <div class="value low">{{ summary.low_deviation_count }}</div>
            </div>
            <div class="stat-card">
                <div class="label">平均偏离度</div>
                <div class="value">{{ "%.2f"|format(summary.avg_deviation_score) }}</div>
            </div>
        </div>

        <div class="charts-grid">
            <div class="chart-card">
                <h3>病历类型分布</h3>
                <div id="typeChart" class="chart-container"></div>
            </div>
            <div class="chart-card">
                <h3>严重级别分布</h3>
                <div id="severityChart" class="chart-container"></div>
                <div class="severity-legend">
                    <span><div class="severity-dot high"></div>高偏离</span>
                    <span><div class="severity-dot medium"></div>中偏离</span>
                    <span><div class="severity-dot low"></div>低偏离</span>
                </div>
            </div>
        </div>

        <div class="charts-grid">
            <div class="chart-card" style="grid-column: 1 / -1;">
                <h3>偏离度分布</h3>
                <div id="histogramChart" class="chart-container"></div>
            </div>
        </div>

        <div class="records-section">
            <h3>偏离详情（共 {{ records|length }} 条）</h3>
            <div class="filter-bar">
                <button class="filter-btn active" data-filter="all">全部</button>
                <button class="filter-btn" data-filter="high">高偏离</button>
                <button class="filter-btn" data-filter="medium">中偏离</button>
                <button class="filter-btn" data-filter="low">低偏离</button>
            </div>
            {% if records %}
            {% for record in records %}
            <div class="record-item" data-severity="{{ record.severity }}">
                <div class="record-header" onclick="toggleDetails(this)">
                    <div class="record-info">
                        <span class="record-id">{{ record.record_id }}</span>
                        <span class="record-type">{{ record.record_type }}</span>
                        {% if record.missing_keywords %}
                        {% for kw in record.missing_keywords[:3] %}
                        <span class="keyword-tag">{{ kw }}</span>
                        {% endfor %}
                        {% endif %}
                    </div>
                    <div style="display: flex; align-items: center; gap: 16px;">
                        <span class="severity-badge {{ record.severity }}">{{ {"high": "高偏离", "medium": "中偏离", "low": "低偏离"}[record.severity] }}</span>
                        <span class="score-display">{{ "%.2f"|format(record.deviation_score) }}</span>
                    </div>
                </div>
                <div class="record-details">
                    <div class="detail-grid">
                        <div class="detail-item">
                            <div class="label">向量相似度</div>
                            <div class="value">{{ "%.4f"|format(record.vector_similarity) }}</div>
                        </div>
                        <div class="detail-item">
                            <div class="label">关键词匹配</div>
                            <div class="value">{{ "%.4f"|format(record.keyword_score) }}</div>
                        </div>
                        <div class="detail-item">
                            <div class="label">关联规则</div>
                            <div class="value">{{ record.rule_id or "N/A" }}</div>
                        </div>
                        {% if record.rule_description %}
                        <div class="detail-item" style="grid-column: 1 / -1;">
                            <div class="label">规则描述</div>
                            <div class="value">{{ record.rule_description }}</div>
                        </div>
                        {% endif %}
                    </div>

                    {% if record.deviation_segments %}
                    <div class="segment-list">
                        <h4 style="margin-bottom: 12px; color: #666;">偏离段落</h4>
                        {% for seg in record.deviation_segments %}
                        <div class="segment-item {% if seg.similarity < 0.4 %}high-severity{% endif %}">
                            <h5>位置: {{ seg.start_pos }}-{{ seg.end_pos }} | 相似度: {{ "%.4f"|format(seg.similarity) }}</h5>
                            <div class="segment-text real"><strong>真实病历:</strong> {{ seg.real_text[:200] }}{% if seg.real_text|length > 200 %}...{% endif %}</div>
                            <div class="segment-text template"><strong>模板参考:</strong> {{ seg.template_text[:200] }}{% if seg.template_text|length > 200 %}...{% endif %}</div>
                            {% if seg.missing_keywords %}
                            <div style="margin-top: 8px;">
                                <strong style="font-size: 12px; color: #666;">缺失关键词:</strong>
                                {% for kw in seg.missing_keywords %}
                                <span class="keyword-tag">{{ kw }}</span>
                                {% endfor %}
                            </div>
                            {% endif %}
                        </div>
                        {% endfor %}
                    </div>
                    {% endif %}

                    {% if record.explanations %}
                    <div class="segment-list">
                        <h4 style="margin-bottom: 12px; color: #666;">改进建议</h4>
                        {% for exp in record.explanations %}
                        <div class="explanation-box">
                            <h5>[{{ exp.deviation_type }}] {% if exp.severity == "high" %}严重{% elif exp.severity == "medium" %}中等{% else %}轻微{% endif %}</h5>
                            <p><strong>原因:</strong> {{ exp.reason }}</p>
                            <p class="suggestion"><strong>建议:</strong> {{ exp.suggestion }}</p>
                        </div>
                        {% endfor %}
                    </div>
                    {% endif %}
                </div>
            </div>
            {% endfor %}
            {% else %}
            <div class="empty-state">
                <h3>暂无数据</h3>
                <p>未检测到偏离病历或输入数据为空</p>
            </div>
            {% endif %}
        </div>
    </div>

    <script>
        // 初始化图表
        document.addEventListener('DOMContentLoaded', function() {
            // 病历类型分布图
            var typeChart = echarts.init(document.getElementById('typeChart'));
            typeChart.setOption({
                tooltip: { trigger: 'item' },
                series: [{
                    type: 'pie',
                    radius: ['40%', '70%'],
                    avoidLabelOverlap: false,
                    itemStyle: { borderRadius: 10, borderColor: '#fff', borderWidth: 2 },
                    label: { show: true, formatter: '{b}: {c} ({d}%)' },
                    data: {{ type_distribution|tojson }}
                }]
            });

            // 严重级别分布图
            var severityChart = echarts.init(document.getElementById('severityChart'));
            severityChart.setOption({
                tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
                xAxis: { type: 'category', data: ['高偏离', '中偏离', '低偏离'] },
                yAxis: { type: 'value' },
                series: [{
                    type: 'bar',
                    data: [
                        { value: {{ severity_distribution.high }}, itemStyle: { color: '#ef4444' } },
                        { value: {{ severity_distribution.medium }}, itemStyle: { color: '#f59e0b' } },
                        { value: {{ severity_distribution.low }}, itemStyle: { color: '#22c55e' } }
                    ],
                    barWidth: '50%',
                    itemStyle: { borderRadius: [4, 4, 0, 0] }
                }]
            });

            // 偏离度直方图
            var histogramChart = echarts.init(document.getElementById('histogramChart'));
            var histogramData = {{ score_histogram|tojson }};
            histogramChart.setOption({
                tooltip: { trigger: 'axis' },
                xAxis: { type: 'category', data: histogramData.map(function(d) { return d.range; }), name: '偏离度区间' },
                yAxis: { type: 'value', name: '病历数' },
                series: [{
                    type: 'bar',
                    data: histogramData.map(function(d) { return d.count; }),
                    itemStyle: {
                        color: function(params) {
                            var idx = params.dataIndex;
                            var ranges = histogramData[idx].range.split('-');
                            var start = parseFloat(ranges[0]);
                            if (start >= 0.7) return '#ef4444';
                            if (start >= 0.4) return '#f59e0b';
                            return '#22c55e';
                        },
                        borderRadius: [4, 4, 0, 0]
                    },
                    barWidth: '80%'
                }]
            });

            // 窗口调整时重绘图表
            window.addEventListener('resize', function() {
                typeChart.resize();
                severityChart.resize();
                histogramChart.resize();
            });
        });

        // 展开/收起详情
        function toggleDetails(header) {
            var details = header.nextElementSibling;
            details.classList.toggle('active');
        }

        // 筛选功能
        document.querySelectorAll('.filter-btn').forEach(function(btn) {
            btn.addEventListener('click', function() {
                var filter = this.getAttribute('data-filter');
                document.querySelectorAll('.filter-btn').forEach(function(b) { b.classList.remove('active'); });
                this.classList.add('active');

                document.querySelectorAll('.record-item').forEach(function(item) {
                    if (filter === 'all') {
                        item.style.display = 'block';
                    } else {
                        if (item.getAttribute('data-severity') === filter) {
                            item.style.display = 'block';
                        } else {
                            item.style.display = 'none';
                        }
                    }
                });
            });
        });
    </script>
</body>
</html>
'''