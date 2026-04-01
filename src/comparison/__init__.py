"""语义相似度比较模块"""

from .similarity_engine import SimilarityEngine, ComparisonResult, DeviationSegment
from .deviation_explainer import DeviationExplainer, DeviationExplanation, ExplanationResult

__all__ = [
    "SimilarityEngine",
    "ComparisonResult",
    "DeviationSegment",
    "DeviationExplainer",
    "DeviationExplanation",
    "ExplanationResult",
]
