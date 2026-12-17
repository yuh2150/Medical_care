"""Compatibility import for the registered Agent capability."""

from .skin_disease_analysis import SkinDiseaseAnalysisTool

MlInferenceTool = SkinDiseaseAnalysisTool
__all__ = ["MlInferenceTool", "SkinDiseaseAnalysisTool"]
