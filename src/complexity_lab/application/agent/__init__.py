"""Autonomous Scientific Agent package for complex systems research."""

from complexity_lab.application.agent.campaign import (
    AutonomousResearchCampaign,
    CampaignRound,
    ResearchCampaignReport,
)
from complexity_lab.application.agent.models import (
    CampaignConclusion,
    ExperimentFinding,
    ExperimentPlan,
    FinalReportDraft,
    Hypothesis,
    PlannedExperiment,
    ProviderStep,
    RoundReflection,
    ScientificReport,
    ToolCall,
)
from complexity_lab.application.agent.orchestrator import ScientificAgent
from complexity_lab.application.agent.providers import (
    ExternalAPIProvider,
    LLMProvider,
)
from complexity_lab.application.agent.tools import (
    BaseTool,
    CompareExperimentsTool,
    DamageSpreadingTool,
    InspectSimulationTool,
    ListSimulationsTool,
    ParameterSweepTool,
    PlotDynamicsTool,
    PlotSweepTool,
    RenderAnimationTool,
    RunExperimentTool,
    ToolRegistry,
)

__all__ = [
    "AutonomousResearchCampaign",
    "BaseTool",
    "CampaignConclusion",
    "CampaignRound",
    "CompareExperimentsTool",
    "DamageSpreadingTool",
    "ExperimentFinding",
    "ExperimentPlan",
    "FinalReportDraft",
    "ExternalAPIProvider",
    "Hypothesis",
    "InspectSimulationTool",
    "LLMProvider",
    "ListSimulationsTool",
    "ParameterSweepTool",
    "PlannedExperiment",
    "ProviderStep",
    "PlotDynamicsTool",
    "PlotSweepTool",
    "RenderAnimationTool",
    "ResearchCampaignReport",
    "RoundReflection",
    "RunExperimentTool",
    "ScientificAgent",
    "ScientificReport",
    "ToolRegistry",
    "ToolCall",
]

