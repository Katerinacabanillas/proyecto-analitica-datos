"""Composición de los pipelines de inferencia y monitoreo.

inference  = [ingest → validate → preprocess] → predict
monitoring = [ingest → validate → preprocess → features] → monitor (→ retrain)
"""

from __future__ import annotations

from sis_mlops.pipelines.steps import (
    FeaturesStep,
    IngestStep,
    MonitorStep,
    Pipeline,
    PipelineStep,
    PredictStep,
    PreprocessStep,
    ValidateStep,
)


def build_inference_pipeline(refresh_data: bool = False) -> Pipeline:
    steps: list[PipelineStep] = []
    if refresh_data:
        steps += [IngestStep(), ValidateStep(), PreprocessStep()]
    steps.append(PredictStep())
    return Pipeline("inference", steps)


def build_monitoring_pipeline(refresh_data: bool = False) -> Pipeline:
    steps: list[PipelineStep] = []
    if refresh_data:
        steps += [IngestStep(), ValidateStep(), PreprocessStep(), FeaturesStep()]
    steps.append(MonitorStep())
    return Pipeline("monitoring", steps)
