"""Composición del pipeline de entrenamiento.

training = ingest → validate → [eda] → preprocess → features → [optimize] → train
           → evaluate → [register]
"""

from __future__ import annotations

from sis_mlops.pipelines.steps import (
    EdaStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    OptimizeStep,
    Pipeline,
    PipelineStep,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)


def build_training_pipeline(
    prepare: bool = True,
    eda: bool = False,
    optimize: bool = False,
    register: bool = True,
) -> Pipeline:
    """``prepare=False`` parte de las variables ya calculadas (p. ej. desde el monitoreo)."""
    steps: list[PipelineStep] = []
    if prepare:
        steps += [IngestStep(), ValidateStep()]
        if eda:
            steps.append(EdaStep())
        steps += [PreprocessStep(), FeaturesStep()]
    if optimize:
        steps.append(OptimizeStep())
    steps += [TrainStep(), EvaluateStep()]
    if register:
        steps.append(RegisterStep())
    return Pipeline("training", steps)
