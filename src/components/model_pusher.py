"""Model pusher component promoting the winning model to local production storage."""

from dataclasses import asdict
from typing import Optional

from src.entity.artifact_entity import (
    DataTransformationArtifact,
    FeatureEngineeringArtifact,
    LSTMTrainerArtifact,
    ModelEvaluationArtifact,
    ModelPusherArtifact,
)
from src.entity.config_entity import ModelPusherConfig
from src.exception import PredictiveMaintenanceException
from src.local_storage.model_storage import LocalModelStorage
from src.utils.main_utils import read_yaml


class ModelPusher:
    """Promotes the winning evaluated model bundle to LocalModelStorage."""

    def __init__(self, config: Optional[ModelPusherConfig] = None) -> None:
        self.config = config or ModelPusherConfig()
        self.model_cfg = read_yaml(self.config.model_config_path)

    def push(
        self,
        transformation_artifact: DataTransformationArtifact,
        feature_artifact: FeatureEngineeringArtifact,
        evaluation_artifact: ModelEvaluationArtifact,
        lstm_artifact: Optional[LSTMTrainerArtifact] = None,
    ) -> ModelPusherArtifact:
        """Copy winning model and preprocessor into production directory."""
        try:
            storage = LocalModelStorage(models_dir=self.config.models_dir)
            rolling_windows = list(
                self.model_cfg["feature_engineering"].get("rolling_windows", [5, 10])
            )
            seq_len = (
                lstm_artifact.sequence_length
                if (evaluation_artifact.best_model_type == "lstm" and lstm_artifact is not None)
                else None
            )
            best_name = evaluation_artifact.best_model_name
            manifest_path = storage.save_production_bundle(
                subset=self.config.subset,
                model_name=best_name,
                model_type=evaluation_artifact.best_model_type,
                source_model_path=evaluation_artifact.best_model_path,
                source_preprocessor_path=transformation_artifact.preprocessor_path,
                feature_columns=feature_artifact.feature_columns,
                rolling_windows=rolling_windows,
                test_metrics=asdict(evaluation_artifact.test_metrics[best_name]),
                sequence_length=seq_len,
            )
            return ModelPusherArtifact(
                subset=self.config.subset,
                manifest_path=manifest_path,
                production_dir=storage.production_dir(self.config.subset),
                promoted_model_name=best_name,
            )
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc
