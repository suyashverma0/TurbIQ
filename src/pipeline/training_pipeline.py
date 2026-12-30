"""End-to-end training pipeline orchestrating ingestion through local model pushing."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.data_validation import DataValidation
from src.components.feature_engineering import FeatureEngineering
from src.components.model_evaluation import ModelEvaluation
from src.components.model_pusher import ModelPusher
from src.components.model_trainer import ModelTrainer
from src.constants import (
    INTERIM_DATA_DIR,
    MODELS_DIR,
    PREPROCESSING_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
)
from src.entity.artifact_entity import ModelEvaluationArtifact, ModelPusherArtifact
from src.entity.config_entity import (
    DataTransformationConfig,
    DataValidationConfig,
    FeatureEngineeringConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
    ModelTrainerConfig,
)
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainingPipelineResult:
    """Summary returned by TrainingPipeline.run()."""

    evaluation_artifact: ModelEvaluationArtifact
    pusher_artifact: ModelPusherArtifact


class TrainingPipeline:
    """Executes the full leak-free training and evaluation pipeline for a C-MAPSS subset."""

    def __init__(
        self,
        subset: str = "FD001",
        raw_data_dir: Path = RAW_DATA_DIR,
        interim_dir: Path = INTERIM_DATA_DIR,
        processed_dir: Path = PROCESSED_DATA_DIR,
        preprocessing_dir: Path = PREPROCESSING_DIR,
        models_dir: Path = MODELS_DIR,
        reports_dir: Path = REPORTS_DIR,
        tracking_uri: Optional[str] = None,
        experiment_name: Optional[str] = None,
        log_to_mlflow: bool = True,
    ) -> None:
        self.subset = subset
        self.raw_data_dir = raw_data_dir
        self.interim_dir = interim_dir
        self.processed_dir = processed_dir
        self.preprocessing_dir = preprocessing_dir
        self.models_dir = models_dir
        self.reports_dir = reports_dir
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.log_to_mlflow = log_to_mlflow

    def run(
        self,
        traditional_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        lstm_overrides: Optional[Dict[str, Any]] = None,
    ) -> TrainingPipelineResult:
        """Run all stages from raw ingestion to local production bundle promotion."""
        logger.info("Starting TrainingPipeline for subset %s", self.subset)

        data = DataIngestion(raw_data_dir=self.raw_data_dir).load_subset(self.subset)

        DataValidation(
            DataValidationConfig(subset=self.subset, report_dir=self.reports_dir)
        ).validate(data["train"], data["test"], data["rul"])

        trans_art = DataTransformation(
            DataTransformationConfig(
                subset=self.subset,
                interim_dir=self.interim_dir,
                preprocessing_dir=self.preprocessing_dir,
            )
        ).transform(data["train"], data["test"])

        feat_art = FeatureEngineering(
            FeatureEngineeringConfig(subset=self.subset, processed_dir=self.processed_dir)
        ).build_features(trans_art)

        trainer = ModelTrainer(
            ModelTrainerConfig(
                subset=self.subset,
                models_dir=self.models_dir,
                reports_dir=self.reports_dir,
            )
        )
        trad_art = trainer.train_traditional_models(
            feat_art, param_overrides=traditional_overrides
        )
        lstm_art = trainer.train_lstm_model(feat_art, param_overrides=lstm_overrides)

        eval_art = ModelEvaluation(
            ModelEvaluationConfig(
                subset=self.subset,
                reports_dir=self.reports_dir,
                tracking_uri=self.tracking_uri,
                experiment_name=self.experiment_name,
                log_to_mlflow=self.log_to_mlflow,
            )
        ).evaluate(
            feature_artifact=feat_art,
            rul_df=data["rul"],
            traditional_artifact=trad_art,
            lstm_artifact=lstm_art,
        )

        pusher_art = ModelPusher(
            ModelPusherConfig(subset=self.subset, models_dir=self.models_dir)
        ).push(
            transformation_artifact=trans_art,
            feature_artifact=feat_art,
            evaluation_artifact=eval_art,
            lstm_artifact=lstm_art,
        )

        logger.info(
            "Completed TrainingPipeline (%s): promoted=%s (test RMSE=%.4f)",
            self.subset,
            pusher_art.promoted_model_name,
            eval_art.test_metrics[pusher_art.promoted_model_name].rmse,
        )
        return TrainingPipelineResult(
            evaluation_artifact=eval_art,
            pusher_artifact=pusher_art,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NASA C-MAPSS training pipeline.")
    parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    args = parser.parse_args()
    TrainingPipeline(subset=args.subset).run()
