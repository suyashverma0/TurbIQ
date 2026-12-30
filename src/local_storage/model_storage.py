"""Local filesystem model storage and production bundle loader."""

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.constants import MODELS_DIR
from src.entity.estimator import RULLSTMRegressor
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import load_object, write_json

logger = get_logger(__name__)


class LocalModelStorage:
    """Manages local production model bundles (model + preprocessor + manifest)."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir

    def production_dir(self, subset: str = "FD001") -> Path:
        return self.models_dir / subset / "production"

    def is_model_available(self, subset: str = "FD001") -> bool:
        prod_dir = self.production_dir(subset)
        return (prod_dir / "manifest.json").is_file()

    def save_production_bundle(
        self,
        subset: str,
        model_name: str,
        model_type: str,
        source_model_path: Path,
        source_preprocessor_path: Path,
        feature_columns: List[str],
        rolling_windows: List[int],
        test_metrics: Dict[str, Any],
        sequence_length: Optional[int] = None,
    ) -> Path:
        """Copy winning model and preprocessor into production/ and write manifest.json."""
        try:
            prod_dir = self.production_dir(subset)
            prod_dir.mkdir(parents=True, exist_ok=True)

            model_filename = f"model{source_model_path.suffix}"
            preprocessor_filename = "preprocessor.pkl"

            dest_model = prod_dir / model_filename
            dest_preprocessor = prod_dir / preprocessor_filename

            shutil.copy2(source_model_path, dest_model)
            shutil.copy2(source_preprocessor_path, dest_preprocessor)

            manifest: Dict[str, Any] = {
                "subset": subset,
                "model_name": model_name,
                "model_type": model_type,
                "model_filename": model_filename,
                "preprocessor_filename": preprocessor_filename,
                "feature_columns": feature_columns,
                "rolling_windows": rolling_windows,
                "sequence_length": sequence_length,
                "test_metrics": test_metrics,
            }
            manifest_path = write_json(prod_dir / "manifest.json", manifest)
            logger.info("Promoted %s (%s) to %s", model_name, subset, prod_dir)
            return manifest_path
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc

    def load_production_bundle(self, subset: str = "FD001") -> Dict[str, Any]:
        """Load production manifest, preprocessor, and model for inference."""
        try:
            prod_dir = self.production_dir(subset)
            manifest_path = prod_dir / "manifest.json"
            if not manifest_path.is_file():
                raise PredictiveMaintenanceException(
                    f"No production model found for subset '{subset}'. Run training pipeline first."
                )

            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

            preprocessor = load_object(prod_dir / manifest["preprocessor_filename"])
            model_path = prod_dir / manifest["model_filename"]

            if manifest["model_type"] == "lstm":
                ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
                model = RULLSTMRegressor(
                    input_size=ckpt["input_size"],
                    hidden_size=ckpt["hidden_size"],
                    num_layers=ckpt["num_layers"],
                    dropout=ckpt["dropout"],
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
            else:
                model = load_object(model_path)

            return {
                "manifest": manifest,
                "preprocessor": preprocessor,
                "model": model,
            }
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc
