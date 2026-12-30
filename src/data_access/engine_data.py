"""MongoDB data access layer for NASA C-MAPSS engine readings, metadata, and RUL labels."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.configuration.mongo_db_connection import MongoDBClient
from src.constants import DATABASE_CONFIG_PATH, SCHEMA_CONFIG_PATH
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import read_yaml

logger = get_logger(__name__)

VALID_SUBSETS = ("FD001", "FD002", "FD003", "FD004")
VALID_SPLITS = ("train", "test")

# Conservative BSON sizing constants (in bytes) for Atlas Free Tier capacity checks
_AVG_READING_BSON_BYTES = 620
_AVG_READING_INDEX_BYTES = 140
_AVG_METADATA_BSON_BYTES = 180
_AVG_RUL_BSON_BYTES = 110


@dataclass(frozen=True)
class StorageEstimate:
    """Estimated MongoDB BSON + index footprint for a dataset subset."""

    subset: str
    reading_docs: int
    metadata_docs: int
    rul_docs: int
    estimated_data_mb: float
    estimated_index_mb: float
    estimated_total_mb: float
    free_tier_limit_mb: float
    fits_within_limit: bool


@dataclass(frozen=True)
class IngestionSummary:
    """Summary of an idempotent MongoDB subset ingestion run."""

    subset: str
    readings_upserted: int
    readings_matched: int
    metadata_upserted: int
    metadata_matched: int
    rul_upserted: int
    rul_matched: int


def _build_update_one(filter_doc: Dict[str, Any], document: Dict[str, Any]) -> Any:
    """Create a PyMongo UpdateOne operation, or a portable dict fallback when mocked."""
    try:
        from pymongo import UpdateOne

        return UpdateOne(filter_doc, {"$setOnInsert": document}, upsert=True)
    except ImportError:
        return {"filter": filter_doc, "update": {"$setOnInsert": document}, "upsert": True}


class EngineDataRepository:
    """Idempotent MongoDB repository for NASA C-MAPSS collections."""

    def __init__(
        self,
        client: Optional[MongoDBClient] = None,
        database_config_path: Any = DATABASE_CONFIG_PATH,
        schema_config_path: Any = SCHEMA_CONFIG_PATH,
    ) -> None:
        self.client = client or MongoDBClient()
        db_cfg = read_yaml(database_config_path)["mongodb"]
        self.collections_cfg: Dict[str, str] = db_cfg["collections"]
        self.batch_size: int = int(db_cfg.get("ingestion", {}).get("batch_size", 1000))
        self.free_tier_limit_mb: float = float(db_cfg.get("free_tier_limit_mb", 512.0))
        self.schema = read_yaml(schema_config_path)

    def _expected_raw_columns(self) -> List[str]:
        cols = self.schema["columns"]
        return (
            list(cols["identifiers"])
            + list(cols["operational_settings"])
            + list(cols["sensors"])
        )

    def validate_readings_dataframe(self, df: pd.DataFrame, subset: str, split: str) -> None:
        """Validate 26-column structure, value bounds, and uniqueness before conversion."""
        if subset not in VALID_SUBSETS:
            raise PredictiveMaintenanceException(f"Invalid subset '{subset}'. Must be one of {VALID_SUBSETS}.")
        if split not in VALID_SPLITS:
            raise PredictiveMaintenanceException(f"Invalid split '{split}'. Must be one of {VALID_SPLITS}.")

        expected_cols = self._expected_raw_columns()
        if list(df.columns) != expected_cols:
            raise PredictiveMaintenanceException(
                f"Schema mismatch for {subset} ({split}): expected {len(expected_cols)} columns."
            )
        if df.empty:
            raise PredictiveMaintenanceException(f"DataFrame for {subset} ({split}) is empty.")
        if df.isna().any().any():
            raise PredictiveMaintenanceException(f"Null values detected in {subset} ({split}).")
        if (df["unit_number"] <= 0).any() or (df["time_cycles"] <= 0).any():
            raise PredictiveMaintenanceException(
                f"Non-positive unit_number or time_cycles detected in {subset} ({split})."
            )
        if df.duplicated(subset=["unit_number", "time_cycles"]).any():
            raise PredictiveMaintenanceException(
                f"Duplicate (unit_number, time_cycles) rows detected in {subset} ({split})."
            )

    def validate_rul_dataframe(self, rul_df: pd.DataFrame, test_df: pd.DataFrame, subset: str) -> None:
        """Validate test RUL labels align 1-to-1 with sorted test engine unit numbers."""
        if subset not in VALID_SUBSETS:
            raise PredictiveMaintenanceException(f"Invalid subset '{subset}'.")
        if rul_df.empty or "RUL" not in rul_df.columns:
            raise PredictiveMaintenanceException(f"Invalid RUL DataFrame for {subset}.")
        if rul_df["RUL"].isna().any() or (rul_df["RUL"] < 0).any():
            raise PredictiveMaintenanceException(f"Invalid RUL values detected for {subset}.")

        test_unit_count = int(test_df["unit_number"].nunique())
        if len(rul_df) != test_unit_count:
            raise PredictiveMaintenanceException(
                f"RUL count ({len(rul_df)}) does not match test unit count ({test_unit_count}) for {subset}."
            )

    @staticmethod
    def dataframe_to_reading_docs(
        df: pd.DataFrame, subset: str, split: str
    ) -> List[Dict[str, Any]]:
        """Convert a validated 26-column C-MAPSS DataFrame into typed MongoDB documents."""
        docs: List[Dict[str, Any]] = []
        sensor_cols = [f"sensor_{i}" for i in range(1, 22)]

        for row in df.itertuples(index=False):
            doc: Dict[str, Any] = {
                "subset": subset,
                "split": split,
                "unit_number": int(row.unit_number),
                "cycle": int(row.time_cycles),
                "operating_setting_1": float(row.op_setting_1),
                "operating_setting_2": float(row.op_setting_2),
                "operating_setting_3": float(row.op_setting_3),
            }
            for idx, col_name in enumerate(sensor_cols, start=1):
                doc[f"sensor_{idx}"] = float(getattr(row, col_name))
            docs.append(doc)
        return docs

    @staticmethod
    def dataframe_to_metadata_docs(
        df: pd.DataFrame, subset: str, split: str
    ) -> List[Dict[str, Any]]:
        """Build per-engine metadata documents summarizing cycle bounds."""
        grouped = df.groupby("unit_number")["time_cycles"].agg(["count", "min", "max"]).reset_index()
        return [
            {
                "subset": subset,
                "split": split,
                "unit_number": int(row.unit_number),
                "total_cycles": int(row["count"]),
                "min_cycle": int(row["min"]),
                "max_cycle": int(row["max"]),
            }
            for _, row in grouped.iterrows()
        ]

    @staticmethod
    def rul_to_docs(
        rul_df: pd.DataFrame, test_df: pd.DataFrame, subset: str
    ) -> List[Dict[str, Any]]:
        """Map RUL_FD00X rows to sorted test unit_number values."""
        sorted_units = sorted(int(u) for u in test_df["unit_number"].unique())
        return [
            {
                "subset": subset,
                "unit_number": unit_num,
                "rul": int(rul_val),
            }
            for unit_num, rul_val in zip(sorted_units, rul_df["RUL"].tolist())
        ]

    def estimate_storage_requirements(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        rul_df: pd.DataFrame,
        subset: str,
        existing_used_mb: float = 0.0,
    ) -> StorageEstimate:
        """Estimate BSON document and index size in MB against the Atlas Free Tier limit."""
        reading_docs = int(len(train_df) + len(test_df))
        metadata_docs = int(train_df["unit_number"].nunique() + test_df["unit_number"].nunique())
        rul_docs = int(len(rul_df))

        bytes_per_mb = 1024.0 * 1024.0
        data_bytes = (
            reading_docs * _AVG_READING_BSON_BYTES
            + metadata_docs * _AVG_METADATA_BSON_BYTES
            + rul_docs * _AVG_RUL_BSON_BYTES
        )
        index_bytes = (reading_docs + metadata_docs + rul_docs) * _AVG_READING_INDEX_BYTES

        est_data_mb = round(data_bytes / bytes_per_mb, 3)
        est_index_mb = round(index_bytes / bytes_per_mb, 3)
        est_total_mb = round(est_data_mb + est_index_mb, 3)
        fits = (existing_used_mb + est_total_mb) < self.free_tier_limit_mb

        return StorageEstimate(
            subset=subset,
            reading_docs=reading_docs,
            metadata_docs=metadata_docs,
            rul_docs=rul_docs,
            estimated_data_mb=est_data_mb,
            estimated_index_mb=est_index_mb,
            estimated_total_mb=est_total_mb,
            free_tier_limit_mb=self.free_tier_limit_mb,
            fits_within_limit=fits,
        )

    def ensure_indexes(self) -> None:
        """Create compound unique indexes to prevent duplicate sensor readings and metadata."""
        readings_col = self.client.get_collection(self.collections_cfg["engine_readings"])
        metadata_col = self.client.get_collection(self.collections_cfg["engine_metadata"])
        rul_col = self.client.get_collection(self.collections_cfg["test_rul_labels"])

        readings_col.create_index(
            [("subset", 1), ("split", 1), ("unit_number", 1), ("cycle", 1)],
            unique=True,
            name="uniq_subset_split_unit_cycle",
        )
        metadata_col.create_index(
            [("subset", 1), ("split", 1), ("unit_number", 1)],
            unique=True,
            name="uniq_subset_split_unit",
        )
        rul_col.create_index(
            [("subset", 1), ("unit_number", 1)],
            unique=True,
            name="uniq_subset_unit_rul",
        )
        logger.info("Verified compound unique indexes on MongoDB collections.")

    def _bulk_upsert_docs(
        self,
        collection_name: str,
        docs: List[Dict[str, Any]],
        key_fields: Tuple[str, ...],
    ) -> Tuple[int, int]:
        """Insert documents in batches using idempotent upsert-on-insert operations."""
        if not docs:
            return 0, 0

        collection = self.client.get_collection(collection_name)
        upserted_total = 0
        matched_total = 0

        for start in range(0, len(docs), self.batch_size):
            batch = docs[start : start + self.batch_size]
            operations = [
                _build_update_one({k: doc[k] for k in key_fields}, doc)
                for doc in batch
            ]
            result = collection.bulk_write(operations, ordered=False)
            upserted_total += int(getattr(result, "upserted_count", 0))
            matched_total += int(getattr(result, "matched_count", 0))

        return upserted_total, matched_total

    def ingest_subset(
        self,
        subset: str,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        rul_df: pd.DataFrame,
        enforce_storage_check: bool = True,
    ) -> IngestionSummary:
        """Validate, check storage capacity, index, and idempotently ingest a subset."""
        self.validate_readings_dataframe(train_df, subset=subset, split="train")
        self.validate_readings_dataframe(test_df, subset=subset, split="test")
        self.validate_rul_dataframe(rul_df, test_df=test_df, subset=subset)

        if enforce_storage_check:
            stats = self.client.get_storage_stats()
            estimate = self.estimate_storage_requirements(
                train_df,
                test_df,
                rul_df,
                subset=subset,
                existing_used_mb=stats.get("total_size_mb", 0.0),
            )
            if not estimate.fits_within_limit:
                raise PredictiveMaintenanceException(
                    f"Ingestion aborted: estimated {estimate.estimated_total_mb} MB + "
                    f"existing {stats.get('total_size_mb', 0.0)} MB exceeds Free Tier limit "
                    f"({estimate.free_tier_limit_mb} MB)."
                )

        self.ensure_indexes()

        train_reading_docs = self.dataframe_to_reading_docs(train_df, subset=subset, split="train")
        test_reading_docs = self.dataframe_to_reading_docs(test_df, subset=subset, split="test")
        all_reading_docs = train_reading_docs + test_reading_docs

        metadata_docs = (
            self.dataframe_to_metadata_docs(train_df, subset=subset, split="train")
            + self.dataframe_to_metadata_docs(test_df, subset=subset, split="test")
        )
        rul_docs = self.rul_to_docs(rul_df, test_df=test_df, subset=subset)

        r_upserted, r_matched = self._bulk_upsert_docs(
            self.collections_cfg["engine_readings"],
            all_reading_docs,
            ("subset", "split", "unit_number", "cycle"),
        )
        m_upserted, m_matched = self._bulk_upsert_docs(
            self.collections_cfg["engine_metadata"],
            metadata_docs,
            ("subset", "split", "unit_number"),
        )
        l_upserted, l_matched = self._bulk_upsert_docs(
            self.collections_cfg["test_rul_labels"],
            rul_docs,
            ("subset", "unit_number"),
        )

        logger.info(
            "Ingested %s -> readings(upserted=%d, matched=%d), metadata(upserted=%d, matched=%d), rul(upserted=%d, matched=%d)",
            subset,
            r_upserted,
            r_matched,
            m_upserted,
            m_matched,
            l_upserted,
            l_matched,
        )
        return IngestionSummary(
            subset=subset,
            readings_upserted=r_upserted,
            readings_matched=r_matched,
            metadata_upserted=m_upserted,
            metadata_matched=m_matched,
            rul_upserted=l_upserted,
            rul_matched=l_matched,
        )

    def fetch_engine_readings(
        self,
        subset: str,
        split: str,
        unit_number: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Retrieve engine readings from MongoDB as a sorted DataFrame."""
        query: Dict[str, Any] = {"subset": subset, "split": split}
        if unit_number is not None:
            query["unit_number"] = int(unit_number)

        collection = self.client.get_collection(self.collections_cfg["engine_readings"])
        cursor = collection.find(query, {"_id": 0}).sort([("unit_number", 1), ("cycle", 1)])
        if limit is not None:
            cursor = cursor.limit(int(limit))
        records = list(cursor)
        return pd.DataFrame(records)

    def fetch_engine_metadata(
        self, subset: str, split: Optional[str] = None
    ) -> pd.DataFrame:
        """Retrieve engine metadata documents for a subset."""
        query: Dict[str, Any] = {"subset": subset}
        if split is not None:
            query["split"] = split
        collection = self.client.get_collection(self.collections_cfg["engine_metadata"])
        records = list(collection.find(query, {"_id": 0}).sort([("split", 1), ("unit_number", 1)]))
        return pd.DataFrame(records)

    def fetch_test_rul_labels(self, subset: str) -> pd.DataFrame:
        """Retrieve official test RUL labels for a subset sorted by unit_number."""
        collection = self.client.get_collection(self.collections_cfg["test_rul_labels"])
        records = list(collection.find({"subset": subset}, {"_id": 0}).sort([("unit_number", 1)]))
        return pd.DataFrame(records)

    def get_collection_counts(self, subset: Optional[str] = None) -> Dict[str, int]:
        """Return document counts across the three C-MAPSS MongoDB collections."""
        query: Dict[str, Any] = {"subset": subset} if subset else {}
        return {
            "engine_readings": int(
                self.client.get_collection(self.collections_cfg["engine_readings"]).count_documents(query)
            ),
            "engine_metadata": int(
                self.client.get_collection(self.collections_cfg["engine_metadata"]).count_documents(query)
            ),
            "test_rul_labels": int(
                self.client.get_collection(self.collections_cfg["test_rul_labels"]).count_documents(query)
            ),
        }

    def save_prediction_history(self, record: Dict[str, Any]) -> None:
        """Persist a prediction record to the prediction_history collection."""
        collection = self.client.get_collection(self.collections_cfg["prediction_history"])
        collection.insert_one(dict(record))

    def fetch_prediction_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return recent prediction_history records sorted newest-first."""
        collection = self.client.get_collection(self.collections_cfg["prediction_history"])
        cursor = collection.find({}, {"_id": 0}).sort([("timestamp_utc", -1)]).limit(int(limit))
        return list(cursor)
