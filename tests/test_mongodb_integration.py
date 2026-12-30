"""Stage D unit tests for MongoDB Atlas configuration, connection, schema, and repository (mocked)."""

from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pandas as pd
import pytest

from src.configuration.mongo_db_connection import MongoDBClient
from src.data_access.engine_data import EngineDataRepository
from src.exception import PredictiveMaintenanceException


class FakeCursor:
    """In-memory cursor supporting sort() and limit()."""

    def __init__(self, docs: List[Dict[str, Any]]) -> None:
        self._docs = list(docs)

    def sort(self, keys: List[Tuple[str, int]]) -> "FakeCursor":
        for field, direction in reversed(keys):
            self._docs.sort(key=lambda d: d[field], reverse=(direction < 0))
        return self

    def limit(self, n: int) -> "FakeCursor":
        self._docs = self._docs[:n]
        return self

    def __iter__(self):
        return iter(self._docs)


class FakeCollection:
    """In-memory MongoDB collection supporting unique indexes, bulk_write upserts, and queries."""

    def __init__(self) -> None:
        self.docs: List[Dict[str, Any]] = []
        self.indexes: List[Dict[str, Any]] = []
        self.bulk_calls: int = 0

    def create_index(self, keys: List[Tuple[str, int]], unique: bool = False, name: str = "") -> str:
        self.indexes.append({"keys": keys, "unique": unique, "name": name})
        return name

    def bulk_write(self, operations: List[Any], ordered: bool = False) -> SimpleNamespace:
        self.bulk_calls += 1
        upserted = 0
        matched = 0
        for op in operations:
            # Supports both PyMongo UpdateOne (_filter/_doc) and portable dict fallback
            if isinstance(op, dict):
                filt = op["filter"]
                doc = op["update"]["$setOnInsert"]
            else:
                filt = op._filter
                doc = op._doc["$setOnInsert"]

            existing = next(
                (d for d in self.docs if all(d.get(k) == v for k, v in filt.items())),
                None,
            )
            if existing is not None:
                matched += 1
            else:
                self.docs.append(dict(doc))
                upserted += 1
        return SimpleNamespace(upserted_count=upserted, matched_count=matched)

    def find(self, query: Dict[str, Any], projection: Dict[str, int] | None = None) -> FakeCursor:
        matched = [
            {k: v for k, v in d.items() if k != "_id"}
            for d in self.docs
            if all(d.get(k) == v for k, v in query.items())
        ]
        return FakeCursor(matched)

    def count_documents(self, query: Dict[str, Any]) -> int:
        return sum(1 for d in self.docs if all(d.get(k) == v for k, v in query.items()))


class FakeDatabase:
    """In-memory MongoDB database holding FakeCollections and dbStats."""

    def __init__(self, used_bytes: float = 0.0) -> None:
        self._collections: Dict[str, FakeCollection] = {}
        self.used_bytes = used_bytes

    def __getitem__(self, name: str) -> FakeCollection:
        if name not in self._collections:
            self._collections[name] = FakeCollection()
        return self._collections[name]

    def command(self, cmd: str) -> Dict[str, float]:
        if cmd == "dbStats":
            return {"dataSize": self.used_bytes, "storageSize": self.used_bytes, "indexSize": 0.0}
        raise ValueError(f"Unsupported db command: {cmd}")


class FakePyMongoClient:
    """In-memory replacement for pymongo.MongoClient."""

    def __init__(self, uri: str, fail_ping: bool = False, used_bytes: float = 0.0, **kwargs: Any) -> None:
        self.uri = uri
        self.kwargs = kwargs
        self.fail_ping = fail_ping
        self.closed = False
        self._dbs: Dict[str, FakeDatabase] = {}
        self.used_bytes = used_bytes
        self.admin = SimpleNamespace(command=self._admin_command)

    def _admin_command(self, cmd: str) -> Dict[str, int]:
        if self.fail_ping:
            raise TimeoutError("Simulated Atlas timeout")
        return {"ok": 1}

    def __getitem__(self, name: str) -> FakeDatabase:
        if name not in self._dbs:
            self._dbs[name] = FakeDatabase(used_bytes=self.used_bytes)
        return self._dbs[name]

    def close(self) -> None:
        self.closed = True


def _sample_cmapss_dfs() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = (
        ["unit_number", "time_cycles"]
        + [f"op_setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )
    train_rows = [
        [1, 1, 0.001, -0.0002, 100.0] + [float(i) for i in range(1, 22)],
        [1, 2, 0.002, -0.0001, 100.0] + [float(i) + 0.1 for i in range(1, 22)],
        [2, 1, -0.001, 0.0001, 100.0] + [float(i) + 0.2 for i in range(1, 22)],
    ]
    test_rows = [
        [1, 1, 0.001, 0.0, 100.0] + [float(i) for i in range(1, 22)],
        [2, 1, 0.002, 0.0, 100.0] + [float(i) for i in range(1, 22)],
    ]
    train_df = pd.DataFrame(train_rows, columns=cols)
    test_df = pd.DataFrame(test_rows, columns=cols)
    rul_df = pd.DataFrame({"RUL": [112, 98]})
    return train_df, test_df, rul_df


def test_mongo_client_rejects_missing_or_placeholder_uri(monkeypatch) -> None:
    monkeypatch.delenv("MONGO_URI", raising=False)
    monkeypatch.delenv("MONGODB_URI", raising=False)
    client = MongoDBClient(load_env=False)
    assert client.is_configured is False
    with pytest.raises(PredictiveMaintenanceException, match="MONGO_URI"):
        client.connect()

    monkeypatch.setenv("MONGO_URI", "mongodb+srv://<username>:<password>@<cluster-url>/")
    assert client.is_configured is False
    with pytest.raises(PredictiveMaintenanceException, match="placeholder"):
        client.connect()


def test_mongo_client_connect_ping_cleanup_and_no_secret_in_error(monkeypatch) -> None:
    secret_uri = "mongodb+srv://user:super_secret_pw@cluster.example.net/"
    monkeypatch.setenv("MONGO_URI", secret_uri)
    monkeypatch.setenv("MONGO_DATABASE", "nasa_predictive_maintenance")

    fake_instances: List[FakePyMongoClient] = []

    def factory(uri: str, **kwargs: Any) -> FakePyMongoClient:
        inst = FakePyMongoClient(uri, **kwargs)
        fake_instances.append(inst)
        return inst

    with MongoDBClient(client_factory=factory) as client:
        assert client.is_configured is True
        stats = client.get_storage_stats()
        assert stats["total_size_mb"] == 0.0
    assert fake_instances[0].closed is True

    def failing_factory(uri: str, **kwargs: Any) -> FakePyMongoClient:
        return FakePyMongoClient(uri, fail_ping=True, **kwargs)

    bad_client = MongoDBClient(client_factory=failing_factory)
    with pytest.raises(PredictiveMaintenanceException) as exc_info:
        bad_client.connect()
    assert "super_secret_pw" not in str(exc_info.value)


def test_schema_validation_rejects_invalid_inputs(monkeypatch) -> None:
    monkeypatch.setenv("MONGO_URI", "mongodb+srv://user:pw@cluster.example.net/")
    repo = EngineDataRepository(client=MongoDBClient(client_factory=FakePyMongoClient))
    train_df, test_df, rul_df = _sample_cmapss_dfs()

    with pytest.raises(PredictiveMaintenanceException):
        repo.validate_readings_dataframe(train_df, subset="FD999", split="train")

    with pytest.raises(PredictiveMaintenanceException):
        repo.validate_readings_dataframe(train_df, subset="FD001", split="val")

    bad_cols = train_df.drop(columns=["sensor_21"])
    with pytest.raises(PredictiveMaintenanceException):
        repo.validate_readings_dataframe(bad_cols, subset="FD001", split="train")

    dup_df = pd.concat([train_df, train_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(PredictiveMaintenanceException):
        repo.validate_readings_dataframe(dup_df, subset="FD001", split="train")

    bad_rul = pd.DataFrame({"RUL": [10]})
    with pytest.raises(PredictiveMaintenanceException):
        repo.validate_rul_dataframe(bad_rul, test_df=test_df, subset="FD001")


def test_document_conversion_and_idempotent_batch_ingestion_and_retrieval(monkeypatch) -> None:
    monkeypatch.setenv("MONGO_URI", "mongodb+srv://user:pw@cluster.example.net/")
    client = MongoDBClient(client_factory=FakePyMongoClient)
    repo = EngineDataRepository(client=client)
    repo.batch_size = 2  # Force multiple batches

    train_df, test_df, rul_df = _sample_cmapss_dfs()

    # First ingestion inserts all records
    summary_1 = repo.ingest_subset("FD001", train_df, test_df, rul_df, enforce_storage_check=True)
    assert summary_1.readings_upserted == 5
    assert summary_1.readings_matched == 0
    assert summary_1.metadata_upserted == 4
    assert summary_1.rul_upserted == 2

    # Verify compound unique indexes were created
    readings_col = client.get_collection("engine_readings")
    assert any(idx["unique"] and idx["name"] == "uniq_subset_split_unit_cycle" for idx in readings_col.indexes)
    assert readings_col.bulk_calls == 3  # 5 docs with batch_size=2 -> 3 batches

    # Second ingestion is idempotent (0 upserted, all matched)
    summary_2 = repo.ingest_subset("FD001", train_df, test_df, rul_df, enforce_storage_check=True)
    assert summary_2.readings_upserted == 0
    assert summary_2.readings_matched == 5
    assert summary_2.metadata_upserted == 0
    assert summary_2.metadata_matched == 4
    assert summary_2.rul_upserted == 0
    assert summary_2.rul_matched == 2

    # Verify counts & sorted retrieval
    counts = repo.get_collection_counts("FD001")
    assert counts == {"engine_readings": 5, "engine_metadata": 4, "test_rul_labels": 2}

    fetched_train = repo.fetch_engine_readings("FD001", "train", unit_number=1)
    assert list(fetched_train["cycle"]) == [1, 2]
    assert "operating_setting_1" in fetched_train.columns
    assert "sensor_21" in fetched_train.columns

    fetched_rul = repo.fetch_test_rul_labels("FD001")
    assert list(fetched_rul["unit_number"]) == [1, 2]
    assert list(fetched_rul["rul"]) == [112, 98]


def test_storage_limit_guard_blocks_oversized_upload(monkeypatch) -> None:
    monkeypatch.setenv("MONGO_URI", "mongodb+srv://user:pw@cluster.example.net/")
    almost_full_bytes = 512.0 * 1024.0 * 1024.0
    client = MongoDBClient(
        client_factory=lambda uri, **kw: FakePyMongoClient(uri, used_bytes=almost_full_bytes, **kw)
    )
    repo = EngineDataRepository(client=client)
    train_df, test_df, rul_df = _sample_cmapss_dfs()

    with pytest.raises(PredictiveMaintenanceException, match="Free Tier limit"):
        repo.ingest_subset("FD001", train_df, test_df, rul_df, enforce_storage_check=True)
