"""MongoDB Atlas connection manager using environment variables and PyMongo."""

import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.constants import (
    DATABASE_CONFIG_PATH,
    DEFAULT_DATABASE_NAME,
    MONGODB_DATABASE_ENV_KEY,
    MONGODB_URI_ENV_KEY,
    MONGO_DATABASE_ENV_KEY,
    MONGO_URI_ENV_KEY,
)
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import read_yaml

logger = get_logger(__name__)

_PLACEHOLDER_MARKERS = ("<username>", "<password>", "<cluster-url>")


def _load_dotenv_if_available() -> None:
    """Load local .env file if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


class MongoDBClient:
    """Manages MongoDB Atlas connections without hardcoding or logging credentials."""

    def __init__(
        self,
        database_name: Optional[str] = None,
        config_path: Path = DATABASE_CONFIG_PATH,
        client_factory: Optional[Callable[..., Any]] = None,
        load_env: bool = True,
    ) -> None:
        if load_env:
            _load_dotenv_if_available()
        self.config: Dict[str, Any] = read_yaml(config_path)["mongodb"]
        self.database_name: str = (
            database_name
            or os.getenv(MONGO_DATABASE_ENV_KEY)
            or os.getenv(MONGODB_DATABASE_ENV_KEY)
            or self.config.get("default_database_name", DEFAULT_DATABASE_NAME)
        )
        self._client_factory = client_factory
        self._client: Any = None
        self._db: Any = None

    @staticmethod
    def _resolve_uri() -> str:
        """Read MongoDB URI from environment variables and validate non-placeholder value."""
        uri = os.getenv(MONGO_URI_ENV_KEY) or os.getenv(MONGODB_URI_ENV_KEY) or ""
        uri = uri.strip()
        if not uri:
            raise PredictiveMaintenanceException(
                "MongoDB URI is not set. Configure MONGO_URI in your local .env file."
            )
        if any(marker in uri for marker in _PLACEHOLDER_MARKERS):
            raise PredictiveMaintenanceException(
                "MongoDB URI still contains placeholder values. Update MONGO_URI in .env."
            )
        return uri

    @property
    def is_configured(self) -> bool:
        """Return True if a non-placeholder MongoDB URI is present in environment variables."""
        uri = (os.getenv(MONGO_URI_ENV_KEY) or os.getenv(MONGODB_URI_ENV_KEY) or "").strip()
        return bool(uri) and not any(marker in uri for marker in _PLACEHOLDER_MARKERS)

    def connect(self) -> Any:
        """Establish a connection to MongoDB Atlas and verify connectivity with ping."""
        if self._client is not None and self._db is not None:
            return self._db

        try:
            uri = self._resolve_uri()
            ingestion_cfg = self.config.get("ingestion", {})
            server_selection_timeout_ms = int(ingestion_cfg.get("server_selection_timeout_ms", 5000))
            connect_timeout_ms = int(ingestion_cfg.get("connect_timeout_ms", 5000))
            socket_timeout_ms = int(ingestion_cfg.get("socket_timeout_ms", 20000))

            if self._client_factory is not None:
                client = self._client_factory(
                    uri,
                    serverSelectionTimeoutMS=server_selection_timeout_ms,
                    connectTimeoutMS=connect_timeout_ms,
                    socketTimeoutMS=socket_timeout_ms,
                )
            else:
                try:
                    from pymongo import MongoClient
                except ImportError as exc:
                    raise PredictiveMaintenanceException(
                        "pymongo is not installed. Run 'pip install pymongo dnspython'."
                    ) from exc

                client = MongoClient(
                    uri,
                    serverSelectionTimeoutMS=server_selection_timeout_ms,
                    connectTimeoutMS=connect_timeout_ms,
                    socketTimeoutMS=socket_timeout_ms,
                )

            # Verify connectivity without ever logging the URI or credentials
            client.admin.command("ping")
            self._client = client
            self._db = client[self.database_name]
            logger.info("Successfully connected to MongoDB database '%s'.", self.database_name)
            return self._db
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            logger.error("Failed to connect to MongoDB database '%s'.", self.database_name)
            raise PredictiveMaintenanceException(
                f"MongoDB connection error for database '{self.database_name}': {type(exc).__name__}"
            ) from exc

    def get_database(self) -> Any:
        """Return the active database handle, connecting if needed."""
        return self.connect()

    def get_collection(self, collection_name: str) -> Any:
        """Return a collection handle from the configured database."""
        db = self.get_database()
        return db[collection_name]

    def get_storage_stats(self) -> Dict[str, float]:
        """Return database storage metrics in MB from MongoDB dbStats."""
        db = self.get_database()
        stats = db.command("dbStats")
        bytes_per_mb = 1024.0 * 1024.0
        data_mb = float(stats.get("dataSize", 0.0)) / bytes_per_mb
        storage_mb = float(stats.get("storageSize", 0.0)) / bytes_per_mb
        index_mb = float(stats.get("indexSize", 0.0)) / bytes_per_mb
        return {
            "data_size_mb": round(data_mb, 3),
            "storage_size_mb": round(storage_mb, 3),
            "index_size_mb": round(index_mb, 3),
            "total_size_mb": round(storage_mb + index_mb, 3),
        }

    def close(self) -> None:
        """Close the MongoDB client connection if open."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
            logger.info("Closed MongoDB connection for database '%s'.", self.database_name)

    def __enter__(self) -> "MongoDBClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
