"""
App configuration.
"""
import json
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

# app/config.py -> app/ -> project root
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

load_dotenv(ROOT_DIR / ".env", override=True)


class Settings:
    """Runtime configuration for the fraud detection platform."""

    APP_NAME = os.getenv("APP_NAME", "MAFeh")
    # The model needs a simulator "source"; wallet transactions and the staff form use this one (never user-chosen).
    WALLET_MODEL_SOURCE = os.getenv("WALLET_MODEL_SOURCE", "paysim")
    HOST = os.getenv("APP_HOST", "127.0.0.1")
    PORT = int(os.getenv("APP_PORT", "8000"))
    RELOAD = os.getenv("APP_RELOAD", "true").lower() == "true"

    # Frontend assets
    TEMPLATES_DIR = BASE_DIR / "templates"
    STATIC_DIR = BASE_DIR / "static"

    # ML artifacts (model + generated reports live alongside the training code).
    MODEL_DIR = BASE_DIR / "models"
    ACTIVE_SCHEMA_PATH = MODEL_DIR / "active_schema.json"

    # Original source CSVs remain in data/; prepared, disjoint splits live below.
    DATA_DIR = ROOT_DIR / "data"
    DATA_PROCESSED_DIR = DATA_DIR / "processed"
    POOLED_DIR = DATA_DIR / "pooled"

    # PostgreSQL (Supabase) connection string, e.g.
    # postgresql://postgres:[PASSWORD]@db.[PROJECT-REF].supabase.co:5432/postgres
    DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

    # Research evaluation settings
    FAIRNESS_THRESHOLD = float(os.getenv("FAIRNESS_THRESHOLD", "0.1"))
    RF_N_ESTIMATORS = int(os.getenv("RF_N_ESTIMATORS", "200"))
    XGB_N_ESTIMATORS = int(os.getenv("XGB_N_ESTIMATORS", "150"))
    LGBM_N_ESTIMATORS = int(os.getenv("LGBM_N_ESTIMATORS", "150"))
    _max_depth = os.getenv("RF_MAX_DEPTH", "")
    RF_MAX_DEPTH = int(_max_depth) if _max_depth.strip() else None
    TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
    RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
    CV_SPLITS = int(os.getenv("CV_SPLITS", "3"))
    # Random-search configurations per boosted family and feature set (trial 0 = defaults).
    TUNING_TRIALS = int(os.getenv("TUNING_TRIALS", "6"))
    MODEL_N_JOBS = int(os.getenv("MODEL_N_JOBS", str(max(1, (os.cpu_count() or 2) - 1))))

    # Sampling from the pooled dataset (8.5 GB RAM target). Train keeps EVERY
    # fraud row plus a seeded uniform sample of legitimate rows; the later
    # splits are seeded uniform samples at their natural fraud rate.
    TRAIN_LEGIT_ROWS = int(os.getenv("TRAIN_LEGIT_ROWS", "400000"))
    VALIDATION_ROWS = int(os.getenv("VALIDATION_ROWS", "400000"))
    THRESHOLD_ROWS = int(os.getenv("THRESHOLD_ROWS", "400000"))
    TEST_ROWS = int(os.getenv("TEST_ROWS", "800000"))
    MAX_SHAP_ROWS = int(os.getenv("MAX_SHAP_ROWS", "500"))
    SHAP_BACKGROUND_ROWS = int(os.getenv("SHAP_BACKGROUND_ROWS", "100"))
    BOOTSTRAP_REPLICATES = int(os.getenv("BOOTSTRAP_REPLICATES", "200"))
    # simC_income_band: the simulated attribute with the largest baseline gap (scenario C).
    SERVED_MITIGATION_ATTRIBUTE = os.getenv("SERVED_MITIGATION_ATTRIBUTE", "simC_income_band")
    MITIGATION_ATTRIBUTES = tuple(
        a.strip() for a in os.getenv(
            "MITIGATION_ATTRIBUTES",
            "source,txn_type,amount_band,simA_residence,simB_residence,simC_residence,simC_income_band"
        ).split(",") if a.strip()
    )


    MAX_BATCH_ROWS = int(os.getenv("MAX_BATCH_ROWS", "5000"))
    MAX_BATCH_BYTES = int(os.getenv("MAX_BATCH_BYTES", str(10 * 1024 * 1024)))
    # A single-transaction JSON body is a few hundred bytes; anything far larger is rejected (413).
    MAX_JSON_BYTES = int(os.getenv("MAX_JSON_BYTES", str(16 * 1024)))
    API_RATE_LIMIT_PER_MINUTE = int(os.getenv("API_RATE_LIMIT_PER_MINUTE", "600"))
    API_RATE_BURST = int(os.getenv("API_RATE_BURST", "60"))
    BATCH_RATE_COST = int(os.getenv("BATCH_RATE_COST", "20"))

    # --- Authentication ---
    _env_secret_key = os.getenv("SECRET_KEY", "").strip()
    SECRET_KEY = _env_secret_key or secrets.token_hex(32)
    SECRET_KEY_WAS_GENERATED = not bool(_env_secret_key)
    SESSION_MAX_AGE_SECONDS = int(os.getenv("SESSION_MAX_AGE_SECONDS", str(8 * 3600)))

    # Static bearer token required by POST /api/predict, /api/predict/batch,
    # and GET /api/schema (Authorization: Bearer <API_KEY>).
    API_KEY = os.getenv("API_KEY", "").strip()


    ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "").strip()
    ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "").strip()

    def discover_datasets(self) -> "list[Path]":
        """Prepared training partitions; raw CSVs must first be processed."""
        if not self.DATA_PROCESSED_DIR.exists():
            return []
        return sorted(
            path / "train.csv.gz"
            for path in self.DATA_PROCESSED_DIR.iterdir()
            if path.is_dir() and (path / "manifest.json").is_file() and (path / "train.csv.gz").is_file()
        )

    def schema_dir(self, schema_name: str) -> Path:
        d = self.MODEL_DIR / schema_name
        d.mkdir(parents=True, exist_ok=True)
        return d


    # Model versioning: every `python train.py` run for a schema creates a
    # new numbered version under <schema>/versions/<n>/ instead of
    # overwriting the previous one, so a bad retrain can be rolled back and
    # past accuracy/fairness scores stay available for comparison.
    def versions_dir(self, schema_name: str) -> Path:
        d = self.schema_dir(schema_name) / "versions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def version_dir(self, schema_name: str, version: int) -> Path:
        d = self.versions_dir(schema_name) / str(version)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def list_versions(self, schema_name: str) -> "list[int]":
        """All version numbers that exist on disk for a schema, ascending."""
        versions = []
        for entry in self.versions_dir(schema_name).iterdir():
            if entry.is_dir() and entry.name.isdigit():
                versions.append(int(entry.name))
        return sorted(versions)

    def next_version(self, schema_name: str) -> int:
        existing = self.list_versions(schema_name)
        return (existing[-1] + 1) if existing else 1

    def current_version_path(self, schema_name: str) -> Path:
        return self.schema_dir(schema_name) / "current_version.json"

    def get_current_version(self, schema_name: str) -> "int | None":
        path = self.current_version_path(schema_name)
        if path.exists():
            try:
                return json.loads(path.read_text())["version"]
            except (json.JSONDecodeError, KeyError, OSError):
                pass
        versions = self.list_versions(schema_name)
        return versions[-1] if versions else None

    def set_current_version(self, schema_name: str, version: int) -> None:
        if version not in self.list_versions(schema_name):
            raise ValueError(f"Version {version} does not exist for schema '{schema_name}'.")
        self.current_version_path(schema_name).write_text(json.dumps({"version": version}))

    def _resolve_version(self, schema_name: str, version: "int | None") -> int:
        v = version if version is not None else self.get_current_version(schema_name)
        if v is None:
            raise ValueError(f"No trained version found for schema '{schema_name}'.")
        return v

    def model_path(self, schema_name: str, version: "int | None" = None) -> Path:
        return self.version_dir(schema_name, self._resolve_version(schema_name, version)) / "saved_model.pkl"

    def metrics_path(self, schema_name: str, version: "int | None" = None) -> Path:
        return self.version_dir(schema_name, self._resolve_version(schema_name, version)) / "metrics.json"

    def fairness_report_path(self, schema_name: str, version: "int | None" = None) -> Path:
        return self.version_dir(schema_name, self._resolve_version(schema_name, version)) / "fairness_report.json"

    def shap_report_path(self, schema_name: str, version: "int | None" = None) -> Path:
        return self.version_dir(schema_name, self._resolve_version(schema_name, version)) / "shap_report.json"

    def training_summary_path(self, schema_name: str, version: "int | None" = None) -> Path:
        return self.version_dir(schema_name, self._resolve_version(schema_name, version)) / "training_summary.json"

    def is_trained(self, schema_name: str) -> bool:
        """Non-raising check: does this schema have a current version with a
        model file on disk? Use this before calling model_path() etc. with
        no explicit version, since those raise if nothing has been trained."""
        version = self.get_current_version(schema_name)
        if version is None:
            return False
        return self.model_path(schema_name, version=version).exists()

    def list_trained_schemas(self) -> "list[str]":
        """Every schema name under app/models/ that has at least one trained
        (current) version -- i.e. every model /results and /dashboard can show."""
        if not self.MODEL_DIR.exists():
            return []
        return sorted(
            entry.name
            for entry in self.MODEL_DIR.iterdir()
            if entry.is_dir() and self.get_current_version(entry.name) is not None
        )

    def get_active_schema_name(self) -> "str | None":
        """Which schema's model the web app currently serves, set by
        train.py after training. None if nothing has been trained yet."""
        if not self.ACTIVE_SCHEMA_PATH.exists():
            return None
        try:
            return json.loads(self.ACTIVE_SCHEMA_PATH.read_text())["schema_name"]
        except (json.JSONDecodeError, KeyError, OSError):
            return None

    def set_active_schema_name(self, schema_name: str) -> None:
        self.ACTIVE_SCHEMA_PATH.write_text(json.dumps({"schema_name": schema_name}))


settings = Settings()

for _dir in (settings.MODEL_DIR, settings.DATA_DIR, settings.DATA_PROCESSED_DIR, settings.STATIC_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
