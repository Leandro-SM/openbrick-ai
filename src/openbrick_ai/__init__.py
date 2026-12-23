"""OpenBrick-AI: Open-Source AI & Automation Suite for Databricks SQL Warehouses."""

__version__ = "0.1.0"

from .warehouse import (
    BaseWarehouseClient,
    DatabricksConfig,
    DatabricksWarehouseClient,
    DemoLakehouseClient,
    SQLGuardrailError,
    create_client,
    validate_sql_safety,
)
from .llm import LLMConfig, LLMEngine
from .batch_ai import BatchAIRunner, BatchRunResult, BATCH_PRESETS
from .governance import GovernanceAuditResult, GovernanceAuditor
from .automations import (
    BusinessReportBuilder,
    BusinessReportResult,
    JobFailureDoctor,
    WebhookDispatcher,
    export_playbook_bundle,
)

__all__ = [
    "__version__",
    "BaseWarehouseClient",
    "DatabricksConfig",
    "DemoLakehouseClient",
    "DatabricksWarehouseClient",
    "SQLGuardrailError",
    "create_client",
    "validate_sql_safety",
    "LLMConfig",
    "LLMEngine",
    "BatchAIRunner",
    "BatchRunResult",
    "BATCH_PRESETS",
    "GovernanceAuditor",
    "GovernanceAuditResult",
    "BusinessReportBuilder",
    "BusinessReportResult",
    "JobFailureDoctor",
    "WebhookDispatcher",
    "export_playbook_bundle",
]
