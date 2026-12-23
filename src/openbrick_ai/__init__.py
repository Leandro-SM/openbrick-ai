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
from .test_data import (
    TEST_TABLE_PRESETS,
    TestTableGenerator,
    TestTableResult,
    infer_table_name_from_prompt,
    normalize_table_identifier,
    sanitize_sql_identifier,
)
from .notebook_ui import (
    build_executive_plotly_figure,
    display_card,
    render_batch_and_governance_card,
    render_environment_card,
    render_executive_report_card,
    render_gradio_launch_card,
    render_install_banner,
    render_seed_result_card,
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
    "TEST_TABLE_PRESETS",
    "TestTableGenerator",
    "TestTableResult",
    "infer_table_name_from_prompt",
    "normalize_table_identifier",
    "sanitize_sql_identifier",
    "build_executive_plotly_figure",
    "display_card",
    "render_batch_and_governance_card",
    "render_environment_card",
    "render_executive_report_card",
    "render_gradio_launch_card",
    "render_install_banner",
    "render_seed_result_card",
]
