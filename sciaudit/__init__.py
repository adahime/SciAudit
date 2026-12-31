"""SciAudit: Decoupled Cross-Discipline Scientific ML Forensic Auditing Engine.

Strict zero heavy dependencies: Python standard library + NumPy only.
"""

from .core.contract import load_contract, verify_contract
from .core.dual_track_compiler import build_frozen_audit_ledger, compile_verified_dual_track_pack
from .core.leakage import (
    audit_group_isolation_tables,
    audit_single_table_split_column,
    audit_split_leakage,
    audit_tabular_split_tables,
)
from .core.statcheck import (
    audit_cross_table_ci_consistency,
    audit_stat_file,
    audit_table_stats,
    audit_tables_suite,
    exact_binomial_test,
    exact_mcnemar_test,
    paired_z_sensitivity_check,
)
from .core.taint_ast import scan_python_taint
from .engine import (
    VERSION,
    audit_directory,
    audit_targets,
    get_domain_checker,
    list_registered_domains,
    register_domain_checker,
)
from .io_utils import read_code_file, read_tables, write_xlsx
from .profiler import profile_directory
from .profiles.loader import discover_builtin_profiles, load_profile, parse_yaml_subset
from .types import (
    Alert,
    AuditAlert,
    AuditReport,
    CodeDocument,
    DomainCheckContext,
    DomainChecker,
    ProfileDetectionResult,
    ProfileSpec,
    TableData,
)

__version__ = VERSION

__all__ = [
    "Alert",
    "AuditAlert",
    "AuditReport",
    "CodeDocument",
    "DomainCheckContext",
    "DomainChecker",
    "ProfileDetectionResult",
    "ProfileSpec",
    "TableData",
    "VERSION",
    "__version__",
    "audit_cross_table_ci_consistency",
    "audit_directory",
    "audit_targets",
    "build_frozen_audit_ledger",
    "compile_verified_dual_track_pack",
    "audit_group_isolation_tables",
    "audit_single_table_split_column",
    "audit_split_leakage",
    "audit_stat_file",
    "audit_table_stats",
    "audit_tables_suite",
    "audit_tabular_split_tables",
    "discover_builtin_profiles",
    "exact_binomial_test",
    "exact_mcnemar_test",
    "get_domain_checker",
    "list_registered_domains",
    "load_contract",
    "load_profile",
    "paired_z_sensitivity_check",
    "parse_yaml_subset",
    "profile_directory",
    "read_code_file",
    "read_tables",
    "register_domain_checker",
    "scan_python_taint",
    "verify_contract",
    "write_xlsx",
]
