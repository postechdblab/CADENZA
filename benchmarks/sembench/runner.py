"""Dispatch one query through an explicitly configured, installed connector."""
from importlib import import_module
from pathlib import Path

from .catalog import resolve_query


def execute_query(scenario: str, query_id: str | int, *, files_dir: str | Path,
                  scale_factor: int, cadenza_config):
    """Return the source query's DataFrame/Series (no benchmark metrics).

    The caller must install LotusConnector using this same cadenza_config,
    configure model/resource roles and LOTUS fallback LMs, and uninstall it
    in a finally block. See README.md. Execution can incur model API costs.
    Queries and the process-global LOTUS connector are not thread-safe.
    """
    scenario, qid = resolve_query(scenario, query_id)
    if isinstance(scale_factor, bool) or not isinstance(scale_factor, int) or scale_factor <= 0:
        raise ValueError("scale_factor must be a positive integer")
    files = Path(files_dir).expanduser().absolute()
    data_dir = files / scenario / "data" / f"sf_{scale_factor}"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Prepared SemBench data directory not found: {data_dir}")

    # These are the two config fields mutated by the extracted query bodies.
    overrides = [(section, field, getattr(section, field))
                 for section, field in (
                     (getattr(cadenza_config, "common", None), "sample_size"),
                     (getattr(cadenza_config, "logical", None), "b_log"),
                 ) if section is not None]
    try:
        prefix = "benchmarks.sembench.queries"
        if scenario in {"cars", "ecomm"}:
            module = import_module(f"{prefix}.{scenario}.q{qid}")
            if scenario == "cars":
                return module.run(str(files / "cars"), scale_factor)
            return module.run(str(data_dir))
        module = import_module(f"{prefix}.{scenario}")
        context = module.CadenzaRunner(files, scenario, scale_factor, cadenza_config)
        return getattr(context, f"_execute_q{qid}")()
    finally:
        for section, field, value in overrides:
            setattr(section, field, value)
