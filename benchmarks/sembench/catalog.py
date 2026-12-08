"""Dependency-free catalog of the five-scenario, 55-query workload."""

QUERY_IDS = {
    "movie": tuple(str(n) for n in range(1, 11)),
    "animals": tuple(str(n) for n in range(1, 11)),
    "mmqa": ("1", "2a", "2b", "3a", "3f", "4", "5", "6a", "6b", "6c", "7"),
    "ecomm": tuple(str(n) for n in range(1, 15)),
    "cars": tuple(str(n) for n in range(1, 11)),
}


def resolve_query(scenario: str, query_id: str | int) -> tuple[str, str]:
    """Validate a catalog key before constructing any module or file path."""
    if scenario not in QUERY_IDS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {tuple(QUERY_IDS)}")
    qid = str(query_id).lower().removeprefix("q")
    if qid not in QUERY_IDS[scenario]:
        raise ValueError(f"Unknown {scenario} query {query_id!r}; choose from {QUERY_IDS[scenario]}")
    return scenario, qid
