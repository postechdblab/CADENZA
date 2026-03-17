"""
connectors — Pluggable integration layer.

Cadenza can run standalone or attach to an external semantic-operator
framework (e.g. LOTUS).  Each connector knows how to intercept the host
system's operator calls and route them through CadenzaOrchestrator.

Usage:
    from cadenza.connectors import LotusConnector

    conn = LotusConnector(cadenza_config=cfg)
    conn.install()          # patches LOTUS sem_ops
    # ... use LOTUS normally — Cadenza optimises under the hood ...
    conn.uninstall()        # restores original behaviour
"""

from cadenza.connectors.base import AbstractConnector
from cadenza.connectors.lotus import LotusConnector

__all__ = [
    "AbstractConnector",
    "LotusConnector",
]
