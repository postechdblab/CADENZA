"""
connectors/base.py
──────────────────────────────
AbstractConnector — interface that every connector must implement.
"""
from __future__ import annotations

import abc


class AbstractConnector(abc.ABC):
    """Base class for all Cadenza connectors.

    A connector knows how to attach Cadenza to an external system so that
    the system's semantic-operator calls are transparently routed through
    CadenzaOrchestrator.
    """

    @abc.abstractmethod
    def install(self) -> None:
        """Patch the external system to route calls through Cadenza."""

    @abc.abstractmethod
    def uninstall(self) -> None:
        """Restore the external system to its original behaviour."""

    @abc.abstractmethod
    def is_available(self) -> bool:
        """Return True if the external system is importable."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable connector name (e.g. 'lotus')."""

    @property
    def installed(self) -> bool:
        """Return True if the connector is currently active."""
        return getattr(self, "_installed", False)
