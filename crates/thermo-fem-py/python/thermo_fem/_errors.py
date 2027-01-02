"""Exceptions of the package."""

from collections.abc import Mapping
from typing import Any


class Error(Exception):
    """Base of all exceptions of this package. Files that cannot be read or written raise ``OSError`` instead."""


class _CaseError(Error):
    """Error that one of several load cases can have."""

    def __init__(self, message: str, results: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.results: Mapping[str, Any] = results or {}


class InputError(_CaseError, ValueError):
    """The mesh, the model or a load is wrong. The message names the entry.

    Attributes:
        results: Results of the other load cases by name, if only the load of one is wrong.

    """


class SolveError(_CaseError, RuntimeError):
    """The input is complete, but there is no solution or it cannot be found.

    Attributes:
        results: Results of the other load cases by name, and what there is of those that failed: the output times that
            a transient case reached, and temperatures without the deformation that failed.

    """


class MissingResultError(Error, AttributeError):
    """The model does not calculate this result, such as a displacement without supports."""
