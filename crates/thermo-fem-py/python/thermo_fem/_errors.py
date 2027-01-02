"""Exceptions of the package."""

from collections.abc import Mapping
from typing import Any


class Error(Exception):
    """Base of all exceptions of this package. Files that cannot be read or written raise ``OSError`` instead."""


class InputError(Error, ValueError):
    """The mesh, the model or a load is wrong. The message names the entry."""


class SolveError(Error, RuntimeError):
    """The input is complete, but there is no solution or it cannot be found.

    Attributes:
        results: Results of the other load cases by name. A transient case has the output times that it reached.

    """

    def __init__(self, message: str, results: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.results: Mapping[str, Any] = results or {}


class MissingResultError(Error, AttributeError):
    """The model does not calculate this result, such as a displacement without supports."""
