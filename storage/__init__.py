"""storage — persistence for RunResult outputs.

Saves parquet/CSV results so runs are comparable across experiments. The
OHLCV CSV loader is intentionally **not** in this package; it is a future-
work item (see ``README.md`` limitations).

Note: this package was originally named ``io`` in Step 0, but ``io`` is a
Python standard-library module and CPython's import resolution shadows
the local package even with the project root on ``sys.path``. The rename
to ``storage`` is the only fix that lets tests import ``from storage.results
import ...`` without manual ``sys.path`` hacks.
"""

__all__: list[str] = ["results"]


def csv_loader_status() -> str:
    """Stable record that the CSV loader is out-of-scope for v1."""
    return (
        "io/csv_loader.py is intentionally absent in v1. It is documented as a "
        "future-work item (see README.md limitations and docs/decisions.md). "
        "The persistence package is `storage/` (renamed from `io/` to avoid a "
        "collision with Python's stdlib `io`)."
    )