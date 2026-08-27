#!/usr/bin/env python
"""
Test runner.

Uses pytest when it is installed::

    pytest tests/

and otherwise falls back to a minimal built-in runner so the suite still runs
in environments without pytest::

    python tests/run_tests.py

The test modules themselves are written as ordinary pytest tests; this file
only provides enough of the ``pytest`` surface (``approx``, ``raises``,
``mark.skipif``) for them to execute unchanged.
"""

import importlib
import inspect
import os
import re
import sys
import traceback
import types

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS_DIR)

TEST_MODULES = [
    "test_trait_registry",
    "test_subspaces",
    "test_ground_distance",
    "test_optimal_transport",
    "test_metrics",
    "test_pipeline",
]


# ── Minimal pytest shim ──────────────────────────────────────────────────

def _install_pytest_shim() -> None:
    import numpy as np

    pytest = types.ModuleType("pytest")

    class _Approx:
        def __init__(self, value, abs_=None, rel=None):
            self.value, self.abs, self.rel = value, abs_, rel

        def _close(self, other):
            a = np.asarray(other, dtype=float)
            b = np.asarray(self.value, dtype=float)
            tol = self.abs if self.abs is not None else 1e-6
            rel = self.rel or 0.0
            return bool(np.all(np.abs(a - b) <= tol + rel * np.abs(b)))

        def __eq__(self, other):
            return self._close(other)

        def __ne__(self, other):
            return not self._close(other)

        def __repr__(self):
            return f"approx({self.value!r})"

    def approx(value, abs=None, rel=None):  # noqa: A002 - mirrors pytest's API
        return _Approx(value, abs, rel)

    class _Raises:
        def __init__(self, expected, match=None):
            self.expected, self.match = expected, match

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            if exc_type is None:
                raise AssertionError(f"DID NOT RAISE {self.expected}")
            if not issubclass(exc_type, self.expected):
                return False
            if self.match and not re.search(self.match, str(exc)):
                raise AssertionError(f"{self.match!r} not found in {str(exc)!r}")
            return True

    class _Mark:
        @staticmethod
        def skipif(condition, reason=""):
            def decorator(obj):
                obj.__skip__ = bool(condition)
                obj.__skip_reason__ = reason
                return obj

            return decorator

    pytest.approx = approx
    pytest.raises = lambda expected, match=None: _Raises(expected, match)
    pytest.mark = _Mark()
    pytest.skip = lambda reason="": (_ for _ in ()).throw(_Skip(reason))
    sys.modules["pytest"] = pytest


class _Skip(Exception):
    pass


# ── Fallback runner ──────────────────────────────────────────────────────

def _collect(module):
    """Yield ``(name, callable)`` for every test in *module*."""
    items, skipped = [], 0
    for name, obj in sorted(vars(module).items()):
        if name.startswith("test_") and inspect.isfunction(obj):
            items.append((name, obj))
        elif name.startswith("Test") and inspect.isclass(obj):
            if getattr(obj, "__skip__", False):
                skipped += sum(1 for m in dir(obj) if m.startswith("test_"))
                continue
            instance = obj()
            for method in sorted(dir(obj)):
                if method.startswith("test_"):
                    items.append((f"{name}::{method}", getattr(instance, method)))
    return items, skipped


def _run_fallback() -> int:
    _install_pytest_shim()
    sys.path.insert(0, ROOT)
    sys.path.insert(0, TESTS_DIR)

    total_pass = total_fail = total_skip = 0
    failures = []

    for mod_name in TEST_MODULES:
        try:
            module = importlib.import_module(mod_name)
        except ImportError as exc:
            print(f"{mod_name}: NOT COLLECTED ({exc})")
            continue

        items, skipped = _collect(module)
        total_skip += skipped
        passed = failed = 0

        for name, fn in items:
            try:
                fn()
                passed += 1
            except _Skip:
                total_skip += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                failures.append((f"{mod_name}::{name}", exc, traceback.format_exc()))

        total_pass += passed
        total_fail += failed
        status = "OK" if failed == 0 else "FAILED"
        print(f"{mod_name:<28} {passed:>3} passed, {failed:>2} failed  [{status}]")

    if failures:
        print("\n" + "=" * 70)
        print("FAILURES")
        print("=" * 70)
        for name, exc, tb in failures:
            print(f"\n--- {name}\n{type(exc).__name__}: {exc}")
            print(tb.rstrip())

    print("\n" + "-" * 70)
    print(f"TOTAL: {total_pass} passed, {total_fail} failed, {total_skip} skipped")
    return 1 if total_fail else 0


def main() -> int:
    try:
        import pytest  # noqa: F401

        has_pytest = True
    except ImportError:
        has_pytest = False

    if has_pytest:
        import pytest

        return pytest.main([TESTS_DIR, "-q"])

    print("pytest not installed — using the built-in fallback runner.\n")
    return _run_fallback()


if __name__ == "__main__":
    sys.exit(main())
