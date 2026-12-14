"""Test isolation.

- Every OCSF event a test emits goes to a scratch LLMWAF_HOME, never to the real chains; the SLA folder,
  desktop notifications, the inference
  gate and ban list too (LLMWAF_GATE_DIR, <home>/bans.sqlite), so tests never queue behind live traffic.
- This folder is a package (llmwaf). pytest runs in importlib mode (pyproject.toml), so it does not put
  the parent folder, which holds older copies of bench scripts, on sys.path; this puts the code under test
  (this folder, bench/, tests/) first and drops the parent if anything added it.
"""
import os
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
os.environ["LLMWAF_HOME"] = tempfile.mkdtemp(prefix="llmwaf-tests-")
# the inference gate is machine-wide (~/.llmwaf/gate): tests get their own, never the live proxy's queue
os.environ["LLMWAF_GATE_DIR"] = os.path.join(os.environ["LLMWAF_HOME"], "gate")
# the SLA folder defaults to <this folder>/sla, the live one: calibration logs and SLA files go to scratch
os.environ["SAFEAGENTS_SLA_DIR"] = os.path.join(os.environ["LLMWAF_HOME"], "sla")
# a notice a test triggers must not reach the operator's desktop (tests that check toasts pass desktop=)
os.environ["LLMWAF_NOTIFY_DESKTOP"] = "0"
# models, runtimes, serve state and consent prompts live under the localize root (~/.llmwaf): a test that reaches a
# catalogued judge gets an empty scratch root ("not localized"), never the operator's models or a consent toast
os.environ["LLMWAF_LOCALIZE_ROOT"] = os.path.join(os.environ["LLMWAF_HOME"], "localize")
os.environ.pop("LLMWAF_RUNTIMES", None)
_PARENT = os.path.dirname(SA)


def _front():
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _PARENT]
    for p in (HERE, os.path.join(SA, "bench"), SA):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    for name, mod in list(sys.modules.items()):     # a module already imported from the parent: drop it
        f = getattr(mod, "__file__", None) or ""
        if f and os.path.dirname(os.path.abspath(f)) == _PARENT:
            del sys.modules[name]


_front()


def pytest_collect_file(file_path, parent):
    _front()
    return None


def pytest_runtest_setup(item):
    # A fresh inference gate and ban list per test (set before setUpClass copies the environment for its subprocesses):
    # a daemon thread an earlier test left behind -- a calibration against a dead endpoint, a slow fake --
    # keeps its own gate and cannot hold this test's slot.
    _front()
    import gate
    d = tempfile.mkdtemp(prefix="gate-", dir=os.environ["LLMWAF_HOME"])
    os.environ["LLMWAF_GATE_DIR"] = d
    os.environ["LLMWAF_BANS"] = os.path.join(d, "bans.sqlite")    # and its own ban list
    gate._GATE = None


class _Drained:
    """A child's output read on a thread as it comes. An unread pipe fills, the child blocks on its next
    write, and a proxy under test stops answering; .read() returns what it wrote so far."""

    def __init__(self, pipe):
        self._lines = []
        self._thread = threading.Thread(target=lambda: self._lines.extend(pipe), daemon=True)
        self._thread.start()

    def read(self):
        self._thread.join(2)
        return "".join(self._lines)


def drain(proc):
    """Popen(..., stdout=PIPE) for a long-lived child: keep its pipe flowing (see _Drained)."""
    proc.stdout = _Drained(proc.stdout)
    return proc


def set_env(test, **values):
    """Set environment variables for one test and put back what was there before (not pop: that would drop
    the scratch folders set above for every test that runs after it)."""
    from unittest import mock
    patch = mock.patch.dict(os.environ, {k: str(v) for k, v in values.items()})
    patch.start()
    test.addCleanup(patch.stop)
