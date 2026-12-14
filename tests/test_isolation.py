"""The suite must never touch the live SLA folder or the operator's desktop (conftest.py)."""
import os
import unittest
from unittest import mock

import escalation
import sla


class Isolation(unittest.TestCase):
    def test_the_sla_folder_is_scratch(self):
        d = os.path.abspath(sla.sla_dir(dict(sla.DEFAULTS)))
        self.assertTrue(d.startswith(os.path.abspath(os.environ["LLMWAF_HOME"])), d)

    def test_a_default_desktop_notice_starts_nothing(self):
        with mock.patch("subprocess.Popen") as popen:
            escalation.Notifier(channels=["desktop"]).send("sla", "title", "body")
        popen.assert_not_called()
