"""Interactive and redirected CLI progress must use readable terminal defaults."""
from __future__ import annotations

import contextlib
import io
import json
import re
import threading
import unittest
from unittest import mock

from rich.console import Console

from colabcola.console import ConsoleUI, emit_json
from colabcola.workflow import _Tee


class Terminal(io.StringIO):
    def isatty(self):
        return True


class ConsoleContrastTests(unittest.TestCase):
    def test_terminal_and_piped_preflight_have_identical_readable_text(self):
        tty = Terminal()
        plain = io.StringIO()
        # Force the real Rich renderer's ANSI support independently of CI's
        # terminal/OS, while exercising ConsoleUI's isatty dispatch.
        def real_console(**kwargs):
            return Console(**kwargs, force_terminal=True, color_system="standard",
                           legacy_windows=False, width=200)

        with mock.patch("rich.console.Console", side_effect=real_console) as factory:
            interactive, redirected = ConsoleUI(tty), ConsoleUI(plain)
            self.assertEqual(factory.call_count, 1)
            for ui in (interactive, redirected):
                ui.say("Preflight: 14/14 checks passed")
                ui.say("Result: SUCCESS - verified final artifacts")
                ui.error("problem", command="run")
        # SGR 1 (bold) and its reset are fine; no color/dim overrides.
        styles = re.findall(r"\x1b\[([0-9;:]*)m", tty.getvalue())
        self.assertTrue(styles)
        self.assertTrue(all(code in ("", "0", "1", "22") for code in styles), styles)
        self.assertNotIn("\x1b", plain.getvalue())
        self.assertEqual(re.sub(r"\x1b\[[0-9;:]*m", "", tty.getvalue()), plain.getvalue())
        self.assertIn("[colabcola] Preflight: 14/14 checks passed", plain.getvalue())

    def test_launch_tee_retains_plain_redacted_log_and_json_stdout(self):
        stream, log = Terminal(), io.StringIO()
        tee = _Tee(stream, log, "stderr", threading.RLock())
        self.assertTrue(tee.isatty())
        tee.write("\x1b[1mPreflight: \x1b[0m")
        tee.write("14/14 checks passed\n")
        tee.write("access_\x1b[1mtoken\x1b[0m=PRIVATE\n")
        tee.finish()
        self.assertIn("\x1b[1m", stream.getvalue())
        self.assertNotIn("\x1b", log.getvalue())
        self.assertIn("Preflight: 14/14 checks passed", log.getvalue())
        self.assertIn("access_token=[redacted]", log.getvalue())
        self.assertNotIn("PRIVATE", log.getvalue())
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            emit_json({"state": "passed", "checks": 14})
        self.assertEqual(json.loads(stdout.getvalue()), {"state": "passed", "checks": 14})


if __name__ == "__main__":
    unittest.main()
