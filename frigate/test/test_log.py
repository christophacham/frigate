import os
import subprocess
import sys
import unittest

from frigate.log import LogPipe


class TestLogPipe(unittest.TestCase):
    def test_survives_non_utf8_output(self):
        pipe = LogPipe("test.logpipe")
        os.write(pipe.fileno(), b"cuInit(0) failed -> \x80\xd3\xf1?CX:\n")
        os.write(pipe.fileno(), b"next line\n")
        pipe.close()
        pipe.join(timeout=5)

        self.assertFalse(pipe.is_alive())
        self.assertEqual(
            list(pipe.deque),
            ["cuInit(0) failed -> ���?CX:", "next line"],
        )


class TestSuppressOsOutput(unittest.TestCase):
    def test_discards_large_writes_without_deadlocking(self):
        # Run in a child process with a bounded timeout so a pipe-buffer
        # deadlock regression fails fast instead of hanging the test runner.
        code = (
            "import os\n"
            "from frigate.log import suppress_os_output\n"
            "payload = b'x' * (128 * 1024)\n"
            "@suppress_os_output\n"
            "def noisy():\n"
            "    os.write(1, payload)\n"
            "    os.write(2, payload)\n"
            "    return 'ok'\n"
            "print(noisy())\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "ok\n")
        self.assertEqual(proc.stderr, "")


if __name__ == "__main__":
    unittest.main()
