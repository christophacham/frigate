import os
import unittest

from frigate.log import LogPipe, suppress_os_output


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
        # Exceeds the 64 KiB POSIX pipe buffer that previously deadlocked os.pipe()
        payload = b"x" * (128 * 1024)

        @suppress_os_output
        def noisy() -> str:
            os.write(1, payload)
            os.write(2, payload)
            return "ok"

        self.assertEqual(noisy(), "ok")


if __name__ == "__main__":
    unittest.main()
