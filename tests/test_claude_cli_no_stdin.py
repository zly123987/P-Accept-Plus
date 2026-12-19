"""Claude CLI adapter feeds `claude -p` the prompt on stdin, never p-accept's own stdin.

The prompt travels on stdin because Linux caps a single argv entry at 128 KiB."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from p_accept.evaluators import cli_adapters
from p_accept.evaluators.cli_adapters import ClaudeCLIOfflineEvaluator

pytestmark = pytest.mark.skipif(not Path("/bin/sh").exists(), reason="/bin/sh not available")


@pytest.mark.parametrize("pipe_open", [False, True])
def test_claude_adapter_closes_stdin(monkeypatch, tmp_path, pipe_open):
    # Fake `claude` that reads stdin to EOF, as the real CLI does for `cat file | claude -p`.
    # PATH holds only the fake and system dirs, so a failed exec cannot fall through to a real CLI.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    seen = tmp_path / "stdin_seen.txt"
    fake = bin_dir / "claude"
    fake.write_text(f"#!/bin/sh\ncat > '{seen}'\nprintf '%s\\n' '{{\"result\": \"{{\\\"ok\\\": 1}}\"}}'\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin")
    assert shutil.which("claude") == str(fake)
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)

    # Make p-accept's stdin a pipe holding text, left open or closed by its writer.
    r, w = os.pipe()
    os.write(w, b"PIPED TEXT FROM THE PARENT SHELL")
    if not pipe_open:
        os.close(w)
    saved = os.dup(0)
    os.dup2(r, 0)
    os.close(r)
    try:
        resp = ClaudeCLIOfflineEvaluator(timeout=10).complete_json("s", "u", retries=1)
    finally:
        os.dup2(saved, 0)
        os.close(saved)
        if pipe_open:
            os.close(w)

    assert resp.parsed == {"ok": 1}
    sent = seen.read_text()
    assert "PIPED TEXT FROM THE PARENT SHELL" not in sent
    assert sent.startswith("u") and "Return ONLY a single valid JSON object." in sent
