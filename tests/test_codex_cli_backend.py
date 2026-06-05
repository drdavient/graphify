"""Tests for the `codex-cli` backend."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from graphify import llm


_EXTRACTION = {
    "nodes": [
        {"id": "foo_module", "label": "Foo", "file_type": "document", "source_file": "foo.md"},
        {"id": "foo_greet", "label": "greet", "file_type": "code", "source_file": "foo.md"},
    ],
    "edges": [
        {
            "source": "foo_module",
            "target": "foo_greet",
            "relation": "references",
            "confidence": "EXTRACTED",
            "confidence_score": 1.0,
        },
    ],
    "hyperedges": [],
}


@pytest.fixture
def fake_codex(monkeypatch):
    completed = MagicMock(returncode=0, stdout="final message", stderr="")

    def fake_run(argv, **_kwargs):
        output_path = argv[argv.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(_EXTRACTION, handle)
        return completed

    monkeypatch.setattr(llm, "_response_is_hollow", lambda raw, parsed: False)
    with patch("platform.system", return_value="Linux"), \
         patch("shutil.which", return_value="/fake/bin/codex"), \
         patch("subprocess.run", side_effect=fake_run) as run:
        yield run


def test_backend_registered_with_zero_cost():
    assert "codex-cli" in llm.BACKENDS
    pricing = llm.BACKENDS["codex-cli"]["pricing"]
    assert pricing["input"] == 0.0
    assert pricing["output"] == 0.0
    assert llm.estimate_cost("codex-cli", 1_000_000, 1_000_000) == 0.0


def test_output_schema_is_strict_for_codex_structured_outputs():
    schema = llm._codex_cli_output_schema()

    assert schema["additionalProperties"] is False
    assert schema["properties"]["nodes"]["items"]["additionalProperties"] is False
    assert schema["properties"]["edges"]["items"]["additionalProperties"] is False


def test_returns_parsed_nodes_and_edges(fake_codex):
    result = llm._call_codex_cli("dummy", max_tokens=8192)
    assert len(result["nodes"]) == 2
    assert len(result["edges"]) == 1
    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["model"] == "codex-cli"
    assert result["finish_reason"] == "stop"


def test_subprocess_uses_schema_output_sandbox_and_timeout(monkeypatch, fake_codex):
    monkeypatch.setenv("GRAPHIFY_API_TIMEOUT", "30")
    llm._call_codex_cli("dummy", max_tokens=8192)

    argv = fake_codex.call_args.args[0]
    assert argv[0] == "codex"
    assert argv[1] == "exec"
    assert "--ephemeral" in argv
    assert "--skip-git-repo-check" in argv
    assert argv[argv.index("--sandbox") + 1] == "read-only"
    assert "--output-schema" in argv
    assert "-o" in argv
    assert fake_codex.call_args.kwargs["input"] == "dummy"
    assert fake_codex.call_args.kwargs["timeout"] == 30.0


def test_extract_files_direct_dispatches_to_codex_cli_without_api_key(tmp_path, fake_codex):
    source = tmp_path / "foo.md"
    source.write_text("# Foo\n\nThe greet() helper formats a name.\n")
    result = llm.extract_files_direct(files=[source], backend="codex-cli", root=tmp_path)
    assert fake_codex.called
    assert len(result["nodes"]) == 2


def test_raises_when_cli_missing():
    with patch("platform.system", return_value="Linux"), \
         patch("shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="Codex CLI not found"):
            llm._call_codex_cli("dummy", max_tokens=8192)


def test_windows_prefers_codex_cmd_over_bare_codex(monkeypatch):
    completed = MagicMock(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(llm, "_response_is_hollow", lambda raw, parsed: False)

    def fake_which(name):
        return {
            "codex": r"C:\Users\u\AppData\Roaming\npm\codex.ps1",
            "codex.cmd": r"C:\Users\u\AppData\Roaming\npm\codex.cmd",
        }.get(name)

    def fake_run(argv, **_kwargs):
        output_path = argv[argv.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(_EXTRACTION, handle)
        return completed

    with patch("platform.system", return_value="Windows"), \
         patch("shutil.which", side_effect=fake_which), \
         patch("subprocess.run", side_effect=fake_run) as run:
        llm._call_codex_cli("dummy", max_tokens=8192)

    argv = run.call_args.args[0]
    assert argv[0] == r"C:\Users\u\AppData\Roaming\npm\codex.cmd"


def test_non_windows_uses_bare_codex(fake_codex):
    llm._call_codex_cli("dummy", max_tokens=8192)
    argv = fake_codex.call_args.args[0]
    assert argv[0] == "codex"


def test_raises_on_nonzero_exit():
    completed = MagicMock(returncode=2, stdout="out details", stderr="auth failed")
    with patch("platform.system", return_value="Linux"), \
         patch("shutil.which", return_value="/fake/bin/codex"), \
         patch("subprocess.run", return_value=completed):
        with pytest.raises(RuntimeError, match="codex exec exited 2") as exc:
            llm._call_codex_cli("dummy", max_tokens=8192)
    assert "auth failed" in str(exc.value)
    assert "out details" in str(exc.value)


def test_raises_on_missing_output_file():
    completed = MagicMock(returncode=0, stdout="", stderr="")
    with patch("platform.system", return_value="Linux"), \
         patch("shutil.which", return_value="/fake/bin/codex"), \
         patch("subprocess.run", return_value=completed):
        with pytest.raises(RuntimeError, match="no parseable output file"):
            llm._call_codex_cli("dummy", max_tokens=8192)


def test_raises_on_invalid_output_json():
    completed = MagicMock(returncode=0, stdout="", stderr="")

    def fake_run(argv, **_kwargs):
        output_path = argv[argv.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("not json")
        return completed

    with patch("platform.system", return_value="Linux"), \
         patch("shutil.which", return_value="/fake/bin/codex"), \
         patch("subprocess.run", side_effect=fake_run):
        with pytest.raises(RuntimeError, match="unparseable JSON output"):
            llm._call_codex_cli("dummy", max_tokens=8192)


def test_raises_on_empty_output_file():
    completed = MagicMock(returncode=0, stdout="", stderr="")

    def fake_run(argv, **_kwargs):
        output_path = argv[argv.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8"):
            pass
        return completed

    with patch("platform.system", return_value="Linux"), \
         patch("shutil.which", return_value="/fake/bin/codex"), \
         patch("subprocess.run", side_effect=fake_run):
        with pytest.raises(RuntimeError, match="empty output file"):
            llm._call_codex_cli("dummy", max_tokens=8192)


def test_hollow_output_is_treated_as_length(monkeypatch):
    completed = MagicMock(returncode=0, stdout="", stderr="")
    hollow = {"nodes": [], "edges": [], "hyperedges": []}

    def fake_run(argv, **_kwargs):
        output_path = argv[argv.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(hollow, handle)
        return completed

    monkeypatch.setattr(llm, "_response_is_hollow", lambda raw, parsed: True)
    with patch("platform.system", return_value="Linux"), \
         patch("shutil.which", return_value="/fake/bin/codex"), \
         patch("subprocess.run", side_effect=fake_run):
        result = llm._call_codex_cli("dummy", max_tokens=8192)
    assert result["finish_reason"] == "length"


def test_detect_backend_does_not_auto_detect_codex_cli(monkeypatch):
    for key in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "MOONSHOT_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "AWS_PROFILE",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "OLLAMA_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    with patch("shutil.which", return_value="/fake/bin/codex"):
        assert llm.detect_backend() is None


def test_call_llm_rejects_codex_cli_with_clear_scope_error():
    with pytest.raises(ValueError, match="codex-cli only supports semantic extraction"):
        llm._call_llm("name this community", backend="codex-cli")


def test_codex_cli_forces_serial_chunk_execution(tmp_path):
    files = [tmp_path / "a.md", tmp_path / "b.md"]
    for file in files:
        file.write_text("x")

    ok = {"nodes": [], "edges": [], "hyperedges": [], "input_tokens": 0, "output_tokens": 0}
    with patch("graphify.llm._pack_chunks_by_tokens", return_value=[[files[0]], [files[1]]]), \
         patch("graphify.llm._extract_with_adaptive_retry", return_value=ok) as extract, \
         patch("graphify.llm.ThreadPoolExecutor") as pool:
        llm.extract_corpus_parallel(files, backend="codex-cli", root=tmp_path, max_concurrency=4)

    assert extract.call_count == 2
    assert not pool.called
