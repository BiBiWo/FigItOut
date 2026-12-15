import pytest

from corecoder.rag.config import ResearchConfig, configuration
from corecoder.rag.memory import MemoryStore


def test_shell_config_is_literal_not_executed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ["EVIDENCEDESK_API_KEY", "SJTU_API_KEY", "OPENAI_API_KEY", "EVIDENCEDESK_MODEL", "SJTU_MODEL"]:
        monkeypatch.delenv(name, raising=False)
    shell = tmp_path / "bashrc"
    shell.write_text('export SJTU_API_KEY="private-key"\nexport SJTU_MODEL="example"\ntouch SHOULD_NOT_EXIST\n')
    values = configuration(shell)
    config = ResearchConfig.from_values(values)
    assert config.api_key == "private-key"
    assert "private-key" not in repr(config)
    assert not (tmp_path / "SHOULD_NOT_EXIST").exists()
    monkeypatch.setenv("SJTU_MODEL", "override")
    assert configuration(shell)["SJTU_MODEL"] == "override"
    shell.write_text('export SJTU_API_KEY="$(touch bad)"\n')
    with pytest.raises(ValueError, match="literal"):
        configuration(shell)


def test_missing_generation_config():
    with pytest.raises(ValueError, match="Configure"):
        ResearchConfig.from_values({})


def test_memory_owner_version_restart_and_forget(tmp_path):
    path = tmp_path / "memory.sqlite"
    memory = MemoryStore(path)
    note = memory.put("alice", "focus", "Small-object segmentation", {"paper1": "v1"})
    assert note["revision"] == 1
    assert memory.get("bob", "focus") is None
    assert memory.list("bob") == []
    memory = MemoryStore(path)
    assert memory.recall("alice", ["focus"], {"paper1": "v1"})[0]["text"] == note["text"]
    with pytest.raises(ValueError, match="stale"):
        memory.recall("alice", ["focus"], {"paper1": "v2"})
    assert memory.put("alice", "focus", "Boundary quality")["revision"] == 2
    assert not memory.delete("bob", "focus")
    assert memory.delete("alice", "focus")
    assert MemoryStore(path).get("alice", "focus") is None


def test_memory_rejects_invalid_values(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    with pytest.raises(ValueError):
        memory.put("", "name", "value")
    with pytest.raises(ValueError):
        memory.put("alice", "name", "")
    with pytest.raises(ValueError):
        memory.put("alice", "name", "value", {"doc": 123})
