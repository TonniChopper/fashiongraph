"""Every test gets its own empty profile, so a profile on this machine never changes a result."""
import pytest


@pytest.fixture(autouse=True)
def _own_profile(tmp_path, monkeypatch):
    from fg import profile
    monkeypatch.setattr(profile, "path", lambda: tmp_path / "profile.json")
    profile._cache.update(mtime=None, data=None)
