import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolated_config(tmp_path_factory):
    """Keep tests away from the real user config folder (presets, preferences, log)."""
    mp = pytest.MonkeyPatch()
    mp.setenv("ZFCRUNCH_CONFIG_DIR", str(tmp_path_factory.mktemp("config")))
    yield
    mp.undo()
