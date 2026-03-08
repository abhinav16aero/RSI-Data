from rsi_service.config import Settings


def test_settings_from_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("RSI_DB_PATH", "/tmp/rsi_test.db")
    monkeypatch.setenv("RSI_EXPORT_DIR", "/tmp/rsi_exports")
    monkeypatch.setenv("RSI_ENABLE_VECTOR_INDEX", "false")
    monkeypatch.setenv("RSI_VECTOR_BACKEND", "chroma")
    monkeypatch.setenv("RSI_VECTOR_QUERY_TOP_K", "25")

    settings = Settings.from_env()

    assert str(settings.db_path) == "/tmp/rsi_test.db"
    assert str(settings.export_dir) == "/tmp/rsi_exports"
    assert settings.enable_vector_index is False
    assert settings.vector_backend == "chroma"
    assert settings.vector_query_top_k == 25
