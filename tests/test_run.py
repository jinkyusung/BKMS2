import pytest
import torch
import yaml

from embedder import run


def test_creates_cache_from_csv(tmp_path):
    csv = tmp_path / "data/raw/Beauty_and_Personal_Care.csv"
    cache = tmp_path / "data/cache/Beauty_and_Personal_Care.pt"
    csv.parent.mkdir(parents=True)
    csv.write_text(
        "user_id,parent_asin,rating,timestamp\n"
        "u1,A,1.0,1690000000123\n"
        "u1,B,5.0,1690000000456\n"
    )
    data = run.load_or_create_data(csv, cache)
    saved = torch.load(cache, map_location="cpu", weights_only=True)
    assert saved["user_mapping"] == [None, "u1"]
    assert saved["item_mapping"] == [None, "A", "B"]
    assert saved["ratings"].tolist() == [1.0, 5.0]
    assert torch.equal(saved["timestamps"], data["timestamps"])
    assert saved["user_indices"].tolist() == [1, 1]


def test_existing_cache_is_loaded_without_reading_csv(tmp_path, monkeypatch):
    csv = tmp_path / "missing.csv"
    cache = tmp_path / "Beauty_and_Personal_Care.pt"
    torch.save({"user_indices": torch.tensor([1, 2])}, cache)

    def unexpected_conversion(*args, **kwargs):
        raise AssertionError("An existing cache must not trigger CSV conversion.")

    monkeypatch.setattr(run, "csv_to_tensor", unexpected_conversion)
    data = run.load_or_create_data(csv, cache)
    assert data["user_indices"].tolist() == [1, 2]
    assert data["user_indices"].device.type == "cpu"


def test_missing_source_reports_download_command(tmp_path):
    cache = tmp_path / "cache/Beauty_and_Personal_Care.pt"
    with pytest.raises(FileNotFoundError, match="download_beauty.sh"):
        run.load_or_create_data(tmp_path / "missing.csv", cache)
    assert not cache.exists()


def test_default_yaml_paths_are_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = run.load_config()
    assert config["csv_path"] == run.PROJECT_ROOT / "data/raw/Beauty_and_Personal_Care.csv"
    assert config["cache_path"] == run.PROJECT_ROOT / "data/cache/Beauty_and_Personal_Care.pt"


def test_main_uses_custom_yaml_to_create_and_reload_cache(tmp_path, monkeypatch, capsys):
    csv = tmp_path / "reviews.csv"
    cache = tmp_path / "cache/reviews.pt"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"csv_path": str(csv), "cache_path": str(cache)}))
    csv.write_text("user_id,parent_asin,rating,timestamp\nu1,A,1.0,1000\n")
    monkeypatch.setattr("sys.argv", ["embedder.run", "--config", str(config)])
    run.main()
    assert cache.is_file()
    assert "Saved tensor cache" in capsys.readouterr().out
    csv.unlink()
    run.main()
    output = capsys.readouterr().out
    assert "Loading tensor cache" in output
    assert "Users: 1, items: 1, interactions: 1" in output


@pytest.mark.parametrize("content", ["", "[]", "csv_path: a.csv\n", "csv_path: 1\ncache_path: a.pt\n"])
def test_invalid_yaml_paths_are_rejected(tmp_path, content):
    config = tmp_path / "invalid.yaml"
    config.write_text(content)
    with pytest.raises(ValueError):
        run.load_config(config)
