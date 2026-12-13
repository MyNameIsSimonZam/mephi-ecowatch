import json
import subprocess
import pytest
from ecowatch.inference import run_speciesnet, InferenceError


def test_cli_contract(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    images.mkdir()
    output = tmp_path / "output.json"

    def fake(command, **kwargs):
        assert command[1:3] == ["-m", "speciesnet.scripts.run_model"]
        assert command[-2:] == ["--country", "RUS"]
        assert kwargs["timeout"] == 1800
        output.write_text(json.dumps({"predictions": []}))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("ecowatch.inference.subprocess.run", fake)
    assert run_speciesnet(images, output, "RUS") == {"predictions": []}


def test_cli_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "ecowatch.inference.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 1, "", "missing package"
        ),
    )
    with pytest.raises(InferenceError):
        run_speciesnet(tmp_path, tmp_path / "results.json")
