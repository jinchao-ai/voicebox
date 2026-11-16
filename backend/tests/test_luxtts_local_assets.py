import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

from backend.backends import luxtts_backend


def test_local_cpu_assets_skip_hub_download(tmp_path, monkeypatch):
    for name in (
        "config.json",
        "tokens.txt",
        "text_encoder.onnx",
        "fm_decoder.onnx",
        "vocoder/config.yaml",
        "vocoder/vocos.bin",
    ):
        file = tmp_path / "model" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    whisper = tmp_path / "whisper"
    whisper.mkdir()
    monkeypatch.setenv("VOICEBOX_LUXTTS_MODEL_PATH", str(tmp_path / "model"))
    monkeypatch.setenv("VOICEBOX_LUXTTS_WHISPER_MODEL_PATH", str(whisper))

    modeling_utils = ModuleType("zipvoice.modeling_utils")
    modeling_utils.snapshot_download = Mock(side_effect=AssertionError("Hub download attempted"))
    modeling_utils.pipeline = Mock(side_effect=AssertionError("remote Whisper attempted"))
    monkeypatch.setitem(sys.modules, "zipvoice.modeling_utils", modeling_utils)
    transcriber = object()
    transformers = ModuleType("transformers")
    transformers.pipeline = Mock(return_value=transcriber)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    loaded = {}

    class FakeLuxTTS:
        def __init__(self, model_path, device, threads):
            loaded["model_path"] = modeling_utils.snapshot_download("YatharthS/LuxTTS")
            loaded["whisper"] = modeling_utils.pipeline(
                "automatic-speech-recognition", model="openai/whisper-tiny", device="cpu"
            )
            loaded["device"] = device

    monkeypatch.setitem(sys.modules, "zipvoice.luxvoice", SimpleNamespace(LuxTTS=FakeLuxTTS))
    monkeypatch.setattr(luxtts_backend, "model_load_progress", lambda *args: nullcontext())
    backend = luxtts_backend.LuxTTSBackend()
    backend._device = "cpu"
    backend._load_model_sync()

    assert backend._is_model_cached()
    assert loaded == {"model_path": str(tmp_path / "model"), "whisper": transcriber, "device": "cpu"}
    modeling_utils.snapshot_download.assert_not_called()
    modeling_utils.pipeline.assert_not_called()
    transformers.pipeline.assert_called_once_with(
        "automatic-speech-recognition", model=str(whisper), device="cpu"
    )


def test_local_assets_reject_non_cpu_device(tmp_path, monkeypatch):
    model = tmp_path / "model"
    for name in (
        "config.json",
        "tokens.txt",
        "text_encoder.onnx",
        "fm_decoder.onnx",
        "vocoder/config.yaml",
        "vocoder/vocos.bin",
    ):
        file = model / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    monkeypatch.setenv("VOICEBOX_LUXTTS_MODEL_PATH", str(model))
    monkeypatch.setitem(
        sys.modules,
        "zipvoice.luxvoice",
        SimpleNamespace(LuxTTS=Mock(side_effect=AssertionError("model must not load"))),
    )
    monkeypatch.setattr(luxtts_backend, "model_load_progress", lambda *args: nullcontext())
    backend = luxtts_backend.LuxTTSBackend()
    backend._device = "cuda"

    try:
        backend._load_model_sync()
    except RuntimeError as error:
        assert str(error) == "VOICEBOX_LUXTTS_MODEL_PATH is supported only for CPU inference"
    else:
        raise AssertionError("local ONNX assets must be rejected for non-CPU inference")
