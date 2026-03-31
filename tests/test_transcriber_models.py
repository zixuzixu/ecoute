import os
import wave
import tempfile
from unittest.mock import patch, MagicMock
import pytest


class TestGetModel:
    def test_returns_local_model_by_default(self):
        with patch("TranscriberModels.WhisperModel") as mock_whisper, \
             patch("TranscriberModels.torch") as mock_torch:
            mock_torch.cuda.is_available.return_value = False
            from TranscriberModels import get_model
            model = get_model(use_api=False)
            from TranscriberModels import FasterWhisperTranscriber
            assert isinstance(model, FasterWhisperTranscriber)

    def test_returns_api_model_with_flag(self):
        with patch("TranscriberModels.OpenAI"):
            from TranscriberModels import get_model
            model = get_model(use_api=True)
            from TranscriberModels import APIWhisperTranscriber
            assert isinstance(model, APIWhisperTranscriber)


class TestFasterWhisperTranscriber:
    def test_init_cpu(self):
        with patch("TranscriberModels.WhisperModel") as mock_whisper, \
             patch("TranscriberModels.torch") as mock_torch:
            mock_torch.cuda.is_available.return_value = False
            from TranscriberModels import FasterWhisperTranscriber
            t = FasterWhisperTranscriber()
            mock_whisper.assert_called_once_with("tiny.en", device="cpu", compute_type="int8")

    def test_init_cuda(self):
        with patch("TranscriberModels.WhisperModel") as mock_whisper, \
             patch("TranscriberModels.torch") as mock_torch:
            mock_torch.cuda.is_available.return_value = True
            from TranscriberModels import FasterWhisperTranscriber
            t = FasterWhisperTranscriber()
            mock_whisper.assert_called_once_with("tiny.en", device="cuda", compute_type="float32")

    def test_transcription_success(self):
        with patch("TranscriberModels.WhisperModel") as mock_whisper, \
             patch("TranscriberModels.torch") as mock_torch:
            mock_torch.cuda.is_available.return_value = False
            mock_segment = MagicMock()
            mock_segment.text = " hello world "
            mock_whisper.return_value.transcribe.return_value = ([mock_segment], None)

            from TranscriberModels import FasterWhisperTranscriber
            t = FasterWhisperTranscriber()
            result = t.get_transcription("test.wav")
            assert result == "hello world"

    def test_transcription_error_returns_empty(self):
        with patch("TranscriberModels.WhisperModel") as mock_whisper, \
             patch("TranscriberModels.torch") as mock_torch:
            mock_torch.cuda.is_available.return_value = False
            mock_whisper.return_value.transcribe.side_effect = RuntimeError("model error")

            from TranscriberModels import FasterWhisperTranscriber
            t = FasterWhisperTranscriber()
            result = t.get_transcription("test.wav")
            assert result == ""


class TestAPIWhisperTranscriber:
    def test_transcription_success(self):
        with patch("TranscriberModels.OpenAI") as mock_openai:
            mock_result = MagicMock()
            mock_result.text = " hello api "
            mock_openai.return_value.audio.transcriptions.create.return_value = mock_result

            from TranscriberModels import APIWhisperTranscriber
            t = APIWhisperTranscriber(api_key="test-key")

            # Create a real temp WAV file
            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            try:
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(b"\x00\x00" * 100)
                result = t.get_transcription(path)
                assert result == "hello api"
            finally:
                os.unlink(path)

    def test_transcription_error_returns_empty(self):
        with patch("TranscriberModels.OpenAI") as mock_openai:
            mock_openai.return_value.audio.transcriptions.create.side_effect = Exception("api error")

            from TranscriberModels import APIWhisperTranscriber
            t = APIWhisperTranscriber(api_key="test-key")

            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            try:
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(b"\x00\x00" * 100)
                result = t.get_transcription(path)
                assert result == ""
            finally:
                os.unlink(path)
