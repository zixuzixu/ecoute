import sys
from unittest.mock import patch, MagicMock
import pytest


def _make_device_info(index, name, max_input_channels=2, sample_rate=48000.0):
    return {
        "index": index,
        "name": name,
        "maxInputChannels": max_input_channels,
        "maxOutputChannels": 0,
        "defaultSampleRate": sample_rate,
    }


BLACKHOLE_DEVICE = _make_device_info(5, "BlackHole 2ch", max_input_channels=2, sample_rate=48000.0)
MIC_DEVICE = _make_device_info(0, "MacBook Pro Microphone", max_input_channels=1, sample_rate=44100.0)
SPEAKER_DEVICE = _make_device_info(1, "MacBook Pro Speakers", max_input_channels=0, sample_rate=44100.0)


@pytest.fixture
def mock_pyaudio():
    """Mock PyAudio to avoid opening real audio devices."""
    mock_pa_instance = MagicMock()
    mock_pa_class = MagicMock(return_value=mock_pa_instance)
    return mock_pa_class, mock_pa_instance


@pytest.fixture
def mock_base_recorder():
    """Mock BaseRecorder.__init__ and adjust_for_noise to avoid real audio access."""
    with patch("AudioRecorder.sr.Microphone") as mock_mic, \
         patch.object(__import__("AudioRecorder").BaseRecorder, "adjust_for_noise"):
        yield mock_mic


class TestDefaultSpeakerRecorderDarwin:
    """Test DefaultSpeakerRecorder on macOS (darwin)."""

    def test_finds_blackhole_device(self, mock_pyaudio, mock_base_recorder):
        mock_pa_class, mock_pa_instance = mock_pyaudio
        devices = [MIC_DEVICE, SPEAKER_DEVICE, BLACKHOLE_DEVICE]
        mock_pa_instance.get_device_count.return_value = len(devices)
        mock_pa_instance.get_device_info_by_index.side_effect = lambda i: devices[i]

        with patch("AudioRecorder.pyaudio.PyAudio", mock_pa_class), \
             patch("sys.platform", "darwin"):
            from AudioRecorder import DefaultSpeakerRecorder
            recorder = DefaultSpeakerRecorder()

            mock_base_recorder.assert_called_once_with(
                device_index=BLACKHOLE_DEVICE["index"],
                sample_rate=int(BLACKHOLE_DEVICE["defaultSampleRate"]),
            )
            mock_pa_instance.terminate.assert_called_once()

    def test_no_blackhole_falls_back(self, mock_pyaudio, mock_base_recorder, capsys):
        mock_pa_class, mock_pa_instance = mock_pyaudio
        devices = [MIC_DEVICE, SPEAKER_DEVICE]
        mock_pa_instance.get_device_count.return_value = len(devices)
        mock_pa_instance.get_device_info_by_index.side_effect = lambda i: devices[i]

        with patch("AudioRecorder.pyaudio.PyAudio", mock_pa_class), \
             patch("sys.platform", "darwin"):
            from AudioRecorder import DefaultSpeakerRecorder
            recorder = DefaultSpeakerRecorder()

            mock_base_recorder.assert_called_once_with(sample_rate=16000)
            captured = capsys.readouterr()
            assert "BlackHole" in captured.out
            assert "brew install blackhole-2ch" in captured.out
            mock_pa_instance.terminate.assert_called_once()

    def test_blackhole_16ch_detected(self, mock_pyaudio, mock_base_recorder):
        mock_pa_class, mock_pa_instance = mock_pyaudio
        bh16 = _make_device_info(3, "BlackHole 16ch", max_input_channels=16, sample_rate=48000.0)
        devices = [MIC_DEVICE, bh16]
        mock_pa_instance.get_device_count.return_value = len(devices)
        mock_pa_instance.get_device_info_by_index.side_effect = lambda i: devices[i]

        with patch("AudioRecorder.pyaudio.PyAudio", mock_pa_class), \
             patch("sys.platform", "darwin"):
            from AudioRecorder import DefaultSpeakerRecorder
            recorder = DefaultSpeakerRecorder()

            mock_base_recorder.assert_called_once_with(
                device_index=bh16["index"],
                sample_rate=int(bh16["defaultSampleRate"]),
            )

    def test_terminate_called_on_exception(self, mock_pyaudio, mock_base_recorder):
        mock_pa_class, mock_pa_instance = mock_pyaudio
        mock_pa_instance.get_device_count.side_effect = RuntimeError("audio error")

        with patch("AudioRecorder.pyaudio.PyAudio", mock_pa_class), \
             patch("sys.platform", "darwin"):
            from AudioRecorder import DefaultSpeakerRecorder
            with pytest.raises(RuntimeError, match="audio error"):
                DefaultSpeakerRecorder()
            mock_pa_instance.terminate.assert_called_once()


class TestDefaultSpeakerRecorderLinux:
    """Test DefaultSpeakerRecorder fallback on unsupported platforms."""

    def test_linux_fallback(self, mock_pyaudio, mock_base_recorder, capsys):
        with patch("sys.platform", "linux"):
            from AudioRecorder import DefaultSpeakerRecorder
            recorder = DefaultSpeakerRecorder()

            mock_base_recorder.assert_called_once_with(sample_rate=16000)
            captured = capsys.readouterr()
            assert "not supported" in captured.out


class TestBaseRecorder:
    def test_none_source_raises(self):
        with pytest.raises(ValueError, match="can't be None"):
            from AudioRecorder import BaseRecorder
            BaseRecorder(source=None)
