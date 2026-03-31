import io
import wave
import pytest

from custom_speech_recognition.audio import AudioData


class TestAudioDataInit:
    def test_valid_creation(self):
        data = AudioData(b"\x00\x00" * 100, 16000, 2)
        assert data.sample_rate == 16000
        assert data.sample_width == 2
        assert data.frame_data == b"\x00\x00" * 100

    def test_invalid_sample_rate(self):
        with pytest.raises(AssertionError):
            AudioData(b"\x00", 0, 2)

    def test_invalid_sample_width_zero(self):
        with pytest.raises(AssertionError):
            AudioData(b"\x00", 16000, 0)

    def test_invalid_sample_width_five(self):
        with pytest.raises(AssertionError):
            AudioData(b"\x00", 16000, 5)


class TestGetSegment:
    def test_full_segment(self):
        data = AudioData(b"\x01\x02" * 100, 16000, 2)
        segment = data.get_segment()
        assert segment.frame_data == data.frame_data

    def test_start_ms(self):
        # 16000 Hz, 2 bytes/sample -> 32000 bytes/sec -> 32 bytes/ms
        raw = bytes(range(256)) * 2  # 512 bytes
        data = AudioData(raw, 16000, 2)
        segment = data.get_segment(start_ms=1)
        assert len(segment.frame_data) == len(raw) - 32

    def test_end_ms(self):
        raw = bytes(320)  # 320 bytes = 10ms at 16000Hz/2bytes
        data = AudioData(raw, 16000, 2)
        segment = data.get_segment(end_ms=5)
        assert len(segment.frame_data) == 160  # 5ms worth

    def test_invalid_start_raises(self):
        data = AudioData(b"\x00" * 100, 16000, 2)
        with pytest.raises(AssertionError):
            data.get_segment(start_ms=-1)


class TestGetRawData:
    def test_no_conversion(self):
        raw = b"\x00\x80" * 100
        data = AudioData(raw, 16000, 2)
        assert data.get_raw_data() == raw

    def test_invalid_convert_rate(self):
        data = AudioData(b"\x00\x00", 16000, 2)
        with pytest.raises(AssertionError):
            data.get_raw_data(convert_rate=0)


class TestGetWavData:
    def test_produces_valid_wav(self):
        raw = b"\x00\x00" * 1600  # 0.1s at 16kHz
        data = AudioData(raw, 16000, 2)
        wav_bytes = data.get_wav_data()

        with io.BytesIO(wav_bytes) as f:
            with wave.open(f, "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getframerate() == 16000
                assert wf.getsampwidth() == 2
                assert wf.getnframes() == 1600

    def test_wav_with_convert_rate(self):
        raw = b"\x00\x00" * 1600
        data = AudioData(raw, 16000, 2)
        wav_bytes = data.get_wav_data(convert_rate=8000)

        with io.BytesIO(wav_bytes) as f:
            with wave.open(f, "rb") as wf:
                assert wf.getframerate() == 8000

    def test_wav_multichannel(self):
        raw = b"\x00\x00" * 1600
        data = AudioData(raw, 16000, 2)
        wav_bytes = data.get_wav_data(nchannels=2)

        with io.BytesIO(wav_bytes) as f:
            with wave.open(f, "rb") as wf:
                assert wf.getnchannels() == 2
