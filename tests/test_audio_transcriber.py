import os
import wave
import tempfile
import threading
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch
import pytest

from AudioTranscriber import AudioTranscriber, PHRASE_TIMEOUT, MAX_PHRASES


def _make_mock_source(sample_rate=16000, sample_width=2, channels=1):
    source = MagicMock()
    source.SAMPLE_RATE = sample_rate
    source.SAMPLE_WIDTH = sample_width
    source.channels = channels
    return source


@pytest.fixture
def transcriber():
    mic = _make_mock_source(sample_rate=16000, sample_width=2, channels=1)
    speaker = _make_mock_source(sample_rate=48000, sample_width=2, channels=2)
    model = MagicMock()
    model.get_transcription.return_value = ""
    return AudioTranscriber(mic, speaker, model)


class TestAudioTranscriberInit:
    def test_initializes_empty_transcripts(self, transcriber):
        assert transcriber.transcript_data == {"You": [], "Speaker": []}

    def test_stores_audio_source_metadata(self, transcriber):
        assert transcriber.audio_sources["You"]["sample_rate"] == 16000
        assert transcriber.audio_sources["Speaker"]["sample_rate"] == 48000
        assert transcriber.audio_sources["Speaker"]["channels"] == 2

    def test_initial_state_new_phrase(self, transcriber):
        assert transcriber.audio_sources["You"]["new_phrase"] is True
        assert transcriber.audio_sources["Speaker"]["new_phrase"] is True
        assert transcriber.audio_sources["You"]["last_sample"] == bytes()


class TestUpdateLastSampleAndPhraseStatus:
    def test_first_data_not_new_phrase(self, transcriber):
        """First data after init sets new_phrase=False (no prior silence gap)."""
        now = datetime.utcnow()
        transcriber.update_last_sample_and_phrase_status("You", b"\x00\x01", now)
        assert transcriber.audio_sources["You"]["new_phrase"] is False
        assert transcriber.audio_sources["You"]["last_sample"] == b"\x00\x01"
        assert transcriber.audio_sources["You"]["last_spoken"] == now

    def test_continuous_speech_not_new_phrase(self, transcriber):
        now = datetime.utcnow()
        transcriber.update_last_sample_and_phrase_status("You", b"\x01", now)
        transcriber.update_last_sample_and_phrase_status("You", b"\x02", now + timedelta(seconds=1))
        assert transcriber.audio_sources["You"]["new_phrase"] is False
        assert transcriber.audio_sources["You"]["last_sample"] == b"\x01\x02"

    def test_silence_gap_triggers_new_phrase(self, transcriber):
        t1 = datetime.utcnow()
        transcriber.update_last_sample_and_phrase_status("You", b"\x01", t1)
        t2 = t1 + timedelta(seconds=PHRASE_TIMEOUT + 1)
        transcriber.update_last_sample_and_phrase_status("You", b"\x02", t2)
        assert transcriber.audio_sources["You"]["new_phrase"] is True
        # last_sample should be reset then appended
        assert transcriber.audio_sources["You"]["last_sample"] == b"\x02"

    def test_exact_timeout_not_new_phrase(self, transcriber):
        t1 = datetime.utcnow()
        transcriber.update_last_sample_and_phrase_status("You", b"\x01", t1)
        t2 = t1 + timedelta(seconds=PHRASE_TIMEOUT)
        transcriber.update_last_sample_and_phrase_status("You", b"\x02", t2)
        assert transcriber.audio_sources["You"]["new_phrase"] is False


class TestUpdateTranscript:
    def test_first_entry_inserted(self, transcriber):
        now = datetime.utcnow()
        transcriber.update_transcript("You", "hello", now)
        assert len(transcriber.transcript_data["You"]) == 1
        assert "hello" in transcriber.transcript_data["You"][0][0]

    def test_same_phrase_updates_in_place(self, transcriber):
        now = datetime.utcnow()
        transcriber.audio_sources["You"]["new_phrase"] = False
        transcriber.update_transcript("You", "hel", now)
        transcriber.update_transcript("You", "hello world", now)
        assert len(transcriber.transcript_data["You"]) == 1
        assert "hello world" in transcriber.transcript_data["You"][0][0]

    def test_new_phrase_inserts_at_front(self, transcriber):
        t1 = datetime.utcnow()
        transcriber.update_transcript("You", "first", t1)
        transcriber.audio_sources["You"]["new_phrase"] = True
        t2 = t1 + timedelta(seconds=5)
        transcriber.update_transcript("You", "second", t2)
        assert len(transcriber.transcript_data["You"]) == 2
        assert "second" in transcriber.transcript_data["You"][0][0]
        assert "first" in transcriber.transcript_data["You"][1][0]

    def test_max_phrases_enforced(self, transcriber):
        now = datetime.utcnow()
        for i in range(MAX_PHRASES + 5):
            transcriber.audio_sources["You"]["new_phrase"] = True
            transcriber.update_transcript("You", f"phrase {i}", now + timedelta(seconds=i))
        assert len(transcriber.transcript_data["You"]) <= MAX_PHRASES + 1


class TestGetTranscript:
    def test_empty_transcript(self, transcriber):
        assert transcriber.get_transcript() == ""

    def test_single_speaker(self, transcriber):
        now = datetime.utcnow()
        transcriber.update_transcript("You", "hello", now)
        result = transcriber.get_transcript()
        assert "You: [hello]" in result

    def test_merged_and_sorted_by_time(self, transcriber):
        t1 = datetime.utcnow()
        t2 = t1 + timedelta(seconds=1)
        t3 = t1 + timedelta(seconds=2)
        transcriber.update_transcript("You", "first", t1)
        transcriber.audio_sources["Speaker"]["new_phrase"] = True
        transcriber.update_transcript("Speaker", "second", t2)
        transcriber.audio_sources["You"]["new_phrase"] = True
        transcriber.update_transcript("You", "third", t3)

        result = transcriber.get_transcript()
        lines = [l for l in result.strip().split("\n\n") if l.strip()]
        # reverse chronological (newest first)
        assert "third" in lines[0]
        assert "second" in lines[1]
        assert "first" in lines[2]

    def test_max_phrases_in_output(self, transcriber):
        now = datetime.utcnow()
        for i in range(MAX_PHRASES + 5):
            transcriber.audio_sources["You"]["new_phrase"] = True
            transcriber.update_transcript("You", f"p{i}", now + timedelta(seconds=i))
        result = transcriber.get_transcript()
        count = result.count("You: [")
        assert count <= MAX_PHRASES


class TestClearTranscriptData:
    def test_clears_all_state(self, transcriber):
        now = datetime.utcnow()
        transcriber.update_transcript("You", "hello", now)
        transcriber.update_transcript("Speaker", "world", now)
        transcriber.audio_sources["You"]["last_sample"] = b"\x01\x02"
        transcriber.audio_sources["You"]["new_phrase"] = False

        transcriber.clear_transcript_data()

        assert transcriber.transcript_data["You"] == []
        assert transcriber.transcript_data["Speaker"] == []
        assert transcriber.audio_sources["You"]["last_sample"] == bytes()
        assert transcriber.audio_sources["You"]["new_phrase"] is True
        assert transcriber.audio_sources["Speaker"]["new_phrase"] is True


class TestProcessMicData:
    def test_creates_valid_wav_file(self, transcriber):
        # 16000 Hz, 2 bytes/sample, 0.1 seconds = 3200 bytes
        raw_data = b"\x00\x00" * 1600
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            transcriber.process_mic_data(raw_data, path)
            with wave.open(path, "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getframerate() == 16000
                assert wf.getsampwidth() == 2
                assert wf.getnframes() == 1600
        finally:
            os.unlink(path)


class TestProcessSpeakerData:
    def test_creates_valid_wav_file(self, transcriber):
        # 48000 Hz, 2 channels, 2 bytes/sample
        raw_data = b"\x00\x00" * 4800
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            transcriber.process_speaker_data(raw_data, path)
            with wave.open(path, "rb") as wf:
                assert wf.getnchannels() == 2
                assert wf.getframerate() == 48000
        finally:
            os.unlink(path)
