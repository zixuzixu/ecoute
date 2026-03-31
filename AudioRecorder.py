import custom_speech_recognition as sr
try:
    import pyaudiowpatch as pyaudio
except ImportError:
    import pyaudio
from datetime import datetime

RECORD_TIMEOUT = 3
ENERGY_THRESHOLD = 1000
DYNAMIC_ENERGY_THRESHOLD = False

class BaseRecorder:
    def __init__(self, source):
        self.recorder = sr.Recognizer()
        self.recorder.energy_threshold = ENERGY_THRESHOLD
        self.recorder.dynamic_energy_threshold = DYNAMIC_ENERGY_THRESHOLD

        if source is None:
            raise ValueError("audio source can't be None")

        self.source = source

    def adjust_for_noise(self, device_name, msg):
        print(f"[INFO] Adjusting for ambient noise from {device_name}. " + msg)
        with self.source:
            self.recorder.adjust_for_ambient_noise(self.source)
        print(f"[INFO] Completed ambient noise adjustment for {device_name}.")

    def record_into_queue(self, audio_queue):
        def record_callback(_, audio:sr.AudioData) -> None:
            data = audio.get_raw_data()
            audio_queue.put((data, datetime.utcnow()))

        self.recorder.listen_in_background(self.source, record_callback, phrase_time_limit=RECORD_TIMEOUT)

class DefaultMicRecorder(BaseRecorder):
    def __init__(self):
        super().__init__(source=sr.Microphone(sample_rate=16000))
        self.adjust_for_noise("Default Mic", "Please make some noise from the Default Mic...")

class DefaultSpeakerRecorder(BaseRecorder):
    def __init__(self):
        import sys
        if sys.platform == "win32":
            p = pyaudio.PyAudio()
            try:
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
                default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

                if not default_speakers["isLoopbackDevice"]:
                    for loopback in p.get_loopback_device_info_generator():
                        if default_speakers["name"] in loopback["name"]:
                            default_speakers = loopback
                            break
                    else:
                        print("[ERROR] No loopback device found.")
            finally:
                p.terminate()

            source = sr.Microphone(speaker=True,
                                   device_index=default_speakers["index"],
                                   sample_rate=int(default_speakers["defaultSampleRate"]),
                                   chunk_size=pyaudio.get_sample_size(pyaudio.paInt16),
                                   channels=default_speakers["maxInputChannels"])
        elif sys.platform == "darwin":
            p = pyaudio.PyAudio()
            blackhole_device = None
            try:
                for i in range(p.get_device_count()):
                    dev = p.get_device_info_by_index(i)
                    if "BlackHole" in dev.get("name", "") and dev["maxInputChannels"] > 0:
                        blackhole_device = dev
                        break
            finally:
                p.terminate()

            if blackhole_device:
                print(f"[INFO] Found BlackHole device: {blackhole_device['name']}")
                source = sr.Microphone(
                    device_index=blackhole_device["index"],
                    sample_rate=int(blackhole_device["defaultSampleRate"]),
                )
            else:
                print("[WARNING] BlackHole virtual audio device not found.")
                print("[WARNING] To capture speaker audio on macOS, install BlackHole:")
                print("[WARNING]   brew install blackhole-2ch")
                print("[WARNING] Then create a Multi-Output Device in Audio MIDI Setup")
                print("[WARNING] that includes both your speakers and BlackHole.")
                print("[WARNING] Falling back to default microphone for speaker channel.")
                source = sr.Microphone(sample_rate=16000)
        else:
            print("[WARNING] Speaker recording via loopback is not supported on this platform.")
            source = sr.Microphone(sample_rate=16000)

        super().__init__(source=source)
        self.adjust_for_noise("Default Speaker", "Please make or play some noise from the Default Speaker...")