import whisper
import soundfile as sf
import numpy as np


class ASRModule:
    def __init__(self, model_name="small"):
        self.model = whisper.load_model(model_name)

    def transcribe_segment(self, audio, sample_rate=16000):
        # Skip very small audio segments
        if len(audio) < 0.5 * sample_rate:
            return "", 0.0

        # Save temporary audio
        sf.write("temp_segment.wav", audio, sample_rate)

        # MUCH faster - disable language detection
        result = self.model.transcribe(
            "temp_segment.wav",
            language="en",
            task="transcribe",
            fp16=False,
            verbose=False
        )

        return result["text"], 1.0  # Whisper CPU gives no confidence
