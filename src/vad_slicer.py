import torch
import librosa
import numpy as np
from silero_vad import load_silero_vad


class VADSegmenter:
    def __init__(self, sample_rate=16000, threshold=0.5):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.model = load_silero_vad()
        self.window_size = 512  # required for 16kHz

    def load_audio(self, path):
        wav, sr = librosa.load(path, sr=self.sample_rate)
        return wav, sr

    def get_speech_segments(self, wav):
        """
        Uses Silero VAD properly: frame-by-frame.
        Returns: list of (start, end, chunk)
        """
        wav = torch.tensor(wav, dtype=torch.float32)

        # Frame into 512-sample windows
        frames = wav.unfold(0, self.window_size, self.window_size)

        speech_flags = []
        for frame in frames:
            prob = self.model(frame, self.sample_rate).item()
            speech_flags.append(prob > self.threshold)

        segments = []
        current_start = None

        for i, is_speech in enumerate(speech_flags):
            start_time = i * (self.window_size / self.sample_rate)
            end_time = (i + 1) * (self.window_size / self.sample_rate)

            if is_speech and current_start is None:
                current_start = start_time

            if not is_speech and current_start is not None:
                segments.append((current_start, start_time,
                                 wav[int(current_start * self.sample_rate):int(start_time * self.sample_rate)].numpy()))
                current_start = None

        # Edge case: audio ends while still speaking
        if current_start is not None:
            end_time = len(wav) / self.sample_rate
            segments.append((current_start, end_time,
                             wav[int(current_start * self.sample_rate):].numpy()))

        return segments
