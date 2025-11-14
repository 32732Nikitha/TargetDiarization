import os
import json
import numpy as np
import soundfile as sf

from .vad_slicer import VADSegmenter
from .speaker_embedding import SpeakerEmbedder
from .target_matcher import TargetMatcher
from .asr_module import ASRModule


class TargetDiarizationService:
    def __init__(self, threshold=0.60, model_name="tiny"):
        self.vad = VADSegmenter()
        self.embedder = SpeakerEmbedder()
        self.matcher = TargetMatcher(threshold=threshold)
        self.asr = ASRModule(model_name=model_name)

    def ensure_dir(self, path):
        if not os.path.exists(path):
            os.makedirs(path)

    def process(self, mixture_path: str, target_path: str, output_dir: str = "output"):
        self.ensure_dir(output_dir)

        mixture_wav, sr = self.vad.load_audio(mixture_path)
        target_wav, _ = self.vad.load_audio(target_path)

        target_emb = self.embedder.embed(target_wav, sr)

        segments = self.vad.get_speech_segments(mixture_wav)

        diarization_output = []
        target_audio = []

        for idx, (start, end, chunk) in enumerate(segments):
            seg_emb = self.embedder.embed(chunk, sr)
            sim, is_target = self.matcher.is_target(seg_emb, target_emb)
            text, conf = self.asr.transcribe_segment(chunk, sr)

            diarization_output.append({
                "segment_id": idx,
                "start": float(start),
                "end": float(end),
                "speaker": "Target" if is_target else "Other",
                "similarity": float(sim),
                "text": text,
                "confidence": conf,
            })

            if is_target:
                target_audio.extend(chunk)

        target_out_path = os.path.join(output_dir, "target_speaker.wav")
        json_out_path = os.path.join(output_dir, "diarization.json")

        if target_audio:
            sf.write(target_out_path, np.array(target_audio), sr)
        else:
            # still create an empty file to avoid frontend errors
            sf.write(target_out_path, np.zeros(1), sr)

        with open(json_out_path, "w") as f:
            json.dump(diarization_output, f, indent=4)

        return {
            "segments": diarization_output,
            "target_audio_path": target_out_path,
            "json_path": json_out_path,
        }
