import json
import numpy as np
import soundfile as sf
import os

from vad_slicer import VADSegmenter
from speaker_embedding import SpeakerEmbedder
from target_matcher import TargetMatcher
from asr_module import ASRModule


# Paths updated to match your folder structure
MIXTURE_PATH = "data/mixtures/mixture_audio.wav"
TARGET_SAMPLE = "data/targets/target_ben.wav"
OUTPUT_DIR = "output"
OUTPUT_JSON = f"{OUTPUT_DIR}/diarization.json"
OUTPUT_TARGET_WAV = f"{OUTPUT_DIR}/target_speaker.wav"


def ensure_output_dir():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


def main():
    ensure_output_dir()

    vad = VADSegmenter()
    embedder = SpeakerEmbedder()
    matcher = TargetMatcher(threshold=0.60)
    asr = ASRModule(model_name="small")

    # Load mixture & target
    mixture_wav, sr = vad.load_audio(MIXTURE_PATH)
    target_wav, _ = vad.load_audio(TARGET_SAMPLE)

    # Embed target speaker
    target_emb = embedder.embed(target_wav, sr)

    # Segment mixture using VAD
    segments = vad.get_speech_segments(mixture_wav)

    diarization_output = []
    target_audio = []

    for idx, (start, end, chunk) in enumerate(segments):
        seg_emb = embedder.embed(chunk, sr)
        sim, is_target = matcher.is_target(seg_emb, target_emb)
        text, conf = asr.transcribe_segment(chunk, sr)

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

    # Save extracted audio
    sf.write(OUTPUT_TARGET_WAV, np.array(target_audio), sr)

    # Save diarization JSON
    with open(OUTPUT_JSON, "w") as f:
        json.dump(diarization_output, f, indent=4)

    print("\n🎉 Pipeline Complete!")
    print(f"➡ diarization.json saved at:  {OUTPUT_JSON}")
    print(f"➡ target_speaker.wav saved at: {OUTPUT_TARGET_WAV}")


if __name__ == "__main__":
    main()
