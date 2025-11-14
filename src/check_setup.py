import os

# Disable download symlink globally
os.environ["SPEECHBRAIN_DOWNLOAD_SYMLINK"] = "False"

import torch
import librosa
import soundfile as sf
import whisper
from silero_vad import load_silero_vad
from speechbrain.pretrained import SpeakerRecognition

print("Torch version:", torch.__version__)
print("Librosa version:", librosa.__version__)
print("SoundFile version:", sf.__version__)

# Whisper test
model = whisper.load_model("tiny")
print("Whisper OK")

# Silero VAD test
vad_model = load_silero_vad()
print("Silero VAD OK")

# Speaker embedding test (NO overrides, NO run_opts)
spkrec = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec"
)
print("SpeechBrain Speaker Encoder OK")
