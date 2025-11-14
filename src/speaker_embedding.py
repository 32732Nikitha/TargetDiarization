import numpy as np
import torch
from speechbrain.pretrained import SpeakerRecognition


class SpeakerEmbedder:
    def __init__(self):
        self.model = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec"
        )

    def embed(self, audio, sample_rate=16000):
        """
        audio: numpy array of PCM samples
        returns: embedding vector
        """
        audio_tensor = torch.tensor(audio, dtype=torch.float32)
        emb = self.model.encode_batch(audio_tensor.unsqueeze(0))
        return emb.squeeze(0).squeeze(0).detach().cpu().numpy()
