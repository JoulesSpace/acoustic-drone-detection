"""Frozen pretrained audio encoders. Each wrapper maps a batch of 16 kHz mono
clips to one fixed-size embedding per clip. No weight is ever updated.

Models and weight licences (checked on the hosting page, 2026-12):

* ``cnn14_16k``  - PANNs Cnn14 trained at 16 kHz on AudioSet (Kong et al. 2020).
  Code MIT, weights CC BY 4.0 (Zenodo record 3987831). 2048-d embedding.
* ``mobilenetv2`` - PANNs MobileNetV2 (32 kHz, AudioSet). Same code / weight
  licences. 1024-d embedding. The small one, for the edge discussion.
* ``ast``        - Audio Spectrogram Transformer fine-tuned on AudioSet
  (MIT/ast-finetuned-audioset-10-10-0.4593, BSD-3-Clause). 768-d pooled output.
* ``clap``       - LAION CLAP HTSAT unfused (laion/clap-htsat-unfused,
  Apache-2.0). 512-d projected audio embedding; also used zero-shot.

Input audio is the 16 kHz band-limited signal the Rust pipeline sees; models
that expect another rate get a sinc resample on top (no new content above
8 kHz is invented, which keeps the comparison fair).
"""

from __future__ import annotations

import os
import urllib.request

import numpy as np
import torch
import torchaudio.functional as AF

CACHE = os.environ.get("EMBED_CACHE_DIR", "/cache")

PANNS_URLS = {
    "cnn14_16k": "https://zenodo.org/records/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1",
    "mobilenetv2": "https://zenodo.org/records/3987831/files/MobileNetV2_mAP%3D0.383.pth?download=1",
}

LICENCES = {
    "cnn14_16k": "PANNs code MIT; weights CC BY 4.0 (zenodo.org/records/3987831)",
    "mobilenetv2": "PANNs code MIT; weights CC BY 4.0 (zenodo.org/records/3987831)",
    "ast": "BSD-3-Clause (huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)",
    "clap": "Apache-2.0 (huggingface.co/laion/clap-htsat-unfused)",
}

# Zero-shot prompts for CLAP. Positive prompts first; score = summed softmax
# mass on the positives. Fixed before looking at any test result.
CLAP_POS_PROMPTS = [
    "the sound of a drone flying",
    "a quadcopter buzzing overhead",
    "the whine of small drone propellers",
]
CLAP_NEG_PROMPTS = [
    "background noise",
    "an airplane flying",
    "a helicopter",
    "a car engine running",
    "a chainsaw",
    "wind blowing",
    "rain falling",
    "ocean waves",
    "people clapping",
    "a dog barking",
    "a fire crackling",
    "people talking",
    "music playing",
    "silence in a room",
]

MIN_SECS = 1.0  # shorter clips are tiled up to this length


def _tile(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x
    reps = -(-n // max(len(x), 1))
    return np.tile(x, reps)[:n]


def _download(url: str, dst: str) -> str:
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        print(f"downloading {url} -> {dst}", flush=True)
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dst)
    return dst


class Encoder:
    name: str
    sr: int
    dim: int

    def __init__(self, device: str):
        self.device = device

    def _resample(self, x: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(_tile(x, int(MIN_SECS * 16_000))).float()
        if self.sr != 16_000:
            t = AF.resample(t, 16_000, self.sr)
        return t

    def embed(self, clips: list[np.ndarray]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def n_params(self) -> int:
        return sum(p.numel() for p in self.module.parameters())


class PannsEncoder(Encoder):
    def __init__(self, name: str, device: str):
        super().__init__(device)
        import models as panns  # /opt/panns/models.py (MIT), see Dockerfile.embed

        self.name = name
        if name == "cnn14_16k":
            self.sr, self.dim = 16_000, 2048
            m = panns.Cnn14_16k(sample_rate=16000, window_size=512, hop_size=160,
                                mel_bins=64, fmin=50, fmax=8000, classes_num=527)
        elif name == "mobilenetv2":
            self.sr, self.dim = 32_000, 1024
            m = panns.MobileNetV2(sample_rate=32000, window_size=1024, hop_size=320,
                                  mel_bins=64, fmin=50, fmax=14000, classes_num=527)
        else:
            raise ValueError(name)
        ckpt = _download(PANNS_URLS[name], os.path.join(CACHE, "weights", f"{name}.pth"))
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
        m.load_state_dict(state)
        self.module = m.eval().to(device)

    @torch.inference_mode()
    def embed(self, clips):
        out = []
        for x in clips:  # variable length: one clip per forward pass
            t = self._resample(x).unsqueeze(0).to(self.device)
            out.append(self.module(t)["embedding"][0].float().cpu().numpy())
        return np.stack(out)


class AstEncoder(Encoder):
    REPO = "MIT/ast-finetuned-audioset-10-10-0.4593"

    def __init__(self, device: str):
        super().__init__(device)
        from transformers import ASTFeatureExtractor, ASTModel

        self.name, self.sr, self.dim = "ast", 16_000, 768
        self.fe = ASTFeatureExtractor.from_pretrained(self.REPO)
        self.module = ASTModel.from_pretrained(self.REPO).eval().to(device)

    @torch.inference_mode()
    def embed(self, clips, batch: int = 16):
        out = []
        for i in range(0, len(clips), batch):
            wav = [self._resample(x).numpy() for x in clips[i:i + batch]]
            feats = self.fe(wav, sampling_rate=self.sr, return_tensors="pt")
            feats = {k: v.to(self.device) for k, v in feats.items()}
            out.append(self.module(**feats).pooler_output.float().cpu().numpy())
        return np.concatenate(out)


class ClapEncoder(Encoder):
    REPO = "laion/clap-htsat-unfused"

    def __init__(self, device: str):
        super().__init__(device)
        from transformers import ClapModel, ClapProcessor

        self.name, self.sr, self.dim = "clap", 48_000, 512
        self.proc = ClapProcessor.from_pretrained(self.REPO)
        self.module = ClapModel.from_pretrained(self.REPO).eval().to(device)

    @torch.inference_mode()
    def embed(self, clips, batch: int = 16):
        out = []
        for i in range(0, len(clips), batch):
            wav = [self._resample(x).numpy() for x in clips[i:i + batch]]
            feats = self.proc(audios=wav, sampling_rate=self.sr, return_tensors="pt")
            feats = {k: v.to(self.device) for k, v in feats.items()}
            out.append(self.module.get_audio_features(**feats).float().cpu().numpy())
        return np.concatenate(out)

    @torch.inference_mode()
    def zero_shot(self, audio_emb: np.ndarray) -> np.ndarray:
        """P(drone) = softmax mass on the positive prompts (no training data)."""
        prompts = CLAP_POS_PROMPTS + CLAP_NEG_PROMPTS
        tok = self.proc(text=prompts, return_tensors="pt", padding=True)
        tok = {k: v.to(self.device) for k, v in tok.items()}
        txt = self.module.get_text_features(**tok)
        txt = torch.nn.functional.normalize(txt, dim=-1)
        aud = torch.nn.functional.normalize(torch.from_numpy(audio_emb).to(self.device), dim=-1)
        logits = aud @ txt.T * self.module.logit_scale_a.exp()
        p = logits.softmax(dim=-1)[:, : len(CLAP_POS_PROMPTS)].sum(dim=-1)
        return p.float().cpu().numpy()


MODELS = ["cnn14_16k", "mobilenetv2", "ast", "clap"]


def load_encoder(name: str, device: str) -> Encoder:
    if name in PANNS_URLS:
        return PannsEncoder(name, device)
    if name == "ast":
        return AstEncoder(device)
    if name == "clap":
        return ClapEncoder(device)
    raise ValueError(f"unknown model {name}; choose from {MODELS}")
