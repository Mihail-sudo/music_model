import os
import torch
import torchaudio.transforms as T
from torch.utils.data import Dataset
from utils import extract_audio_to_memory, load_audio_from_memory, cut_the_track, audio_to_spectrogram, pad_to_multiple


SAMPLE_RATE = 44100

CHANNEL_MAP = {
    "mix": "0:a:0",
    "drums": "0:a:1", 
    "bass": "0:a:2",
    "other": "0:a:3",
    "vocal": "0:a:4"
}


class Musdb18(Dataset):
    def __init__(self, audio_dir, channel="drums", sr=22050, segment_seconds=1):
        super().__init__()
        self.audio_paths = [os.path.join(audio_dir, fname) for fname in os.listdir(audio_dir)]
        self.segment_samples = sr * segment_seconds
        self.resampler = T.Resample(orig_freq=SAMPLE_RATE, new_freq=sr)
        self.sr = sr
        self.channel = CHANNEL_MAP[channel]

    def __len__(self):
        return len(self.audio_paths)

    def _prepare_track(self, path, channel):
        """Загружаем, ресемплим и обрезаем трек."""
        audio_bytes = extract_audio_to_memory(path, channel)
        waveform, sr = load_audio_from_memory(audio_bytes)
        
        # Приводим sample rate к целевому
        waveform = self.resampler(waveform)

        # Укорачиваем или дополняем до segment_samples
        waveform = self._cut_or_pad(waveform, self.segment_samples)

        return waveform

    def _cut_or_pad(self, waveform, num_samples):
        current_samples = waveform.shape[1]
        if current_samples < num_samples:
            pad_amount = num_samples - current_samples
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        elif current_samples > num_samples:
            start = torch.randint(0, current_samples - num_samples + 1, (1,)).item()
            waveform = waveform[:, start: start + num_samples]
        return waveform

    def __getitem__(self, idx):
        stem_path = self.audio_paths[idx]

        mix_wav = self._prepare_track(stem_path, CHANNEL_MAP["mix"])
        target_wav = self._prepare_track(stem_path, self.channel)

        # → STFT
        mix_mag, mix_phase, _, _ = audio_to_spectrogram(mix_wav, self.sr)
        target_mag, target_phase, _, _ = audio_to_spectrogram(target_wav, self.sr)


        mix_mag = torch.log1p(mix_mag)
        target_mag = torch.log1p(target_mag)

        mix_mag = mix_mag / (mix_mag.abs().max() + 1e-8)
        target_mag = target_mag / (target_mag.abs().max() + 1e-8)

        return {
            "mix": mix_mag.squeeze(0),        # [513, T]
            "source": target_mag.squeeze(0),   # [513, T]
            'mix_phase': mix_phase.squeeze(0), # [513, T]
            "target_phase": target_phase.squeeze(0)
        }



def pad_freq(spec, mult=16):
    """
    Pad frequency axis to be multiple of `mult` for U-Net
    spec: [F, T] или [1, F, T]
    """
    if spec.dim() == 2:  # [F, T]
        F, T = spec.shape
        pad_f = (mult - F % mult) % mult
        if pad_f > 0:
            spec = torch.nn.functional.pad(spec, (0, 0, 0, pad_f))
        return spec, pad_f

    elif spec.dim() == 3:  # [1, F, T]
        _, F, T = spec.shape
        pad_f = (mult - F % mult) % mult
        if pad_f > 0:
            spec = torch.nn.functional.pad(spec, (0, 0, 0, pad_f))
        return spec, pad_f

    else:
        raise ValueError(f"Unexpected spec shape: {spec.shape}")


class Musdb18_2(Dataset):
    def __init__(self, audio_dir, channel="drums", sr=22050, segment_seconds=4):
        super().__init__()
        self.audio_paths = [os.path.join(audio_dir, fname) for fname in os.listdir(audio_dir)]
        self.segment_samples = sr * segment_seconds
        self.resampler = T.Resample(orig_freq=SAMPLE_RATE, new_freq=sr)
        self.sr = sr
        self.channel = CHANNEL_MAP[channel]

    def __len__(self):
        return len(self.audio_paths)

    def _prepare_track(self, path, channel):
        audio_bytes = extract_audio_to_memory(path, channel)
        waveform, sr = load_audio_from_memory(audio_bytes)
        waveform = self.resampler(waveform)
        waveform = self._cut_or_pad(waveform, self.segment_samples)
        return waveform

    def _cut_or_pad(self, waveform, num_samples):
        current_samples = waveform.shape[1]
        if current_samples < num_samples:
            pad_amount = num_samples - current_samples
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        elif current_samples > num_samples:
            start = torch.randint(0, current_samples - num_samples + 1, (1,)).item()
            waveform = waveform[:, start: start + num_samples]
        return waveform

    def __getitem__(self, idx):
        stem_path = self.audio_paths[idx]

        # Получаем waveform
        mix_wav = self._prepare_track(stem_path, CHANNEL_MAP["mix"])
        target_wav = self._prepare_track(stem_path, self.channel)

        # → STFT
        mix_mag, mix_phase, _, _ = audio_to_spectrogram(mix_wav, self.sr)
        target_mag, target_phase, _, _ = audio_to_spectrogram(target_wav, self.sr)

        # Логарифмический масштаб
        mix_mag = torch.log1p(mix_mag)
        target_mag = torch.log1p(target_mag)

        # Pad только по частоте
        mix_mag, pad_f = pad_freq(mix_mag, mult=16)
        target_mag, _ = pad_freq(target_mag, mult=16)

        # Phase тоже пэддим по частоте
        if pad_f > 0:
            mix_phase = torch.nn.functional.pad(mix_phase, (0, 0, 0, pad_f))
            target_phase = torch.nn.functional.pad(target_phase, (0, 0, 0, pad_f))

        return {
            "mix_mag": mix_mag,      # [1, F, T]
            "mix_phase": mix_phase,               # [F, T]
            "target_mag": target_mag,
            "target_phase": target_phase          # [F, T]
        }

