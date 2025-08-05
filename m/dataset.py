import os
import torch
import torchaudio.transforms as T
from torch.utils.data import Dataset
from utils import extract_audio_to_memory, load_audio_from_memory, cut_the_track, audio_to_spectrogram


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
        # Считывание конкретного канала аудио (функция твоя должна возвращать waveform, sr)
        audio_bytes = extract_audio_to_memory(path, channel)   # -> bytes
        waveform, sr = load_audio_from_memory(audio_bytes)     # -> (1, samples), sr
        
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
        mixture = self._prepare_track(stem_path, channel=CHANNEL_MAP["mix"])
        target = self._prepare_track(stem_path, channel=self.channel)

        return {
            "mix": mixture,
            "source": target
        }
