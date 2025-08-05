import torch
import torchaudio
import ffmpeg
import io


def cut_the_track(track, target_len):
    """
    Центрированный кроп аудиосигнала до нужной длины.
    """
    current_len = track.shape[1]
    if current_len < target_len:
        # Паддинг справа, если трек короче
        pad = target_len - current_len
        return torch.nn.functional.pad(track, (0, pad))
    else:
        # Вырезаем по центру
        start = (current_len - target_len) // 2
        end = start + target_len
        return track[:, start:end]


def audio_to_spectrogram(audio, sample_rate, n_fft=1024, hop_length=512):
    """
    Аудио → спектрограмма (магнитуда и фаза).
    """
    window = torch.hann_window(n_fft)
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)  # Convert to mono

    spec = torch.stft(audio, n_fft=n_fft, hop_length=hop_length,
                      window=window, return_complex=True)

    magnitude = spec.abs()
    phase = spec.angle()

    return magnitude, phase, sample_rate, hop_length


def spectrogram_to_audio(magnitude, phase, hop_length=512, n_fft=1024):
    """
    Спектрограмма (магнитуда + фаза) → аудио.
    """
    window = torch.hann_window(n_fft)
    complex_spec = torch.polar(magnitude, phase)
    audio = torch.istft(complex_spec, n_fft=n_fft,
                        hop_length=hop_length, window=window)
    return audio.unsqueeze(0)


def extract_audio_to_memory(input_file, track_index='0:a:0'):
    """
    Вытащить нужный stem из .wav/.stem.m4a в память (bytes)
    """
    process = (
        ffmpeg
        .input(input_file)
        .output('pipe:', format='wav', acodec='pcm_s16le', map=track_index)
        .run_async(pipe_stdout=True, pipe_stderr=True)
    )

    out, _ = process.communicate()
    return out


def load_audio_from_memory(audio_bytes):
    """
    Загрузить waveform из памяти.
    """
    audio_buffer = io.BytesIO(audio_bytes)
    waveform, sample_rate = torchaudio.load(audio_buffer)
    return waveform, sample_rate
