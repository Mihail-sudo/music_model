import torch
import torchaudio
import ffmpeg
import io
import soundfile as sf
import torch.nn.functional as F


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
    window = torch.hann_window(n_fft, device=magnitude.device)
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
    audio_buffer = io.BytesIO(audio_bytes)
    waveform, sample_rate = sf.read(audio_buffer, dtype="float32")
    waveform = torch.from_numpy(waveform.T)
    return waveform, sample_rate


def multi_res_stft_loss_wave(pred, target, n_ffts=[512, 1024, 2048], hops=[128, 256, 512]):
    if pred.dim() == 3:
        pred = pred.mean(dim=1)      # [B, T]
    if target.dim() == 3:
        target = target.mean(dim=1)  

    loss = 0.0
    for n_fft, hop in zip(n_ffts, hops):
        w = torch.hann_window(n_fft).to(pred.device)

        pred_stft = torch.stft(pred, n_fft, hop, window=w, return_complex=True)
        tgt_stft  = torch.stft(target, n_fft, hop, window=w, return_complex=True)

        loss += torch.nn.functional.l1_loss(
            torch.log1p(pred_stft.abs()),
            torch.log1p(tgt_stft.abs())
        )
    return loss / len(n_ffts)

# def pad_to_multiple(spec, mult=16):
#     """
#     spec: [F, T]
#     pad only frequency axis
#     """
#     F, T = spec.shape
#     pad_f = (mult - F % mult) % mult
#     spec = torch.nn.functional.pad(spec, (0, 0, 0, pad_f))  # pad only F
#     return spec, pad_f, 0


def pad_to_multiple(spec, mult=16): 
    """ spec: [1, F, T] или [B, 1, F, T] """ 
    if spec.dim() == 3: 
        _, Freq, Time = spec.shape 
    else: 
        _, _, Freq, Time = spec.shape 
    pad_f = int((mult - Freq % mult) % mult) 
    pad_t = int((mult - Time % mult) % mult) 
    # pad format: (left, right, top, bottom) spec = torch.nn.functional.pad(spec, (0, pad_t, 0, pad_f)) return spec, pad_f, pad_t