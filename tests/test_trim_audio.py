import torch

from inspiremusic.utils.audio_utils import detect_silence, trim_audio


def test_trim_generated_audio_on_the_sample_axis():
    waveform = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0]])
    result = trim_audio(waveform, sample_rate=2, minimum_silence_start_sample=1)
    assert torch.equal(result, waveform[:, :3])
    assert torch.equal(trim_audio(waveform[0], sample_rate=2, minimum_silence_start_sample=4), waveform[0, :4])


def test_trim_requires_silence_in_all_channels():
    left = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    right = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
    waveform = torch.stack([left, right])
    assert detect_silence(waveform, sample_rate=2) == 3
    assert detect_silence(waveform[:, :3], sample_rate=2) == 3
    result = trim_audio(waveform, sample_rate=2, minimum_silence_start_sample=1)
    assert torch.equal(result, waveform[:, :3])
