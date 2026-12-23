import torch

from inspiremusic.utils.audio_utils import fade_out


def test_zero_sample_fade_keeps_the_waveform():
    waveform = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    for duration in (0.0, 0.5 / 24000):
        result = fade_out(waveform, sample_rate=24000, fade_duration=duration)
        assert torch.equal(result, waveform)
        assert result.data_ptr() != waveform.data_ptr()


def test_fade_out_changes_only_the_tail_and_clamps_to_clip_length():
    waveform = torch.ones(1, 5)
    result = fade_out(waveform, sample_rate=3, fade_duration=1.0)
    assert torch.equal(result, torch.tensor([[1.0, 1.0, 1.0, 0.5, 0.0]]))
    full = fade_out(waveform, sample_rate=3, fade_duration=2.0)
    assert torch.equal(full, torch.tensor([[1.0, 0.75, 0.5, 0.25, 0.0]]))
    assert torch.equal(waveform, torch.ones(1, 5))
