"""AuT timing, normalization and frame selection."""
from __future__ import annotations

import torch


POST_ENCODER_CONTRACT = {
    'audio_frame_align_position': 'post_encoder',
    'audio_block_region': 'sample',
    'audio_mel_normalization': 'causal_running_max',
    'audio_mel_warmup_ms': 320,
    'audio_mel_dynamic_range': 8.0,
}


def _get(config, key, default=None):
    return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def audio_contract_from_config(config):
    """Read root/nested settings, rejecting ambiguous or incomplete post mode."""
    thinker = _get(config, 'thinker_config', {}) or {}
    values = {}
    for key in (*POST_ENCODER_CONTRACT, 'audio_block_mask_B', 'audio_tokens_per_second'):
        root, nested = _get(config, key), _get(thinker, key)
        if root is not None and nested is not None and root != nested:
            raise ValueError(f'Conflicting root/thinker {key}: {root!r} != {nested!r}')
        values[key] = root if root is not None else nested
    position = values['audio_frame_align_position'] or 'pre_encoder'
    if position not in ('pre_encoder', 'post_encoder'):
        raise ValueError(f'Unsupported audio_frame_align_position: {position!r}')
    if position == 'post_encoder':
        expected = {**POST_ENCODER_CONTRACT, 'audio_block_mask_B': 2, 'audio_tokens_per_second': 12.5}
        for key, value in expected.items():
            if values[key] != value:
                raise ValueError(f'Post-encoder AuT requires {key}={value!r}; got {values[key]!r}')
    else:
        values.update(audio_frame_align_position='pre_encoder',
                      audio_block_region=values['audio_block_region'] or 'native',
                      audio_mel_normalization=values['audio_mel_normalization'] or 'global_max')
        if values['audio_block_region'] != 'native':
            raise ValueError('Pre-encoder alignment requires native attention regions')
    return values


def causal_running_max_normalize(log_spec, *, warmup_frames=32, dynamic_range=8.0):
    """320ms shared-prefix peak followed by a per-frame running peak.

    Each leading batch/sample dimension is independent. Padding should happen
    after per-utterance extraction so reflect-STFT boundaries remain local.
    """
    if log_spec.ndim < 2 or warmup_frames < 1 or dynamic_range <= 0:
        raise ValueError('Invalid log-mel shape, warmup or dynamic range')
    peak = log_spec.amax(dim=-2, keepdim=True)
    running = peak.cummax(dim=-1).values
    prefix = min(int(warmup_frames), int(log_spec.shape[-1]))
    if prefix:
        running = running.clone()
        running[..., :prefix] = peak[..., :prefix].amax(dim=-1, keepdim=True)
    return (torch.maximum(log_spec, running - float(dynamic_range)) + 4.0) / 4.0


def align_packed_hidden_states_12p5hz(hidden_states, source_lens, target_lens, *,
                                    source_window_frames=104, target_window_frames=100):
    """Center-bin selection per sample and per alignment window, with gradients.

    A full native 104-frame window maps to 100 rows. A final partial window
    uses its actual source and target lengths. A suffix shorter than 80ms
    after a full window contributes no extra target row (floor(mel/8)).
    """
    if source_window_frames < 1 or target_window_frames < 1:
        raise ValueError('Alignment window sizes must be positive')
    if source_lens.ndim != 1 or target_lens.ndim != 1 or source_lens.numel() != target_lens.numel():
        raise ValueError('Source/target lengths must be matching vectors')
    if bool((source_lens < 0).any()) or bool((target_lens < 0).any()):
        raise ValueError('Audio lengths cannot be negative')
    if int(source_lens.sum()) != hidden_states.shape[0]:
        raise ValueError('Packed native rows do not match per-sample source lengths')
    samples, offset = [], 0
    for source_len, target_len in zip(source_lens.tolist(), target_lens.tolist()):
        sample = hidden_states[offset:offset + source_len]
        offset += source_len
        remaining, chunks = target_len, []
        for start in range(0, source_len, source_window_frames):
            if remaining <= 0:
                break
            chunk = sample[start:start + source_window_frames]
            target = min(target_window_frames, remaining)
            if target > len(chunk):
                raise ValueError('12.5Hz alignment cannot create additional native rows')
            indices = torch.div((2 * torch.arange(target, device=hidden_states.device) + 1) * len(chunk),
                                2 * target, rounding_mode='floor').clamp_max(len(chunk) - 1)
            chunks.append(chunk.index_select(0, indices))
            remaining -= target
        if remaining:
            raise ValueError(f'Missing native rows for {target_len} target rows')
        if chunks:
            samples.append(torch.cat(chunks, dim=0))
    result = torch.cat(samples, dim=0) if samples else hidden_states[:0]
    if result.shape[0] != int(target_lens.sum()):
        raise ValueError('Post-encoder audio length mismatch')
    return result
