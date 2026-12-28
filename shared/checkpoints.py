"""CPU preflight shared by the two Skydive-Neo architectures."""

from pathlib import Path


def check_speaker_model(path: Path) -> None:
    """Check the state dictionary against the active engine without touching CUDA."""
    import torch
    from causal_cam import CAMPPlusFrameModel

    # The launchers put only their own engine on sys.path. Use its exact
    # class and PyTorch's strict key and shape checks, without materializing
    # a second speaker model or altering the caller's random number stream.
    try:
        state = torch.load(str(path), map_location="meta", weights_only=True)
        with torch.device("meta"):
            model = CAMPPlusFrameModel()
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise ValueError(
            f"Invalid --cam-weights at {path}. Expected a compatible CAM++ state dictionary."
        ) from exc
