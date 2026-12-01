"""Architectures and sampling settings of the released models (as used for the paper)."""

MODELS = {
    "mask": {
        "checkpoint": "handxr_mask.safetensors",
        "net": dict(input_size=1024, patch_size=64, in_channels=27, out_channels=28, hidden_size=1280,
                    depth=24, num_heads=16, bottleneck_dim=128, in_context_len=32, in_context_start=10),
        "sampling": dict(steps=250, eta=0.5, guidance=1.3),
    },
    "xray": {
        "checkpoint": "handxr_xray.safetensors",
        "net": dict(input_size=1024, patch_size=64, in_channels=29, out_channels=1, hidden_size=1024,
                    depth=32, num_heads=16, bottleneck_dim=128, in_context_len=32, in_context_start=10),
        "sampling": dict(steps=250, eta=0.5, guidance=2.0),
    },
    "onestage": {
        "checkpoint": "handxr_onestage.safetensors",
        "net": dict(input_size=1024, patch_size=64, in_channels=1, out_channels=1, hidden_size=1024,
                    depth=32, num_heads=16, bottleneck_dim=128, in_context_len=32, in_context_start=10),
        "sampling": dict(steps=250, eta=0.45, guidance=1.3),
    },
}

NUM_BONES = 27
