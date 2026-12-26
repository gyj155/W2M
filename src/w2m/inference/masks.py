import torch.nn.functional as F


def binary_mask(logits, size):
    return (
        (
            F.interpolate(
                logits[None, None].float(),
                size=size,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            > 0
        )
        .cpu()
        .numpy()
        .astype("uint8")
    )
