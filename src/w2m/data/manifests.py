"""Training and evaluation manifests for W2M."""

from pathlib import Path

from huggingface_hub import hf_hub_download


def get_manifest(filename: str) -> Path:
    """Fetch a selection file from the versioned W2M dataset."""
    return Path(
        hf_hub_download(
            repo_id="Gyj155/W2M-Data",
            repo_type="dataset",
            revision="v1",
            filename=filename,
        )
    )
