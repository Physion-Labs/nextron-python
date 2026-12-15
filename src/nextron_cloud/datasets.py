from __future__ import annotations

import builtins
import hashlib
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from ._client import NexTronError, StorageError, poll, storage_client
from .data import check_file, read_media, write_bundle
from .types import Dataset

if TYPE_CHECKING:
    from ._client import NexTron


class Datasets:
    """Training data: JSONL files you upload or import from Hugging Face, checked by the server before use."""

    def __init__(self, client: NexTron):
        self._client = client

    def list(self) -> list[Dataset]:
        """Your datasets and the sample datasets every account can use."""
        return [Dataset.model_validate(x) for x in self._client._get("/v1/datasets")]

    def get(self, dataset_id: str) -> Dataset:
        return Dataset.model_validate(self._client._get(f"/v1/datasets/{dataset_id}"))

    def delete(self, dataset_id: str) -> None:
        self._client._request("DELETE", f"/v1/datasets/{dataset_id}")

    def upload(self, path: str | os.PathLike[str], *, name: str | None = None, check: bool = True) -> Dataset:
        """Upload a JSONL file; one whose samples carry images or videos goes with those files, packed into one tar.
        With `check`, the server's format check runs locally first, so a bad file fails before it is sent. The dataset
        is "checking" when this returns; `wait` for "ready"."""
        path = Path(path)
        images = True   # not known without the check: packing then tells
        if check:
            result = check_file(path)
            if not result.ok:
                raise NexTronError(f"{path.name} would not pass the format check: " + "; ".join(result.errors))
            images = result.images + result.videos > 0
        with tempfile.TemporaryDirectory() as work:
            bundle = Path(work) / "bundle.tar"
            if images:
                images = write_bundle(path, bundle) > 0
            return self._send(bundle if images else path, name or path.name, images)

    def upload_images(self, images: Sequence[str | os.PathLike[str]], *, name: str = "images", timeout: float = 3600) -> Dataset:
        """Image files (JPEG, PNG) and MP4 videos as one dataset for an inference or RL run's prompts, checked by the
        server before any run is billed: give it to the run with `live.add_images(paths, dataset_id=...)`. Returns
        when the check is done."""
        from .live import write_media_tar

        sources = {}
        for image in images:
            kind = "video" if str(image).lower().endswith(".mp4") else "image"
            sources[hashlib.sha256(read_media(kind, str(image), Path.cwd(), confine=False)[1]).hexdigest()] = (kind, str(image))
        with tempfile.TemporaryDirectory() as work:
            bundle = Path(work) / "images.tar"
            write_media_tar(sources, bundle)
            dataset = self._send(bundle, name, True)
        dataset = self.wait(dataset.id, timeout=timeout)
        if dataset.state != "ready":
            raise NexTronError("the images did not pass their check: " + "; ".join(dataset.errors))
        return dataset

    def _send(self, file: Path, name: str, images: bool) -> Dataset:
        """Upload a JSONL file, or with `images` a bundle (a tar of image and video files, with or without samples)."""
        body = {"name": name, "bytes": file.stat().st_size} | ({"images": True} if images else {})
        created = self._client._post("/v1/datasets", body)
        with storage_client(timeout=600) as storage, file.open("rb") as f:
            if "part_urls" in created:
                for url in created["part_urls"]:
                    _put(storage, url, f.read(created["part_bytes"]), {})
            else:
                _put(storage, created["upload_url"], f.read(), created["upload_headers"])
        return Dataset.model_validate(self._client._post(f"/v1/datasets/{created['id']}/complete"))

    def huggingface_splits(self, url: str, *, hf_token: str | None = None) -> builtins.list[dict[str, Any]]:
        """The configs and splits of a Hugging Face dataset, with their rows and sizes."""
        body = {"url": url, "hf_token": hf_token}
        return list(self._client._post("/v1/datasets/huggingface/splits", body)["splits"])

    def import_huggingface(self, url: str, *, config: str = "default", split: str = "train", name: str | None = None,
                           hf_token: str | None = None) -> Dataset:
        """Import one split of a Hugging Face dataset; `wait` for "ready"."""
        body = {"url": url, "config": config, "split": split, "name": name, "hf_token": hf_token}
        return Dataset.model_validate(self._client._post("/v1/datasets/huggingface", body))

    def download_url(self, dataset_id: str) -> str:
        """A one-hour link to the dataset as training reads it (after any format conversion)."""
        return str(self._client._get(f"/v1/datasets/{dataset_id}/download")["url"])

    def wait(self, dataset_id: str, *, timeout: float | None = 3600, poll_interval: float = 5) -> Dataset:
        """Wait until the format check ends: "ready", or "invalid" with `errors` saying why."""
        return poll(lambda: self.get(dataset_id), lambda d: d.done, timeout, poll_interval)


def _put(storage: httpx.Client, url: str, data: bytes, headers: dict[str, str], attempts: int = 4) -> None:
    for attempt in range(attempts):
        try:
            storage.put(url, content=data, headers=headers).raise_for_status()
            return
        except (httpx.HTTPError, StorageError):
            if attempt == attempts - 1:
                raise
