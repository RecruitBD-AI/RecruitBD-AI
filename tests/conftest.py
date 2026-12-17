from datetime import date, timedelta
import numpy as np
import pytest

from backend.indexer import build_snapshot
from backend.schemas import EncoderSpec, Job
from backend.snapshots import IndexStore


class FakeEncoder:
    spec = EncoderSpec(model_name="fixture", fingerprint="test-only", dimension=2)

    def encode(self, text):
        return np.array([1, 0], dtype=np.float32), False


@pytest.fixture
def encoder():
    return FakeEncoder()


@pytest.fixture
def job():
    return Job(
        job_id="101",
        job_title="Python Developer",
        skills=["python"],
        deadline=date.today() + timedelta(days=365),
        description="Build Python services",
        workplace="office",
        location="Dhaka",
    )


@pytest.fixture
def store(tmp_path, encoder, job):
    root = tmp_path / "index"
    build_snapshot([job], encoder, root / "snapshots" / "v1", "v1")
    store = IndexStore(root, encoder.spec)
    store.activate(root / "snapshots" / "v1")
    return store
