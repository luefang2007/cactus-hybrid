"""The reference probe must keep reproducing the pinned golden values.

The goldens were computed from the released checkpoint; any drift here means
either the checkpoint or the reference math changed, and every engine
implementation would silently drift with it.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from cactus_hybrid.probe import HandoffProbe, default_probe_path

GOLDEN = json.loads((Path(__file__).parent / "golden" / "probe_golden.json").read_text())


@pytest.fixture(scope="module")
def probe() -> HandoffProbe:
    return HandoffProbe(default_probe_path())


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: f"seed{c['seed']}-T{c['tokens']}")
def test_golden(probe: HandoffProbe, case: dict) -> None:
    rng = np.random.default_rng(case["seed"])
    x = rng.normal(case["loc"], case["scale"], size=(case["tokens"], 1536)).astype(np.float32)
    assert probe.p_wrong(x) == pytest.approx(case["p_wrong"], abs=1e-6)


def test_confidence_is_complement(probe: HandoffProbe) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(16, 1536)).astype(np.float32)
    assert probe.confidence(x) == pytest.approx(1.0 - probe.p_wrong(x))


def test_token_cap_at_1024(probe: HandoffProbe) -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(2000, 1536)).astype(np.float32)
    assert probe.p_wrong(x) == pytest.approx(probe.p_wrong(x[:1024]), abs=1e-9)


def test_rejects_bad_shapes(probe: HandoffProbe) -> None:
    with pytest.raises(ValueError):
        probe.p_wrong(np.zeros((4, 999), dtype=np.float32))
    with pytest.raises(ValueError):
        probe.p_wrong(np.zeros((0, 1536), dtype=np.float32))
    with pytest.raises(ValueError):
        probe.p_wrong(np.zeros(1536, dtype=np.float32))
