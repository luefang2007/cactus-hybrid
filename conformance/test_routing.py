import pytest

from cactus_hybrid.routing import should_handoff


def test_threshold_boundary() -> None:
    assert should_handoff(0.84, 0.85)
    assert not should_handoff(0.85, 0.85)
    assert not should_handoff(0.99, 0.85)


def test_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        should_handoff(1.2, 0.85)
    with pytest.raises(ValueError):
        should_handoff(0.5, -0.1)
