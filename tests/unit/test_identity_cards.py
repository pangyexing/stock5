"""Identity-card enforcement (factor-innovation roadmap 1c): every pinned
production feature must carry a complete identity card, and every registered
card must have well-formed fields."""

from stock5.config import load_yaml
from stock5.factors.spec import load_library


def test_pinned_production_factors_have_identity_cards():
    pinned = load_yaml("model")["features"]
    registry = load_library()
    missing = [n for n in pinned if n not in registry]
    assert not missing, f"pinned features not in registry: {missing}"
    incomplete = [n for n in pinned if not registry[n].has_identity_card]
    assert not incomplete, (
        f"pinned production factors missing identity cards: {incomplete} — "
        "fill hypothesis/data_sources/expected_horizon/failure_conditions in @register_factor"
    )


def test_identity_card_fields_well_formed():
    for spec in load_library().values():
        if not spec.has_identity_card:
            continue
        assert isinstance(spec.data_sources, tuple), spec.name
        assert all("." in s for s in spec.data_sources), (
            f"{spec.name}: data_sources entries should be table.column, got {spec.data_sources}"
        )
        assert any(ch.isdigit() for ch in spec.expected_horizon), (
            f"{spec.name}: expected_horizon should name a horizon like '10-20d'"
        )
