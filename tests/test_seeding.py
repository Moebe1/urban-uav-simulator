from __future__ import annotations

import numpy as np

from uavsim.seeding import derive_seed, rng_for


def test_seed_derivation_is_stable_and_order_sensitive() -> None:
    assert derive_seed(42, "prototype", "full", 7) == derive_seed(42, "prototype", "full", 7)
    assert derive_seed(42, "prototype", "full", 7) != derive_seed(42, "full", "prototype", 7)


def test_derived_seed_is_an_unsigned_64_bit_integer() -> None:
    result = derive_seed(42, "prototype")

    assert isinstance(result, int)
    assert 0 <= result < 2**64


def test_rng_for_reproduces_stream_without_sharing_state() -> None:
    first = rng_for(42, "sensor", 1)
    second = rng_for(42, "sensor", 1)
    other = rng_for(42, "sensor", 2)

    np.testing.assert_array_equal(first.random(8), second.random(8))
    assert not np.array_equal(first.random(8), other.random(8))
