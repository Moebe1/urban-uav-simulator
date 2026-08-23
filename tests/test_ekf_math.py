from __future__ import annotations

import numpy as np


def test_constant_velocity_prediction_advances_position() -> None:
    """Catches a prediction that fails to propagate position by velocity times elapsed time."""

    from uavsim.fusion.ekf import predict

    state = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    predicted, covariance = predict(state, np.eye(6), dt=2.0, acceleration_std=0.0)

    np.testing.assert_allclose(predicted, [9, 12, 15, 4, 5, 6])
    assert covariance.shape == (6, 6)


def test_bearing_jacobian_matches_finite_difference() -> None:
    """Catches an incorrect analytic derivative of azimuth or elevation."""

    from uavsim.fusion.ekf import bearing_jacobian, bearing_measurement

    state = np.array([50.0, 30.0, 25.0, 2.0, 1.0, 0.0])
    sensor = np.array([10.0, 5.0, 2.0])
    step = 1e-6
    numeric = np.empty((2, 6))
    for column in range(6):
        offset = np.zeros(6)
        offset[column] = step
        numeric[:, column] = (
            bearing_measurement(state + offset, sensor) - bearing_measurement(state - offset, sensor)
        ) / (2.0 * step)

    np.testing.assert_allclose(bearing_jacobian(state, sensor), numeric, atol=1e-6)
