from types import SimpleNamespace

import numpy as np
import pytest

from shift_dreamer.benchmark.physics import PhysicsShiftController


def fake_physics() -> SimpleNamespace:
    model = SimpleNamespace(
        body_mass=np.array([0.0, 1.0, 2.0]),
        geom_friction=np.array([[1.0, 0.1, 0.01], [2.0, 0.2, 0.02]]),
        opt=SimpleNamespace(gravity=np.array([0.0, 0.0, -9.81])),
        actuator_gainprm=np.array([[1.0, 0.0], [2.0, 0.0]]),
    )
    return SimpleNamespace(model=model)


def test_mass_shift_is_baseline_relative_not_cumulative() -> None:
    physics = fake_physics()
    controller = PhysicsShiftController(physics)

    controller.apply("mass", 1.5)
    controller.apply("mass", 2.0)

    np.testing.assert_allclose(physics.model.body_mass, [0.0, 2.0, 4.0])


def test_switching_factor_restores_previous_factor() -> None:
    physics = fake_physics()
    controller = PhysicsShiftController(physics)

    controller.apply("mass", 2.0)
    controller.apply("friction", 0.5)

    np.testing.assert_allclose(physics.model.body_mass, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(
        physics.model.geom_friction,
        [[0.5, 0.05, 0.005], [1.0, 0.1, 0.01]],
    )


@pytest.mark.parametrize(
    ("factor", "attribute", "expected"),
    [
        ("gravity", "gravity", [0.0, 0.0, -4.905]),
        ("actuator_gain", "actuator_gainprm", [[0.5, 0.0], [1.0, 0.0]]),
    ],
)
def test_supported_factor_scales_baseline_array(
    factor: str,
    attribute: str,
    expected: list[object],
) -> None:
    physics = fake_physics()
    controller = PhysicsShiftController(physics)

    controller.apply(factor, 0.5)

    actual = (
        physics.model.opt.gravity
        if attribute == "gravity"
        else getattr(physics.model, attribute)
    )
    np.testing.assert_allclose(actual, expected)


def test_restore_recovers_every_supported_factor() -> None:
    physics = fake_physics()
    controller = PhysicsShiftController(physics)
    original_friction = physics.model.geom_friction.copy()
    original_gain = physics.model.actuator_gainprm.copy()

    for factor in ("mass", "friction", "gravity", "actuator_gain"):
        controller.apply(factor, 0.5)
    controller.restore()

    np.testing.assert_allclose(physics.model.body_mass, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(physics.model.geom_friction, original_friction)
    np.testing.assert_allclose(physics.model.opt.gravity, [0.0, 0.0, -9.81])
    np.testing.assert_allclose(physics.model.actuator_gainprm, original_gain)


def test_controller_rejects_invalid_factor_and_scale() -> None:
    controller = PhysicsShiftController(fake_physics())

    with pytest.raises(ValueError, match="unsupported shift factor"):
        controller.apply("temperature", 1.5)
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        controller.apply("mass", 0.0)
