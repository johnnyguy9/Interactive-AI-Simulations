"""
Headless tests for the simulation core.

Perception, steering, and the FSM are plain Python over panda3d vector types,
so they run without a window or a ShowBase instance. The engine layer
(scene graph, rendering) is exercised by running the simulation itself.

    pip install -r requirements.txt pytest
    pytest
"""

import math
import os
import random
import sys
from typing import List, Optional, Tuple

import pytest
from panda3d.core import NodePath, Vec3

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ai_agent_simulation as sim  # noqa: E402


CFG = sim.SimulationConfig()


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------
def make_beacon(name: str, x: float, y: float, priority: float = 1.0,
                active: bool = True) -> sim.SensorBeacon:
    return sim.SensorBeacon(
        name=name,
        location=Vec3(x, y, 0.0),
        priority=priority,
        node=NodePath(name),
        active=active,
    )


def facing(x: float, y: float, vx: float, vy: float) -> sim.Body:
    """Body at (x, y) whose heading is set by its velocity."""
    return sim.Body(position=Vec3(x, y, 0.0), velocity=Vec3(vx, vy, 0.0))


class FakeEnvironment:
    """Duck-typed stand-in for DigitalTwinEnvironment with no scene graph."""

    def __init__(self, beacons: Optional[List[sim.SensorBeacon]] = None,
                 obstacles: Tuple[sim.Obstacle, ...] = (),
                 waypoint: Vec3 = Vec3(5.0, 0.0, 0.0)):
        self.beacons = beacons or []
        self.obstacles = obstacles
        self.bounds = sim.WorldBounds(-8.0, 8.0, -8.0, 8.0)
        self._waypoint = waypoint
        self.acknowledged: List[Tuple[str, str]] = []

    def sample_waypoint(self, clearance: float, rng: random.Random) -> Vec3:
        return Vec3(self._waypoint)

    def find_beacon(self, name: Optional[str]) -> Optional[sim.SensorBeacon]:
        return next((b for b in self.beacons if b.name == name), None)

    def acknowledge_beacon(self, beacon: sim.SensorBeacon,
                           by_agent: str) -> None:
        beacon.acknowledged_by = by_agent
        beacon.active = False
        self.acknowledged.append((beacon.name, by_agent))


def make_brain(seed: int = 7) -> sim.Brain:
    return sim.Brain(CFG, agent_name="test", rng=random.Random(seed))


def think(brain: sim.Brain, body: sim.Body, env: FakeEnvironment,
          dt: float = 0.1) -> Vec3:
    return brain.think(dt, body, sim.Sensor(CFG), sim.Steering(CFG), env, [])


# ---------------------------------------------------------------------------
# World geometry
# ---------------------------------------------------------------------------
def test_bounds_clamp_keeps_points_inside_and_preserves_z():
    bounds = sim.WorldBounds(-2.0, 2.0, -3.0, 3.0)
    clamped = bounds.clamp(Vec3(9.0, -9.0, 0.38))
    assert (clamped.x, clamped.y) == (2.0, -3.0)
    assert clamped.z == pytest.approx(0.38)
    assert bounds.contains(clamped)
    assert not bounds.contains(Vec3(2.01, 0.0, 0.0))


def test_obstacle_clearance_is_measured_on_the_xy_plane():
    obstacle = sim.Obstacle("crate", Vec3(0.0, 0.0, 0.0), radius=1.0)
    assert obstacle.contains_2d(Vec3(1.4, 0.0, 50.0), clearance=0.5)
    assert not obstacle.contains_2d(Vec3(1.6, 0.0, 0.0), clearance=0.5)


def test_truncate_caps_length_and_leaves_short_vectors_alone():
    short = Vec3(0.3, 0.4, 0.0)
    assert sim._truncate(short, 1.0) == short
    capped = sim._truncate(Vec3(30.0, 40.0, 0.0), 5.0)
    assert capped.length() == pytest.approx(5.0)
    assert capped.y / capped.x == pytest.approx(40.0 / 30.0)


# ---------------------------------------------------------------------------
# Perception
# ---------------------------------------------------------------------------
def test_sensor_sees_beacon_inside_cone_and_range():
    sensor = sim.Sensor(CFG)
    body = facing(0.0, 0.0, 1.0, 0.0)
    ahead = make_beacon("ahead", 3.0, 0.5)
    assert sensor.perceive(body, [ahead]) is ahead


def test_sensor_ignores_beacon_behind_the_agent():
    sensor = sim.Sensor(CFG)
    body = facing(0.0, 0.0, 1.0, 0.0)
    assert sensor.perceive(body, [make_beacon("behind", -3.0, 0.0)]) is None


def test_sensor_cone_edge_matches_configured_fov():
    sensor = sim.Sensor(CFG)
    body = facing(0.0, 0.0, 1.0, 0.0)
    half = math.radians(CFG.agent_fov_degrees) / 2.0
    inside = half - math.radians(1.0)
    outside = half + math.radians(1.0)
    r = 3.0
    assert sensor.perceive(
        body, [make_beacon("in", r * math.cos(inside), r * math.sin(inside))]
    ) is not None
    assert sensor.perceive(
        body, [make_beacon("out", r * math.cos(outside), r * math.sin(outside))]
    ) is None


def test_sensor_respects_sight_range():
    sensor = sim.Sensor(CFG)
    body = facing(0.0, 0.0, 1.0, 0.0)
    assert sensor.perceive(
        body, [make_beacon("far", CFG.agent_sight_range + 0.5, 0.0)]
    ) is None


def test_sensor_skips_inactive_and_acknowledged_beacons():
    sensor = sim.Sensor(CFG)
    body = facing(0.0, 0.0, 1.0, 0.0)
    inactive = make_beacon("inactive", 2.0, 0.0, active=False)
    taken = make_beacon("taken", 2.0, 0.0)
    taken.acknowledged_by = "agent-0"
    assert sensor.perceive(body, [inactive, taken]) is None


def test_sensor_prefers_priority_over_small_distance_advantage():
    sensor = sim.Sensor(CFG)
    body = facing(0.0, 0.0, 1.0, 0.0)
    near_low = make_beacon("near-low", 2.0, 0.0, priority=1.0)
    far_high = make_beacon("far-high", 5.0, 0.0, priority=2.0)
    assert sensor.perceive(body, [near_low, far_high]) is far_high


# ---------------------------------------------------------------------------
# Steering
# ---------------------------------------------------------------------------
def test_seek_force_is_capped_and_points_at_target():
    steering = sim.Steering(CFG)
    force = steering.seek(facing(0.0, 0.0, 0.0, 0.0), Vec3(10.0, 0.0, 0.0))
    assert force.x > 0.0 and force.y == pytest.approx(0.0)
    assert force.length() <= CFG.agent_max_force + 1e-6


def test_arrive_requests_lower_speed_inside_slowdown_radius():
    steering = sim.Steering(CFG)
    at_rest = facing(0.0, 0.0, 0.0, 0.0)
    far = steering.arrive(at_rest, Vec3(CFG.agent_slowdown_radius * 3, 0, 0))
    near = steering.arrive(at_rest, Vec3(CFG.agent_slowdown_radius * 0.25, 0, 0))
    assert near.length() < far.length()
    assert near.length() == pytest.approx(CFG.agent_max_speed * 0.25, rel=1e-4)


def test_arrive_brakes_when_moving_fast_near_target():
    steering = sim.Steering(CFG)
    body = facing(0.0, 0.0, CFG.agent_max_speed, 0.0)
    force = steering.arrive(body, Vec3(0.2, 0.0, 0.0))
    assert force.x < 0.0


def test_separation_pushes_away_and_ignores_distant_peers():
    steering = sim.Steering(CFG)
    me = facing(0.0, 0.0, 0.0, 0.0)
    close = facing(0.5, 0.0, 0.0, 0.0)
    distant = facing(CFG.agent_separation_radius + 1.0, 0.0, 0.0, 0.0)
    assert steering.separate(me, [me, close]).x < 0.0
    assert steering.separate(me, [me, distant]).length() == pytest.approx(0.0)


def test_avoidance_steers_laterally_off_an_obstacle_in_the_path():
    steering = sim.Steering(CFG)
    body = facing(0.0, 0.0, 2.0, 0.0)
    obstacle = sim.Obstacle(
        "crate", Vec3(CFG.agent_avoid_lookahead, -0.3, 0.0), radius=1.0,
    )
    force = steering.avoid_obstacles(body, [obstacle])
    assert force.y > 0.0
    assert force.length() == pytest.approx(CFG.agent_max_force)


def test_avoidance_is_zero_with_a_clear_path_or_at_rest():
    steering = sim.Steering(CFG)
    far = sim.Obstacle("far", Vec3(0.0, 20.0, 0.0), radius=1.0)
    moving = facing(0.0, 0.0, 2.0, 0.0)
    resting = facing(0.0, 0.0, 0.0, 0.0)
    assert steering.avoid_obstacles(moving, [far]).length() == 0.0
    assert steering.avoid_obstacles(resting, [far]).length() == 0.0


# ---------------------------------------------------------------------------
# Finite state machine
# ---------------------------------------------------------------------------
def test_brain_starts_idle_then_patrols_after_dwell():
    brain = make_brain()
    env = FakeEnvironment()
    body = facing(0.0, 0.0, 0.0, 0.0)
    assert brain.state is sim.AgentState.IDLE
    think(brain, body, env, dt=CFG.idle_duration[1] + 0.1)
    assert brain.state is sim.AgentState.PATROL


def test_perception_preempts_current_state_and_records_last_known_location():
    brain = make_brain()
    beacon = make_beacon("pump", 3.0, 0.0)
    env = FakeEnvironment(beacons=[beacon])
    body = facing(0.0, 0.0, 1.0, 0.0)
    think(brain, body, env)
    assert brain.state is sim.AgentState.SEEK
    assert brain.blackboard.pursued_beacon == "pump"
    assert brain.blackboard.last_known_location == beacon.location


def test_seek_falls_back_to_investigate_when_target_deactivates():
    brain = make_brain()
    beacon = make_beacon("pump", 3.0, 0.0)
    env = FakeEnvironment(beacons=[beacon])
    body = facing(0.0, 0.0, 1.0, 0.0)
    think(brain, body, env)
    beacon.active = False
    think(brain, body, env)
    assert brain.state is sim.AgentState.INVESTIGATE


def test_seek_acknowledges_beacon_on_arrival():
    brain = make_brain()
    beacon = make_beacon("pump", 3.0, 0.0)
    env = FakeEnvironment(beacons=[beacon])
    body = facing(0.0, 0.0, 1.0, 0.0)
    think(brain, body, env)
    body.position = Vec3(3.0 - CFG.agent_arrival_radius / 2.0, 0.0, 0.0)
    think(brain, body, env)
    assert env.acknowledged == [("pump", "test")]
    assert brain.state is sim.AgentState.IDLE


def test_seek_times_out_into_investigate():
    brain = make_brain()
    env = FakeEnvironment(beacons=[make_beacon("pump", 6.0, 0.0)])
    body = facing(0.0, 0.0, 1.0, 0.0)
    think(brain, body, env)
    think(brain, body, env, dt=CFG.seek_timeout + 0.1)
    assert brain.state is sim.AgentState.INVESTIGATE


def test_investigate_returns_to_idle_at_last_known_location():
    brain = make_brain()
    beacon = make_beacon("pump", 3.0, 0.0)
    env = FakeEnvironment(beacons=[beacon])
    body = facing(0.0, 0.0, 1.0, 0.0)
    think(brain, body, env)
    beacon.active = False
    think(brain, body, env)
    body.position = Vec3(beacon.location)
    think(brain, body, env)
    assert brain.state is sim.AgentState.IDLE


# ---------------------------------------------------------------------------
# Determinism and integration of the decision loop
# ---------------------------------------------------------------------------
def rollout(seed: int, ticks: int = 600, dt: float = 1.0 / 60.0):
    """Run the decision and integration loop headlessly; return the trace."""
    rng = random.Random(seed)
    brain = sim.Brain(CFG, agent_name="trace", rng=rng)
    sensor, steering = sim.Sensor(CFG), sim.Steering(CFG)
    env = FakeEnvironment(
        beacons=[make_beacon("pump", 6.0, 4.0, active=False)],
        obstacles=(sim.Obstacle("crate", Vec3(2.5, 0.2, 0.0), 0.8),),
    )
    env.sample_waypoint = lambda clearance, r: env.bounds.random_point(r)
    body = sim.Body(position=Vec3(0.0, 0.0, 0.0))
    trace = []
    for tick in range(ticks):
        if tick == 240:
            env.beacons[0].active = True
        force = brain.think(dt, body, sensor, steering, env, [body])
        body.velocity = sim._truncate(
            body.velocity + force * dt, CFG.agent_max_speed,
        )
        body.position = env.bounds.clamp(body.position + body.velocity * dt)
        trace.append((round(body.position.x, 6), round(body.position.y, 6),
                      brain.state.value))
    return trace


def test_same_seed_reproduces_the_same_trajectory():
    assert rollout(42) == rollout(42)


def test_different_seeds_diverge():
    assert rollout(1) != rollout(2)


def test_rollout_respects_speed_limit_and_bounds():
    dt = 1.0 / 60.0
    trace = rollout(11)
    for (x0, y0, _), (x1, y1, _) in zip(trace, trace[1:]):
        assert math.hypot(x1 - x0, y1 - y0) <= CFG.agent_max_speed * dt + 1e-5
        assert -8.0 <= x1 <= 8.0 and -8.0 <= y1 <= 8.0
