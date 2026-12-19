# Autonomous Agent Simulation

Multi-agent simulation in Panda3D. Agents patrol a procedurally built operations floor, perceive events through a limited field of view, pursue them with steering forces, and fall back to investigating the last known location when a target disappears. The decision layer is independent of the engine and is covered by a headless test suite.

**Stack:** Python 3, Panda3D 1.10, pytest. One source file, no art assets: the floor, grid, obstacles, beacons, agents, and debug overlays are generated from geometry primitives at runtime.

```bash
pip install -r requirements.txt
python ai_agent_simulation.py --seed 42
```

## Architecture

```mermaid
flowchart TD
    app[SimulationApplication: Panda3D ShowBase, render loop] --> dir[Director]
    app --> env[DigitalTwinEnvironment]
    app --> agents[Agent x N]
    dir -->|activates and expires beacons| env
    agents --> brain[Brain: FSM and blackboard]
    agents --> sensor[Sensor: range and FOV]
    agents --> steer[Steering: force generators]
    agents --> body[Body: position and velocity]
    brain -->|reads beacons, obstacles, waypoints| env
    brain -->|steering force| body
    body -->|transform| app
```

The engine owns the window, scene graph, and clock. Everything that decides behavior (`Sensor`, `Steering`, `Brain`, `Blackboard`, `Body`) is plain Python over vector types and takes the world as an argument. That boundary is what makes the logic testable without a display and replaceable without touching rendering.

### Tick order

1. Clamp frame time to 100 ms so a stall cannot launch agents across the arena.
2. `Director` expires old beacons and activates new ones, weighted by priority, up to a cap on concurrent events.
3. Each agent runs perception, advances its state machine, and returns one blended steering force.
4. Velocity and position integrate with semi-implicit Euler. Speed is capped, and at the arena edge the outward velocity component is damped and reversed so agents turn instead of snapping back.
5. Scene graph nodes and debug overlays update from the new state.

## Behavior model

### State machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PATROL: dwell timer expires
    PATROL --> IDLE: waypoint reached or patrol timer expires
    IDLE --> SEEK: beacon perceived
    PATROL --> SEEK: beacon perceived
    INVESTIGATE --> SEEK: new beacon perceived
    SEEK --> IDLE: beacon reached and acknowledged
    SEEK --> INVESTIGATE: target deactivated or seek timeout
    INVESTIGATE --> IDLE: last known location reached or timeout
```

All transitions go through one entry function that resets the state timer and logs the previous state, the new state, and the reason. Acknowledging a beacon removes it from every other agent's perception, so two agents do not converge on a target that has already been handled.

### Perception

A beacon is visible when both tests pass:

- squared distance to the beacon is within the squared sight range (6.5 units by default), and
- the cosine of the angle between heading and the agent-to-beacon ray is at least `cos(FOV / 2)`, with a 110 degree default cone.

Among visible beacons the sensor picks the highest `priority - 0.05 * distance`, so an important event slightly farther away beats a minor one that is closer. The cone test uses a precomputed cosine and a dot product, with no trigonometry in the per-beacon loop.

### Steering

Each state blends force generators with its own weights and the sum is clamped to a maximum force:

| Generator | Behavior |
| --- | --- |
| `seek` | Accelerate toward the target at full speed |
| `arrive` | Seek with desired speed scaled by distance inside a slowdown radius, which removes overshoot and oscillation at the target |
| `wander` | Reynolds wander: a jittered point on a circle projected ahead of the agent. Implemented as a generator; the current states do not use it. |
| `avoid_obstacles` | Lookahead probe against circular obstacles. The deepest penetration produces a lateral force away from that obstacle's center. |
| `separate` | Repulsion from peers inside the separation radius, growing as they get closer |

Example: `PATROL` uses `arrive x 1.0 + avoid_obstacles x 1.6 + separate x 0.8`. Tuning a behavior means changing weights or `SimulationConfig` values, not the motion model. `SimulationConfig` is a frozen dataclass, so a run cannot drift from its starting parameters.

## Testing

```bash
pip install pytest
pytest
```

24 tests run in well under a second with no window:

- **Geometry:** bounds clamping, obstacle clearance, vector truncation.
- **Perception:** cone edge within one degree of the configured FOV, range cutoff, inactive and acknowledged beacons, priority scoring.
- **Steering:** force caps, arrival slowdown and braking, separation falloff, lateral avoidance.
- **State machine:** every transition in the diagram above, driven through a stub environment.
- **Determinism:** a 600-tick fixed-timestep rollout reproduces the same trajectory for the same seed, diverges for different seeds, and never exceeds the speed limit or leaves the arena.

On determinism: every random choice draws from one seeded generator, so a fixed timestep gives a reproducible run. The windowed application steps with real frame time, so two interactive runs with the same seed make the same random draws but can differ in timing.

## Runtime options

```bash
python ai_agent_simulation.py --agents 5     # number of agents, default 3
python ai_agent_simulation.py --arena 12     # arena half-extent, default 8
python ai_agent_simulation.py --seed 42      # seed the random generator
python ai_agent_simulation.py --no-debug     # hide FOV cones and velocity arrows
```

## Telemetry

Console output is structured for behavior debugging:

| Prefix | Content |
| --- | --- |
| `FSM` | Every transition with its reason |
| `vec` | Position, direction, distance, step length, and whether the boundary corrected the move |
| `snap` | Periodic state, position, speed, and target per agent |
| `beacon` | Activation, expiry, and acknowledgment events |

## Extending it

- Swap `Brain` for a behavior tree or GOAP planner. `Sensor` and `Steering` keep the same contracts.
- Replace `Director` with an external event feed to drive agents from live telemetry.
- Add a fixed-timestep headless runner that writes the trace as JSONL for regression comparison.
- Replace circular obstacles with a navmesh for concave layouts.

More detail in [docs/TECHNICAL_REVIEW.md](docs/TECHNICAL_REVIEW.md).

## License

MIT. See [LICENSE](LICENSE).
