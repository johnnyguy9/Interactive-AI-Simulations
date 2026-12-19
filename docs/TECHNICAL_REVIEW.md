# Technical Review Guide

Notes for reading and extending the simulation.

## What To Look For

- The script separates rendering, environment semantics, perception, decision logic, and steering.
- Agents do not use omniscient target selection; they perceive events through configured sensor constraints.
- Movement is force-based and integrates with the frame's delta time.
- Procedural assets participate in navigation as obstacles and landmarks.
- Logs expose the reasoning loop instead of only showing final movement.

## Behavior Contract

Each simulation tick follows a stable order:

1. Clamp frame delta time.
2. Update the event director.
3. Collect peer bodies for the separation force.
4. Query perception for each agent.
5. Advance the FSM.
6. Blend steering forces.
7. Integrate velocity and position.
8. Update Panda3D scene graph nodes.

Every random choice draws from one seeded generator, so a fixed timestep reproduces a run exactly. `tests/test_core.py` checks this with a 600-tick headless rollout.

## Quality Gates

Recommended checks:

```bash
pytest
python ai_agent_simulation.py --seed 7 --agents 4
```

Visual review:

- Agents should patrol without clustering permanently.
- FOV/debug overlays should move with the agent bodies.
- Beacon events should trigger visible state changes.
- Agents should slow near targets rather than oscillating violently.
- Console logs should show transition reasons and vector telemetry.

## Extension Points

- Replace `Brain` with a behavior tree while preserving the same sensor and steering contracts.
- Replace the synthetic `Director` with external telemetry.
- Export the event stream to JSONL for analysis.
- Add authored models while keeping obstacle metadata in the environment layer.

## Traceability

Each behavior can be followed end to end in the console: event generation, perception, state transition with its reason, steering vector, and the final transform.
