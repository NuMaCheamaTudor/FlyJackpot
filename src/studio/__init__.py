"""FlyJackpot Research Studio: an interactive application layer.

The studio wraps the existing FlyGym/MuJoCo body and the recorded Phase 3.1
full-C0 episodes in a scenario system, an episode recorder, a server-side
renderer and a browser interface. It never modifies the C0 graph, the
validated Phase 3.1 arena or any frozen benchmark output.

Every behaviour produced by the studio's own controllers is scripted
software (diagnostic demonstration), not a neural or scientific result.
"""

STUDIO_VERSION = "0.1.0"
