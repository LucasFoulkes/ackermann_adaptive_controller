"""Initialize navigation from the same learned model used by the controller."""
from dataclasses import fields
from pathlib import Path
import math
import yaml
from .core import AdaptiveCore
from .policy import Policy


def turning_limits(parameters):
    policy = Policy(**{f.name: parameters[f.name] for f in fields(Policy)
                       if f.name in parameters})
    core = AdaptiveCore(policy)
    source = 'controller_prior'
    path = Path(parameters.get('state_file', str(Path.home()/'.ros/ackermann_adaptive_controller.yaml'))).expanduser()
    if path.exists():
        try:
            data = yaml.safe_load(path.read_text())
            restored = AdaptiveCore(policy)
            if restored.load_state(data):
                core = restored
                source = 'saved_controller_model'
        except Exception:        # any profile that cannot be used: the prior, as the controller does
            pass
    radius = core.turning.min_turning_radius(core.model)
    sides = core.turning.side_radii(core.model)
    planner = {side: r * policy.radius_push_margin for side, r in sides.items()}
    if not all(math.isfinite(v) and v > 0 for v in (radius, *sides.values(), *planner.values())):
        raise ValueError('Controller cannot provide finite positive turning limits')
    return dict(controller_radius=radius, controller_radii=sides, planner_radii=planner,
                source=source, turning_confirmed=core.turning.confirmed)
