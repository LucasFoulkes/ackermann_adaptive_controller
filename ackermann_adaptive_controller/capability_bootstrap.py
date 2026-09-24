"""Initialize navigation from the same learned model used by the controller."""
from dataclasses import fields
from pathlib import Path
import math
import yaml
from .core import AdaptiveCore
from .nav2_lattice import travel_radii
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
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            pass
    radius = core.turning.min_turning_radius(core.model)
    sides = core.turning.side_radii(core.model)
    planner = [r * policy.radius_push_margin for r in travel_radii(
        sides['forward_left'], sides['forward_right'], sides['reverse_left'], sides['reverse_right'])]
    if not all(math.isfinite(v) and v > 0 for v in (radius, *sides.values(), *planner)):
        raise ValueError('Controller cannot provide finite positive turning limits')
    return dict(controller_radius=radius, controller_radii=sides, planner_radii=tuple(planner),
                source=source, turning_confirmed=core.turning.confirmed)
