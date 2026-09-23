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
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            pass
    radius = core.envelope.min_turning_radius(core.model)
    planner = radius * policy.radius_push_margin
    if not all(math.isfinite(v) and v > 0 for v in (radius, planner)):
        raise ValueError('Controller cannot provide finite positive turning limits')
    return dict(controller_radius=radius, planner_radius=planner, source=source,
                envelope_confirmed=core.envelope.confirmed)
