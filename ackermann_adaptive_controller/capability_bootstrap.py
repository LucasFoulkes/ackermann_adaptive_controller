"""Start navigation from what the controller has learned of the car's turning."""
import math
from dataclasses import fields
from pathlib import Path

import yaml

from .simple import Settings, SimpleCore

PLANNER_MARGIN = 1.2        # the planner's arcs are this much wider than the car's tightest


def turning_limits(parameters):
    """The four turning radii (forward/reverse, left/right) from the controller's saved state, or
    from its guess where there is none that loads; and those times `radius_push_margin` for the
    planner."""
    settings = Settings(**{f.name: float(parameters[f.name]) for f in fields(Settings) if f.name in parameters})
    core, source = SimpleCore(settings), 'controller_prior'
    path = Path(parameters.get('state_file', str(Path.home() / '.ros/simple_controller.yaml'))).expanduser()
    try:
        if core.load(yaml.safe_load(path.read_text())):
            source = 'saved_controller_model'
    except Exception:           # no file, or one that cannot be used: the guess, as the controller does
        pass
    sides, confirmed = core.radii()
    margin = float(parameters.get('radius_push_margin', PLANNER_MARGIN))
    planner = {side: r * margin for side, r in sides.items()}
    if not all(math.isfinite(v) and v > 0 for v in (*sides.values(), *planner.values())):
        raise ValueError('Controller cannot provide finite positive turning limits')
    return dict(controller_radius=max(sides.values()), controller_radii=sides, planner_radii=planner,
                source=source, turning_confirmed=confirmed)
