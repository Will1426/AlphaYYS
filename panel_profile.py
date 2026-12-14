"""Shared measurements of the canonical button HUD; coordinates outside this profile are inferred."""
import numpy as np

from replay_viewport import SIZE


# Existing normalized HUD profile in decision_evidence and replay_actions.
BUTTON_X = (616,683,749,816)
BUTTON_PITCH = (BUTTON_X[-1]-BUTTON_X[0])/(len(BUTTON_X)-1)
BUTTON_HALF_WIDTH = round(BUTTON_PITCH/2)
BUTTON_CROP_HEIGHT = 75
BUTTON_TOP = SIZE[1]-BUTTON_CROP_HEIGHT
BUTTON_CENTERS_IN_CROP = np.arange(37,45,2)
BUTTON_Y = BUTTON_TOP+float(BUTTON_CENTERS_IN_CROP.mean())
BUTTON_RADII = np.arange(23,31)
BUTTON_RADIUS = float(np.median(BUTTON_RADII))

# Coverage fractions in the original decision_evidence and panel-closes
# hysteresis. More ambiguous rescaled layouts require a stronger quorum.
OPEN_RIM = .84
CLOSED_RIM = .74
SLOT_RIM = .82
SLOT_QUADRANT = .55
STRICT_RIM = .86
STRICT_QUADRANT = .62
MIN_RAIL_ICONS = 3

# Calibrated interior statistics from the existing 8-bit HUD reader. Report
# unknown in very low contrast when no slot passes either evidence threshold.
DARK_MEDIAN, DARK_P85, DARK_SATURATION = 78, 107, 72
BRIGHT_MEDIAN, BRIGHT_P85, BRIGHT_SATURATION = 90,120,90


def button_art_crop(frame, button, *, half_height=.53, offset_y=.075):
    """The input is already slot-normalized; observed source coordinates are separate metadata."""
    radius=button.get("radius",BUTTON_RADIUS)
    x=round(button["x"])
    y=round(button.get("y",BUTTON_Y)+offset_y*radius)
    dx,dy=round(.56*radius),round(half_height*radius)
    return frame[y-dy:y+dy+1,x-dx:x+dx+1]
