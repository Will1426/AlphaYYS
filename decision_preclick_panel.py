import cv2 as cv
import numpy as np
from panel_profile import BUTTON_RADIUS, BUTTON_X, BUTTON_Y, SLOT_QUADRANT, SLOT_RIM



def _flare(light,x):
    # The selected frame has two inward-facing pale chevrons at the same
    # height. Compare each flank to the same rim immediately above and below:
    # a bright background or a bright circular icon alone is insufficient.
    r, y = BUTTON_RADIUS, light.shape[0]//2
    sides = []
    for direction in (-1,1):
        lo,hi = sorted((round(x+direction*.78*r),round(x+direction*1.10*r)))
        light_strip = light[:,lo:hi+1]
        middle = light_strip[y-2:y+3]
        surround = np.r_[light_strip[y-11:y-5],light_strip[y+6:y+12]]
        delta = np.percentile(middle,75)-np.percentile(surround,75)
        # Both an absolutely pale tip and a clear local contrast are required.
        sides.append(min(delta,float(np.median(middle))-92.))
    return min(sides)



def _flank_light(frame):
    hsv=cv.cvtColor(frame[round(BUTTON_Y)-12:round(BUTTON_Y)+13],cv.COLOR_BGR2HSV)
    return hsv[:,:,2].astype(np.float32)*(1-hsv[:,:,1].astype(np.float32)/320)
_STRONG_FLANK=34
