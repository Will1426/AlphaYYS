"""Count red and pink flames in a normalized 852 × 480 BGR game viewport."""
import cv2 as cv
import numpy as np


def false_fires(frame, current):
    """言灵's 义火: flames counted in the number before /8 that stand on an unlit paw, after the golden ones.

    The flame itself turns from dark red to pink while a skill is about to spend it; its paw stays dull."""
    if type(current) is not int or not 0 < current <= 8:
        return 0
    paws, flames = frame[456:466, 405:625].astype(int), cv.cvtColor(frame[429:451, 405:625], cv.COLOR_BGR2HSV)
    def cell(i):
        x = round(14 + 26.1*i)
        blue, green, red = np.median(paws[:, x-6:x+7].reshape(-1, 3), axis=0)
        h, s, v = flames[:, x-8:x+9].transpose(2, 0, 1)
        warm = (h <= 13) | (h >= 172)
        gold = ((h >= 16) & (h <= 36) & (s > 70) & (v > 150)).mean()
        # Video compression and the pink highlight both lift a dark paw's
        # red channel slightly. A bright base is also richer in gold.
        lit = red-green > 14 and (red >= 172 or red >= 151 and red-green >= 40)
        return lit, gold, (warm & (s > 60) & (v > 95)).mean()
    count = 0
    for i in range(current-1, -1, -1):
        lit, gold, flame = cell(i)
        if lit or gold > .42 or flame < .25:
            break
        count += 1
    return min(count, 5)
