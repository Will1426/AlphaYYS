"""Evidence from the player's open menu in the normalized battle viewport."""
import cv2 as cv
import numpy as np


def player_menu(hud):
    return (hud.get("panel") is True and hud.get("toggle") not in ("自动", "auto")
            and not any(hud.get(k) for k in ("auto_cards", "exit_dialog", "controlled_enemy")))


def themed_countdown(frame, recognize):
    """Read the gold numeral interior independently of its animated sprite/backdrop."""
    roi = frame[315:367, 645:703]
    mask = cv.inRange(cv.cvtColor(roi, cv.COLOR_BGR2HSV), (6, 75, 200), (36, 255, 255))
    components = [cv.boundingRect(c) for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
                  if cv.contourArea(c) > 40]
    if not 1 <= len(components) <= 2 or any(not 17 <= h <= 46 for _, _, _, h in components):
        return None
    x = min(b[0] for b in components)
    y = min(b[1] for b in components)
    right = max(b[0]+b[2] for b in components)
    bottom = max(b[1]+b[3] for b in components)
    crop = cv.copyMakeBorder(255-mask[y:bottom, x:right], 2, 2, 2, 2, cv.BORDER_REPLICATE)
    crop = cv.cvtColor(cv.resize(crop, None, fx=3, fy=3), cv.COLOR_GRAY2BGR)
    (word, confidence), = recognize([crop])[0]
    if confidence >= .86 and word.isascii() and word.isdecimal() and 1 <= int(word) <= 20:
        return int(word)
    return None
