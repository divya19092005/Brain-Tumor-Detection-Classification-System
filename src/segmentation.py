import cv2
import numpy as np

def segment_tumor(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)

    _, mask = cv2.threshold(
        blur,0,255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return mask


def extract_roi(image):

    mask = segment_tumor(image)

    coords = cv2.findNonZero(mask)

    if coords is None:
        return cv2.resize(image,(224,224))

    x,y,w,h = cv2.boundingRect(coords)

    roi = image[y:y+h, x:x+w]

    return cv2.resize(roi,(224,224))