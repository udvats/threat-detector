"""Drawing helpers for labelled bounding boxes."""
import cv2

THREAT_COLOR = (0, 0, 255)  # red (BGR)
SAFE_COLOR = (0, 200, 0)    # green (BGR)
FONT = cv2.FONT_HERSHEY_PLAIN


def draw_box(img, box, label, color, text_color=(255, 255, 255), thickness=3):
    """Draw a box with a filled label tag in its top-left corner."""
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    (text_w, text_h), baseline = cv2.getTextSize(label, FONT, 1.5, 2)
    cv2.rectangle(img, (x1, y1), (x1 + text_w + 6, y1 + text_h + baseline + 6), color, -1)
    cv2.putText(img, label, (x1 + 3, y1 + text_h + 3), FONT, 1.5, text_color, 2)
    return img


def draw_bb(img, box, is_threat):
    """Draw a red THREAT box or a green NO THREAT box."""
    if is_threat:
        return draw_box(img, box, "THREAT", THREAT_COLOR)
    return draw_box(img, box, "NO THREAT", SAFE_COLOR, text_color=(0, 0, 0))
