"""Threat detection: YOLOv3 finds people, a Haar cascade looks for a gun on each person.

Usage:
    python threat_detection_haar.py --video path/to/video.mp4
    python threat_detection_haar.py            # opens a file picker
"""
import cv2

from draw_program import draw_bb
from yolo_pipeline import build_arg_parser, choose_video, detect_people, load_yolo, run_on_video


def has_gun(cascade, frame, box):
    """Run the gun cascade on one person crop."""
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    crop = cv2.resize(crop, (500, 500))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    guns = cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
    return len(guns) > 0


def main():
    parser = build_arg_parser("Threat detection with YOLOv3 and a Haar cascade gun detector")
    parser.add_argument("--cascade", default="cascade.xml",
                        help="Haar cascade for guns (default: cascade.xml)")
    args = parser.parse_args()

    cascade = cv2.CascadeClassifier(args.cascade)
    if cascade.empty():
        raise SystemExit(f"Could not load Haar cascade from '{args.cascade}'")
    model, use_cuda = load_yolo(args.cfgfile, args.weightsfile, args.reso)
    video = choose_video(args.video)

    def annotate(frame):
        people = detect_people(model, frame, use_cuda, args.confidence, args.nms_thresh)
        # Classify every person before drawing, so boxes never leak into another person's crop.
        results = [(box, has_gun(cascade, frame, box)) for box in people]
        for box, is_threat in results:
            draw_bb(frame, box, is_threat)

    run_on_video(video, annotate, output=args.output)


if __name__ == "__main__":
    main()
