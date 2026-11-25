"""Threat detection: YOLOv3 finds people, a CNN classifies each person as threat / no threat.

Usage:
    python threat_detection_cnn.py --video path/to/video.mp4
    python threat_detection_cnn.py            # opens a file picker
"""
import os

from cnn_detector import load_threat_model, threat_probabilities
from draw_program import draw_bb
from yolo_pipeline import build_arg_parser, choose_video, detect_people, load_yolo, run_on_video


def main():
    parser = build_arg_parser("Threat detection with YOLOv3 and a CNN classifier")
    parser.add_argument("--model", default="threat_cnn.h5",
                        help="Trained Keras classifier (default: threat_cnn.h5)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Flag a person as a threat when P(threat) >= this (default: 0.5)")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise SystemExit(f"Classifier not found at '{args.model}'. Train one with threat_cnn.py.")
    classifier = load_threat_model(args.model)
    model, use_cuda = load_yolo(args.cfgfile, args.weightsfile, args.reso)
    video = choose_video(args.video)

    def annotate(frame):
        people = detect_people(model, frame, use_cuda, args.confidence, args.nms_thresh)
        crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in people]
        for box, p_threat in zip(people, threat_probabilities(classifier, crops)):
            draw_bb(frame, box, p_threat >= args.threshold)

    run_on_video(video, annotate, output=args.output)


if __name__ == "__main__":
    main()
