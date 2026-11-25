"""Person detection only (no threat classification), using YOLOv3.

Usage:
    python person_detector.py --video path/to/video.mp4
    python person_detector.py            # opens a file picker
"""
from draw_program import draw_box
from yolo_pipeline import build_arg_parser, choose_video, detect_people, load_yolo, run_on_video

PERSON_COLOR = (255, 128, 0)  # blue (BGR)


def main():
    args = build_arg_parser("Person detection with YOLOv3").parse_args()
    model, use_cuda = load_yolo(args.cfgfile, args.weightsfile, args.reso)
    video = choose_video(args.video)

    def annotate(frame):
        for box in detect_people(model, frame, use_cuda, args.confidence, args.nms_thresh):
            draw_box(frame, box, "person", PERSON_COLOR)

    run_on_video(video, annotate, window="Person Detection", output=args.output)


if __name__ == "__main__":
    main()
