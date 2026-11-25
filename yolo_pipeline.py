"""Shared YOLOv3 person detection used by the threat-detection scripts.

Wraps the upstream Darknet/YOLOv3 code (darknet.py, util.py, preprocess.py) so
each script only has to decide how to label a detected person.
"""
import argparse
import os
import time

import cv2
import torch

from darknet import Darknet
from preprocess import letterbox_image
from util import write_results

NUM_CLASSES = 80   # COCO
PERSON_CLASS = 0   # index of "person" in data/coco.names
WEIGHTS_URL = "https://pjreddie.com/media/files/yolov3.weights"


def build_arg_parser(description):
    """Command-line options shared by every video script."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--video", help="Video file to process. If omitted, a file picker opens.")
    parser.add_argument("--output", help="Also save the annotated video to this file (.mp4)")
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="Minimum YOLO object confidence (default: 0.5)")
    parser.add_argument("--nms_thresh", type=float, default=0.4,
                        help="Non-maximum suppression IoU threshold (default: 0.4)")
    parser.add_argument("--cfg", dest="cfgfile", default="cfg/yolov3.cfg",
                        help="YOLO config file (default: cfg/yolov3.cfg)")
    parser.add_argument("--weights", dest="weightsfile", default="yolov3.weights",
                        help="YOLO weights file (default: yolov3.weights)")
    parser.add_argument("--reso", type=int, default=416,
                        help="Network input size, a multiple of 32. Higher is more accurate but slower.")
    return parser


def load_yolo(cfgfile, weightsfile, reso):
    """Load YOLOv3 in inference mode. Returns (model, use_cuda)."""
    if reso % 32 != 0 or reso <= 32:
        raise SystemExit("--reso must be a multiple of 32 and greater than 32")
    if not os.path.isfile(weightsfile):
        raise SystemExit(f"YOLO weights not found at '{weightsfile}'. Download them from {WEIGHTS_URL}")

    print("Loading YOLOv3 network...")
    model = Darknet(cfgfile)
    model.load_weights(weightsfile)
    model.net_info["height"] = reso
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        model.cuda()
    model.eval()  # batch-norm must use its stored statistics at inference time
    print("Network loaded on " + ("GPU" if use_cuda else "CPU"))
    return model, use_cuda


def detect_people(model, frame, use_cuda, confidence=0.5, nms_thresh=0.4):
    """Return an (x1, y1, x2, y2) integer box for every person in a BGR frame."""
    inp_dim = int(model.net_info["height"])
    height, width = frame.shape[:2]

    img = letterbox_image(frame, (inp_dim, inp_dim))
    img = torch.from_numpy(img[:, :, ::-1].transpose((2, 0, 1)).copy()).float().div(255.0).unsqueeze(0)
    if use_cuda:
        img = img.cuda()

    with torch.no_grad():
        output = model(img, use_cuda)
    output = write_results(output, confidence, NUM_CLASSES, nms=True, nms_conf=nms_thresh)
    if isinstance(output, int):  # no detections
        return []

    # Undo the letterbox padding and scaling to get coordinates in the original frame.
    output = output.cpu()
    scale = min(inp_dim / width, inp_dim / height)
    output[:, [1, 3]] -= (inp_dim - scale * width) / 2
    output[:, [2, 4]] -= (inp_dim - scale * height) / 2
    output[:, 1:5] /= scale
    output[:, [1, 3]] = output[:, [1, 3]].clamp(0, width)
    output[:, [2, 4]] = output[:, [2, 4]].clamp(0, height)

    boxes = []
    for det in output:  # columns: batch, x1, y1, x2, y2, objectness, class score, class
        if int(det[-1]) != PERSON_CLASS:
            continue
        x1, y1, x2, y2 = (int(v) for v in det[1:5].tolist())
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def choose_video(path=None):
    """Return `path`, or ask for a video with a file picker when none was given."""
    if path:
        return path
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select a video",
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
    )
    root.destroy()
    if not path:
        raise SystemExit("No video selected.")
    return path


def run_on_video(path, annotate, window="Threat Detection", output=None):
    """Call annotate(frame) on every frame of a video and display it. Press q to quit.

    If `output` is given, the annotated frames are also saved to that video file.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")

    writer = None
    if output:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            cap.release()
            raise SystemExit(f"Cannot write video: {output}")

    frames = 0
    start = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotate(frame)
            frames += 1
            if writer is not None:
                writer.write(frame)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            print("FPS: {:5.2f}".format(frames / (time.time() - start)), end="\r")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print()
        if writer is not None:
            print(f"Saved annotated video to {output}")
