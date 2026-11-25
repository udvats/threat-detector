"""Classify a single image with the trained threat CNN.

Usage:
    python cnn_testing_for_one_image.py path/to/image.jpg
    python cnn_testing_for_one_image.py            # opens a file picker
"""
import argparse

import cv2

from cnn_detector import load_threat_model, threat_probabilities


def pick_image():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*")],
    )
    root.destroy()
    return path


def main():
    parser = argparse.ArgumentParser(description="Classify one image as THREAT / NO THREAT")
    parser.add_argument("image", nargs="?", help="Image to classify. If omitted, a file picker opens.")
    parser.add_argument("--model", default="threat_cnn.h5", help="Trained Keras classifier")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold (default: 0.5)")
    args = parser.parse_args()

    path = args.image or pick_image()
    if not path:
        raise SystemExit("No image selected.")
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Could not read image: {path}")

    p_threat = threat_probabilities(load_threat_model(args.model), [img])[0]
    print(f"{'THREAT' if p_threat >= args.threshold else 'NO THREAT'} (P(threat) = {p_threat:.2f})")


if __name__ == "__main__":
    main()
