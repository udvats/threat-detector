# Threat Detector

A computer vision prototype that combines person detection with a custom CNN classifier to identify potential visual threats in video.

![Demo: YOLOv3 finds each person and the CNN labels them THREAT or NO THREAT](docs/demo.gif)

*Output of `threat_detection_cnn.py` on a sample video. See [Limitations](#limitations) for where the classifier fails.*

## Overview

This project was developed in 2019 as an exploration of automated video monitoring using computer vision.

The system first identifies people within video frames using YOLOv3. Detected person regions can then be evaluated using a custom CNN classifier or an alternative Haar Cascade based approach for potential threat indicators. OpenCV is used to display the resulting classifications directly on the video.

## System Flow

**Video Input → Person Detection → Person Region Extraction → Threat Classification → Video Annotation**

## Threat Classification

### CNN Approach

A custom binary convolutional neural network was developed using Keras.

The classifier uses:

1. 150 × 150 image inputs
2. Three convolutional layers
3. ReLU activations
4. Max pooling
5. A 64 unit dense layer
6. Dropout for regularization
7. A sigmoid output for binary classification

The original training configuration used 1,850 training samples and 391 validation samples with image augmentation during training. On the 391 validation images, the included model correctly classifies about 90% of threat images and about 75% of non-threat images. It performs considerably worse on real video, as described under Limitations.

### Haar Cascade Approach

An alternative implementation combines YOLOv3 based person detection with a Haar Cascade classifier applied to detected person regions.

## Setup

Python 3.10 to 3.12 is recommended, because TensorFlow support for newer Python versions tends to lag.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Download the pretrained YOLOv3 COCO weights from <https://pjreddie.com/media/files/yolov3.weights>. Save the file in the project root as `yolov3.weights`.

## Usage

Every video script accepts `--video PATH`. If you leave it out, a file picker opens. Press `q` to stop playback.

```bash
# YOLOv3 + CNN classifier
python threat_detection_cnn.py --video path/to/video.mp4

# YOLOv3 + Haar Cascade
python threat_detection_haar.py --video path/to/video.mp4

# Person detection only
python person_detector.py --video path/to/video.mp4

# Classify a single image with the CNN
python cnn_testing_for_one_image.py path/to/image.jpg
```

Useful options:

| Option | Effect |
| --- | --- |
| `--output` | Also save the annotated video to a file, for example `--output result.mp4` |
| `--threshold` | CNN decision threshold, default 0.5 |
| `--confidence` | YOLO detection confidence, default 0.5 |
| `--reso` | Network input size, a multiple of 32, default 416. Lower values run faster. |

Run any script with `-h` to see all options.

## Training the CNN

Place your images in this layout:

```
data/train/nthreat/
data/train/threat/
data/validation/nthreat/
data/validation/threat/
```

Then run:

```bash
python threat_cnn.py --epochs 100 --output threat_cnn.h5
```

## Project Structure

`threat_cnn.py`

Defines and trains the custom CNN classifier.

`threat_detection_cnn.py`

Integrates YOLOv3 person detection with the CNN based threat classification workflow.

`threat_detection_haar.py`

Implements the alternative YOLOv3 plus Haar Cascade workflow.

`cnn_detector.py`

Defines the CNN architecture, loads the trained model and applies it to detected person regions.

`cnn_testing_for_one_image.py`

Classifies a single image with the trained CNN.

`person_detector.py`

Handles person detection within video frames.

`yolo_pipeline.py`

Shared YOLOv3 loading, person detection and video playback used by the scripts above.

`draw_program.py`

Renders `THREAT` and `NO THREAT` labels using OpenCV.

`darknet.py`, `detect.py`, `bbox.py`, `util.py`, `preprocess.py`

Supporting components for the YOLOv3 object detection pipeline.

`video_demo.py`, `cam_demo.py`

The original YOLOv3 demos for detection on a video file and on a webcam.

`cfg/`

Contains YOLO configuration files.

`data/`

Contains class name metadata required by the object detector. The original training and validation datasets are not included.

`threat_cnn.h5`

Trained CNN classification model.

## Technologies

Python

OpenCV

PyTorch

Keras

TensorFlow

NumPy

Pandas

YOLOv3

## Model Files

The custom trained CNN model is included in this repository.

The large pretrained `yolov3.weights` file (237 MB) is not included because it exceeds GitHub's file size limit. See Setup above for the download link.

## Data

The original image dataset used to train and validate the threat classifier is intentionally not included in this public repository.

The training code remains available in `threat_cnn.py`.

## 2026 Maintenance Update

The code was updated to run on current versions of its libraries:

- PyTorch 2.x, OpenCV 4.x and Keras 3.
- OpenCV is pinned below version 5, because OpenCV 5 removed the Haar Cascade classifier.

Bugs fixed in the update:

- **CNN input preprocessing.** It did not match how the model was trained, so almost every person was classified as a threat. Inference now uses RGB input scaled to 0–1, as in training.
- **CNN video workflow.** It now classifies every person in every frame.
- **YOLOv3 inference mode.** The model now runs in inference mode.
- **Frames with no detections.** These are now handled correctly.

## Attribution

The person detection portion of this project builds on the PyTorch YOLOv3 implementation by Ayoosh Kathuria, which is in turn based on YOLOv3 by Joseph Redmon and Ali Farhadi.

Original project: [ayooshkathuria/pytorch-yolo-v3](https://github.com/ayooshkathuria/pytorch-yolo-v3)

The custom threat classification model and the integration of threat classification into the video processing workflow were developed as part of this project.

## Limitations

This repository represents an experimental computer vision prototype developed for learning and research.

It was not designed or validated for production security, surveillance, policing, or other safety critical applications. Performance can vary substantially depending on video quality, lighting, camera angle, environment, and the visual characteristics of the subject.

Known weaknesses, measured on sample videos:

- **CNN false positives.** In a film clip with no weapons, the CNN labelled 35 of 48 detected people as threats.
- **Training data bias.** The threat training images are mostly large photos, with a median size of 600 × 425. The non-threat images are mostly small pedestrian crops, with a median size of 87 × 222. The model appears to have partly learned image size and sharpness instead of the presence of a weapon. Shrinking the video crops to the non-threat image size cut the false positives from 35 to 21 of 48.
- **Haar Cascade false positives.** The Haar Cascade approach also flagged many unarmed people.

A more balanced dataset, with threat and non-threat examples cropped the same way from similar footage, would be the most important improvement.
