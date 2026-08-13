# Threat Detector

A computer vision prototype that combines person detection with a custom CNN classifier to identify potential visual threats in video.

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

The original training configuration used 1,850 training samples and 391 validation samples with image augmentation during training.

### Haar Cascade Approach

An alternative implementation combines YOLOv3 based person detection with a Haar Cascade classifier applied to detected person regions.

## Project Structure

`threat_cnn.py`

Defines and trains the custom CNN classifier.

`threat_detection_cnn.py`

Integrates YOLOv3 person detection with the CNN based threat classification workflow.

`threat_detection_haar.py`

Implements the alternative YOLOv3 plus Haar Cascade workflow.

`cnn_detector.py`

Applies the trained CNN to detected person regions.

`person_detector.py`

Handles person detection within video frames.

`draw_program.py`

Renders `THREAT` and `NO THREAT` labels using OpenCV.

`darknet.py`, `detect.py`, `bbox.py`, `util.py`, `preprocess.py`

Supporting components for the YOLOv3 object detection pipeline.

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

The large pretrained `yolov3.weights` file is not included because of GitHub browser upload size limits. Standard YOLOv3 weights should be placed in the project root as `yolov3.weights` when running the original implementation.

## Data

The original image dataset used to train and validate the threat classifier is intentionally not included in this public repository.

The training code remains available in `threat_cnn.py`.

## Attribution

The person detection portion of this project builds on the PyTorch YOLOv3 implementation by Ayoosh Kathuria.

Original project: `ayooshkathuria/pytorch-yolo-v3`

The custom threat classification model and the integration of threat classification into the video processing workflow were developed as part of this project.

## Limitations

This repository represents an experimental computer vision prototype developed for learning and research.

It was not designed or validated for production security, surveillance, policing, or other safety critical applications. Performance can vary substantially depending on video quality, lighting, camera angle, environment, and the visual characteristics of the subject.
