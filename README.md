# Feature Detection and Matching for Object Detection

This project compares classical computer vision feature detection and matching techniques for identifying the same object across images with different positions and environments.

The program uses OpenCV to detect keypoints, compute descriptors, match features, and save visual results showing the strongest matches between a reference image and comparison images.

## Project Overview

The goal is to test how well different feature detection and matching methods work for object matching. A master image is compared with two other images:

- `varied_position.jpg`: the object appears in a different position
- `different_environment.jpg`: the object appears in a different environment

The project compares these feature detectors:

- SIFT
- BRISK
- ORB

And these matching methods:

- Brute Force Matcher
- FLANN Based Matcher

## Project Structure

```text
Feature-Detection-and-Matching-for-Object-Detection/
├── images/
│   ├── master.jpg
│   ├── varied_position.jpg
│   └── different_environment.jpg
├── output_images/
│   ├── SIFT_BF_image1.png
│   ├── SIFT_FLANN_image1.png
│   ├── SIFT_BF_image2.png
│   └── ...
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository and install the required Python packages:

```bash
pip install -r requirements.txt
```

## How To Run

Place the input images in the `images/` folder using these exact names:

```text
master.jpg
varied_position.jpg
different_environment.jpg
```

Then run:

```bash
python main.py
```

The generated feature matching results will be saved in the `output_images/` folder.

## Example Results

### SIFT With Brute Force Matching

![SIFT BF Image 1](output_images/SIFT_BF_image1.png)

![SIFT BF Image 2](output_images/SIFT_BF_image2.png)

### SIFT With FLANN Matching

![SIFT FLANN Image 1](output_images/SIFT_FLANN_image1.png)

![SIFT FLANN Image 2](output_images/SIFT_FLANN_image2.png)

### ORB With Brute Force Matching

![ORB BF Image 1](output_images/ORB_BF_image1.png)

![ORB BF Image 2](output_images/ORB_BF_image2.png)

### BRISK With Brute Force Matching

![BRISK BF Image 1](output_images/BRISK_BF_image1.png)

![BRISK BF Image 2](output_images/BRISK_BF_image2.png)

## What The Code Does

1. Loads a master image and two comparison images.
2. Detects keypoints using SIFT, BRISK, and ORB.
3. Computes feature descriptors for each image.
4. Matches descriptors using Brute Force and FLANN matchers.
5. Applies Lowe's ratio test to keep stronger matches.
6. Draws the top matches and saves the result images.

## Technologies Used

- Python
- OpenCV
- NumPy

## Notes

The `images/` folder should contain the input images before running the project. The `output_images/` folder will contain the generated result images that can be displayed in this README on GitHub.
