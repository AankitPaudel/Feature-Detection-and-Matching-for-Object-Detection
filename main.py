import cv2
import numpy as np
import os

INPUT_IMAGES = {
    "master": os.path.join("images1", "master.jpg"),
    "image1": os.path.join("images1", "varied_position.jpg"),
    "image2": os.path.join("images1", "different_environment.jpg"),
}
OUTPUT_FOLDER = "output_images1"


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(
            f"Could not load {image_path}. Make sure the image exists in the input image folder."
        )
    return image


def detect_features(image, method):
    if method == "SIFT":
        detector = cv2.SIFT_create()
    elif method == "BRISK":
        detector = cv2.BRISK_create()
    elif method == "ORB":
        detector = cv2.ORB_create()
    else:
        raise ValueError(f"Unknown feature detection method: {method}")

    keypoints, descriptors = detector.detectAndCompute(image, None)
    if descriptors is None:
        raise ValueError(f"No descriptors found using {method}. Try a clearer input image.")
    return keypoints, descriptors


def match_features(desc1, desc2, method, feature_method):
    if method == "BF":
        norm_type = cv2.NORM_L2 if feature_method == "SIFT" else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    elif method == "FLANN":
        if desc1.dtype.type == np.float32:
            index_params = dict(algorithm=1, trees=10)
            search_params = dict(checks=100)
        else:
            index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
            search_params = dict(checks=50)
            desc1 = np.uint8(desc1)
            desc2 = np.uint8(desc2)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
    else:
        raise ValueError(f"Unknown matching method: {method}")

    matches = matcher.knnMatch(desc1, desc2, k=2)
    good_matches = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
    return sorted(good_matches, key=lambda x: x.distance)


def draw_matches(master, image, kp1, kp2, matches, output_folder, feature_method, match_method, img_name):
    result = cv2.drawMatches(master, kp1, image, kp2, matches[:10], None, flags=2)
    output_filename = f"{feature_method}_{match_method}_{img_name}.png"
    output_path = os.path.join(output_folder, output_filename)
    cv2.imwrite(output_path, result)
    return output_path


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    master_image = load_image(INPUT_IMAGES["master"])
    comparison_images = [
        ("image1", load_image(INPUT_IMAGES["image1"])),
        ("image2", load_image(INPUT_IMAGES["image2"])),
    ]

    feature_methods = ["SIFT", "BRISK", "ORB"]
    matching_methods = ["BF", "FLANN"]

    for feature_method in feature_methods:
        master_kp, master_desc = detect_features(master_image, feature_method)

        for img_name, image in comparison_images:
            kp, desc = detect_features(image, feature_method)

            for match_method in matching_methods:
                matches = match_features(master_desc, desc, match_method, feature_method)
                output_path = draw_matches(
                    master_image,
                    image,
                    master_kp,
                    kp,
                    matches,
                    OUTPUT_FOLDER,
                    feature_method,
                    match_method,
                    img_name,
                )
                print(f"Saved {len(matches)} matches to {output_path}")

    print("All output files have been saved successfully.")


if __name__ == "__main__":
    main()
