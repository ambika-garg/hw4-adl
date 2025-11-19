import json
from pathlib import Path
import os
import fire
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import math

# Define object type mapping
OBJECT_TYPES = {
    1: "Kart",
    2: "Track Boundary",
    3: "Track Element",
    4: "Special Element 1",
    5: "Special Element 2",
    6: "Special Element 3",
}

# Define colors for different object types (RGB format)
COLORS = {
    1: (0, 255, 0),  # Green for karts
    2: (255, 0, 0),  # Blue for track boundaries
    3: (0, 0, 255),  # Red for track elements
    4: (255, 255, 0),  # Cyan for special elements
    5: (255, 0, 255),  # Magenta for special elements
    6: (0, 255, 255),  # Yellow for special elements
}

# Original image dimensions for the bounding box coordinates
ORIGINAL_WIDTH = 600
ORIGINAL_HEIGHT = 400


def extract_frame_info(image_path: str) -> tuple[int, int]:
    """
    Extract frame ID and view index from image filename.

    Args:
        image_path: Path to the image file

    Returns:
        Tuple of (frame_id, view_index)
    """
    filename = Path(image_path).name
    # Format is typically: XXXXX_YY_im.png where XXXXX is frame_id and YY is view_index
    parts = filename.split("_")
    if len(parts) >= 2:
        frame_id = int(parts[0], 16)  # Convert hex to decimal
        view_index = int(parts[1])
        return frame_id, view_index
    return 0, 0  # Default values if parsing fails


def draw_detections(
        image_path: str, info_path: str, font_scale: float = 0.5, thickness: int = 1, min_box_size: int = 5
) -> np.ndarray:
    """
    Draw detection bounding boxes and labels on the image.

    Args:
        image_path: Path to the image file
        info_path: Path to the corresponding info.json file
        font_scale: Scale of the font for labels
        thickness: Thickness of the bounding box lines
        min_box_size: Minimum size for bounding boxes to be drawn

    Returns:
        The annotated image as a numpy array
    """
    # Read the image using PIL
    pil_image = Image.open(image_path)
    if pil_image is None:
        raise ValueError(f"Could not read image at {image_path}")

    # Get image dimensions
    img_width, img_height = pil_image.size

    # Create a drawing context
    draw = ImageDraw.Draw(pil_image)

    # Read the info.json file
    with open(info_path) as f:
        info = json.load(f)

    # Extract frame ID and view index from image filename
    _, view_index = extract_frame_info(image_path)

    # Get the correct detection frame based on view index
    if view_index < len(info["detections"]):
        frame_detections = info["detections"][view_index]
    else:
        print(f"Warning: View index {view_index} out of range for detections")
        return np.array(pil_image)

    # Calculate scaling factors
    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT

    # Draw each detection
    for detection in frame_detections:
        class_id, track_id, x1, y1, x2, y2 = detection
        class_id = int(class_id)
        track_id = int(track_id)
        # print(f"======>>> class_id: {class_id}, track_id: {track_id}, x1: {x1}, y1: {y1}, x2: {x2}, y2: {y2}")
        if class_id != 1:
            continue

        # Scale coordinates to fit the current image size
        x1_scaled = int(x1 * scale_x)
        y1_scaled = int(y1 * scale_y)
        x2_scaled = int(x2 * scale_x)
        y2_scaled = int(y2 * scale_y)

        # Skip if bounding box is too small
        if (x2_scaled - x1_scaled) < min_box_size or (y2_scaled - y1_scaled) < min_box_size:
            continue

        if x2_scaled < 0 or x1_scaled > img_width or y2_scaled < 0 or y1_scaled > img_height:
            continue

        # Get color for this object type
        if track_id == 0:
            color = (255, 0, 0)
        else:
            color = COLORS.get(class_id, (255, 255, 255))

        # Draw bounding box using PIL
        draw.rectangle([(x1_scaled, y1_scaled), (x2_scaled, y2_scaled)], outline=color, width=thickness)

    # Convert PIL image to numpy array for matplotlib
    return np.array(pil_image)


def extract_kart_objects(
        info_path: str, view_index: int, img_width: int = 150, img_height: int = 100, min_box_size: int = 5
) -> list:
    """
    Extract kart objects from the info.json file, including their center points and identify the center kart.
    Filters out karts that are out of sight (outside the image boundaries).

    Args:
        info_path: Path to the corresponding info.json file
        view_index: Index of the view to analyze
        img_width: Width of the image (default: 150)
        img_height: Height of the image (default: 100)

    Returns:
        List of kart objects, each containing:
        - instance_id: The track ID of the kart
        - kart_name: The name of the kart
        - center: (x, y) coordinates of the kart's center
        - is_center_kart: Boolean indicating if this is the kart closest to image center
    """
    extract_list = []
    # raise NotImplementedError("Not implemented")
    # Read the info.json file
    with open(info_path) as f:
        info = json.load(f)

    # Get the correct detection frame based on view index

    frame_detections = info["detections"][view_index]
    karts_list = info["karts"]
    # Calculate scaling factors
    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT
    image_center_x = img_width / 2
    image_center_y = img_height / 2
    min_distance = math.inf
    # Draw each detection
    for detection in frame_detections:
        class_id, track_id, x1, y1, x2, y2 = detection
        class_id = int(class_id)
        track_id = int(track_id)
        # print(f"======>>> class_id: {class_id}, track_id: {track_id}, x1: {x1}, y1: {y1}, x2: {x2}, y2: {y2}")
        if class_id != 1:
            continue

        # Scale coordinates to fit the current image size
        x1_scaled = int(x1 * scale_x)
        y1_scaled = int(y1 * scale_y)
        x2_scaled = int(x2 * scale_x)
        y2_scaled = int(y2 * scale_y)

        # Skip if bounding box is too small
        if (x2_scaled - x1_scaled) < min_box_size or (y2_scaled - y1_scaled) < min_box_size:
            continue

        # skip if the karts out of sight
        if x2_scaled < 0 or x1_scaled > img_width or y2_scaled < 0 or y1_scaled > img_height:
            continue

        item = {"instance_id": track_id}
        kart_name = karts_list[track_id]
        item["kart_name"] = kart_name
        kart_center_x = (x1_scaled + x2_scaled) / 2
        kart_center_y = (y1_scaled + y2_scaled) / 2
        item["center"] = (kart_center_x, kart_center_y)
        distance_2 = (image_center_x - kart_center_x) ** 2 + (image_center_y - kart_center_y) ** 2
        item["distance_2"] = distance_2
        item["is_center_kart"] = False
        if min_distance > distance_2:
            min_distance = distance_2

        extract_list.append(item)

    for one in extract_list:
        if one["distance_2"] <= min_distance:
            one["is_center_kart"] = True

    # print(f"======>>> extract_list len: {len(extract_list)}, data: {extract_list}")

    return extract_list


def extract_track_info(info_path: str) -> str:
    """
    Extract track information from the info.json file.

    Args:
        info_path: Path to the info.json file

    Returns:
        Track name as a string
    """

    # raise NotImplementedError("Not implemented")
    with open(info_path, "r") as fd:
        info = json.load(fd)
    return info["track"]


def generate_qa_pairs(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate question-answer pairs for a given view.

    Args:
        info_path: Path to the info.json file
        view_index: Index of the view to analyze
        img_width: Width of the image (default: 150)
        img_height: Height of the image (default: 100)

    Returns:
        List of dictionaries, each containing a question and answer
    """

    data_list = []
    extract_list = extract_kart_objects(info_path, view_index, img_width, img_height)
    print(f"======>>> info_path: {info_path}, view_index: {view_index}, extract_list: {extract_list}")
    track_info = extract_track_info(info_path)
    base_name = Path(info_path).stem.replace("_info", "")
    image_file_path = list(Path(info_path).parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]
    image_file = os.path.relpath(str(image_file_path), image_file_path.parent.parent)

    # 1. Ego car question
    # What kart is the ego car?

    # 2. Total karts question
    # How many karts are there in the scenario?

    # 3. Track information questions
    # What track is this?

    # 4. Relative position questions for each kart
    # Is {kart_name} to the left or right of the ego car?
    # Is {kart_name} in front of or behind the ego car?
    # Where is {kart_name} relative to the ego car?

    # 5. Counting questions
    # How many karts are to the left of the ego car?
    # How many karts are to the right of the ego car?
    # How many karts are in front of the ego car?
    # How many karts are behind the ego car?

    # raise NotImplementedError("Not implemented")
    item = {"question": "How many karts are there in the scenario?",
            "answer": len(extract_list),
            "image_file": str(image_file)}
    data_list.append(item)

    item = {"question": "What track is this?",
            "answer": track_info,
            "image_file": str(image_file)}
    data_list.append(item)

    center_index = None

    for index in range(len(extract_list)):
        one = extract_list[index]
        if one["is_center_kart"]:
            item = {"question": "What kart is the ego car?",
                    "answer": one["kart_name"],
                    "image_file": str(image_file)
                    }

            data_list.append(item)

            center_index = index
            break

    # left, right, back, front
    count = {"left": 0, "right": 0, "back": 0, "front": 0}
    if center_index is not None:
        ego_item = extract_list[center_index]
        ego_center_x, ego_center_y = ego_item["center"]

        for index in range(len(extract_list)):
            if index == center_index:
                continue

            one = extract_list[index]
            kart_name = one["kart_name"]
            kart_center_x, kart_center_y = one["center"]
            # left or right
            if kart_center_x <= ego_center_x:
                count["left"] = count["left"] + 1
                item = {
                    "question": f"Is {kart_name} to the left or right of the ego car?",
                    "answer": "left",
                    "image_file": str(image_file)}
                data_list.append(item)

            else:
                count["right"] = count["right"] + 1
                item = {
                    "question": f"Is {kart_name} to the left or right of the ego car?",
                    "answer": "right",
                    "image_file": str(image_file)}
                data_list.append(item)

            # behind or front
            if kart_center_y <= ego_center_y:
                count["front"] = count["front"] + 1
                item = {
                    "question": f"Is {kart_name} in front of or behind the ego car?",
                    "answer": "front",
                    "image_file": str(image_file)}
                data_list.append(item)

            else:
                count["back"] = count["back"] + 1
                item = {
                    "question": f"Is {kart_name} in front of or behind the ego car?",
                    "answer": "back",
                    "image_file": str(image_file)}
                data_list.append(item)

            if kart_center_x <= ego_center_x and kart_center_y <= ego_center_y:
                item = {
                    "question": f"Where is {kart_name} relative to the ego car?",
                    "answer": "front and left",
                    "image_file": str(image_file)}
                data_list.append(item)
            elif kart_center_x <= ego_center_x and kart_center_y > ego_center_y:
                item = {
                    "question": f"Where is {kart_name} relative to the ego car?",
                    "answer": "back and left",
                    "image_file": str(image_file)}
                data_list.append(item)
            elif kart_center_x > ego_center_x and kart_center_y > ego_center_y:
                item = {
                    "question": f"Where is {kart_name} relative to the ego car?",
                    "answer": "back and right",
                    "image_file": str(image_file)}
                data_list.append(item)
            elif kart_center_x > ego_center_x and kart_center_y <= ego_center_y:
                item = {
                    "question": f"Where is {kart_name} relative to the ego car?",
                    "answer": "front and right",
                    "image_file": str(image_file)}
                data_list.append(item)

    item = {
        "question": "How many karts are to the left of the ego car?",
        "answer": count["left"],
        "image_file": str(image_file)}
    data_list.append(item)

    item = {
        "question": "How many karts are to the right of the ego car?",
        "answer": count["right"],
        "image_file": str(image_file)}
    data_list.append(item)

    item = {
        "question": "How many karts are in front of the ego car?",
        "answer": count["front"],
        "image_file": str(image_file)}
    data_list.append(item)

    item = {
        "question": "How many karts are behind the ego car?",
        "answer": count["back"],
        "image_file": str(image_file)}
    data_list.append(item)

    return data_list


def check_qa_pairs(info_file: str, view_index: int):
    """
    Check QA pairs for a specific info file and view index.

    Args:
        info_file: Path to the info.json file
        view_index: Index of the view to analyze
    """
    # Find corresponding image file
    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    # Visualize detections
    annotated_image = draw_detections(str(image_file), info_file)

    # Display the image
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()

    # Generate QA pairs
    qa_pairs = generate_qa_pairs(info_file, view_index)

    # Print QA pairs
    print("\nQuestion-Answer Pairs:")
    print("-" * 50)
    for qa in qa_pairs:
        # print(f"qa: type: {type(qa)}, {qa}")
        print(f"Q: {qa['question']}")
        print(f"A: {qa['answer']}")
        print("-" * 50)


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_qa.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def generate_qa(dir_path: str = "../data/train"):
    # print("show ---------------------------------------------")
    files = os.listdir(dir_path)

    for one in files:
        # print(f"======>>> one: {one}")
        if "_info.json" in one:
            # print(f"======>>> one: {one}")
            info_path = Path(os.path.join(dir_path, one))
            base_name = info_path.stem.replace("_info", "")
            json_file = f"{base_name}_qa_pairs.json"
            # print(f"======>>> json_file: {json_file}")
            data = []
            for view_index in range(10):
                # Generate QA pairs
                qa_pairs = generate_qa_pairs(info_path, view_index)
                # print(f"======>>> qa_pairs: {qa_pairs}")
                data.extend(qa_pairs)

            base_dir = f"{str(Path(dir_path).parent)}/train_new_2"
            target_path = os.path.join(base_dir, json_file)
            os.makedirs(base_dir, exist_ok=True)
            with open(target_path, "w") as fd:
                json.dump(data, fd, indent=4)


def main():
    fire.Fire({"check": check_qa_pairs, "generate": generate_qa})


if __name__ == "__main__":
    main()
