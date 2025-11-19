from pathlib import Path

import fire
from matplotlib import pyplot as plt
import json
import os
from .generate_qa import draw_detections, extract_frame_info, extract_kart_objects, extract_track_info


def generate_caption(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate caption for a specific view.
    """
    # 1. Ego car
    # {kart_name} is the ego car.

    # 2. Counting
    # There are {num_karts} karts in the scenario.

    # 3. Track name
    # The track is {track_name}.

    # 4. Relative position
    # {kart_name} is {position} of the ego car.

    # raise NotImplementedError("Not implemented")

    data_list = []
    extract_list = extract_kart_objects(info_path, view_index, img_width, img_height)
    print(f"======>>> info_path: {info_path}, view_index: {view_index}, extract_list: {extract_list}")
    track_info = extract_track_info(info_path)
    base_name = Path(info_path).stem.replace("_info", "")
    image_file_path = list(Path(info_path).parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]
    image_file = os.path.relpath(str(image_file_path), image_file_path.parent.parent)
    # raise NotImplementedError("Not implemented")
    item = {"caption": f"There are {len(extract_list)} karts in the scene.",
            # "answer": len(extract_list),
            "image_file": str(image_file)}
    data_list.append(item)

    item = {"caption": f"The track is {track_info}",
            # "answer": track_info,
            "image_file": str(image_file)}
    data_list.append(item)

    center_index = None

    for index in range(len(extract_list)):
        one = extract_list[index]
        if one["is_center_kart"]:
            kart_name = one["kart_name"]
            item = {"caption": f"{kart_name} is the ego car.",
                    # "answer": one["kart_name"],
                    "image_file": str(image_file)
                    }

            data_list.append(item)

            center_index = index
            break

    # left, right, back, front
    count = {"left": 0, "right": 0, "behind": 0, "front": 0}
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
                position = "left"
                item = {
                    "caption": f"{kart_name} is {position} of the ego car.",
                    # "answer": "left",
                    "image_file": str(image_file)}
                data_list.append(item)

            else:
                count["right"] = count["right"] + 1
                position = "right"
                item = {
                    "caption": f"{kart_name} is {position} of the ego car.",
                    # "answer": "right",
                    "image_file": str(image_file)}
                data_list.append(item)

            # behind or front
            if kart_center_y <= ego_center_y:
                count["front"] = count["front"] + 1
                position = "in front"
                item = {
                    "caption": f"{kart_name} is {position} of the ego car.",
                    # "answer": "front",
                    "image_file": str(image_file)}
                data_list.append(item)

            else:
                count["behind"] = count["behind"] + 1
                position = "behind"
                item = {
                    "caption": f"{kart_name} is behind the ego car.",
                    # "answer": "back",
                    "image_file": str(image_file)}
                data_list.append(item)

    return data_list


def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_captions.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def generate_caption_pairs(dir_path: str = "../data/train", out_path: str = "train_clip_captions"):
    # print("show ---------------------------------------------")
    files = os.listdir(dir_path)

    for one in files:
        # print(f"======>>> one: {one}")
        if "_info.json" in one:
            # print(f"======>>> one: {one}")
            info_path = Path(os.path.join(dir_path, one))
            base_name = info_path.stem.replace("_info", "")
            json_file = f"{base_name}_captions.json"
            # print(f"======>>> json_file: {json_file}")
            data = []
            for view_index in range(10):
                # Generate QA pairs
                qa_pairs = generate_caption(info_path, view_index)
                # print(f"======>>> qa_pairs: {qa_pairs}")
                data.extend(qa_pairs)

            base_dir = f"{str(Path(dir_path).parent)}/{out_path}"
            target_path = os.path.join(base_dir, json_file)
            os.makedirs(base_dir, exist_ok=True)
            with open(target_path, "w") as fd:
                json.dump(data, fd, indent=4)


def main():
    fire.Fire({"check": check_caption, "generate": generate_caption_pairs})


if __name__ == "__main__":
    main()
