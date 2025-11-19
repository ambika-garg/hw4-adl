import json
import os
def validate_index():
    root = "../data/train"
    files=os.listdir(root)
    tag = True
    check_list = []
    for one in files:
        if ".json" in one:
            check_list.append(one)
            with open(os.path.join(root, one)) as fd:
                info = json.load(fd)

            frame_detections = info["detections"]
            for detections in frame_detections:
                for detection in detections:
                    class_id, track_id, x1, y1, x2, y2 = detection
                    class_id = int(class_id)
                    track_id = int(track_id)
                    if class_id == 1:
                        tag = (track_id > -1 and track_id < 10)
                        if not tag:
                            print(f"======>>> file: {one}, class_id: {class_id}, track_id: {track_id}, x1: {x1}, y1: {y1}, x2: {x2}, y2: {y2}")

    print(f"======>>> check_list length: {len(check_list)}, data:{check_list}")

validate_index()
