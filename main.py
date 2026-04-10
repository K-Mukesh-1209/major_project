import os
import cv2
import numpy as np
from ultralytics import YOLO
import face_recognition
from datetime import datetime
import string

# ------------------------------ CONFIG ------------------------------
model_path = r'G:\projects\major_project\best (2).pt'
video_path = r'G:\projects\major_project\Dataset_Preparation\WhatsApp Video 2025-08-21 at 11.31.38_81f0c74e.mp4'

output_crops_dir = r'G:\projects\major_project\Output\frames'   # will contain annotated crops
output_yolo_labels_dir = r'G:\projects\major_project\Output\labels'  # existing label txts
output_frames_dir = r'G:\projects\major_project\Output\annotated_frames'  # annotated full frames with names/unauth
training_faces_dir = 'Training_face'   # folder with one image per person (filename -> name)

os.makedirs(output_crops_dir, exist_ok=True)
os.makedirs(output_yolo_labels_dir, exist_ok=True)
os.makedirs(output_frames_dir, exist_ok=True)

# face recognition threshold (distance). Lower => stricter.
FACE_DISTANCE_THRESHOLD = 0.6

# whether to mark attendance when face recognized (calls mark_attendance)
ENABLE_MARK_ATTENDANCE = True

# ------------------------------ UTILITIES ------------------------------
def safe_filename(s: str) -> str:
    """Return filename-safe version of string (strip punctuation/spaces)."""
    valid_chars = "-_.() %s%s" % (string.ascii_letters, string.digits)
    cleaned = ''.join(c if c in valid_chars else '_' for c in s)
    return cleaned[:200]  # limit length

def mark_attendance(name: str, csv_path: str = 'Attendance.csv'):
    """Append name and hh:mm:ss if not already present in file."""
    if not os.path.exists(csv_path):
        with open(csv_path, 'w') as _:
            pass
    with open(csv_path, 'r+') as f:
        lines = f.readlines()
        present = {line.split(',')[0].strip() for line in lines if line.strip()}
        if name not in present:
            now = datetime.now()
            f.write(f"{name},{now.strftime('%H:%M:%S')}\n")
            print(f"[Attendance] Marked {name} at {now.strftime('%H:%M:%S')}")

# ------------------------------ FACE ENCODINGS ------------------------------
def load_known_encodings(training_dir: str):
    """Load images from training_dir, compute face encodings and return (encodings, names)."""
    encodings = []
    names = []
    if not os.path.isdir(training_dir):
        print(f"Training dir '{training_dir}' not found. No known faces loaded.")
        return encodings, names

    for fname in os.listdir(training_dir):
        fpath = os.path.join(training_dir, fname)
        if not os.path.isfile(fpath):
            continue
        img = cv2.imread(fpath)
        if img is None:
            print(f"Warning: could not read {fpath}")
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb)
        if len(encs) > 0:
            encodings.append(encs[0])
            names.append(os.path.splitext(fname)[0])
        else:
            print(f"Warning: no face found in training image {fname}; skipping.")
    print(f"Loaded {len(encodings)} known face encodings.")
    return encodings, names

def recognize_names_in_crop(bgr_img, known_encodings, known_names, threshold=FACE_DISTANCE_THRESHOLD):
    """
    Given a cropped BGR image, detect faces, compute encodings and return recognized names list.
    If any name matched within threshold, that name is included.
    """
    recognized = []
    if bgr_img is None or bgr_img.size == 0:
        return recognized

    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    H, W = rgb_img.shape[:2]
    # Upscale tiny crops for better face detection
    if max(H, W) < 80:
        scale = 80.0 / max(H, W)
        rgb_img = cv2.resize(rgb_img, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_LINEAR)

    face_locs = face_recognition.face_locations(rgb_img, model='hog')
    if not face_locs:
        return recognized

    encs = face_recognition.face_encodings(rgb_img, face_locs)
    for enc in encs:
        if len(known_encodings) == 0:
            break
        dists = face_recognition.face_distance(known_encodings, enc)
        match_idx = np.argmin(dists)
        if dists[match_idx] <= threshold:
            name = known_names[match_idx]
            if name not in recognized:
                recognized.append(name)
                if ENABLE_MARK_ATTENDANCE:
                    mark_attendance(name)
    return recognized

# ------------------------------ MODEL + CLASS NAMES ------------------------------
model = YOLO(model_path)

# Prefer model.names if available, otherwise use fallback list
if hasattr(model, 'names') and model.names:
    try:
        # model.names may be dict {id: name} or list
        if isinstance(model.names, dict):
            class_names = [model.names[i] for i in sorted(model.names.keys())]
        else:
            class_names = list(model.names)
    except Exception:
        class_names = ['automatic-rifle', 'knife', 'person', 'person-with-weapon', 'pistol']
else:
    class_names = ['automatic-rifle', 'knife', 'person', 'person-with-weapon', 'pistol']

class_map = {name: i for i, name in enumerate(class_names)}
weapon_class_ids = [class_map.get('automatic-rifle'), class_map.get('knife'), class_map.get('pistol')]
weapon_class_ids = [cid for cid in weapon_class_ids if cid is not None]
person_with_weapon_class_id = class_map.get('person-with-weapon')
person_class_id = class_map.get('person')

print("Class mapping:", class_map)
print("Weapon ids:", weapon_class_ids, "person-with-weapon id:", person_with_weapon_class_id, "person id:", person_class_id)

# ------------------------------ LOAD KNOWN FACES ------------------------------
known_encs, known_names = load_known_encodings(training_faces_dir)

# ------------------------------ CONTAINMENT HELPER ------------------------------
def is_contained(inner_bbox_norm, outer_bbox_norm):
    inner_xc, inner_yc, inner_w, inner_h = inner_bbox_norm
    outer_xc, outer_yc, outer_w, outer_h = outer_bbox_norm

    inner_xmin = inner_xc - inner_w / 2
    inner_ymin = inner_yc - inner_h / 2
    inner_xmax = inner_xc + inner_w / 2
    inner_ymax = inner_yc + inner_h / 2

    outer_xmin = outer_xc - outer_w / 2
    outer_ymin = outer_yc - outer_h / 2
    outer_xmax = outer_xc + outer_w / 2
    outer_ymax = outer_yc + outer_h / 2

    return (
        inner_xmin >= outer_xmin and
        inner_ymin >= outer_ymin and
        inner_xmax <= outer_xmax and
        inner_ymax <= outer_ymax
    )

# ------------------------------ VIDEO PROCESSING ------------------------------
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError(f"Error: Could not open video file {video_path}")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    h, w, _ = frame.shape

    # YOLO inference on single frame
    results_list = model.predict(source=frame, save=False, conf=0.25, iou=0.7, verbose=False)
    results = results_list[0] if results_list else None

    final_yolo_lines = []
    cropped_images_to_save = []  # (crop_img, class_id, class_name, names_found, bbox_coords)

    if results and getattr(results, 'boxes', None):
        all_detections_current_frame = []
        person_with_weapon_boxes_for_containment = []

        for box in results.boxes:
            class_id = int(box.cls.cpu().numpy()[0])
            xywhn = box.xywhn.cpu().numpy()[0]  # normalized xywh
            conf = float(box.conf.cpu().numpy()[0])
            det_info = {'class_id': class_id, 'xywhn': xywhn, 'conf': conf}
            all_detections_current_frame.append(det_info)
            if class_id == person_with_weapon_class_id:
                person_with_weapon_boxes_for_containment.append(xywhn)

        # Determine crops and labels using your logic
        for det in all_detections_current_frame:
            class_id = det['class_id']
            xywhn = det['xywhn']

            should_crop = False
            include_in_yolo_output = True
            is_current_det_a_weapon = (class_id in weapon_class_ids)

            # if weapon, check containment in any person-with-weapon
            is_weapon_contained_by_person_with_weapon = False
            if is_current_det_a_weapon:
                for pw_bbox_norm in person_with_weapon_boxes_for_containment:
                    if is_contained(xywhn, pw_bbox_norm):
                        is_weapon_contained_by_person_with_weapon = True
                        break

            if is_current_det_a_weapon:
                if is_weapon_contained_by_person_with_weapon:
                    should_crop = True
                    include_in_yolo_output = False
                else:
                    should_crop = False
                    include_in_yolo_output = True

            elif class_id == person_with_weapon_class_id:
                pw_contains_weapon = False
                for other_det in all_detections_current_frame:
                    if other_det['class_id'] in weapon_class_ids and is_contained(other_det['xywhn'], xywhn):
                        pw_contains_weapon = True
                        break
                should_crop = pw_contains_weapon
                include_in_yolo_output = True

            elif class_id == person_class_id:
                should_crop = False
                include_in_yolo_output = True

            if include_in_yolo_output:
                final_yolo_lines.append(f"{class_id} {xywhn[0]:.6f} {xywhn[1]:.6f} {xywhn[2]:.6f} {xywhn[3]:.6f}")

            if should_crop:
                xc, yc, bw, bh = xywhn
                x_min_px = max(0, int((xc - bw / 2) * w))
                y_min_px = max(0, int((yc - bh / 2) * h))
                x_max_px = min(w, int((xc + bw / 2) * w))
                y_max_px = min(h, int((yc + bh / 2) * h))
                cropped_img = frame[y_min_px:y_max_px, x_min_px:x_max_px]
                if cropped_img.shape[0] > 0 and cropped_img.shape[1] > 0:
                    # Recognize faces in crop
                    names_found = recognize_names_in_crop(cropped_img, known_encs, known_names, threshold=FACE_DISTANCE_THRESHOLD)
                    crop_class_name = class_names[class_id] if class_id < len(class_names) else f'cls_{class_id}'
                    cropped_images_to_save.append((cropped_img, class_id, crop_class_name, names_found, (x_min_px, y_min_px, x_max_px, y_max_px)))

    # Save final YOLO label file for frame
    output_yolo_filename = os.path.join(output_yolo_labels_dir, f'frame_{frame_count:05d}.txt')
    with open(output_yolo_filename, 'w') as f:
        for line in final_yolo_lines:
            f.write(line + '\n')

    # Annotate frame with bounding boxes + labels and save crops
    annotated_frame = frame.copy()
    for crop_idx, (crop_img, crop_class_id, crop_class_name, names_found, bbox) in enumerate(cropped_images_to_save):
        x_min_px, y_min_px, x_max_px, y_max_px = bbox

        # Determine text label: recognized names or UNAUTHORIZED
        if names_found:
            display_label = ",".join(names_found)
        else:
            display_label = "UNAUTHORIZED"

        # Draw rectangle on annotated_frame
        cv2.rectangle(annotated_frame, (x_min_px, y_min_px), (x_max_px, y_max_px), (0, 255, 0), 2)
        # Put label above rectangle
        txt = f"{crop_class_name} | {display_label}"
        cv2.rectangle(annotated_frame, (x_min_px, max(0, y_min_px - 20)), (x_min_px + 10 + len(txt) * 7, y_min_px), (0, 255, 0), cv2.FILLED)
        cv2.putText(annotated_frame, txt, (x_min_px + 5, y_min_px - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # Annotate crop image with label too
        crop_annot = crop_img.copy()
        # put the display_label on the top
        label_txt = display_label if display_label else "UNAUTHORIZED"
        cv2.rectangle(crop_annot, (0,0), (crop_annot.shape[1], 20), (0,255,0), cv2.FILLED)
        cv2.putText(crop_annot, label_txt, (5,15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

        # Save crop to disk with safe filename
        safe_label_for_name = safe_filename(",".join(names_found)) if names_found else "UNAUTHORIZED"
        crop_filename = os.path.join(
            output_crops_dir,
            f'frame_{frame_count:05d}_class_{crop_class_id}_{safe_filename(crop_class_name)}_{crop_idx:02d}_{safe_label_for_name}.jpg'
        )
        cv2.imwrite(crop_filename, crop_annot)

    # Save annotated frame for this frame (only if at least one crop / you can save every frame if desired)
    # Here we save annotated_frame regardless (so you'll always have a per-frame output)
    annotated_frame_filename = os.path.join(output_frames_dir, f'frame_{frame_count:05d}_annotated.jpg')
    cv2.imwrite(annotated_frame_filename, annotated_frame)

    if frame_count % 50 == 0:
        print(f"Processed {frame_count} frames. Saved annotated frame: {annotated_frame_filename}")

cap.release()
print(f"Finished processing {frame_count} frames.")
print(f"Crops saved to: {output_crops_dir}")
print(f"YOLO labels saved to: {output_yolo_labels_dir}")
print(f"Annotated frames saved to: {output_frames_dir}")
