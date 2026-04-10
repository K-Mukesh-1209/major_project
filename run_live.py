import cv2
import numpy as np
import onnxruntime as ort

# --- CONFIGURATION ---
MODEL_PATH = 'best.onnx'
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.5

# Replace this with the class names from your 'data.yaml' file in the exact same order
CLASS_NAMES = ['pistol', 'rifle', 'knife'] # <-- IMPORTANT: UPDATE THIS LIST

# --- 1. LOAD THE ONNX MODEL ---
try:
    session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
    print("ONNX model loaded successfully.")
except Exception as e:
    print(f"Error loading ONNX model: {e}")
    exit()

# Get model input details
model_inputs = session.get_inputs()
input_name = model_inputs[0].name
input_shape = model_inputs[0].shape
input_height, input_width = input_shape[2], input_shape[3]

# --- 2. INITIALIZE VIDEO CAPTURE ---
cap = cv2.VideoCapture(0) # Use 0 for the default webcam

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# --- MAIN LOOP FOR REAL-TIME DETECTION ---
while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    original_height, original_width = frame.shape[:2]

    # --- 3. PREPROCESS THE FRAME ---
    # Resize and pad the image to maintain aspect ratio
    h, w, _ = frame.shape
    scale = min(input_height / h, input_width / w)
    resized_h, resized_w = int(h * scale), int(w * scale)
    resized_img = cv2.resize(frame, (resized_w, resized_h))

    padded_img = np.full((input_height, input_width, 3), 114, dtype=np.uint8)
    y_offset = (input_height - resized_h) // 2
    x_offset = (input_width - resized_w) // 2
    padded_img[y_offset:y_offset + resized_h, x_offset:x_offset + resized_w, :] = resized_img

    # Prepare image for the model
    input_tensor = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
    input_tensor = input_tensor.transpose(2, 0, 1).astype(np.float32) / 255.0
    input_tensor = np.expand_dims(input_tensor, axis=0)

    # --- 4. RUN INFERENCE ---
    outputs = session.run(None, {input_name: input_tensor})

    # --- 5. POST-PROCESS THE OUTPUT ---
    detections = np.squeeze(outputs[0]).T

    boxes = []
    confidences = []
    class_ids = []

    for detection in detections:
        class_scores = detection[4:]
        class_id = np.argmax(class_scores)
        confidence = class_scores[class_id]

        if confidence > CONFIDENCE_THRESHOLD:
            cx, cy, w, h = detection[:4]

            # Scale box coordinates from model input size back to original frame size
            x1 = int((cx - w / 2 - x_offset) / scale)
            y1 = int((cy - h / 2 - y_offset) / scale)
            w_box = int(w / scale)
            h_box = int(h / scale)
            
            boxes.append([x1, y1, w_box, h_box])
            confidences.append(float(confidence))
            class_ids.append(class_id)

    # Apply Non-Maximum Suppression
    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONFIDENCE_THRESHOLD, IOU_THRESHOLD)

    # --- 6. DRAW BOUNDING BOXES ON THE FRAME ---
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            class_id = class_ids[i]
            confidence = confidences[i]
            
            class_name = CLASS_NAMES[class_id]
            label = f"{class_name}: {confidence:.2f}"
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label background
            (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x, y - label_height - 10), (x + label_width, y), (0, 255, 0), -1)
            
            # Draw label text
            cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # --- 7. DISPLAY THE RESULT ---
    cv2.imshow('Real-Time Weapon Detection', frame)

    # Exit loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 8. CLEAN UP ---
cap.release()
cv2.destroyAllWindows()