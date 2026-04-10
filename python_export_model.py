from ultralytics import YOLO

# Load your custom-trained YOLOv8 model
model = YOLO('best.pt')

# --- OPTION A: Standard ONNX Export (Good Performance) ---
# This creates a standard 'best.onnx' file.
# model.export(format='onnx')

# --- OPTION B: INT8 Quantized ONNX Export (Best Performance) ---
# This is STRONGLY recommended for your CPU. It makes the model much faster
# but requires your 'data.yaml' file for calibration.
model.export(format='onnx', int8=True, data='data.yaml', imgsz=640)

print("Model has been exported to ONNX format.")