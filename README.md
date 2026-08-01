Hybrid Indoor Object Detection for Visually Challenged People

A hybrid deep learning pipeline that fuses YOLOv11 (multi-scale CNN features) with RF-DETR (transformer-based global context) for indoor object detection, wrapped in an assistive layer that turns detections into spoken, spatial guidance for visually impaired users.

How it works
Branch	Model	Strength
Multi-scale features	YOLOv11 (Ultralytics)	CNN + FPN/PAN neck — fast, strong on small/near objects
Global context	RF-DETR (Roboflow, DINOv2 backbone)	Transformer encoder-decoder — strong scene understanding, fewer duplicate boxes, good on large/contextual objects

Requires Python 3.10 or 3.11 (RF-DETR has known install issues on 3.12+ due to dependencies needing a manual cmake build).

bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements_indoor.txt

First run of either script/notebook will automatically download the YOLOv11 and RF-DETR checkpoints.

Usage
Script — single image
bash
python indoor_assistant.py --image room.jpg --output annotated.jpg
Script — live webcam with audio guidance
bash
python indoor_assistant.py --webcam

Press q to quit. Use --no-audio to disable text-to-speech and just view annotated boxes.

Notebook

Open indoor_assistant.ipynb, set IMAGE_PATH in the "Run on a single image" cell to your photo, and run all cells top to bottom. use_audio defaults to False since most notebook environments have no speaker — set it to True if running locally with audio.

Useful flags (script)
Flag	Default	Meaning
--yolo-weights	yolo11n.pt	YOLOv11 checkpoint size (n/s/m/l/x) — bigger = more accurate, slower
--rfdetr-variant	base	RF-DETR size (nano/base/large)
--conf	0.4	Confidence threshold for both models
--iou	0.5	IoU threshold for the fusion NMS step
--cooldown	3.0	Seconds before re-announcing the same object/zone
--no-audio	off	Disable text-to-speech
