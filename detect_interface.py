import gradio as gr
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

MODEL_PATH = "runs/detect/yolov9c/weights/best.pt"
model = YOLO(MODEL_PATH)

CLASS_COLORS = {
    "Elevator":    (52,  152, 219),
    "Ventilation": (46,  204, 113),
    "Roof":        (231,  76,  60),
}
DEFAULT_COLOR = (241, 196, 15)


def draw_detections(image: np.ndarray, result) -> np.ndarray:
    img = image.copy()
    boxes = result.boxes

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        label = f"{cls_name} {conf:.0%}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - baseline - 4), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def predict(images, conf_threshold: float):
    if not images:
        return [], "Aucune image fournie."

    output_images = []
    summary_lines = []

    for img_input in images:
        # Gradio peut passer un PIL Image ou un numpy array
        if isinstance(img_input, Image.Image):
            img_np = np.array(img_input.convert("RGB"))
        else:
            img_np = np.array(img_input)

        results = model.predict(source=img_np, conf=conf_threshold, verbose=False)
        result = results[0]

        annotated = draw_detections(img_np, result)
        output_images.append(annotated)

        counts = {}
        for box in result.boxes:
            name = model.names[int(box.cls[0])]
            counts[name] = counts.get(name, 0) + 1

        if counts:
            det_str = ", ".join(f"{n}: {c}" for n, c in counts.items())
        else:
            det_str = "aucune détection"
        summary_lines.append(det_str)

    summary = "\n".join(
        f"Image {i+1} — {line}" for i, line in enumerate(summary_lines)
    )
    return output_images, summary


with gr.Blocks(title="Détection YOLO — Elevator / Ventilation / Roof") as demo:
    gr.Markdown(
        "## Détection d'objets — YOLOv9c\n"
        "Chargez une ou plusieurs images pour détecter **Elevator**, **Ventilation** et **Roof**."
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.File(
                label="Images d'entrée",
                file_types=["image"],
                file_count="multiple",
            )
            run_btn = gr.Button("Lancer la détection", variant="primary")

        with gr.Column(scale=2):
            gallery_output = gr.Gallery(
                label="Résultats annotés",
                columns=2,
                object_fit="contain",
                height="auto",
            )
            summary_output = gr.Textbox(
                label="Résumé des détections",
                lines=6,
                interactive=False,
            )

    def on_run(files):
        if not files:
            return [], "Aucune image fournie."
        images = [Image.open(f.name) for f in files]
        return predict(images, conf_threshold=0.25)

    run_btn.click(
        fn=on_run,
        inputs=[image_input],
        outputs=[gallery_output, summary_output],
    )

if __name__ == "__main__":
    demo.launch(share=False)
