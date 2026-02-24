import os
from PIL import Image
import torch
from facenet_pytorch import MTCNN
import numpy as np
from tqdm import tqdm

# ------------------- Config --------------------
INPUT_DIR = 'dataset'              # contains 'real', 'fake'
OUTPUT_DIR = 'cropped_dataset'     # will contain 'real', 'fake'
IMAGE_SIZE = 128                # final output size
MARGIN = 25                        # padding around face box
CONFIDENCE_THRESHOLD = 0.90
SKIP_EXT = ('.jpg', '.jpeg', '.png')

# ------------------- Setup ---------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(keep_all=False, post_process=False, device=device)  # disable post-process

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------- Processing ----------------
for category in ['real', 'fake']:
    input_path = os.path.join(INPUT_DIR, category)
    output_path = os.path.join(OUTPUT_DIR, category)
    os.makedirs(output_path, exist_ok=True)

    print(f"\n🔍 Processing {category.upper()} images...")

    for img_name in tqdm(os.listdir(input_path)):
        if not img_name.lower().endswith(SKIP_EXT):
            continue

        input_img = os.path.join(input_path, img_name)
        output_img = os.path.join(output_path, img_name)

        try:
            img = Image.open(input_img).convert("RGB")
            width, height = img.size

            # Get face boxes
            boxes, probs = mtcnn.detect(img)

            if boxes is None or probs is None or probs[0] < CONFIDENCE_THRESHOLD:
                print(f"[x] No face or low confidence: {img_name}")
                continue

            # Get bounding box and apply margin
            box = boxes[0]
            x1, y1, x2, y2 = box
            x1 = max(int(x1) - MARGIN, 0)
            y1 = max(int(y1) - MARGIN, 0)
            x2 = min(int(x2) + MARGIN, width)
            y2 = min(int(y2) + MARGIN, height)

            face_crop = img.crop((x1, y1, x2, y2)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

            face_crop.save(output_img)

        except Exception as e:
            print(f"[!] Error on {img_name}: {e}")
