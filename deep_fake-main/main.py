import os
import cv2
import torch
import random
from PIL import Image
from facenet_pytorch import MTCNN
from torchvision import transforms, models

# ---------------- Configuration ----------------
VIDEO_PATH = "input_video/sample.mp4"
FRAMES_DIR = "frames"
MODEL_PATH = "models/deepfake_resnet18.pth"
DEBUG_FACE_DIR = "debug_faces"
NUM_FRAMES_TO_SAMPLE = 60
FAKE_THRESHOLD = 80          # % of frames
FRAME_CONF_THRESHOLD = 0.55
  # confidence threshold per frame

# --------------- Device Setup ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------- Model & Face Detector -----------
mtcnn = MTCNN(keep_all=False, device=device)

model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# ---------------- Transforms -------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------- Prepare Directories ------------
os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(DEBUG_FACE_DIR, exist_ok=True)

for folder in [FRAMES_DIR, DEBUG_FACE_DIR]:
    for f in os.listdir(folder):
        os.remove(os.path.join(folder, f))

# ------------- Extract Random Frames -----------
cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
num_samples = min(NUM_FRAMES_TO_SAMPLE, total_frames)

random.seed(42)
random_indices = sorted(random.sample(range(total_frames), num_samples))

saved_frames = []
frame_id = 0
selected_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if selected_idx < len(random_indices) and frame_id == random_indices[selected_idx]:
        path = os.path.join(FRAMES_DIR, f"frame_{frame_id}.jpg")
        cv2.imwrite(path, frame)
        saved_frames.append(path)
        selected_idx += 1

    frame_id += 1

cap.release()

# ----------- Detect Face and Predict ------------
fake_count = 0
processed = 0

print("\n🔍 Frame-wise predictions:\n")

for path in saved_frames:
    img = Image.open(path).convert("RGB")
    face = mtcnn(img)

    if face is None:
        print(f"⚠️ No face detected in: {path}")
        continue

    # tensor → image (safe conversion)
    face = face.clamp(0, 1)
    face_np = (face.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    face_pil = Image.fromarray(face_np)

    face_pil.save(os.path.join(DEBUG_FACE_DIR, f"face_{os.path.basename(path)}"))

    face_tensor = transform(face_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(face_tensor)
        probs = torch.softmax(output, dim=1)

    fake_prob = probs[0][0].item()
    real_prob = probs[0][1].item()
    pred = torch.argmax(probs, 1).item()

    print(f"{os.path.basename(path)} → Fake: {fake_prob:.4f}, Real: {real_prob:.4f}")

    # ✅ CONFIDENCE-BASED COUNTING (IMPORTANT FIX)
    if fake_prob >= FRAME_CONF_THRESHOLD:
        fake_count += 1

    processed += 1

# ---------------- Final Decision ----------------
print("\n================ FINAL RESULT ================")

if processed == 0:
    print("⚠️ No faces were processed from the video.")
else:
    percent_fake = (fake_count / processed) * 100
    print(f"🧠 Fake frames: {fake_count}/{processed}")
    print(f"📊 Percentage fake: {percent_fake:.2f}%")

    if percent_fake >= FAKE_THRESHOLD:
        print("❗ FINAL VERDICT: DEEPFAKE VIDEO DETECTED")
    else:
        print("✅ FINAL VERDICT: VIDEO IS LIKELY REAL")
