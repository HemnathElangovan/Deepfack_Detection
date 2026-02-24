import torch
from torchvision import transforms, models
from PIL import Image

# ------------------ Config ------------------
image_path = 'sample_face.png'  # Change this to your test image
model_path = 'models/deepfake_resnet18.pth'

# ------------------ Device ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------ Transform (match training) ------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ------------------ Load Image ------------------
try:
    image = Image.open(image_path).convert('RGB')
except Exception as e:
    print(f"❌ Error loading image: {e}")
    exit(1)

face_tensor = transform(image).unsqueeze(0).to(device)  # Add batch dimension

# ------------------ Load Model ------------------
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)

try:
    model.load_state_dict(torch.load(model_path, map_location=device))
except Exception as e:
    print(f"❌ Error loading model weights: {e}")
    exit(1)

model = model.to(device)
model.eval()

# ------------------ Inference ------------------
with torch.no_grad():
    output = model(face_tensor)
    probs = torch.softmax(output, dim=1)
    pred = torch.argmax(probs, dim=1).item()

    print("🔍 Raw logits:", output)
    print("📊 Softmax probs:", probs)
    print(f"🧠 Predicted label: {'Fake' if pred == 0 else 'Real'}")
