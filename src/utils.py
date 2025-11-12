import torch
from PIL import Image
from torchvision import transforms
from model import SRCNN

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def upscale_image(input_path, output_path, model_path="srcnn_model.pt"):
    model = SRCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    img = Image.open(input_path).convert("RGB")
    img_lr = img.resize((img.width // 2, img.height // 2), Image.BICUBIC)
    img_lr = img_lr.resize((img.width, img.height), Image.BICUBIC)

    to_tensor = transforms.ToTensor()
    to_image = transforms.ToPILImage()

    with torch.no_grad():
        inp = to_tensor(img_lr).unsqueeze(0).to(device)
        out = model(inp).squeeze(0).cpu()
        result = to_image(out)
        result.save(output_path)

    print(f"✅ Saved upscaled image: {output_path}")
