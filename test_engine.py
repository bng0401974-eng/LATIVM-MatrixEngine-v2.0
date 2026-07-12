import torch
import torch_directml
from PIL import Image
import torchvision.transforms as transforms

# 1. Се закачуваме на твојата RX 480
device = torch_directml.device()
print(f"Активен уред: {device}")


# 2. Микро-модел (Image Enhancer)
class MicroEngine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # 3 влезна канали (RGB), 3 излезни канали, филтер 3x3
        self.conv = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1)

    def forward(self, x):
        return torch.relu(self.conv(x))


engine = MicroEngine().to(device)

try:
    # 3. Вчитување на сликата
    img = Image.open("test.jpg").convert('RGB')
    transform = transforms.Compose([transforms.ToTensor()])
    input_tensor = transform(img).unsqueeze(0).to(device)

    # 4. Пресметка на GPU
    with torch.no_grad():
        output = engine(input_tensor)

    print("Тензорска пресметка завршена на GPU.")

    # 5. Конверзија назад од Тензор во Слика
    # Го тргаме batch-от (unsqueeze контра), го враќаме на CPU и правиме PIL Image
    output_tensor = output.squeeze(0).cpu()
    output_img = transforms.ToPILImage()(output_tensor)

    # Зачувување на резултатот во истата папка
    output_img.save("output.jpg")
    print("Резултатот е успешно зачуван како 'output.jpg' во C:\\Dev\\DirectLM\\")

except FileNotFoundError:
    print("ГРЕШКА: Не најдов 'test.jpg'. Провери ја патеката.")
except Exception as e:
    print(f"Настана грешка: {e}")