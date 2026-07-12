import torch
import torch_directml
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from skimage.measure import label, regionprops
import time  # Додадовме модул за време

device = torch_directml.device()

sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)


def count_objects(image_path):
    # Почеток на мерењето
    start_time = time.perf_counter()

    img = Image.open(image_path).convert('L')
    tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)

    # Примена на Sobel филтер (Conv2d)
    edge_x = torch.nn.functional.conv2d(tensor, sobel_x.to(device), padding=1)
    edge_y = torch.nn.functional.conv2d(tensor, sobel_y.to(device), padding=1)
    edges = torch.sqrt(edge_x ** 2 + edge_y ** 2)

    # Бинаризација со зголемен праг од 0.7 за чистење на шумот
    binary = (edges > 0.7).float()

    mask = binary.squeeze().cpu().numpy()
    labeled_img = label(mask)
    regions = regionprops(labeled_img)

    # Крај на мерењето
    end_time = time.perf_counter()

    # Пресметка на изминато време во милисекунди
    execution_time = (end_time - start_time) * 1000

    return len(regions), execution_time


count, exec_ms = count_objects("test.jpg")
print(f"Матричната анализа завршена.")
print(f"Детектирани објекти: {count}")
print(f"Време на обработка на GPU: {exec_ms:.2f} ms")