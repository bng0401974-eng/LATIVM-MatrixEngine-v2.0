import torch
import torch_directml
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import binary_dilation, disk
import time

# Иницијализација на GPU
device = torch_directml.device()
print(f"Активен уред за броење: {device}")

# Дефинираме Собелов оператор за детекција на рабови (x и y)
sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)


def count_people(image_path):
    start_time = time.perf_counter()

    # 1. Вчитување на сликата и конверзија во сиви нијанси (1 канал)
    img = Image.open(image_path).convert('L')
    tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)

    # 2. Примена на Sobel филтер (Conv2d) на GPU за вадење контури
    edge_x = torch.nn.functional.conv2d(tensor, sobel_x.to(device), padding=1)
    edge_y = torch.nn.functional.conv2d(tensor, sobel_y.to(device), padding=1)
    edges = torch.sqrt(edge_x ** 2 + edge_y ** 2)

    # 3. Бинаризација на маската (thresholding) за создавање силуети
    # Прагот е поставен на 0.5 за да се извадат главните контури на луѓето
    binary = (edges > 0.5).float()

    # Враќање на маската на CPU за морфолошка анализа
    mask = binary.squeeze().cpu().numpy()

    # 4. Морфолошка операција: Проширување (Dilation)
    # Ова е клучниот чекор! Ќе ги прошириме контурите за 5 пиксели за да се спојат
    # одделните делови од телото (на пр. рака и глава) во единствен „објект“.
    selem = disk(5)  # Диск со дијаметар 11 пиксели
    dilated_mask = binary_dilation(mask, selem)

    # 5. Labeling - етикетирање на поврзаните компоненти
    labeled_img = label(dilated_mask)
    regions = regionprops(labeled_img)

    # Филтрирање на многу мали објекти (шум) под 200 пиксели
    valid_regions = [prop for prop in regions if prop.area > 200]

    end_time = time.perf_counter()
    execution_time = (end_time - start_time) * 1000

    return len(valid_regions), execution_time


count, exec_ms = count_people("people.jpg")
print(f"Матричната анализа завршена.")
print(f"Детектирани и споени објекти (луѓе): {count}")
print(f"Време на обработка на GPU: {exec_ms:.2f} ms")