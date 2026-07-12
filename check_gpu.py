import onnxruntime as ort
import numpy as np

# Проверка дали DirectML е достапен како provider
providers = ort.get_available_providers()
print(f"Достапни провајдери: {providers}")

if 'DmlExecutionProvider' in providers:
    print("Газда, RX 480 е спремна! DirectML е активен.")
    # Сесија за тест со DirectML
    sess_options = ort.SessionOptions()
    session = ort.InferenceSession("dummy_model.onnx", sess_options, providers=['DmlExecutionProvider'])
else:
    print("Нешто не штима – DirectML не е најден.")