from paddleocr import PaddleOCR
import os

# Initialize OCR
ocr = PaddleOCR(use_angle_cls=True, lang='en')

# Folder containing plate images
folder = 'images'

# Process each image
for image_name in os.listdir(folder):

    image_path = os.path.join(folder, image_name)

    result = ocr.ocr(image_path)

    print(f'\nImage: {image_name}')

    if result[0] is not None:
        for line in result[0]:
            text = line[1][0]
            print("Detected Number:", text)