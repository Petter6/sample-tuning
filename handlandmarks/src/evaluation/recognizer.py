from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp
import torchvision.transforms.functional as F
import matplotlib.pyplot as plt
import numpy as np
import torch


class Recognizer:

    def __init__(self, model_path):
        """
        Initialize the Recognizer object with the path to the model.

        :param model_path (str): The path to the model file.
        """
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.GestureRecognizerOptions(
            base_options=base_options, num_hands=2
        )

        options.canned_gesture_classifier_options.score_threshold = 0
        self.recognizer = vision.GestureRecognizer.create_from_options(options)

    def recognize_landmarks_gestures(self, image_path, adapter, index):
        """
        Recognize the landmarks in the input image.

        :param image_path: The path to the input image.
        :return: The recognized landmarks.
        """
        image = mp.Image.create_from_file(image_path)

        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

        tensor = F.to_tensor(image.numpy_view()).unsqueeze(0).to("cuda")
        output = adapter(tensor)
        output = (output * std + mean).clamp(0, 1)

        pil_image = F.to_pil_image(output.squeeze(0))

        if index == 0:
            plt.imshow(output[0].detach().cpu().permute(1, 2, 0))
            plt.savefig("test.png")

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(pil_image))

        results = self.recognizer.recognize(image)

        return results
