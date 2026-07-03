import json
import os
import asyncio
from dotenv import load_dotenv
import cv2

from .evaluation.PCKCalculator import PCKCalculator

IR_IMAGE_DIRECTORY = "/home/petter/Documents/phd/dinodingen/clip_diff/handlandmarks/resources/rectangle-ir/train/handen"
IR_GROUND_TRUTH = "/home/petter/Documents/phd/dinodingen/clip_diff/handlandmarks/resources/rectangle-ir/train/handen"

RGB_IMAGE_DIRECTORY = "./resources/all_data/RGB"
RGB_GROUND_TRUTH = "./resources/all_data/RGB"

OUTPUT_FILE = "pck_results_three.json"


def get_acc(threshold=0.05, adapter=None, output_file=None):

    # Load environment variables from the .env file
    load_dotenv()
    # Initialize the PCKCalculator
    pck_calculator = PCKCalculator(threshold=threshold)

    # Schedule upper and lower bound calculations concurrently
    acc = pck_calculator.calculate_pck_bound(
        image_directory=IR_IMAGE_DIRECTORY,
        ground_truth_directory=IR_GROUND_TRUTH,
        bound_type="lower",
        adapter=adapter,
    )

    return acc


#     pck_calculator.calculate_pck_bound(
#         image_directory=RGB_IMAGE_DIRECTORY,
#         ground_truth_directory=RGB_GROUND_TRUTH,
#         bound_type="upper",
#     )
