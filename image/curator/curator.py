import os
import sys
import warnings

from dotenv import load_dotenv
from transformers import logging as hf_logging

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from curator.config import DATA_DIR
from curator.helpers import pretty_filename
from curator.pipeline import clasify_images, get_top_images
from curator.resources import CuratorResources
from curator.visualization import plot_scores
from simul_api import api_simul

load_dotenv()
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")


if __name__ == "__main__":
    print("Setting up curator pipeline...")
    folder_path = DATA_DIR
    resources = CuratorResources()
    image_list = api_simul(folder_path)
    print(f"Total images loaded: {len(image_list)}")

    brisque_scores, aesthetic_scores, final_scores = clasify_images(image_list, min_imgs=6, resources=resources)
    brisque_scores = dict(sorted(brisque_scores.items(), key=lambda item: item[1], reverse=True))
    aesthetic_scores = dict(sorted(aesthetic_scores.items(), key=lambda item: item[1], reverse=True))
    final_scores = dict(sorted(final_scores.items(), key=lambda item: item[1], reverse=True))

    for filename in final_scores.keys():
        print(
            f"Selected: {pretty_filename(filename)} - "
            f"Aesthetic Score: {aesthetic_scores[filename]:.2f}, "
            f"BRISQUE Score: {brisque_scores[filename]:.2f}"
        )

    plot_scores(brisque_scores, folder_path)
    plot_scores(aesthetic_scores, folder_path)
    plot_scores(final_scores, folder_path)

    top_images = get_top_images(image_list, top_n=6, resources=resources)
    print("\nTop 6 images:")
    for image in top_images:
        print(f"{pretty_filename(image.filename)} - Final Score: {final_scores[image.filename]:.2f}/100")
