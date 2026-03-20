import os

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

from curator.helpers import pretty_filename


def plot_scores(scores, folder_path):
    filenames = list(scores.keys())
    score_values = list(scores.values())

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(range(len(filenames)), score_values, color="blue", alpha=0.6)

    for index, (filename, score) in enumerate(zip(filenames, score_values)):
        image_path = filename if os.path.isabs(filename) else os.path.join(folder_path, filename)
        try:
            with Image.open(image_path) as image:
                image.thumbnail((60, 60))
                imagebox = OffsetImage(image, zoom=1)
                annotation = AnnotationBbox(
                    imagebox,
                    (index, score),
                    xybox=(0, 20),
                    xycoords="data",
                    boxcoords="offset points",
                    frameon=True,
                    pad=0.3,
                )
                ax.add_artist(annotation)
        except Exception as error:
            print(f"Erreur lors du chargement de {filename}: {error}")

    ax.set_xticks(range(len(filenames)))
    ax.set_xticklabels(pretty_filename(filenames), rotation=45, ha="right")
    ax.set_xlabel("Image Filename")
    ax.set_ylabel("Score")
    ax.set_title("Scores for Images in Folder")
    plt.tight_layout()
    plt.show()
