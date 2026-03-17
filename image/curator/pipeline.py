from typing import Optional

from curator.config import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TARGET_RATIO
from curator.loading import load_image_candidates
from curator.resources import CuratorResources
from curator.scoring import compose_scores, deduplicate_candidates, score_candidates
from smart_crop.crop import crop_candidates


def clasify_images(image_list, min_imgs=5, resources: Optional[CuratorResources] = None):
    resources = resources or CuratorResources()
    candidates = load_image_candidates(image_list=image_list)
    score_candidates(candidates, resources)
    candidates = deduplicate_candidates(
        candidates,
        resources=resources,
        threshold=DEFAULT_SIMILARITY_THRESHOLD,
        min_candidates=min_imgs,
    )
    return compose_scores(candidates, min_candidates=min_imgs)


def get_top_images(
    image_list,
    top_n=5,
    crop=False,
    target_ratio: float = DEFAULT_TARGET_RATIO,
    resources: Optional[CuratorResources] = None,
):
    resources = resources or CuratorResources()
    candidates = load_image_candidates(image_list=image_list)
    score_candidates(candidates, resources)
    candidates = deduplicate_candidates(
        candidates,
        resources=resources,
        threshold=DEFAULT_SIMILARITY_THRESHOLD,
        min_candidates=top_n,
    )
    _, _, final_scores = compose_scores(candidates, min_candidates=top_n)

    by_filename = {candidate.filename: candidate for candidate in candidates}
    top_candidates = [
        by_filename[filename]
        for filename, _ in sorted(final_scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
    ]

    if crop:
        crop_candidates(top_candidates, target_ratio=target_ratio, resources=resources)
        return [candidate.cropped_image for candidate in top_candidates if candidate.cropped_image is not None]

    return [candidate.clone_image() for candidate in top_candidates]
