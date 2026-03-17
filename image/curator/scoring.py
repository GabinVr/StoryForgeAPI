from typing import Optional, Sequence

import cv2
import imagehash
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from curator.config import (
    DEFAULT_SIMILARITY_THRESHOLD,
    SEUIL_MINIMUM_LAION,
    SEUIL_REJET_BRISQUE,
    TARGET_WIDTH,
)
from curator.entities import ImageCandidate
from curator.helpers import pil_to_cv2, pretty_filename
from curator.resources import CuratorResources


def compute_phash(candidate: ImageCandidate):
    if candidate.phash is None:
        candidate.phash = imagehash.phash(candidate.image)
    return candidate.phash


def extract_clip_features(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.clip_features is not None:
        return candidate.clip_features

    model_clip, preprocess, _ = resources.get_clip_bundle()
    inputs = preprocess(images=candidate.image, return_tensors="pt").to(resources.device)

    with torch.no_grad():
        vision_outputs = model_clip.vision_model(pixel_values=inputs["pixel_values"])
        pooled = vision_outputs.pooler_output

        if pooled.shape[-1] == model_clip.visual_projection.in_features:
            features = model_clip.visual_projection(pooled)
        else:
            features = pooled

        features = features / features.norm(dim=-1, keepdim=True)
        candidate.clip_features = features.float()

    return candidate.clip_features


def get_brisque_score(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.brisque_score is not None:
        return candidate.brisque_score

    algorithm = resources.get_brisque_algorithm()
    image_cv = pil_to_cv2(candidate.image)
    height, width = image_cv.shape[:2]
    ratio = TARGET_WIDTH / width
    new_height = int(height * ratio)
    resized = cv2.resize(image_cv, (TARGET_WIDTH, new_height), interpolation=cv2.INTER_AREA)
    score = algorithm.compute(resized)[0]
    candidate.brisque_score = float(np.asarray(score).reshape(-1)[0])
    print(f"BRISQUE Score for {candidate.filename}: {candidate.brisque_score:.2f}")
    return candidate.brisque_score


def predict_aesthetic_score(candidate: ImageCandidate, resources: CuratorResources):
    if candidate.aesthetic_score is not None:
        return candidate.aesthetic_score

    _, _, predictor = resources.get_clip_bundle()
    with torch.no_grad():
        image_features = extract_clip_features(candidate, resources)
        score = predictor(image_features)

    candidate.aesthetic_score = float(score.item())
    print(f"Aesthetic Score for {candidate.filename}: {candidate.aesthetic_score:.2f}")
    return candidate.aesthetic_score


def score_candidates(candidates: Sequence[ImageCandidate], resources: Optional[CuratorResources] = None):
    resources = resources or CuratorResources()
    print("Calculating BRISQUE scores...")
    for candidate in tqdm(candidates, desc="Analyse BRISQUE", unit="img"):
        get_brisque_score(candidate, resources)

    print("\nCalculating aesthetic scores...")
    for candidate in tqdm(candidates, desc="Analyse Aesthetic", unit="img"):
        predict_aesthetic_score(candidate, resources)

    return list(candidates)


def check_similarity_clip(candidate1: ImageCandidate, candidate2: ImageCandidate, resources: CuratorResources):
    with torch.no_grad():
        features1 = extract_clip_features(candidate1, resources)
        features2 = extract_clip_features(candidate2, resources)
        similarity = F.cosine_similarity(features1, features2).item()
    print(f"CLIP Similarity: {similarity * 100:.4f}")
    return similarity


def check_similarity_hash(candidate1: ImageCandidate, candidate2: ImageCandidate):
    hash1 = compute_phash(candidate1)
    hash2 = compute_phash(candidate2)
    distance = hash1 - hash2
    print(f"Hash Distance: {distance}")
    return distance


def pick_better_candidate(candidate1: ImageCandidate, candidate2: ImageCandidate):
    score1 = candidate1.brisque_score if candidate1.brisque_score is not None else float("inf")
    score2 = candidate2.brisque_score if candidate2.brisque_score is not None else float("inf")
    if score1 != score2:
        return candidate1 if score1 < score2 else candidate2

    aesthetic1 = candidate1.aesthetic_score if candidate1.aesthetic_score is not None else float("-inf")
    aesthetic2 = candidate2.aesthetic_score if candidate2.aesthetic_score is not None else float("-inf")
    return candidate1 if aesthetic1 >= aesthetic2 else candidate2


def deduplicate_candidates(
    candidates: Sequence[ImageCandidate],
    resources: Optional[CuratorResources] = None,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    min_candidates: int = 5,
):
    resources = resources or CuratorResources()

    by_hash: dict[imagehash.ImageHash, ImageCandidate] = {}
    deduplicated: list[ImageCandidate] = []
    for candidate in candidates:
        candidate_hash = compute_phash(candidate)
        original = by_hash.get(candidate_hash)
        if original is None:
            by_hash[candidate_hash] = candidate
            deduplicated.append(candidate)
        else:
            print(
                f"Duplicate found: {pretty_filename(candidate.filename)} "
                f"is a duplicate of {pretty_filename(original.filename)}"
            )

    filtered: list[ImageCandidate] = []
    removed = 0
    total = len(deduplicated)

    for candidate in deduplicated:
        similar_index = None
        for index, kept in enumerate(filtered):
            similarity = check_similarity_clip(candidate, kept, resources)
            if similarity > threshold:
                similar_index = index
                print(
                    f"Similar images: {pretty_filename(candidate.filename)} and "
                    f"{pretty_filename(kept.filename)} (Similarity: {similarity * 100:.4f})"
                )
                break

        if similar_index is None:
            filtered.append(candidate)
            continue

        if total - removed <= min_candidates:
            filtered.append(candidate)
            continue

        kept = filtered[similar_index]
        preferred = pick_better_candidate(candidate, kept)
        if preferred is candidate:
            print(
                f"Replacing {pretty_filename(kept.filename)} with {pretty_filename(candidate.filename)} "
                f"based on BRISQUE/aesthetic scores."
            )
            filtered[similar_index] = candidate
        else:
            print(
                f"Removing {pretty_filename(candidate.filename)} in favor of "
                f"{pretty_filename(kept.filename)}."
            )
        removed += 1

    return filtered


def get_combined_score(brisque_score: Optional[float], aesthetic_score: Optional[float]):
    if brisque_score is None or aesthetic_score is None:
        return None
    return 0.5 * (aesthetic_score * 10) + 0.5 * (100 - brisque_score)


def compose_scores(candidates: Sequence[ImageCandidate], min_candidates: int = 5):
    brisque_scores = {candidate.filename: candidate.brisque_score for candidate in candidates}
    sorted_by_brisque = sorted(
        (candidate for candidate in candidates if candidate.brisque_score is not None),
        key=lambda candidate: candidate.brisque_score,
    )

    if len(sorted_by_brisque) <= min_candidates:
        shortlisted = sorted_by_brisque
    else:
        under_threshold = [
            candidate
            for candidate in sorted_by_brisque
            if candidate.brisque_score is not None and candidate.brisque_score < SEUIL_REJET_BRISQUE
        ]
        shortlisted = under_threshold if len(under_threshold) >= min_candidates else sorted_by_brisque[:min_candidates]

    aesthetic_scores = {candidate.filename: candidate.aesthetic_score for candidate in shortlisted}
    sorted_by_aesthetic = sorted(
        (candidate for candidate in shortlisted if candidate.aesthetic_score is not None),
        key=lambda candidate: candidate.aesthetic_score,
    )

    if len(sorted_by_aesthetic) <= min_candidates:
        selected = sorted_by_aesthetic
    else:
        above_threshold = [
            candidate
            for candidate in sorted_by_aesthetic
            if candidate.aesthetic_score is not None and candidate.aesthetic_score > SEUIL_MINIMUM_LAION
        ]
        selected = above_threshold if len(above_threshold) >= min_candidates else sorted_by_aesthetic[-min_candidates:]

    final_scores = {}
    for candidate in selected:
        candidate.combined_score = get_combined_score(candidate.brisque_score, candidate.aesthetic_score)
        if candidate.combined_score is not None:
            final_scores[candidate.filename] = candidate.combined_score

    print("Classification completed.")
    return brisque_scores, aesthetic_scores, final_scores
