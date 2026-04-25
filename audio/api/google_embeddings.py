from google import genai
from google.genai import types
import os
from abc import ABC, abstractmethod
from typing import Optional, List
from pathlib import Path
from dotenv import load_dotenv
import logging


logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

# ## Multimodal embeddings
#
# `gemini-embedding-2-preview` supports the following formats:
# - Text   Supports up to 8,192 tokens.
# - Image  Maximum of 6 images per request. Supported formats: PNG, JPEG.
# - PDF    Maximum of 6 pages.
# - Audio  Maximum duration of 80 seconds. Supported formats: MP3, WAV.
# - Video  Maximum duration of 128 seconds. Supported formats: MP4, MOV.
#
# The overall maximum input tokens limit is 8192 tokens.


# ---------------------------------------------------------------------------
# Part abstractions  (ISP: each part type knows how to build itself)
# ---------------------------------------------------------------------------

class EmbeddingPart(ABC):
    """Abstract base for a single modality part inside an embedding request."""

    @abstractmethod
    def to_genai_part(self) -> types.Part:
        ...


class TextPart(EmbeddingPart):
    def __init__(self, text: str):
        self._text = text

    def to_genai_part(self) -> types.Part:
        return types.Part(text=self._text)


class ImagePart(EmbeddingPart):
    _MIME_TYPES = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }

    def __init__(self, image_path: str):
        suffix = Path(image_path).suffix.lower()
        if suffix not in self._MIME_TYPES:
            raise ValueError(
                f"Unsupported image format '{suffix}'. Supported: PNG, JPEG."
            )
        with open(image_path, "rb") as f:
            self._data = f.read()
        self._mime_type = self._MIME_TYPES[suffix]

    def to_genai_part(self) -> types.Part:
        return types.Part.from_bytes(data=self._data, mime_type=self._mime_type)


class AudioPart(EmbeddingPart):
    _MIME_TYPES = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
    }

    def __init__(self, audio_path: str):
        suffix = Path(audio_path).suffix.lower()
        if suffix not in self._MIME_TYPES:
            raise ValueError(
                f"Unsupported audio format '{suffix}'. Supported: MP3, WAV."
            )
        with open(audio_path, "rb") as f:
            self._data = f.read()
        self._mime_type = self._MIME_TYPES[suffix]

    def to_genai_part(self) -> types.Part:
        return types.Part.from_bytes(data=self._data, mime_type=self._mime_type)


class VideoPart(EmbeddingPart):
    _MIME_TYPES = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
    }

    def __init__(self, video_path: str):
        suffix = Path(video_path).suffix.lower()
        if suffix not in self._MIME_TYPES:
            raise ValueError(
                f"Unsupported video format '{suffix}'. Supported: MP4, MOV."
            )
        with open(video_path, "rb") as f:
            self._data = f.read()
        self._mime_type = self._MIME_TYPES[suffix]

    def to_genai_part(self) -> types.Part:
        return types.Part.from_bytes(data=self._data, mime_type=self._mime_type)


# ---------------------------------------------------------------------------
# Builder  (aggregates parts, executes one aggregated request)
# ---------------------------------------------------------------------------

class EmbeddingRequestBuilder:
    """
    Fluent builder for multimodal embedding requests.

    Combines any number of text, image, audio, and video parts into a single
    aggregated embedding (one embedding vector for the whole content).

    Usage::

        embeddings = (
            client.build_request()
            .add_text("An image of a jetpack")
            .add_image("jetpack.png")
            .embed()
        )
        for e in embeddings:
            print(e.values)
    """

    def __init__(self, client: "GoogleEmbeddingsClient"):
        self._client = client
        self._parts: List[EmbeddingPart] = []

    def add_text(self, text: str) -> "EmbeddingRequestBuilder":
        self._parts.append(TextPart(text))
        return self

    def add_image(self, image_path: str) -> "EmbeddingRequestBuilder":
        self._parts.append(ImagePart(image_path))
        return self

    def add_audio(self, audio_path: str) -> "EmbeddingRequestBuilder":
        self._parts.append(AudioPart(audio_path))
        return self

    def add_video(self, video_path: str) -> "EmbeddingRequestBuilder":
        self._parts.append(VideoPart(video_path))
        return self

    def add_part(self, part: EmbeddingPart) -> "EmbeddingRequestBuilder":
        """Escape hatch for custom EmbeddingPart implementations (OCP)."""
        self._parts.append(part)
        return self

    def embed(self) -> Optional[list]:
        if not self._parts:
            raise ValueError("No parts added to the embedding request.")
        return self._client._execute(self._parts)


# ---------------------------------------------------------------------------
# Client  (SRP: owns the API connection; delegates composition to the builder)
# ---------------------------------------------------------------------------

class GoogleEmbeddingsClient:
    """
    Client for Google's GenAI multimodal embedding API.

    Use :meth:`build_request` to compose aggregated multimodal embeddings,
    or the convenience helpers for single-modality requests.
    """

    def __init__(
        self,
        google_api_key: str = None,
        model_id: str = "gemini-embedding-2-preview",
    ):
        load_dotenv()
        self.api_key = google_api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            logger.error(
                "Google API key must be provided either as a parameter or in the .env file."
            )
            raise ValueError("Google API key is required.")
        try:
            self.client = genai.Client(api_key=self.api_key)
            self.model_id = model_id or os.getenv(
                "MODEL_ID", "gemini-embedding-2-preview"
            )
            logger.info("GoogleEmbeddingsClient initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize GoogleEmbeddingsClient: {e}")
            raise

    # ------------------------------------------------------------------
    # Primary API: builder entry-point
    # ------------------------------------------------------------------

    def build_request(self) -> EmbeddingRequestBuilder:
        """Return a builder for composing a multimodal embedding request."""
        return EmbeddingRequestBuilder(self)

    # ------------------------------------------------------------------
    # Internal: single API call (used by the builder)
    # ------------------------------------------------------------------

    def _execute(self, parts: List[EmbeddingPart]) -> Optional[list]:
        """Send the assembled parts to the API and return the embeddings list."""
        try:
            genai_parts = [p.to_genai_part() for p in parts]
            response = self.client.models.embed_content(
                model=self.model_id,
                contents=[types.Content(parts=genai_parts)],
            )
            logger.info(
                f"Successfully generated embedding for {len(parts)} part(s)."
            )
            return response.embeddings
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return None

    # ------------------------------------------------------------------
    # Convenience helpers (single-modality shortcuts via the builder)
    # ------------------------------------------------------------------

    def get_text_embedding(self, text: str) -> Optional[list]:
        return self.build_request().add_text(text).embed()

    def get_image_embedding(self, image_path: str) -> Optional[list]:
        return self.build_request().add_image(image_path).embed()

    def get_audio_embedding(self, audio_path: str) -> Optional[list]:
        return self.build_request().add_audio(audio_path).embed()

    def get_video_embedding(self, video_path: str) -> Optional[list]:
        return self.build_request().add_video(video_path).embed()


if __name__ == "__main__":
    # Test the GoogleEmbeddingsClient with a sample text and image
    client = GoogleEmbeddingsClient()
    embeddings = (
        client.build_request()
        .add_text("An image of a jetpack")
        .add_image("/Users/gabinvrillault/Documents/Ensicaen/3A/COURS/8INF934-AtelierPratiqueIA1/StoryForgeAPI/audio/data/jetpack.png")
        .embed()
    )
    if embeddings:
        for i, e in enumerate(embeddings):
            print(f"Embedding {i}: {e.values[:5]}...")  # Print first 5 values for brevity
    else:
        logger.error("No embeddings returned from the API.")