import os
from typing import Optional
from dotenv import load_dotenv
import logging
import chromadb

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)


class ChromaDBClient:
    """
    ChromaDB client for storing and querying song embeddings.

    Implements the ProcessedTracksRepository protocol (has / save) used by
    the weekly batch job, and exposes similarity-search methods for user
    taste building.

    Metadata is schemaless — new fields (genre, mood_tags, lyrics …) can be
    added to future inserts without migrating existing records.
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        collection_name: Optional[str] = None,
    ):
        load_dotenv()
        self._host = host or os.getenv("CHROMADB_HOST", "localhost")
        self._port = int(port or os.getenv("CHROMADB_PORT", "8000"))
        self._collection_name = collection_name or os.getenv(
            "CHROMADB_COLLECTION", "audio_tracks"
        )

        try:
            self._client = chromadb.HttpClient(host=self._host, port=self._port)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "ChromaDBClient initialized (host=%s, port=%s, collection=%s)",
                self._host,
                self._port,
                self._collection_name,
            )
        except Exception as e:
            logger.error("Failed to initialize ChromaDBClient: %s", e)
            raise

    # ------------------------------------------------------------------
    # ProcessedTracksRepository protocol
    # ------------------------------------------------------------------

    def has(self, track_key: str) -> bool:
        result = self._collection.get(ids=[track_key])
        return len(result["ids"]) > 0

    def save(self, track) -> None:
        """Persist a ProcessedTrack. Uses upsert for idempotency."""
        self._collection.upsert(
            ids=[track.key],
            embeddings=[track.features],
            metadatas=[
                {
                    "title": track.title,
                    "artist": track.artist,
                    "source": track.source,
                }
            ],
            documents=[f"{track.artist} - {track.title}"],
        )
        logger.info("Saved track '%s' to ChromaDB", track.key)

    # ------------------------------------------------------------------
    # Query methods (for taste building & similarity search)
    # ------------------------------------------------------------------

    def query_by_embedding(
        self,
        embedding: list[float],
        n_results: int = 10,
        where: Optional[dict] = None,
    ) -> list[dict]:
        """
        Find the *n* nearest tracks to the given embedding vector.

        Returns a list of dicts with keys: key, title, artist, source, distance.
        Optional ``where`` filter (e.g. ``{"source": "spotify"}``).
        """
        kwargs = {
            "query_embeddings": [embedding],
            "n_results": n_results,
            "include": ["metadatas", "distances", "documents"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        tracks: list[dict] = []
        for i, track_id in enumerate(results["ids"][0]):
            tracks.append(
                {
                    "key": track_id,
                    "title": results["metadatas"][0][i]["title"],
                    "artist": results["metadatas"][0][i]["artist"],
                    "source": results["metadatas"][0][i]["source"],
                    "distance": results["distances"][0][i],
                }
            )
        return tracks

    def get_track(self, track_key: str) -> Optional[dict]:
        """Retrieve a single track by key, returning metadata + embedding."""
        result = self._collection.get(
            ids=[track_key],
            include=["metadatas", "embeddings", "documents"],
        )
        if not result["ids"]:
            return None
        return {
            "key": result["ids"][0],
            "title": result["metadatas"][0]["title"],
            "artist": result["metadatas"][0]["artist"],
            "source": result["metadatas"][0]["source"],
            "features": result["embeddings"][0],
        }

    def get_all_keys(self) -> list[str]:
        """Return all stored track keys."""
        result = self._collection.get(include=[])
        return result["ids"]

    def count(self) -> int:
        """Return total number of tracks in the collection."""
        return self._collection.count()
