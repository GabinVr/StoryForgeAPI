import os
import requests
from typing import Optional
import tempfile
from pathlib import Path
from dotenv import load_dotenv
import logging
import time

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)


class iTunesClient:
    def __init__(self):
        load_dotenv()
        self._last_itunes_call_at = None
        self._itunes_min_interval = 3.0  # Minimum interval between iTunes API
        logger.info("iTunesClient initialized.")

    
    def _get_itunes_preview_url(self, song_title: str, artist_name: str) -> Optional[str]:
        base_url = "https://itunes.apple.com/search"
        params = {
            "term": f"{artist_name} {song_title}",
            "entity": "song",
            "limit": 5
        }

        try:
            response = requests.get(base_url, params=params, timeout=20)
            response.raise_for_status()
            data = response.json()
            logger.info(f"Received response from iTunes API for '{artist_name} - {song_title}' with {len(data.get('results', []))} results.")
        except requests.exceptions.RequestException as exc:
            logger.error(f"[iTunes] Request failed for '{artist_name} - {song_title}': {exc}")
            return None
        results = data.get("results", [])
        expected_artist = artist_name.strip().casefold()
        for track in results:
            track_artist = str(track.get("artistName", "")).strip().casefold()
            if expected_artist in track_artist or track_artist in expected_artist:
                preview_url = track.get("previewUrl")
                if preview_url:
                    return preview_url
        logger.info(f"[iTunes] No exact match for '{artist_name} - {song_title}'")
        return None
    
    def _stream_preview_to_temp_file(self, preview_url: str, suffix: str = ".m4a") -> Path:
        with requests.get(preview_url, stream=True, timeout=30) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        temp_file.write(chunk)
                return Path(temp_file.name)
            
    def _throttle_itunes(self) -> None:
        """
        Itunes API has a strict rate limit of 20 requests per minute. 
        This method ensures that we do not exceed this limit 
        by introducing a delay between requests if necessary.
        """
        now = time.monotonic()
        if self._last_itunes_call_at is None:
            self._last_itunes_call_at = now
            return
        elapsed = now - self._last_itunes_call_at
        if elapsed < self._itunes_min_interval:
            time.sleep(self._itunes_min_interval - elapsed)
        self._last_itunes_call_at = time.monotonic()

    def get_audio(self, song_title: str, artist_name: str):
        """
        Fetches a preview audio for a given song title and artist name from the iTunes API.
        Parameters:
        - song_title (str): The title of the song to search for.
        - artist_name (str): The name of the artist to search for.
        Warnings:
        Make sure to delete the temporary file after using it to avoid cluttering the filesystem. 
        You can use os.remove(temp_file_path) to delete the file when you're done with it.
        """
        preview_url = self._get_itunes_preview_url(song_title, artist_name)
        if not preview_url:
            logger.warning(f"No preview URL found for '{artist_name} - {song_title}'")
            return None
        self._throttle_itunes()
        try:
            temp_file_path = self._stream_preview_to_temp_file(preview_url)
            logger.info(f"Successfully downloaded preview for '{artist_name} - {song_title}' to '{temp_file_path}'")
            return temp_file_path
        except requests.exceptions.RequestException as exc:
            logger.error(f"Failed to download preview for '{artist_name} - {song_title}': {exc}")
            return None


if __name__ == "__main__":
    # Test the iTunesClient with a sample song and artist 
    import subprocess

    itunes_client = iTunesClient()
    song_title = "Shape of You"
    artist_name = "Ed Sheeran"
    
    audio_process = subprocess.Popen(
                ["afplay", itunes_client.get_audio(song_title, artist_name)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    audio_process.wait()
    os.remove(audio_process.args[1])  # Clean up the temporary file after playing the audio
    