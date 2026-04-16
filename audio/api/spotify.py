import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import os
from pathlib import Path
from dotenv import load_dotenv
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)


class SpotifyClient:
    def __init__(self, spotify_client_id, spotify_client_secret):
        load_dotenv()
        self.client_id = spotify_client_id if spotify_client_id else os.getenv("SPOTIFY_CLIENT_ID")
        self.client_secret = spotify_client_secret if spotify_client_secret else os.getenv("SPOTIFY_CLIENT_SECRET")
        if not self.client_id or not self.client_secret:
            logger.error("Spotify client ID and secret must be provided either as parameters or in the .env file.")
            raise ValueError("Spotify client ID and secret are required.")
        
        try:
            self.client_credentials_manager = SpotifyClientCredentials(client_id=self.client_id, client_secret=self.client_secret)
            self.sp = spotipy.Spotify(client_credentials_manager=self.client_credentials_manager)
        except Exception as e:
            logger.error(f"Failed to initialize Spotify client: {e}")
            raise
    
    def get_top_tracks(self, limit: int = 25):
        """
        Fetches the trending top tracks from Spotify. The limit parameter specifies how many top tracks to retrieve (default is 25).
        Parameters:
        - limit (int): The number of top tracks to fetch (default is 25).
        Returns:
        - A list of top tracks from Spotify, each containing details such as track name, artist, and popularity.
        """
        logger.info(f"Fetching top {limit} tracks from Spotify...")
        results = self.sp.search(q='year:2024', type='track', limit=limit)
        return results['tracks']['items']

    def get_user_top_tracks(self):
        raise NotImplementedError("The current implementation does not support fetching user-specific top tracks from Spotify.")
