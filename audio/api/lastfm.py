import pylast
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

class LastFMClient:
    def __init__(self, pylast_username, 
                 pylast_password_hash, 
                 pylast_api_key, 
                 pylast_api_secret):
        load_dotenv()
        self.username = pylast_username if pylast_username else os.getenv("PYLAST_USERNAME")
        self.password_hash = pylast_password_hash if pylast_password_hash else os.getenv("PYLAST_PASSWORD_HASH")
        self.api_key = pylast_api_key if pylast_api_key else os.getenv("PYLAST_API_KEY")
        self.api_secret = pylast_api_secret if pylast_api_secret else os.getenv("PYLAST_API_SECRET")
        try:
            self.network = pylast.LastFMNetwork(api_key=self.api_key, api_secret=self.api_secret,
                                      username=self.username, password_hash=self.password_hash)
        except Exception as e:
            logger.error(f"Failed to initialize LastFMNetwork: {e}")
            raise

    def get_top_tracks(self, limit: int = 25):
        """
        Fetches the trending top tracks from Last.fm. The limit parameter specifies how many top tracks to retrieve (default is 25).
        Parameters:
        - limit (int): The number of top tracks to fetch (default is 25).
        Returns:
        - A list of top tracks from Last.fm, each containing details such as track name, artist, and play count.
        """
        logger.info(f"Fetching top {limit} tracks from Last.fm...")
        return self.network.get_top_tracks(limit=limit)

    def get_user_top_tracks(self, limit: int = 25):
        """
        Fetches the top tracks for the authenticated user from Last.fm. The limit parameter specifies how many top tracks to retrieve (default is 25).
        Parameters:
        - limit (int): The number of top tracks to fetch for the user (default is 25).
        Returns:
        - A list of top tracks for the authenticated user from Last.fm, each containing details such as track name, artist, and play count.
        """
        logger.info(f"Fetching top {limit} tracks for user '{self.username}' from Last.fm...")
        user = self.network.get_user(self.username)
        return user.get_top_tracks(limit=limit)
    
    
	
