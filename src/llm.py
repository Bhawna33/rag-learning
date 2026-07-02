import os

from dotenv import load_dotenv
from google import genai

class LLMClient:
    def __init__(self):
        load_dotenv()

        api_key = os.getenv("GOOGLE_API_KEY")

        if api_key is None:
            raise ValueError("GOOGLE_API_KEY NOT FOUND!")
        
        self.client = genai.Client(api_key=api_key)

    def generate_response(self, prompt):
        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text
        