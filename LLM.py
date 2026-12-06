import os
from dotenv import load_dotenv
from google import genai


load_dotenv()


client = genai.Client()

model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


response = client.models.generate_content(
    model=model_name, contents=""
)
print(response.text)