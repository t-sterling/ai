import os

from dotenv import load_dotenv
from openai import OpenAI

if __name__ == "__main__":

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello how are you?"},
        ],
    )

    print(response.choices[0].message.content)
