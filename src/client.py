import os
from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat



def get_client(temperature=0.1):
    return GigaChat(
        model="GigaChat-2",
        temperature=temperature,
        max_tokens=600,
    )
