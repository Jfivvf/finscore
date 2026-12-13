import os
from contextvars import ContextVar

from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat

load_dotenv()

# Ключ конкретного пользователя (вводится в интерфейсе). ContextVar, а не глобальная переменная:
# на сервере Streamlit одновременно работают разные пользователи, ключи не должны смешиваться.
_credentials: ContextVar[str | None] = ContextVar("gigachat_credentials", default=None)
_scope: ContextVar[str | None] = ContextVar("gigachat_scope", default=None)


def set_credentials(key: str | None, scope: str | None = None) -> None:
    _credentials.set(key.strip() if key else None)
    _scope.set(scope)


def get_client(temperature=0.1):
    key = _credentials.get() or os.getenv("AUTH_KEY")  # env остаётся только как запасной вариант для разработки
    if not key:
        raise RuntimeError("Не задан ключ GigaChat: введите его в боковой панели или в AUTH_KEY.")
    return GigaChat(
        credentials=key,
        model="GigaChat-2",
        scope=_scope.get() or os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        # ca_bundle_file=os.getenv("CERTIFI_PATH"),
        verify_ssl_certs=os.getenv("GIGACHAT_VERIFY_SSL", "false").lower() == "true",
        temperature=temperature,
        max_tokens=600,
    )
