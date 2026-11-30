from abc import ABC, abstractmethod

from src.providers.response import LLMResponse


class BaseLLMProvider(ABC):

    def __init__(self, model_name: str):
        self.model_name = model_name

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass

    @abstractmethod
    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None = None
    ) -> LLMResponse:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass