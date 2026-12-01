from src.providers.base_provider import BaseLLMProvider
from src.providers.response import LLMResponse


class DummyProvider(BaseLLMProvider):

    @property
    def provider_name(self):
        return "dummy"

    def generate(self, messages, tools=None):
        return LLMResponse(
            content="Test response",
            provider=self.provider_name,
            model=self.model_name
        )

    def is_available(self):
        return True


def test_provider_interface():

    provider = DummyProvider("test-model")

    response = provider.generate(
        messages=[
            {"role": "user", "content": "Hello"}
        ]
    )

    assert provider.provider_name == "dummy"
    assert provider.is_available() is True
    assert response.content == "Test response"
    assert response.provider == "dummy"

    print("Provider interface test passed!")


if __name__ == "__main__":
    test_provider_interface()