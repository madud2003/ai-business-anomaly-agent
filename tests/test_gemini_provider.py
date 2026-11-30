from src.providers.gemini_provider import GeminiProvider


def test_gemini_provider():

    provider = GeminiProvider()

    assert provider.provider_name == "gemini"
    assert provider.model_name != ""
    assert callable(provider.generate)
    assert callable(provider.is_available)

    print("Gemini provider structure test passed.")
    print("Provider:", provider.provider_name)
    print("Model:", provider.model_name)


if __name__ == "__main__":
    test_gemini_provider()