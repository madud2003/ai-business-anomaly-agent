from src.providers.nvidia_provider import NVIDIAProvider


def test_nvidia_provider():

    provider = NVIDIAProvider()

    assert provider.provider_name == "nvidia"
    assert provider.model_name
    assert callable(provider.generate)
    assert callable(provider.is_available)

    print("NVIDIA provider structure test passed.")
    print("Provider:", provider.provider_name)
    print("Model:", provider.model_name)


if __name__ == "__main__":
    test_nvidia_provider()