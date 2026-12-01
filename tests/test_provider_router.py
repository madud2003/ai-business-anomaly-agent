from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter


class DummyProvider:

    def __init__(self, name):
        self.name = name


def test_provider_router():

    monitor = ProviderMonitor(
        window_size=10,
        cooldown_seconds=60
    )

    # Register providers
    monitor.register("nvidia")
    monitor.register("gemini")

    nvidia = DummyProvider("nvidia")
    gemini = DummyProvider("gemini")

    providers = {
        "nvidia": nvidia,
        "gemini": gemini
    }

    router = ProviderRouter(
        providers=providers,
        monitor=monitor
    )

    # Record performance
    monitor.record_success("nvidia", 0.8)
    monitor.record_success("gemini", 2.0)

    # NVIDIA should be selected
    selected = router.select_provider()

    assert selected.name == "nvidia"

    print("Selected:", selected.name)

    # Put NVIDIA into cooldown
    monitor.record_failure("nvidia")
    monitor.record_failure("nvidia")
    monitor.record_failure("nvidia")

    # Gemini should now be selected
    selected = router.select_provider()

    assert selected.name == "gemini"

    print("Selected after cooldown:", selected.name)

    # Put Gemini into cooldown too
    monitor.record_failure("gemini")
    monitor.record_failure("gemini")
    monitor.record_failure("gemini")

    # No eligible providers
    selected = router.select_provider()

    assert selected is None

    print("Selected when all providers fail:", selected)

    print("\nAll router tests passed!")


if __name__ == "__main__":
    test_provider_router()
    