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
    monitor.register("backup")

    nvidia = DummyProvider("nvidia")
    backup = DummyProvider("backup")

    providers = {
        "nvidia": nvidia,
        "backup": backup
    }

    router = ProviderRouter(
        providers=providers,
        monitor=monitor
    )

    # Record performance
    monitor.record_success("nvidia", 0.8)
    monitor.record_success("backup", 2.0)

    # NVIDIA should be selected
    selected = router.select_provider()

    assert selected.name == "nvidia"

    print("Selected:", selected.name)

    # Put NVIDIA into cooldown
    monitor.record_failure("nvidia")
    monitor.record_failure("nvidia")
    monitor.record_failure("nvidia")

    # Backup should now be selected
    selected = router.select_provider()

    assert selected.name == "backup"

    print("Selected after cooldown:", selected.name)

    # Put Backup into cooldown too
    monitor.record_failure("backup")
    monitor.record_failure("backup")
    monitor.record_failure("backup")

    # No eligible providers
    selected = router.select_provider()

    assert selected is None

    print("Selected when all providers fail:", selected)

    print("\nAll router tests passed!")


if __name__ == "__main__":
    test_provider_router()
    