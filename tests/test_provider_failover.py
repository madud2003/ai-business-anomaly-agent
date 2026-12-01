from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter


class DummyResponse:

    def __init__(self, content, latency):
        self.content = content
        self.latency = latency
        self.provider = ""
        self.model = ""
        self.tool_calls = []


class DummyProvider:

    def __init__(self, name, should_fail=False):
        self.name = name
        self.should_fail = should_fail

    def generate(self, messages, tools=None):

        if self.should_fail:
            raise RuntimeError(
                f"{self.name} simulated failure"
            )

        return DummyResponse(
            content=f"Response from {self.name}",
            latency=0.5
        )


def test_failover():

    monitor = ProviderMonitor(
        window_size=10,
        cooldown_seconds=60
    )

    monitor.register("nvidia")
    monitor.register("backup")

    nvidia = DummyProvider(
        "nvidia",
        should_fail=True
    )

    backup = DummyProvider(
        "backup",
        should_fail=False
    )

    providers = {
        "nvidia": nvidia,
        "backup": backup
    }

    router = ProviderRouter(
        providers,
        monitor
    )

    messages = [
        {"role": "user", "content": "Test question"}
    ]

    result = router.execute_with_failover(
        messages=messages
    )

    assert result is not None
    assert result.content == "Response from backup"

    assert monitor.providers["nvidia"]["failure_count"] == 1

    assert monitor.providers["backup"]["failure_count"] == 0

    print("\nFailover successful!")
    print("Response:", result.content)


def test_all_providers_fail():

    monitor = ProviderMonitor(
        window_size=10,
        cooldown_seconds=60
    )

    monitor.register("nvidia")
    monitor.register("backup")

    providers = {
        "nvidia": DummyProvider("nvidia", True),
        "backup": DummyProvider("backup", True)
    }

    router = ProviderRouter(
        providers,
        monitor
    )

    result = router.execute_with_failover(
        messages=[
            {"role": "user", "content": "Test"}
        ]
    )

    assert isinstance(result, dict)
    assert result["error"] == "All LLM providers unavailable"

    print("\nGraceful failure!")
    print(result)


if __name__ == "__main__":
    test_failover()
    test_all_providers_fail()