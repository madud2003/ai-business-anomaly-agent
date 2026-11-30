from src.providers.provider_monitor import ProviderMonitor


def test_provider_monitor():

    monitor = ProviderMonitor(
        window_size=3,
        cooldown_seconds=60
    )

    monitor.register("nvidia")
    monitor.register("gemini")

    # Record successful requests
    monitor.record_success("nvidia", 0.8)
    monitor.record_success("nvidia", 1.2)
    monitor.record_success("nvidia", 1.0)

    monitor.record_success("gemini", 2.5)

    # Check latency
    nvidia_latency = monitor.get_average_latency("nvidia")

    print("NVIDIA average latency:", nvidia_latency)

    assert round(nvidia_latency, 2) == 1.0

    # Check eligibility
    assert monitor.is_eligible("nvidia")
    assert monitor.is_eligible("gemini")

    # Record three failures
    monitor.record_failure("nvidia")
    monitor.record_failure("nvidia")
    monitor.record_failure("nvidia")

    # NVIDIA should now be in cooldown
    assert not monitor.is_eligible("nvidia")

    print("NVIDIA:", monitor.get_status("nvidia"))
    print("Gemini:", monitor.get_status("gemini"))

    print("\nAll tests passed!")


if __name__ == "__main__":
    test_provider_monitor()