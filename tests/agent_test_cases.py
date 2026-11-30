TEST_CASES = [

    {
        "id": 1,
        "question": "What is the average revenue?",
        "expected_tool": "get_metric_summary",
        "expected_metric": "revenue"
    },

    {
        "id": 2,
        "question": "Show recent revenue anomalies.",
        "expected_tool": "get_anomaly_history",
        "expected_metric": "revenue"
    },

    {
        "id": 3,
        "question": "Which alerts are unresolved?",
        "expected_tool": "get_active_alerts",
        "expected_metric": None
    },

    {
        "id": 4,
        "question": "What is the maximum traffic?",
        "expected_tool": "get_metric_summary",
        "expected_metric": "traffic"
    },

    {
        "id": 5,
        "question": "Show recent refund anomalies.",
        "expected_tool": "get_anomaly_history",
        "expected_metric": "refunds"
    }
]