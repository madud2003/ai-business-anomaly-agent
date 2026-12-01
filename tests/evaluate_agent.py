import time

from src.gemini_agent import run_business_agent


EVALUATION_CASES = [
    {
        "question": "What is the average revenue?",
        "expected_behavior": "Retrieves revenue statistics."
    },
    {
        "question": "What are recent revenue anomalies?",
        "expected_behavior": "Retrieves recent revenue anomaly history."
    },
    {
        "question": "Which alerts are unresolved?",
        "expected_behavior": "Retrieves active unresolved alerts."
    },
    {
        "question": "What is the maximum traffic?",
        "expected_behavior": "Retrieves traffic statistics, including the maximum."
    },
    {
        "question": "Show recent refund anomalies.",
        "expected_behavior": "Retrieves recent refund anomaly history."
    },
]


def get_manual_evaluation():

    while True:

        evaluation = input(
            "Manual evaluation: [p]ass, [f]ail, [s]kip: "
        ).strip().lower()

        if evaluation in {"p", "f", "s"}:
            return {
                "p": "Pass",
                "f": "Fail",
                "s": "Skipped"
            }[evaluation]

        print("Enter p, f, or s.")


def evaluate_agent():

    results = []

    for case in EVALUATION_CASES:

        print("\n" + "=" * 60)

        print("QUESTION:", case["question"])
        print("EXPECTED BEHAVIOR:", case["expected_behavior"])

        start_time = time.perf_counter()

        try:

            answer = run_business_agent(
                case["question"]
            )

        except Exception as error:

            elapsed = (
                time.perf_counter() - start_time
            )

            print("\nERROR:", error)

            results.append({
                "question": case["question"],
                "answer": str(error),
                "execution_time": round(
                    elapsed, 2
                ),
                "status": "Failed",
                "manual_evaluation": "Not evaluated"
            })

            continue

        elapsed = time.perf_counter() - start_time

        print("\nANSWER:")
        print(answer)

        print(
            f"\nExecution time: "
            f"{elapsed:.2f} seconds"
        )

        manual_evaluation = get_manual_evaluation()

        results.append({
            "question": case["question"],
            "answer": answer,
            "execution_time": round(elapsed, 2),
            "status": "Success",
            "manual_evaluation": manual_evaluation
        })

    print("\n" + "=" * 60)

    print("EVALUATION SUMMARY")

    for result in results:

        print(
            f"{result['status']} | "
            f"{result['manual_evaluation']} | "
            f"{result['execution_time']} seconds | "
            f"{result['question']}"
        )


if __name__ == "__main__":

    evaluate_agent()