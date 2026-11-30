from src.gemini_agent import run_business_agent


question = (
    "Investigate the historical revenue anomalies. "
    "Retrieve recent records and explain the pattern."
)

answer = run_business_agent(question)

print("\nAGENT REPORT")
print("=" * 60)
print(answer)