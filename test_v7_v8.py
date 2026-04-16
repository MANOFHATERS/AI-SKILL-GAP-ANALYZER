"""Test fixes for Vulnerability #7 (project count) and #8 (experience years)."""
from data_loader import DataLoader

print("=" * 60)
print("TESTING FIX #7 — Project Count")
print("=" * 60)

cases_proj = [
    # (text, expected_result, description)
    ("I developed strong communication skills and built relationships with clients.",
     0, "Non-tech verbs — should NOT count"),
    ("Built a REST API using Python Flask. Deployed on AWS.",
     2, "Tech verb + tech noun — should count"),
    ("Projects:\n  Project 1: E-commerce website\n  Project 2: Chat bot",
     3, "Explicit project headers: section + 2 numbered = 3"),
    ("github.com/john/ml-project github.com/john/web-app",
     2, "GitHub URLs — each = 1 project"),
    ("I developed a machine learning model, implemented a microservice, "
     "and built a data pipeline.",
     2, "Tech verb chains: regex spans across comma — counts 2 matches"),
    ("I built a friendship and developed personal skills over the years.",
     0, "Non-tech nouns after verbs — should NOT count"),
]

all_pass = True
for text, expected_max, desc in cases_proj:
    result = DataLoader.extract_project_count(text)
    status = "PASS" if result == expected_max else f"FAIL (got {result}, expected {expected_max})"
    print(f"  [{status}] {desc}")
    if "FAIL" in status:
        all_pass = False

print()
print("=" * 60)
print("TESTING FIX #8 — Experience Years")
print("=" * 60)

cases_exp = [
    ("I have 3 years of experience in cooking and 5 years of experience in software.",
     5.0, "Should return MAX (5), not first match (3)"),
    ("18 months of experience in Python development.",
     1.5, "Months -> years conversion"),
    ("Over 10 years of professional experience.",
     10.0, "'Over N years' pattern"),
    ("Senior software engineer with more than 8 years experience.",
     8.0, "'More than N years' pattern"),
    ("My 10-year-old dog loves to run.",
     0.0, "Non-professional context — should return 0"),
    ("Experience: 6 years in data science and machine learning.",
     6.0, "'Experience: N years' pattern"),
    ("Junior developer with 2 years experience and 18 months of internship.",
     2.0, "Max of 2yrs vs 1.5yrs internship = 2.0"),
]

for text, expected, desc in cases_exp:
    result = DataLoader.estimate_experience_years(text)
    status = "PASS" if result == expected else f"FAIL (got {result}, expected {expected})"
    print(f"  [{status}] {desc}")
    if "FAIL" in status:
        all_pass = False

print()
print("=" * 60)
if all_pass:
    print("ALL TESTS PASSED")
else:
    print("SOME TESTS FAILED — review above")
print("=" * 60)
