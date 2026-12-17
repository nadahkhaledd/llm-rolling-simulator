import csv
from collections import Counter

buckets = Counter()
with open("/home/nada/AzureLLMInferenceTrace_conv_1week.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if not row["TIMESTAMP"].startswith("2024-05-14"):
            continue
        ctx = int(row["ContextTokens"])
        gen = int(row["GeneratedTokens"])
        if ctx < 2000 and gen < 200:
            if ctx < 100:
                label = "ctx<100"
            elif ctx < 500:
                label = "ctx_100-500"
            elif ctx < 1000:
                label = "ctx_500-1k"
            else:
                label = "ctx_1k-2k"
            buckets[label] += 1

for k, v in sorted(buckets.items()):
    print(f"{k:>15}: {v:>10,}")
print(f"{'TOTAL':>15}: {sum(buckets.values()):>10,}")