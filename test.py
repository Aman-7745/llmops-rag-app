#PYTHONPATH=src .venv/bin/python - <<'PY'
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(".env")

from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import OpenAIModel

dataset_path = Path("data/evaluation/eval_dataset/evaluation_dataset_final.json")
cases = json.loads(dataset_path.read_text())
case = cases[0]

test_case = LLMTestCase(
    input=case["input"],
    actual_output=case["actual_output"],
    retrieval_context=case["retrieval_context"],
)

judge = OpenAIModel(
    model="gpt-5.4-mini",
   # generation_kwargs={"max_completion_tokens": 4096},
)

metric = FaithfulnessMetric(
    model=judge,
    truths_extraction_limit=5,
    verbose_mode=True,
)

score = metric.measure(test_case)

print(f"Faithfulness score: {score:.2f}")
print(metric.reason or "")
