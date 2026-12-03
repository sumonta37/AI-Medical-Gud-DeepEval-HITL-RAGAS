import os
import json
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from ragas import EvaluationDataset, SingleTurnSample
from ragas import evaluate

from ragas.llms import llm_factory

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

QUESTIONS_FILE = (
    BASE_DIR / "questions.json"
)


# ============================================================
# Environment
# ============================================================

load_dotenv(
    BASE_DIR.parent / ".env"
)

OLLAMA_API_KEY = os.getenv(
    "OLLAMA_API_KEY"
)

if not OLLAMA_API_KEY:
    raise ValueError(
        "OLLAMA_API_KEY is missing from .env"
    )


# ============================================================
# Ollama Cloud - OpenAI compatible client
# ============================================================

ollama_client = OpenAI(
    api_key=OLLAMA_API_KEY,
    base_url="https://ollama.com/v1"
)


# ============================================================
# RAGAS evaluator LLM
# ============================================================

evaluator_llm = llm_factory(
    "gpt-oss:120b",
    provider="openai",
    client=ollama_client,
    temperature=0
)


# ============================================================
# Load evaluation questions
# ============================================================

with open(
    QUESTIONS_FILE,
    "r",
    encoding="utf-8"
) as file:

    questions = json.load(file)


# ============================================================
# Import application RAG
# ============================================================

sys.path.insert(
    0,
    str(BASE_DIR.parent)
)

from rag_service import ask_medical_assistant


# ============================================================
# Execute RAG application
# ============================================================

def run_application(question):

    result = ask_medical_assistant(
        question
    )

    answer = result.get(
        "answer",
        ""
    )

    contexts = result.get(
        "retrieved_contexts",
        []
    )

    return answer, contexts


# ============================================================
# Build RAGAS dataset
# ============================================================

def build_dataset():

    samples = []

    for item in questions:

        question = item["question"]

        reference = item["reference"]

        print(
            "\n----------------------------------------"
        )

        print(
            "QUESTION:",
            question
        )

        answer, contexts = run_application(
            question
        )

        print(
            "ANSWER:",
            answer
        )

        print(
            "CONTEXTS:",
            len(contexts)
        )

        sample = SingleTurnSample(

            user_input=question,

            response=answer,

            retrieved_contexts=contexts,

            reference=reference
        )

        samples.append(sample)

    return EvaluationDataset(
        samples=samples
    )


# ============================================================
# Run RAGAS
# ============================================================

async def main():

    print(
        "\n============================================"
    )

    print(
        "RAGAS EVALUATION"
    )

    print(
        "============================================"
    )

    dataset = build_dataset()

    metrics = [

        Faithfulness(
            llm=evaluator_llm
        ),

        AnswerRelevancy(
            llm=evaluator_llm
        ),

        ContextPrecision(
            llm=evaluator_llm
        ),

        ContextRecall(
            llm=evaluator_llm
        )
    ]

    print(
        "\nRunning RAGAS metrics..."
    )

    results = evaluate(

        dataset=dataset,

        metrics=metrics
    )

    print(
        "\n============================================"
    )

    print(
        "RAGAS RESULTS"
    )

    print(
        "============================================"
    )

    print(results)

    output_file = (
        BASE_DIR
        / "ragas_results.csv"
    )

    results.to_pandas().to_csv(
        output_file,
        index=False
    )

    print(
        "\nResults saved to:"
    )

    print(
        output_file
    )


if __name__ == "__main__":

    asyncio.run(main())