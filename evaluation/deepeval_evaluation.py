import os
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from deepeval import evaluate
from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = (
    BASE_DIR
    / "evaluation"
    / "questions.json"
)


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv(
    BASE_DIR / ".env",
    override=True
)


OLLAMA_API_KEY = os.getenv(
    "OLLAMA_API_KEY"
)


if not OLLAMA_API_KEY:

    raise ValueError(
        "OLLAMA_API_KEY is missing from .env"
    )


# ============================================================
# OLLAMA CLOUD CLIENT
# ============================================================

print(
    "Initializing Ollama Cloud evaluator..."
)


ollama_client = OpenAI(

    api_key=OLLAMA_API_KEY,

    base_url="https://ollama.com/v1"
)


# ============================================================
# DEEPEVAL CUSTOM LLM
# ============================================================
#
# DeepEval's metrics need an evaluator/judge LLM.
#
# We use Ollama Cloud instead of OpenAI.
#
# ============================================================

from deepeval.models.base_model import DeepEvalBaseLLM


class OllamaCloudModel(
    DeepEvalBaseLLM
):

    def __init__(
        self,
        model_name="gpt-oss:120b"
    ):

        self.model_name = model_name

        self.client = OpenAI(

            api_key=OLLAMA_API_KEY,

            base_url="https://ollama.com/v1"
        )


    def load_model(self):

        return self.client


    def generate(
        self,
        prompt: str
    ):

        response = (
            self.client
            .chat
            .completions
            .create(

                model=self.model_name,

                messages=[

                    {
                        "role": "user",
                        "content": prompt
                    }

                ],

                temperature=0
            )
        )


        return (
            response
            .choices[0]
            .message
            .content
        )


    async def a_generate(
        self,
        prompt: str
    ):

        # Simple synchronous implementation
        # exposed through async interface.

        return self.generate(
            prompt
        )


    def get_model_name(self):

        return self.model_name


# ============================================================
# CREATE EVALUATOR MODEL
# ============================================================

evaluator_model = OllamaCloudModel(
    model_name="gpt-oss:120b"
)


print(
    "DeepEval evaluator initialized."
)


# ============================================================
# LOAD QUESTIONS
# ============================================================

with open(
    QUESTIONS_FILE,
    "r",
    encoding="utf-8"
) as file:

    questions = json.load(file)


# ============================================================
# IMPORT APPLICATION RAG
# ============================================================

import sys

sys.path.insert(
    0,
    str(BASE_DIR)
)


from rag_service import (
    ask_medical_assistant
)


# ============================================================
# BUILD DEEPEVAL TEST CASES
# ============================================================

def build_test_cases():

    test_cases = []


    for item in questions:

        question = item[
            "question"
        ]


        reference = item.get(
            "reference",
            ""
        )


        print()
        print(
            "-" * 40
        )

        print(
            "QUESTION:",
            question
        )


        # ====================================================
        # RUN YOUR ACTUAL RAG APPLICATION
        # ====================================================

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


        print(
            "ANSWER:",
            answer
        )


        print(
            "CONTEXTS:",
            len(contexts)
        )


        # ====================================================
        # CREATE DEEPEVAL TEST CASE
        # ====================================================

        test_case = LLMTestCase(

            input=question,

            actual_output=answer,

            expected_output=reference,

            retrieval_context=contexts
        )


        test_cases.append(
            test_case
        )


    return test_cases


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "=" * 60
    )

    print(
        "DEEPEVAL RAG EVALUATION"
    )

    print(
        "=" * 60
    )


    # ========================================================
    # BUILD TEST CASES
    # ========================================================

    test_cases = (
        build_test_cases()
    )


    print()
    print(
        "=" * 60
    )

    print(
        "CREATING DEEPEVAL METRICS"
    )

    print(
        "=" * 60
    )


    # ========================================================
    # METRICS
    # ========================================================

    faithfulness = (
        FaithfulnessMetric(

            threshold=0.5,

            model=evaluator_model,

            include_reason=True
        )
    )


    answer_relevancy = (
        AnswerRelevancyMetric(

            threshold=0.5,

            model=evaluator_model,

            include_reason=True
        )
    )


    contextual_relevancy = (
        ContextualRelevancyMetric(

            threshold=0.5,

            model=evaluator_model,

            include_reason=True
        )
    )


    contextual_precision = (
        ContextualPrecisionMetric(

            threshold=0.5,

            model=evaluator_model,

            include_reason=True
        )
    )


    contextual_recall = (
        ContextualRecallMetric(

            threshold=0.5,

            model=evaluator_model,

            include_reason=True
        )
    )


    metrics = [

        faithfulness,

        answer_relevancy,

        contextual_relevancy,

        contextual_precision,

        contextual_recall

    ]


    # ========================================================
    # RUN EVALUATION
    # ========================================================

    print()
    print(
        "=" * 60
    )

    print(
        "RUNNING DEEPEVAL"
    )

    print(
        "=" * 60
    )


    results = evaluate(

        test_cases=test_cases,

        metrics=metrics
    )


    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print(
        "=" * 60
    )

    print(
        "DEEPEVAL RESULTS"
    )

    print(
        "=" * 60
    )


    print(
        results
    )


    print()
    print(
        "Evaluation completed."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()