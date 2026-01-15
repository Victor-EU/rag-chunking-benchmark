"""RAGAS-based evaluation for RAG benchmark."""

from __future__ import annotations

from typing import List, Tuple

import structlog
from openai import OpenAI
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.models import Question, EvaluationMetrics

logger = structlog.get_logger()

# OpenAI LLM pricing (per 1M tokens)
LLM_COSTS = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
}


class Evaluator:
    """
    RAGAS-based evaluator for RAG systems.

    Computes faithfulness, answer relevancy, context precision, and context recall.
    Uses an LLM judge for evaluation.
    """

    def __init__(self, llm_model: str = "gpt-4o-mini", embedding_model: str = "text-embedding-3-small"):
        """
        Args:
            llm_model: OpenAI model for evaluation judgments.
            embedding_model: Embedding model for answer relevancy.
        """
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.total_input_tokens = 0
        self.total_output_tokens = 0

        # Initialize RAGAS with LangChain wrappers
        self.llm = LangchainLLMWrapper(ChatOpenAI(model=llm_model))
        self.embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=embedding_model))

    def generate_answer(self, question: str, context: list[str]) -> tuple[str, int, int]:
        """
        Generate an answer using the LLM given retrieved context.

        Args:
            question: The question to answer.
            context: List of retrieved context strings.

        Returns:
            Tuple of (answer, input_tokens, output_tokens).
        """
        client = OpenAI()
        context_text = "\n\n".join(context)

        response = client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the question based only on the provided context. "
                        "If the context doesn't contain the answer, say so clearly."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_text}\n\nQuestion: {question}",
                },
            ],
            max_tokens=500,
        )

        answer = response.choices[0].message.content or ""
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        return answer, input_tokens, output_tokens

    def evaluate_single(
        self,
        question: Question,
        retrieved_context: list[str],
        generated_answer: str,
    ) -> EvaluationMetrics:
        """
        Evaluate a single question-answer pair.

        Args:
            question: The test question with ground truth.
            retrieved_context: List of retrieved context strings.
            generated_answer: The generated answer.

        Returns:
            EvaluationMetrics with all RAGAS scores.
        """
        # Create dataset for RAGAS
        data = {
            "question": [question.question],
            "answer": [generated_answer],
            "contexts": [retrieved_context],
            "ground_truth": [question.ground_truth],
        }
        dataset = Dataset.from_dict(data)

        # Run RAGAS evaluation
        try:
            result = evaluate(
                dataset,
                metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                llm=self.llm,
                embeddings=self.embeddings,
            )

            # RAGAS returns lists even for single-item datasets; extract first element
            def get_score(key: str) -> float:
                val = result[key]
                if isinstance(val, list):
                    return float(val[0]) if val else 0.0
                return float(val) if val is not None else 0.0

            return EvaluationMetrics(
                faithfulness=get_score("faithfulness"),
                answer_relevancy=get_score("answer_relevancy"),
                context_precision=get_score("context_precision"),
                context_recall=get_score("context_recall"),
            )
        except Exception as e:
            logger.warning("ragas_evaluation_failed", error=str(e))
            # Return zeros on failure rather than crashing
            return EvaluationMetrics(
                faithfulness=0.0,
                answer_relevancy=0.0,
                context_precision=0.0,
                context_recall=0.0,
            )

    def evaluate_batch(
        self,
        questions: list[Question],
        contexts: list[list[str]],
        answers: list[str],
    ) -> list[EvaluationMetrics]:
        """
        Evaluate a batch of question-answer pairs.

        Args:
            questions: List of test questions.
            contexts: List of context lists (one per question).
            answers: List of generated answers.

        Returns:
            List of EvaluationMetrics.
        """
        if not (len(questions) == len(contexts) == len(answers)):
            raise ValueError("Questions, contexts, and answers must have same length")

        logger.info("evaluating_batch", count=len(questions))

        # Create batch dataset
        data = {
            "question": [q.question for q in questions],
            "answer": answers,
            "contexts": contexts,
            "ground_truth": [q.ground_truth for q in questions],
        }
        dataset = Dataset.from_dict(data)

        try:
            result = evaluate(
                dataset,
                metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                llm=self.llm,
                embeddings=self.embeddings,
            )

            # Extract per-question metrics from result dataframe
            df = result.to_pandas()
            metrics_list = []
            for _, row in df.iterrows():
                metrics_list.append(
                    EvaluationMetrics(
                        faithfulness=row.get("faithfulness", 0.0),
                        answer_relevancy=row.get("answer_relevancy", 0.0),
                        context_precision=row.get("context_precision", 0.0),
                        context_recall=row.get("context_recall", 0.0),
                    )
                )
            return metrics_list

        except Exception as e:
            logger.error("batch_evaluation_failed", error=str(e))
            return [
                EvaluationMetrics(
                    faithfulness=0.0,
                    answer_relevancy=0.0,
                    context_precision=0.0,
                    context_recall=0.0,
                )
                for _ in questions
            ]

    def get_llm_cost(self) -> float:
        """Calculate total LLM cost in USD."""
        costs = LLM_COSTS.get(self.llm_model, {"input": 0.15, "output": 0.60})
        input_cost = (self.total_input_tokens / 1_000_000) * costs["input"]
        output_cost = (self.total_output_tokens / 1_000_000) * costs["output"]
        return input_cost + output_cost

    def reset_token_counter(self) -> None:
        """Reset token usage counters."""
        self.total_input_tokens = 0
        self.total_output_tokens = 0
