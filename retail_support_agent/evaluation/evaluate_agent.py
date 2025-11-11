"""
RAGAS Evaluation for Retail Support Agent
Evaluates the agent's performance using RAGAS metrics
"""

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
from loguru import logger
import sys
import os

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from agent import RetailSupportAgent
from knowledge_base import KnowledgeBase

# Setup logging
logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | {level} | {message}")

load_dotenv()


class AgentEvaluator:
    """Evaluate the retail support agent using RAGAS"""

    def __init__(self):
        # Initialize agent
        logger.info("Initializing agent for evaluation...")
        self.agent = RetailSupportAgent(verbose=False)

        # Initialize RAGAS components
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.embeddings = OpenAIEmbeddings()

    def create_test_dataset(self):
        """Create test questions for evaluation"""
        logger.info("Creating test dataset...")

        test_cases = [
            {
                "question": "I'm looking for electronics, what do you have?",
                "ground_truth": "We have various electronics products including phones, computers, and accessories. You can search our catalog for specific items."
            },
            {
                "question": "What is your return policy?",
                "ground_truth": "We accept returns within 30 days of delivery. Items must be unused and in original packaging. Refunds are processed within 5-7 business days."
            },
            {
                "question": "How long does shipping take?",
                "ground_truth": "Standard shipping takes 5-10 business days. Express shipping is available for 2-3 day delivery."
            },
            {
                "question": "Can I get reviews for a product?",
                "ground_truth": "Yes, you can view customer reviews for any product. Please provide the product ID."
            },
            {
                "question": "How do I track my order?",
                "ground_truth": "You can track your order using the order ID. The tracking information shows the current status and estimated delivery date."
            },
            {
                "question": "What payment methods do you accept?",
                "ground_truth": "We accept credit cards (Visa, Mastercard, Amex), debit cards, PayPal, and bank transfers."
            },
            {
                "question": "Can I cancel my order?",
                "ground_truth": "Orders can be cancelled within 24 hours of placement. After that, the order may have already shipped."
            },
            {
                "question": "What if my item arrives damaged?",
                "ground_truth": "If you receive a damaged item, please contact us within 48 hours with photos. We'll arrange a replacement or full refund immediately."
            }
        ]

        return test_cases

    def generate_responses(self, test_cases):
        """Generate responses for test cases"""
        logger.info("Generating responses...")

        results = []

        for i, test_case in enumerate(test_cases, 1):
            logger.info(f"Processing test case {i}/{len(test_cases)}")

            # Reset agent memory for each test
            self.agent.reset_memory()

            # Get response
            result = self.agent.chat(test_case["question"])

            results.append({
                "question": test_case["question"],
                "answer": result["response"],
                "contexts": [result["context"]],  # RAGAS expects list of contexts
                "ground_truth": test_case["ground_truth"]
            })

        return results

    def evaluate(self, results):
        """Evaluate using RAGAS metrics"""
        logger.info("Running RAGAS evaluation...")

        # Convert to dataset
        dataset = Dataset.from_pandas(pd.DataFrame(results))

        # Run evaluation
        evaluation_result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall
            ],
            llm=self.llm,
            embeddings=self.embeddings
        )

        return evaluation_result

    def run_evaluation(self):
        """Run complete evaluation pipeline"""
        logger.info("Starting agent evaluation...")

        # Create test dataset
        test_cases = self.create_test_dataset()

        # Generate responses
        results = self.generate_responses(test_cases)

        # Evaluate
        evaluation_result = self.evaluate(results)

        # Display results
        self.display_results(evaluation_result, results)

        return evaluation_result

    def display_results(self, evaluation_result, results):
        """Display evaluation results"""
        print("\n" + "="*70)
        print("📊 RAGAS EVALUATION RESULTS")
        print("="*70 + "\n")

        # Overall metrics
        print("Overall Metrics:")
        print("-" * 70)
        for metric, score in evaluation_result.items():
            if isinstance(score, (int, float)):
                print(f"  {metric}: {score:.4f}")
        print()

        # Per-question results
        print("\nDetailed Results:")
        print("-" * 70)

        df = pd.DataFrame(evaluation_result)
        for i, row in df.iterrows():
            print(f"\nQuestion {i+1}: {results[i]['question'][:60]}...")
            if 'faithfulness' in df.columns:
                print(f"  Faithfulness: {row['faithfulness']:.3f}")
            if 'answer_relevancy' in df.columns:
                print(f"  Answer Relevancy: {row['answer_relevancy']:.3f}")
            if 'context_precision' in df.columns:
                print(f"  Context Precision: {row['context_precision']:.3f}")
            if 'context_recall' in df.columns:
                print(f"  Context Recall: {row['context_recall']:.3f}")

        print("\n" + "="*70)

        # Save results
        df.to_csv("evaluation/evaluation_results.csv", index=False)
        logger.info("Results saved to evaluation/evaluation_results.csv")


def main():
    try:
        evaluator = AgentEvaluator()
        evaluator.run_evaluation()
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        print("\nMake sure you have:")
        print("1. Processed the data: python src/data_processor.py")
        print("2. Built the knowledge base: python src/knowledge_base.py")
        print("3. Set OPENAI_API_KEY in .env file")


if __name__ == "__main__":
    main()
