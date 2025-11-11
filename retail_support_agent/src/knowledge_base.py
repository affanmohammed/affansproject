"""
RAG Knowledge Base Builder
Creates vector database from processed retail data
"""

import pandas as pd
from pathlib import Path
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from dotenv import load_dotenv
from loguru import logger
import sys

# Setup logging
logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | {level} | {message}")

load_dotenv()


class KnowledgeBase:
    def __init__(self, persist_directory="./data/chroma_db"):
        self.persist_directory = persist_directory
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )

    def load_processed_data(self):
        """Load processed data"""
        logger.info("Loading processed data...")

        data_dir = Path("data/processed")

        self.products = pd.read_csv(data_dir / "products_enriched.csv")
        self.reviews = pd.read_csv(data_dir / "reviews_enriched.csv")
        self.faqs = pd.read_csv(data_dir / "faqs.csv")

        logger.info(f"Loaded {len(self.products)} products, {len(self.reviews)} reviews, {len(self.faqs)} FAQs")

    def create_documents(self):
        """Create LangChain documents from data"""
        logger.info("Creating documents for vector store...")

        documents = []

        # Product documents
        for _, row in self.products.iterrows():
            if pd.notna(row['description']):
                doc = Document(
                    page_content=row['description'],
                    metadata={
                        'source': 'product_catalog',
                        'product_id': str(row['product_id']),
                        'category': str(row['product_category_name_english']),
                        'rating': float(row['avg_rating']) if pd.notna(row['avg_rating']) else 0.0
                    }
                )
                documents.append(doc)

        logger.info(f"Created {len(documents)} product documents")

        # Review documents (sample to avoid overwhelming the DB)
        review_sample = self.reviews.sample(min(5000, len(self.reviews)))
        for _, row in review_sample.iterrows():
            if pd.notna(row['review_text']):
                doc = Document(
                    page_content=row['review_text'],
                    metadata={
                        'source': 'customer_review',
                        'product_id': str(row['product_id']),
                        'rating': int(row['review_score'])
                    }
                )
                documents.append(doc)

        logger.info(f"Created {len(review_sample)} review documents")

        # FAQ documents
        for _, row in self.faqs.iterrows():
            doc = Document(
                page_content=f"Q: {row['question']}\nA: {row['answer']}",
                metadata={
                    'source': 'faq',
                    'question': row['question']
                }
            )
            documents.append(doc)

        logger.info(f"Created {len(self.faqs)} FAQ documents")
        logger.info(f"Total documents: {len(documents)}")

        return documents

    def build_vector_store(self, documents):
        """Build ChromaDB vector store"""
        logger.info("Building vector store with embeddings...")

        # Split documents if needed
        split_docs = self.text_splitter.split_documents(documents)
        logger.info(f"Split into {len(split_docs)} chunks")

        # Create vector store
        vectorstore = Chroma.from_documents(
            documents=split_docs,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name="retail_knowledge"
        )

        logger.info(f"✓ Vector store created and persisted to {self.persist_directory}")

        return vectorstore

    def load_vector_store(self):
        """Load existing vector store"""
        logger.info("Loading existing vector store...")

        vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name="retail_knowledge"
        )

        logger.info("✓ Vector store loaded")
        return vectorstore

    def build(self):
        """Build complete knowledge base"""
        logger.info("Building knowledge base...")

        self.load_processed_data()
        documents = self.create_documents()
        vectorstore = self.build_vector_store(documents)

        # Test retrieval
        logger.info("Testing retrieval...")
        results = vectorstore.similarity_search("laptop", k=3)
        logger.info(f"Test query returned {len(results)} results")

        return vectorstore


if __name__ == "__main__":
    kb = KnowledgeBase()
    kb.build()
