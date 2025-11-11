"""
Data Processor for Olist E-commerce Dataset
Prepares data for RAG system and agent tools
"""

import pandas as pd
import json
from pathlib import Path
from loguru import logger
import sys

# Setup logging
logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | {level} | {message}")


class DataProcessor:
    def __init__(self, data_dir="../"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path("data/processed")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_datasets(self):
        """Load all Olist datasets"""
        logger.info("Loading datasets...")

        self.products = pd.read_csv(self.data_dir / "olist_products_dataset.csv")
        self.orders = pd.read_csv(self.data_dir / "olist_orders_dataset.csv")
        self.order_items = pd.read_csv(self.data_dir / "olist_order_items_dataset.csv")
        self.order_reviews = pd.read_csv(self.data_dir / "olist_order_reviews_dataset.csv")
        self.customers = pd.read_csv(self.data_dir / "olist_customers_dataset.csv")
        self.category_translation = pd.read_csv(self.data_dir / "product_category_name_translation.csv")

        logger.info(f"Loaded {len(self.products)} products, {len(self.orders)} orders")

    def process_products(self):
        """Process product data for RAG"""
        logger.info("Processing product catalog...")

        # Merge with category translation
        products_enriched = self.products.merge(
            self.category_translation,
            on='product_category_name',
            how='left'
        )

        # Add product reviews summary
        reviews_summary = self.order_reviews.merge(
            self.order_items[['order_id', 'product_id']],
            on='order_id'
        ).groupby('product_id').agg({
            'review_score': ['mean', 'count'],
            'review_comment_message': lambda x: ' '.join(x.dropna().astype(str)[:5])
        }).reset_index()

        reviews_summary.columns = ['product_id', 'avg_rating', 'review_count', 'sample_reviews']

        products_enriched = products_enriched.merge(reviews_summary, on='product_id', how='left')

        # Fill missing values
        products_enriched['avg_rating'] = products_enriched['avg_rating'].fillna(0)
        products_enriched['review_count'] = products_enriched['review_count'].fillna(0)
        products_enriched['product_category_name_english'] = products_enriched['product_category_name_english'].fillna('Unknown')

        # Create product descriptions for RAG
        products_enriched['description'] = products_enriched.apply(
            lambda row: f"Product ID: {row['product_id']}. "
                       f"Category: {row['product_category_name_english']}. "
                       f"Weight: {row['product_weight_g']}g. "
                       f"Dimensions: {row['product_length_cm']}x{row['product_width_cm']}x{row['product_height_cm']} cm. "
                       f"Average Rating: {row['avg_rating']:.2f}/5 ({int(row['review_count'])} reviews).",
            axis=1
        )

        products_enriched.to_csv(self.output_dir / "products_enriched.csv", index=False)
        logger.info(f"Saved enriched product catalog: {len(products_enriched)} products")

        return products_enriched

    def process_orders(self):
        """Process order data for agent tools"""
        logger.info("Processing orders...")

        # Merge orders with items and customers
        orders_full = self.orders.merge(self.customers, on='customer_id', how='left')
        orders_full = orders_full.merge(
            self.order_items.groupby('order_id').agg({
                'product_id': 'count',
                'price': 'sum'
            }).reset_index().rename(columns={'product_id': 'item_count', 'price': 'total_price'}),
            on='order_id',
            how='left'
        )

        orders_full.to_csv(self.output_dir / "orders_full.csv", index=False)
        logger.info(f"Saved order data: {len(orders_full)} orders")

        return orders_full

    def process_reviews(self):
        """Process reviews for RAG"""
        logger.info("Processing reviews...")

        # Get reviews with product info
        reviews_enriched = self.order_reviews.merge(
            self.order_items[['order_id', 'product_id']],
            on='order_id',
            how='left'
        )

        # Clean and format reviews
        reviews_enriched = reviews_enriched[
            reviews_enriched['review_comment_message'].notna()
        ]

        reviews_enriched['review_text'] = reviews_enriched.apply(
            lambda row: f"Product {row['product_id']} - Rating: {row['review_score']}/5 - "
                       f"Review: {row['review_comment_message'][:500]}",
            axis=1
        )

        reviews_enriched.to_csv(self.output_dir / "reviews_enriched.csv", index=False)
        logger.info(f"Saved reviews: {len(reviews_enriched)} reviews")

        return reviews_enriched

    def create_faq_data(self):
        """Create synthetic FAQ data for RAG"""
        logger.info("Creating FAQ data...")

        faqs = [
            {
                "question": "What is your return policy?",
                "answer": "We accept returns within 30 days of delivery. Items must be unused and in original packaging. Refunds are processed within 5-7 business days."
            },
            {
                "question": "How long does shipping take?",
                "answer": "Standard shipping takes 5-10 business days. Express shipping is available for 2-3 day delivery. Tracking information is provided once your order ships."
            },
            {
                "question": "Do you ship internationally?",
                "answer": "Yes, we ship to most countries worldwide. International shipping takes 10-20 business days. Custom fees may apply."
            },
            {
                "question": "How can I track my order?",
                "answer": "You can track your order using the tracking number sent to your email. Visit our order tracking page and enter your order ID."
            },
            {
                "question": "What payment methods do you accept?",
                "answer": "We accept credit cards (Visa, Mastercard, Amex), debit cards, PayPal, and bank transfers."
            },
            {
                "question": "Can I cancel my order?",
                "answer": "Orders can be cancelled within 24 hours of placement. After that, the order may have already shipped. Contact customer service for assistance."
            },
            {
                "question": "What if my item is damaged?",
                "answer": "If you receive a damaged item, please contact us within 48 hours with photos. We'll arrange a replacement or full refund immediately."
            },
            {
                "question": "Do you offer gift wrapping?",
                "answer": "Yes, gift wrapping is available for $5 per item. You can select this option during checkout."
            },
            {
                "question": "How do I change my shipping address?",
                "answer": "Contact customer service immediately if your order hasn't shipped yet. Once shipped, the address cannot be changed."
            },
            {
                "question": "What is your price match policy?",
                "answer": "We match prices from major competitors. Provide proof of the lower price within 7 days of purchase for a refund of the difference."
            }
        ]

        faq_df = pd.DataFrame(faqs)
        faq_df.to_csv(self.output_dir / "faqs.csv", index=False)
        logger.info(f"Created {len(faqs)} FAQs")

        return faq_df

    def run(self):
        """Run complete data processing pipeline"""
        logger.info("Starting data processing pipeline...")

        self.load_datasets()
        products = self.process_products()
        orders = self.process_orders()
        reviews = self.process_reviews()
        faqs = self.create_faq_data()

        logger.info("✓ Data processing complete!")

        return {
            'products': products,
            'orders': orders,
            'reviews': reviews,
            'faqs': faqs
        }


if __name__ == "__main__":
    processor = DataProcessor()
    processor.run()
