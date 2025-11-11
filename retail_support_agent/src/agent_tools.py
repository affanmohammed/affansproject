"""
Agent Tools for Retail Customer Support
Implements various tools the agent can use to help customers
"""

import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Any
from langchain.tools import Tool
from langchain.pydantic_v1 import BaseModel, Field
from loguru import logger
import sys

# Setup logging
logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | {level} | {message}")


class RetailTools:
    """Collection of tools for the retail support agent"""

    def __init__(self, data_dir="data/processed"):
        self.data_dir = Path(data_dir)
        self._load_data()

    def _load_data(self):
        """Load necessary data for tools"""
        try:
            self.products = pd.read_csv(self.data_dir / "products_enriched.csv")
            self.orders = pd.read_csv(self.data_dir / "orders_full.csv")
            self.order_items = pd.read_csv(Path("../") / "olist_order_items_dataset.csv")
            self.reviews = pd.read_csv(self.data_dir / "reviews_enriched.csv")
            logger.info("✓ Loaded data for agent tools")
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def product_search(self, query: str) -> str:
        """
        Search for products by category or keyword.

        Args:
            query: Search term (category name or keyword)

        Returns:
            Formatted string with product results
        """
        logger.info(f"Searching products for: {query}")

        # Search in category
        query_lower = query.lower()
        results = self.products[
            self.products['product_category_name_english'].str.lower().str.contains(query_lower, na=False)
        ]

        if len(results) == 0:
            return f"No products found matching '{query}'. Try searching for categories like: electronics, furniture, sports, beauty, etc."

        # Get top 5 products by rating
        results = results.nlargest(5, 'avg_rating')

        output = f"Found {len(self.products[self.products['product_category_name_english'].str.lower().str.contains(query_lower, na=False)])} products in '{query}'. Top 5:\n\n"

        for idx, row in results.iterrows():
            output += f"• Category: {row['product_category_name_english']}\n"
            output += f"  Product ID: {row['product_id']}\n"
            output += f"  Rating: {row['avg_rating']:.1f}/5 ({int(row['review_count'])} reviews)\n"
            output += f"  Dimensions: {row['product_length_cm']}x{row['product_width_cm']}x{row['product_height_cm']} cm\n"
            output += f"  Weight: {row['product_weight_g']}g\n\n"

        return output

    def check_order_status(self, order_id: str) -> str:
        """
        Check the status of an order.

        Args:
            order_id: The order ID to check

        Returns:
            Order status information
        """
        logger.info(f"Checking order status for: {order_id}")

        order = self.orders[self.orders['order_id'] == order_id]

        if len(order) == 0:
            return f"Order ID '{order_id}' not found. Please verify the order ID and try again."

        order = order.iloc[0]

        output = f"Order Status for {order_id}:\n\n"
        output += f"• Status: {order['order_status']}\n"
        output += f"• Purchase Date: {order['order_purchase_timestamp']}\n"

        if pd.notna(order['order_delivered_customer_date']):
            output += f"• Delivered: {order['order_delivered_customer_date']}\n"
        elif pd.notna(order['order_estimated_delivery_date']):
            output += f"• Estimated Delivery: {order['order_estimated_delivery_date']}\n"

        output += f"• Total Items: {int(order['item_count'])}\n"
        output += f"• Total Price: ${order['total_price']:.2f}\n"

        # Get items in order
        items = self.order_items[self.order_items['order_id'] == order_id]
        if len(items) > 0:
            output += f"\nItems in this order:\n"
            for _, item in items.head(5).iterrows():
                output += f"  - Product ID: {item['product_id']}, Price: ${item['price']:.2f}\n"

        return output

    def process_return(self, order_id: str, reason: str = "") -> str:
        """
        Process a return request for an order.

        Args:
            order_id: The order ID to return
            reason: Reason for return (optional)

        Returns:
            Return processing information
        """
        logger.info(f"Processing return for order: {order_id}")

        order = self.orders[self.orders['order_id'] == order_id]

        if len(order) == 0:
            return f"Order ID '{order_id}' not found. Please verify the order ID."

        order = order.iloc[0]
        status = order['order_status']

        if status != 'delivered':
            return f"This order is currently '{status}' and cannot be returned yet. Returns are only available for delivered orders."

        # Check if order is within return window (simulated)
        output = f"Return Request Initiated for Order {order_id}\n\n"
        output += f"• Order Status: {status}\n"
        output += f"• Total Refund Amount: ${order['total_price']:.2f}\n"

        if reason:
            output += f"• Return Reason: {reason}\n"

        output += f"\nReturn Instructions:\n"
        output += f"1. Pack items in original packaging\n"
        output += f"2. Return label will be sent to your email within 24 hours\n"
        output += f"3. Drop off at any authorized shipping location\n"
        output += f"4. Refund will be processed within 5-7 business days after we receive the items\n"
        output += f"\nReturn Reference Number: RET-{order_id[:8].upper()}\n"

        return output

    def get_product_reviews(self, product_id: str, limit: int = 5) -> str:
        """
        Get customer reviews for a specific product.

        Args:
            product_id: The product ID
            limit: Number of reviews to return

        Returns:
            Formatted product reviews
        """
        logger.info(f"Fetching reviews for product: {product_id}")

        reviews = self.reviews[self.reviews['product_id'] == product_id]

        if len(reviews) == 0:
            return f"No reviews found for product '{product_id}'."

        # Get product info
        product = self.products[self.products['product_id'] == product_id]

        output = ""
        if len(product) > 0:
            product = product.iloc[0]
            output += f"Product: {product['product_category_name_english']}\n"
            output += f"Average Rating: {product['avg_rating']:.1f}/5 ({int(product['review_count'])} reviews)\n\n"

        output += f"Recent Customer Reviews:\n\n"

        for idx, (_, review) in enumerate(reviews.head(limit).iterrows(), 1):
            output += f"{idx}. Rating: {int(review['review_score'])}/5\n"
            if pd.notna(review['review_comment_message']):
                comment = str(review['review_comment_message'])[:200]
                output += f"   \"{comment}...\"\n\n"

        return output

    def get_tools(self) -> List[Tool]:
        """
        Get all tools as LangChain Tool objects.

        Returns:
            List of LangChain Tools
        """
        return [
            Tool(
                name="product_search",
                func=self.product_search,
                description="Search for products by category or keyword. Input should be a category name or search term like 'electronics', 'furniture', 'laptop', etc."
            ),
            Tool(
                name="check_order_status",
                func=self.check_order_status,
                description="Check the status of an order. Input should be a valid order ID."
            ),
            Tool(
                name="process_return",
                func=self.process_return,
                description="Process a return/refund request for an order. Input should be the order ID, optionally with a return reason."
            ),
            Tool(
                name="get_product_reviews",
                func=self.get_product_reviews,
                description="Get customer reviews for a specific product. Input should be a product ID."
            )
        ]


if __name__ == "__main__":
    # Test tools
    tools = RetailTools()

    print("\n" + "="*50)
    print("Testing product_search:")
    print("="*50)
    print(tools.product_search("electronics"))

    print("\n" + "="*50)
    print("Testing check_order_status:")
    print("="*50)
    # Get a sample order ID
    sample_order = tools.orders.iloc[0]['order_id']
    print(tools.check_order_status(sample_order))

    print("\n" + "="*50)
    print("Testing process_return:")
    print("="*50)
    delivered_order = tools.orders[tools.orders['order_status'] == 'delivered'].iloc[0]['order_id']
    print(tools.process_return(delivered_order, "Product not as described"))

    print("\n" + "="*50)
    print("Testing get_product_reviews:")
    print("="*50)
    sample_product = tools.products[tools.products['review_count'] > 0].iloc[0]['product_id']
    print(tools.get_product_reviews(sample_product))
