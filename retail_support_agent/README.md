# Intelligent Retail Customer Support Agent 🛍️

An AI-powered customer support agent for e-commerce retail using **RAG**, **Agentic AI**, **RAGAS evaluation**, and **advanced prompt engineering**.

## 🎯 Features

- **RAG System**: Retrieval-Augmented Generation with product catalog and customer data
- **Agentic AI**: Autonomous agent with multiple tools:
  - `product_search`: Search products by name/category
  - `check_order_status`: Track order status and delivery
  - `process_return`: Handle return/refund requests
  - `get_product_reviews`: Fetch product reviews and ratings
- **RAGAS Evaluation**: Automated evaluation of response quality
- **Multi-turn Conversations**: Contextual chat with memory
- **Interactive UI**: Streamlit-based chat interface

## 📊 Dataset

Using the **Olist Brazilian E-commerce Dataset** which includes:
- 100k+ orders
- Product catalog with categories
- Customer reviews
- Order status and delivery information

## 🚀 Quick Start

### 1. Installation

```bash
cd retail_support_agent
pip install -r requirements.txt
```

### 2. Setup Environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Process Data and Build Knowledge Base

```bash
python src/data_processor.py
python src/build_knowledge_base.py
```

### 4. Run the Agent

```bash
# Streamlit UI
streamlit run src/app.py

# Or use the CLI
python src/agent.py
```

### 5. Evaluate with RAGAS

```bash
python evaluation/evaluate_agent.py
```

## 📁 Project Structure

```
retail_support_agent/
├── data/                   # Data directory
│   ├── chroma_db/         # Vector database
│   └── processed/         # Processed datasets
├── src/                   # Source code
│   ├── data_processor.py  # Data preprocessing
│   ├── knowledge_base.py  # RAG system
│   ├── agent_tools.py     # Agent tools implementation
│   ├── agent.py           # Main agent logic
│   └── app.py             # Streamlit UI
├── evaluation/            # RAGAS evaluation
│   └── evaluate_agent.py
├── configs/               # Configuration files
├── notebooks/             # Jupyter notebooks
└── requirements.txt       # Dependencies
```

## 🧪 Example Queries

- "I'm looking for a laptop under $1000, what do you recommend?"
- "What's the status of my order #12345?"
- "I want to return a product I ordered last week"
- "Show me reviews for the Samsung Galaxy phone"
- "I need help with a damaged item"

## 📈 RAGAS Metrics

The agent is evaluated on:
- **Faithfulness**: Factual accuracy of responses
- **Answer Relevancy**: How relevant the answer is to the question
- **Context Precision**: Quality of retrieved context
- **Context Recall**: Completeness of retrieved information

## 🛠️ Technologies

- **LangChain**: Agent framework and orchestration
- **ChromaDB**: Vector database for RAG
- **OpenAI GPT**: Language model
- **Sentence Transformers**: Text embeddings
- **RAGAS**: Evaluation framework
- **Streamlit**: User interface

## 📝 License

MIT License

## 🤝 Contributing

Feel free to open issues or submit pull requests!
