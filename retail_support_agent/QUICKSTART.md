# 🚀 Quick Start Guide

Get your Retail Support Agent running in minutes!

## Prerequisites

- Python 3.8 or higher
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))

## Installation (5 minutes)

### Step 1: Navigate to project directory

```bash
cd retail_support_agent
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Configure API key

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-...
```

## Data Setup (5 minutes)

The project uses the Olist Brazilian E-commerce dataset that's already in the parent directory.

### Step 1: Process the data

```bash
python src/data_processor.py
```

This will:
- Load the Olist datasets
- Enrich products with reviews and ratings
- Create synthetic FAQs
- Save processed data to `data/processed/`

**Expected output:** "✓ Data processing complete!"

### Step 2: Build the knowledge base

```bash
python src/knowledge_base.py
```

This will:
- Create vector embeddings for products, reviews, and FAQs
- Build a ChromaDB vector store
- Enable RAG capabilities

**Expected output:** "✓ Vector store created and persisted"

⏱️ **Note:** This step takes 3-5 minutes depending on your internet speed.

## Running the Agent (3 options)

### Option 1: Streamlit UI (Recommended)

```bash
streamlit run src/app.py
```

Opens in browser at `http://localhost:8501`

**Features:**
- 💬 Interactive chat interface
- 🎨 Beautiful UI
- 📊 Real-time metrics
- 🔧 See which tools the agent uses

### Option 2: Command Line Interface

```bash
python src/agent.py
```

**Commands:**
- Type your questions naturally
- `clear` - Reset conversation
- `quit` - Exit

### Option 3: Programmatic Usage

```python
from src.agent import RetailSupportAgent

# Initialize agent
agent = RetailSupportAgent()

# Chat
response = agent.chat("I'm looking for electronics")
print(response['response'])
```

## Testing with Example Queries

Try these queries to see the agent in action:

### Product Search
```
"Show me electronics products"
"I'm looking for furniture"
"What sports equipment do you have?"
```

### Policy Questions
```
"What is your return policy?"
"How long does shipping take?"
"What payment methods do you accept?"
```

### Order Management
```
"Check the status of order abc123"
"I want to return an order"
"Track my delivery"
```

### Product Reviews
```
"Show me reviews for product xyz789"
"What do customers say about this item?"
```

## Evaluation with RAGAS (5 minutes)

Evaluate the agent's performance:

```bash
python evaluation/evaluate_agent.py
```

This will:
- Run 8 test queries
- Measure faithfulness, relevancy, precision, and recall
- Generate detailed report
- Save results to `evaluation/evaluation_results.csv`

**Sample output:**
```
📊 RAGAS EVALUATION RESULTS
Overall Metrics:
  faithfulness: 0.9234
  answer_relevancy: 0.8876
  context_precision: 0.9012
  context_recall: 0.8654
```

## Project Structure

```
retail_support_agent/
├── src/
│   ├── data_processor.py      # Data preparation
│   ├── knowledge_base.py      # RAG system
│   ├── agent_tools.py         # Agent tools
│   ├── agent.py               # Main agent
│   └── app.py                 # Streamlit UI
├── evaluation/
│   └── evaluate_agent.py      # RAGAS evaluation
├── data/
│   ├── processed/             # Processed datasets
│   └── chroma_db/             # Vector database
├── requirements.txt           # Dependencies
├── .env                       # API keys (you create this)
└── README.md                  # Full documentation
```

## Troubleshooting

### "Error loading agent"
- Make sure you ran `data_processor.py` and `knowledge_base.py`
- Check that `data/chroma_db/` directory exists

### "OpenAI API error"
- Verify OPENAI_API_KEY in `.env` file
- Check you have API credits available

### "Module not found"
- Run `pip install -r requirements.txt`
- Make sure you're in the `retail_support_agent/` directory

### "No such file or directory"
- Make sure parent directory has the Olist CSV files
- Check the paths in `data_processor.py` line 18

## Next Steps

1. **Customize the agent:**
   - Add more tools in `agent_tools.py`
   - Modify the system prompt in `agent.py`
   - Add more FAQs in `data_processor.py`

2. **Fine-tune a model:**
   - Export conversation data
   - Create training dataset
   - Fine-tune GPT-3.5 or open-source model

3. **Improve RAG:**
   - Experiment with different embedding models
   - Adjust chunk sizes
   - Add hybrid search (keyword + semantic)

4. **Deploy:**
   - Use Streamlit Cloud for free hosting
   - Deploy on AWS/GCP with FastAPI
   - Add authentication and logging

## Resources

- [LangChain Documentation](https://python.langchain.com/)
- [RAGAS Documentation](https://docs.ragas.io/)
- [OpenAI API Reference](https://platform.openai.com/docs)
- [Streamlit Documentation](https://docs.streamlit.io/)

## Support

If you encounter issues:
1. Check the troubleshooting section above
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Verify your API key is set correctly

---

**Happy building! 🎉**

Got questions? The agent can help answer them! 😄
