"""
Streamlit UI for Retail Support Agent
Interactive chat interface
"""

import streamlit as st
from agent import RetailSupportAgent
from dotenv import load_dotenv
import sys
from pathlib import Path

load_dotenv()

# Page config
st.set_page_config(
    page_title="Retail Support Agent",
    page_icon="🛍️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .agent-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    .tool-usage {
        font-size: 0.85rem;
        color: #666;
        font-style: italic;
        margin-top: 0.5rem;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_agent():
    """Load agent (cached to prevent reloading)"""
    try:
        return RetailSupportAgent(verbose=False)
    except Exception as e:
        st.error(f"Error loading agent: {e}")
        st.info("""
        Make sure you have:
        1. Processed the data: `python src/data_processor.py`
        2. Built the knowledge base: `python src/knowledge_base.py`
        3. Set OPENAI_API_KEY in .env file
        """)
        st.stop()


def main():
    # Header
    st.markdown('<div class="main-header">🛍️ Retail Customer Support Agent</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Powered by RAG, Agentic AI, and LLM</div>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This intelligent agent can help you with:

        - 🔍 **Product Search** - Find products by category
        - 📦 **Order Tracking** - Check order status
        - 🔄 **Returns** - Process return requests
        - ⭐ **Reviews** - View product reviews
        - ❓ **FAQs** - Answer policy questions

        ---

        **Technologies:**
        - RAG (Retrieval-Augmented Generation)
        - Agentic AI with tools
        - LangChain framework
        - OpenAI GPT models
        - ChromaDB vector store
        - RAGAS evaluation
        """)

        st.header("Settings")

        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            if 'agent' in st.session_state:
                st.session_state.agent.reset_memory()
            st.rerun()

        st.header("Example Queries")
        examples = [
            "I'm looking for electronics",
            "What is your return policy?",
            "How long does shipping take?",
            "Show me furniture products"
        ]

        for example in examples:
            if st.button(f"💬 {example}", key=example, use_container_width=True):
                st.session_state.current_query = example
                st.rerun()

    # Initialize session state
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    if 'agent' not in st.session_state:
        with st.spinner("Loading agent... This may take a moment."):
            st.session_state.agent = load_agent()
        st.success("✓ Agent ready!")

    # Display chat history
    for message in st.session_state.messages:
        role = message["role"]
        content = message["content"]

        if role == "user":
            st.markdown(f'<div class="chat-message user-message"><strong>👤 You:</strong><br>{content}</div>',
                       unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-message agent-message"><strong>🤖 Agent:</strong><br>{content}</div>',
                       unsafe_allow_html=True)

            # Show tool usage if available
            if "tools_used" in message and message["tools_used"]:
                tools_text = ", ".join(message["tools_used"])
                st.markdown(f'<div class="tool-usage">🔧 Used tools: {tools_text}</div>',
                           unsafe_allow_html=True)

    # Chat input
    user_input = None

    # Check if there's a query from sidebar
    if 'current_query' in st.session_state:
        user_input = st.session_state.current_query
        del st.session_state.current_query
    else:
        user_input = st.chat_input("Type your message here...")

    if user_input:
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        # Get agent response
        with st.spinner("🤔 Thinking..."):
            result = st.session_state.agent.chat(user_input)

        # Extract tools used
        tools_used = []
        if result.get('intermediate_steps'):
            for step in result['intermediate_steps']:
                if hasattr(step[0], 'tool'):
                    tools_used.append(step[0].tool)

        # Add agent message
        st.session_state.messages.append({
            "role": "agent",
            "content": result["response"],
            "tools_used": tools_used
        })

        # Rerun to update chat display
        st.rerun()

    # Footer
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("💬 Messages", len(st.session_state.messages))
    with col2:
        agent_messages = len([m for m in st.session_state.messages if m["role"] == "agent"])
        st.metric("🤖 Responses", agent_messages)
    with col3:
        total_tools = sum([len(m.get("tools_used", [])) for m in st.session_state.messages])
        st.metric("🔧 Tools Used", total_tools)


if __name__ == "__main__":
    main()
