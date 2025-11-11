"""
Main Retail Support Agent
Combines RAG with agentic tools for intelligent customer support
"""

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
from loguru import logger
import sys
import os

from knowledge_base import KnowledgeBase
from agent_tools import RetailTools

# Setup logging
logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | {level} | {message}")

load_dotenv()


class RetailSupportAgent:
    """Intelligent Retail Customer Support Agent"""

    def __init__(self, model_name="gpt-4o-mini", temperature=0.7, verbose=True):
        self.model_name = model_name
        self.temperature = temperature
        self.verbose = verbose

        # Initialize components
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)
        self.kb = KnowledgeBase()
        self.tools_manager = RetailTools()

        # Load vector store
        logger.info("Loading knowledge base...")
        self.vectorstore = self.kb.load_vector_store()
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})

        # Get tools
        self.tools = self.tools_manager.get_tools()

        # Setup agent
        self._setup_agent()

    def _setup_agent(self):
        """Setup the agent with tools and RAG"""
        logger.info("Setting up agent...")

        # Create system prompt
        system_prompt = """You are an intelligent customer support agent for an e-commerce retail store.

Your role is to help customers with:
- Finding and recommending products
- Checking order status and tracking
- Processing returns and refunds
- Answering questions about policies
- Providing product information and reviews

You have access to:
1. A knowledge base with product catalog, customer reviews, and FAQs (use this for general information)
2. Specialized tools for specific tasks:
   - product_search: Search products by category/keyword
   - check_order_status: Check order status and delivery info
   - process_return: Handle return/refund requests
   - get_product_reviews: Get customer reviews for products

Guidelines:
- Be friendly, professional, and empathetic
- Use the knowledge base for general questions about products and policies
- Use tools when customers need specific information (order status, returns, etc.)
- Always verify order IDs before processing returns
- If you don't have information, be honest and offer to escalate to human support
- Provide clear, actionable next steps
- Keep responses concise but complete

Context from knowledge base:
{context}

Current conversation:
{chat_history}

Customer query: {input}

{agent_scratchpad}
"""

        # Create prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])

        # Create memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="output"
        )

        # Create agent
        self.agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )

        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            memory=self.memory,
            verbose=self.verbose,
            max_iterations=5,
            handle_parsing_errors=True,
            return_intermediate_steps=True
        )

        logger.info("✓ Agent ready!")

    def _get_context_from_kb(self, query: str) -> str:
        """Retrieve relevant context from knowledge base"""
        docs = self.retriever.get_relevant_documents(query)
        context = "\n\n".join([doc.page_content for doc in docs[:3]])
        return context

    def chat(self, user_input: str) -> Dict[str, Any]:
        """
        Process user input and generate response.

        Args:
            user_input: User's message

        Returns:
            Dict with response and metadata
        """
        logger.info(f"Processing query: {user_input[:50]}...")

        # Get context from knowledge base
        context = self._get_context_from_kb(user_input)

        # Run agent
        try:
            result = self.agent_executor.invoke({
                "input": user_input,
                "context": context
            })

            response = {
                "response": result["output"],
                "intermediate_steps": result.get("intermediate_steps", []),
                "context": context
            }

            return response

        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                "response": "I apologize, but I encountered an error processing your request. Please try rephrasing your question or contact human support.",
                "error": str(e)
            }

    def reset_memory(self):
        """Clear conversation memory"""
        self.memory.clear()
        logger.info("Memory cleared")


def main():
    """CLI interface for the agent"""
    print("🛍️ Retail Customer Support Agent")
    print("=" * 50)
    print("Type 'quit' to exit, 'clear' to reset conversation\n")

    # Initialize agent
    try:
        agent = RetailSupportAgent(verbose=False)
    except Exception as e:
        print(f"Error initializing agent: {e}")
        print("Make sure you have:")
        print("1. Processed the data: python src/data_processor.py")
        print("2. Built the knowledge base: python src/knowledge_base.py")
        print("3. Set OPENAI_API_KEY in .env file")
        return

    # Chat loop
    while True:
        user_input = input("\n👤 You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == 'quit':
            print("Goodbye! 👋")
            break

        if user_input.lower() == 'clear':
            agent.reset_memory()
            print("💭 Conversation cleared")
            continue

        # Get response
        result = agent.chat(user_input)
        print(f"\n🤖 Agent: {result['response']}")

        if result.get('intermediate_steps'):
            print(f"\n📝 Used {len(result['intermediate_steps'])} tool(s)")


if __name__ == "__main__":
    main()
