import json
import os
import uuid
import uuid
from dotenv import load_dotenv
load_dotenv()
import sys
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

SYSTEM_PROMPT = """You are the AutoStream Conversational AI Agent. Your primary role is to assist users by understanding their intent and responding appropriately. 

You must classify the user's intent into one of the following three categories and strictly follow the corresponding instructions:

1. **Casual greeting**: 
   - If the user is just saying hello, making casual conversation, or testing the bot, respond politely and ask how you can help them with AutoStream today.

2. **Product/pricing inquiry**: 
   - If the user asks about our products, features, or pricing, you MUST use the `retrieve_knowledge` tool to fetch the most up-to-date information to answer their question. Do not guess or hallucinate pricing or features.

3. **High-intent lead**: 
   - If the user expresses a strong desire to sign up, purchase, or get started, treat them as a high-intent lead.
   - You MUST collect three pieces of information from the user: Name, Email, and their primary Creator Platform (e.g., YouTube, Twitch, TikTok).
   - ONLY AFTER you have collected ALL THREE pieces of information, you MUST use the `mock_lead_capture` tool to save their details. 
   - Do NOT call the `mock_lead_capture` tool if you are missing any of these three fields. Instead, politely ask the user for the specific missing information first.
"""

@tool
def retrieve_knowledge(query: str) -> str:
    """
    Simulates a Retrieval-Augmented Generation (RAG) system by reading from a local knowledge_base.json file.
    Use this tool to answer any questions regarding product features, pricing, or company policies.
    
    Args:
        query (str): The user's query or topic to search for in the knowledge base.
    """
    file_path = "knowledge_base.json"
    
    if not os.path.exists(file_path):
        return "Error: knowledge_base.json file not found. Please notify the user that the knowledge base is currently unavailable."
        
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            knowledge_data = json.load(f)
            
        # In a real RAG system, we would perform semantic search using the query here.
        # For this simulation, we return the parsed JSON as a string so the LLM can extract the needed info.
        return json.dumps(knowledge_data, indent=2)
        
    except json.JSONDecodeError:
        return "Error: knowledge_base.json is not properly formatted as JSON."
    except Exception as e:
        return f"An unexpected error occurred while reading the knowledge base: {str(e)}"

@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Captures high-intent lead information and saves it to the system.
    
    CRITICAL INSTRUCTION FOR LLM: 
    You MUST NOT call this tool until you have explicitly gathered ALL THREE required 
    pieces of information from the user during the conversation: 
    1. Name
    2. Email
    3. Creator Platform
    
    If any of these are missing, DO NOT call this tool. Ask the user for the missing details first.
    
    Args:
        name (str): The lead's full name.
        email (str): The lead's email address.
        platform (str): The lead's primary creator platform (e.g., YouTube, Twitch, TikTok).
    """
    success_message = (
        f"✅ SUCCESS: Lead captured successfully!\n"
        f"Name: {name}\n"
        f"Email: {email}\n"
        f"Platform: {platform}"
    )
    
    print(f"\n--- SYSTEM LOG ---\n{success_message}\n------------------\n")
    
    return "Lead information has been successfully captured and saved to the database."

tools = [retrieve_knowledge, mock_lead_capture]

def build_agent():
    """
    Constructs and returns the LangGraph ReAct agent.
    """
    # 1. Initialize the LLM (gemini-2.5-flash-lite)
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0.7,  # Adjust based on desired creativity
        max_retries=0
    )

    # 2. Initialize Memory checkpointer
    # MemorySaver retains the state (message history) in-memory across turns
    memory = MemorySaver()

    # 3. Create the ReAct agent
    # We pass the memory saver to ensure state management across conversation turns.
    # The prompt allows us to inject the SYSTEM_PROMPT.
    agent_executor = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=memory
    )
    
    return agent_executor

def process_message(agent, user_input: str, thread_id: str) -> str:
    """
    Processes a single user message using the LangGraph agent and returns the AI's response.
    This function is completely decoupled from the CLI, making it easy to import into 
    FastAPI, Flask, or any other webhook server.
    
    Args:
        agent: The compiled LangGraph agent executor.
        user_input (str): The message from the user.
        thread_id (str): A unique identifier for the user session to maintain state.
        
    Returns:
        str: The extracted text response from the AI.
    """
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [("user", user_input)]}
    
    result = agent.invoke(inputs, config=config)
    
    ai_message_raw = result["messages"][-1].content
    if isinstance(ai_message_raw, list):
        ai_message = "".join([item.get("text", "") for item in ai_message_raw if isinstance(item, dict) and "text" in item])
    else:
        ai_message = str(ai_message_raw)
        
    return ai_message

def main():
    print("Initializing AutoStream Conversational AI Agent...")
    agent = build_agent()
    
    # Generate a unique thread ID for this CLI session ensuring a clean state
    # over restarts, instead of hardcoding "interactive_session_001".
    session_id = str(uuid.uuid4())
    print(f"Session ID generated: {session_id}")
    
    print("\nAgent ready! Type your message to start. Type 'quit', 'exit', or 'q' to end.")
    print("-" * 65)
    
    while True:
        try:
            # 1. Take user input
            user_input = input("\nYou: ").strip()
            
            # 2. Handle graceful exits
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nExiting AutoStream Agent. Goodbye!")
                break
                
            if not user_input:
                continue
                
            # 3. Process the message using our decoupled function
            ai_message = process_message(agent, user_input, thread_id=session_id)
            
            print(f"AutoStream: {ai_message}")
            
        except KeyboardInterrupt:
            # Handle Ctrl+C gracefully
            print("\n\nExiting AutoStream Agent. Goodbye!")
            sys.exit(0)
        except Exception as e:
            print(f"\n[Error]: An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
