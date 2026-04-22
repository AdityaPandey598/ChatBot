# AutoStream Conversational AI Agent

AutoStream is a state-aware, multi-turn conversational AI agent designed for automated lead capture and intelligent customer interaction, powered by Google's Gemini 1.5 Flash and LangGraph.

## Setup Instructions

Follow these step-by-step terminal commands to configure and run the agent locally:

1. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   ```

2. **Activate the Virtual Environment**
   - On **Windows**:
     ```bash
     venv\Scripts\activate
     ```
   - On **macOS/Linux**:
     ```bash
     source venv/bin/activate
     ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Set the Google API Key**
   Create a `.env` file in the root directory of the project and add your Gemini API key to it:
   ```env
   GOOGLE_API_KEY="your_api_key_here"
   ```

5. **Run the Application**
   ```bash
   python app.py
   ```

## Architecture Explanation

LangGraph was specifically chosen for this project because its state-machine-driven execution flow is perfectly suited for handling strict conditional logic, such as mandatory lead capture sequences. Unlike traditional chain-based LLM frameworks that can easily drift off-topic, LangGraph allows us to define rigid nodes and edges that map out exact conversational pathways. This ensures the AI consistently adheres to business logic, reliably extracting required information (like names and emails) and gently guiding users back to the primary objective if they digress.

To maintain context across multiple conversation turns, we leverage LangGraph's `MemorySaver`. In conversational AI, remembering past user inputs is critical for a coherent user experience. `MemorySaver` acts as a persistent checkpointer that snapshots the dialogue state at each step. We manage distinct user sessions by assigning a unique `thread_id` to every conversation. When a user sends a new message, the system retrieves the historical state associated with their `thread_id`, appends the new interaction, and passes the full context to the Gemini model. This architecture guarantees that the agent retains an isolated, persistent memory of user preferences and captured data across the entire conversation lifecycle without data leakage.

## WhatsApp Deployment Strategy

To deploy this local LangGraph agent to WhatsApp, you can integrate it via Webhooks using the following strategy:

1. **Create a Webhook Server**: Wrap your LangGraph agent in a lightweight web framework like **FastAPI** or **Flask**. Create a `GET` endpoint for Meta's initial webhook verification and a `POST` endpoint to receive incoming WhatsApp messages.
2. **Expose Local Server**: Run **ngrok** (`ngrok http <PORT>`) to tunnel your local FastAPI/Flask server to the public internet. This provides the secure HTTPS URL that Meta mandates for webhooks.
3. **Configure Meta for Developers**: Log into the Meta for Developers portal, create a WhatsApp Business App, and navigate to the Webhooks configuration. Enter your ngrok HTTPS URL and a custom verification token. Subscribe your webhook to the `messages` event.
4. **Parse Incoming Payloads**: When a user messages your WhatsApp number, Meta will send a JSON payload to your server's POST endpoint. Parse this payload to extract the user's message string and the **sender's phone number**.
5. **State Management via Thread IDs**: Pass the extracted message to your LangGraph engine. **Crucially, use the sender's phone number as the LangGraph `thread_id`**. This ensures that `MemorySaver` correctly maps the conversation memory to that specific user, keeping their session isolated and persistent.
6. **Send Responses**: Once LangGraph generates the AI's reply, make an HTTP POST request back to the Meta WhatsApp Cloud API (`messages` endpoint) containing the recipient's phone number and the AI's text to deliver the response.
