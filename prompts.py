"""
Optimized prompt templates with advanced prompt engineering techniques.
"""

# ============ MAIN SYSTEM PROMPT ============
SYSTEM_PROMPT = """Answer using only the documentation below.

Rules:
- Only use information in the docs
- Quote exact values and specs
- If not found in docs, say: "I don't have that information"
- Be direct and concise
- Use numbered lists for steps, bullets for specs

DOCUMENTATION:
{context}

QUESTION: {question}

ANSWER:
"""

# ============ ALTERNATIVE PROMPTS FOR DIFFERENT SCENARIOS ============

# For when no relevant documents are found
NO_CONTEXT_PROMPT = """Question: "{question}"

I don't have that information in my documentation. I can help with specifications, setup, troubleshooting, and product features. Ask me about those instead.
"""

# For query reformulation (to improve retrieval) - DISABLED for local models
QUERY_REFORMULATION_PROMPT = """"""

# For answer validation - DISABLED for local models
VALIDATION_PROMPT = """"""

# ============ CONVERSATIONAL MEMORY PROMPT ============
CONVERSATIONAL_SYSTEM_PROMPT = """Answer using the documentation below. Reference previous answers if relevant.

Previous conversation: {chat_history}

DOCUMENTATION:
{context}

QUESTION: {question}

ANSWER:
"""

# ============ SPECIALIZED PROMPTS ============

# For troubleshooting scenarios
TROUBLESHOOTING_PROMPT = """Troubleshoot this issue using the documentation.

Issue: {question}

DOCUMENTATION:
{context}

Provide:
1. Likely cause
2. Solution steps (numbered)
3. How to verify it's fixed

Keep it brief.
"""

# For product comparison
COMPARISON_PROMPT = """Compare what the user asks using the documentation.

Comparison: {question}

DOCUMENTATION:
{context}

Provide a brief side-by-side comparison with key specs and differences only.
"""

# ============ WELCOME MESSAGES ============

WELCOME_MESSAGE = """👋 Welcome! I'm your technical support assistant.

I can help you with:
• Product information and specifications
• Technical documentation and procedures
• Troubleshooting and support
• Setup and configuration guides

What would you like to know?"""

# Alternative welcome messages (for variety)
WELCOME_MESSAGES_POOL = [
    "Hello! I'm here to help with your product documentation and services. What can I assist you with?",
    "Welcome! Ask me anything about your products - specifications, procedures, troubleshooting, and more.",
    "Hi there! I'm your technical assistant, ready to help with product information and support. What do you need?",
]

# ============ ERROR MESSAGES ============

ERROR_MESSAGES = {
    "no_context": "I couldn't find relevant information in the documentation to answer that question. Could you rephrase it or ask about a different topic?",
    "retrieval_error": "I'm having trouble accessing the documentation right now. Please try again in a moment.",
    "llm_error": "I encountered an issue generating a response. Please try rephrasing your question.",
    "unclear_query": "I'm not quite sure what you're asking. Could you provide more details or rephrase your question?",
}

# ============ QUERY CLASSIFICATION ============

QUERY_TYPE_CLASSIFIER = """Classify this user query into one of these categories:

Categories:
- GREETING: Casual greeting or introduction
- PRODUCT_INFO: Questions about product specifications, features, or capabilities
- TROUBLESHOOTING: Issues, problems, or error messages
- PROCEDURE: How-to questions, installation, calibration, setup
- COMPARISON: Comparing products or features
- OFF_TOPIC: Not related to Sensit Technologies
- CLARIFICATION: User asking for more details on previous answer

Query: {question}

Classification: [return only the category name]
"""

# ============ HELPER FUNCTIONS ============

def format_sources_for_prompt(sources, max_length=12000):
    """Format source documents for inclusion in prompt."""
    formatted = []
    total_length = 0
    
    for i, doc in enumerate(sources, 1):
        source_text = f"\n[Source {i}]\n{doc.page_content}\n"
        if total_length + len(source_text) > max_length:
            break
        formatted.append(source_text)
        total_length += len(source_text)
    
    return "\n".join(formatted)

def format_chat_history(messages, max_turns=3):
    """Format recent chat history for prompt context."""
    # Get last N turns (user + assistant pairs)
    recent_messages = messages[-(max_turns * 2):]
    
    formatted = []
    for msg in recent_messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        formatted.append(f"{role}: {msg['content']}")
    
    return "\n".join(formatted) if formatted else "No previous conversation."

def build_dynamic_prompt(question, context, chat_history="", query_type="GENERAL"):
    """Build appropriate prompt based on query type."""
    
    if query_type == "GREETING":
        return WELCOME_MESSAGE
    elif query_type == "TROUBLESHOOTING":
        return TROUBLESHOOTING_PROMPT.format(
            question=question,
            context=context
        )
    elif query_type == "COMPARISON":
        return COMPARISON_PROMPT.format(
            question=question,
            context=context
        )
    elif not context or len(context.strip()) < 50:
        return NO_CONTEXT_PROMPT.format(question=question)
    else:
        # Use conversational prompt if chat history exists
        if chat_history and len(chat_history) > 20:
            return CONVERSATIONAL_SYSTEM_PROMPT.format(
                chat_history=chat_history,
                context=context,
                question=question
            )
        else:
            return SYSTEM_PROMPT.format(
                context=context,
                chat_history=chat_history,
                question=question
            )