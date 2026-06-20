"""
Enhanced Streamlit GUI with better UX, source display, and feedback mechanisms.
"""

import streamlit as st
from typing import List, Optional
from datetime import datetime
import re


class AssistantGUI:
    """Enhanced GUI with better formatting, source display, and user feedback."""
    
    def __init__(self, assistant):
        """Initialize GUI with assistant instance."""
        self.assistant = assistant
        
        # Initialize feedback tracking
        if "feedback" not in st.session_state:
            st.session_state.feedback = {}
    
    def _format_message_content(self, content: str) -> str:
        """Format message content for better display."""
        # Add proper spacing for lists
        content = re.sub(r'(\d+\.)\s', r'\n\1 ', content)
        
        # Ensure code blocks are properly formatted
        content = re.sub(r'```(\w+)?\n', r'\n```\1\n', content)
        
        return content
    
    def _display_message(self, message: dict, message_idx: int):
        """Display a single message with formatting."""
        role = message["role"]
        content = message["content"]
        
        with st.chat_message(role):
            # Format and display content
            formatted_content = self._format_message_content(content)
            st.markdown(formatted_content)
            
            # Add feedback buttons for AI responses (except welcome)
            if role == "ai" and message_idx > 0:
                self._render_feedback_buttons(message_idx)
    
    def _render_feedback_buttons(self, message_idx: int):
        """Render thumbs up/down feedback buttons."""
        feedback_key = f"feedback_{message_idx}"
        
        # Create columns for feedback buttons
        col1, col2, col3 = st.columns([1, 1, 10])
        
        with col1:
            if st.button("👍", key=f"up_{message_idx}", help="Helpful response"):
                st.session_state.feedback[feedback_key] = "positive"
                st.toast("Thanks for your feedback! 👍", icon="✅")
        
        with col2:
            if st.button("👎", key=f"down_{message_idx}", help="Not helpful"):
                st.session_state.feedback[feedback_key] = "negative"
                st.toast("Thanks for your feedback. We'll improve! 👎", icon="ℹ️")
        
        # Show feedback status
        if feedback_key in st.session_state.feedback:
            with col3:
                feedback_type = st.session_state.feedback[feedback_key]
                emoji = "👍" if feedback_type == "positive" else "👎"
                st.caption(f"{emoji} Feedback recorded")
    
    def _display_sources(
        self,
        sources: List,
        show_full_content: bool = False,
        max_preview_length: int = 300
    ):
        """
        Display source documents in an organized, user-friendly way.
        
        Args:
            sources: List of source documents
            show_full_content: Show full content or preview
            max_preview_length: Max chars for preview
        """
        if not sources:
            return
        
        st.markdown("---")
        st.markdown("### 📚 Source Documents")
        
        # Summary statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Sources", len(sources))
        with col2:
            unique_files = len(set(doc.metadata.get("source", "Unknown") for doc in sources))
            st.metric("Unique Files", unique_files)
        with col3:
            avg_length = sum(len(doc.page_content) for doc in sources) // len(sources)
            st.metric("Avg Length", f"{avg_length} chars")
        
        st.markdown("")
        
        # Group sources by file
        sources_by_file = {}
        for doc in sources:
            source_file = doc.metadata.get("source", "Unknown")
            if source_file not in sources_by_file:
                sources_by_file[source_file] = []
            sources_by_file[source_file].append(doc)
        
        # Display sources grouped by file
        for file_name, docs in sources_by_file.items():
            with st.expander(f"📄 **{file_name}** ({len(docs)} chunk{'s' if len(docs) > 1 else ''})"):
                for i, doc in enumerate(docs, 1):
                    # Extract metadata
                    page = doc.metadata.get("page", "N/A")
                    chunk_id = doc.metadata.get("chunk_id", "N/A")
                    
                    # Display metadata
                    st.markdown(f"**Chunk {i}** • Page: {page} • ID: `{chunk_id}`")
                    
                    # Display content
                    content = doc.page_content
                    
                    if show_full_content or len(content) <= max_preview_length:
                        # Show full content
                        st.markdown(f"```\n{content}\n```")
                    else:
                        # Show preview with expand option
                        preview = content[:max_preview_length] + "..."
                        st.markdown(f"```\n{preview}\n```")
                        
                        # Show full content in nested expander
                        with st.expander("📖 Show full content"):
                            st.markdown(f"```\n{content}\n```")
                    
                    # Add copy button
                    col1, col2 = st.columns([1, 5])
                    with col1:
                        if st.button(
                            "📋 Copy",
                            key=f"copy_{file_name}_{i}",
                            help="Copy this chunk to clipboard"
                        ):
                            st.code(content, language="text")
                            st.toast("Content ready to copy!", icon="📋")
                    
                    if i < len(docs):
                        st.markdown("---")
    
    def _render_query_suggestions(self):
        """Render suggested queries for users."""
        st.markdown("### Try asking:")

        suggestions = [
            "What are the product specifications?",
            "How do I set up or install the product?",
            "How do I troubleshoot this issue?",
            "What are the key features and capabilities?"
        ]
        
        cols = st.columns(len(suggestions))
        for col, suggestion in zip(cols, suggestions):
            with col:
                if st.button(
                    suggestion,
                    key=f"suggest_{suggestion}",
                    use_container_width=True
                ):
                    # Simulate user input
                    st.session_state.suggested_query = suggestion
    
    def _render_input_area(self):
        """Render the chat input area with enhancements."""
        # Check for suggested query
        suggested_query = st.session_state.get("suggested_query", None)
        
        if suggested_query:
            # Process suggested query
            prompt = suggested_query
            st.session_state.suggested_query = None  # Clear it
        else:
            # Normal input
            prompt = st.chat_input(
                "Ask me anything about the product...",
                key="user_input"
            )
        
        return prompt
    
    def _show_processing_status(self):
        """Show processing status with progress."""
        with st.status("🤖 Processing your question...", expanded=True) as status:
            st.write("🔍 Retrieving relevant documents...")
            st.write("🧠 Generating response...")
            st.write("✅ Done!")
            status.update(label="✅ Response ready!", state="complete")
    
    def _render_stats_panel(self):
        """Render assistant statistics in the main area."""
        if hasattr(self.assistant, 'get_stats'):
            stats = self.assistant.get_stats()
            
            st.markdown("### 📊 Session Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Total Queries",
                    stats.get("total_queries", 0),
                    help="Number of questions asked"
                )
            
            with col2:
                st.metric(
                    "Successful",
                    stats.get("successful_queries", 0),
                    help="Successfully answered queries"
                )
            
            with col3:
                success_rate = 0
                if stats.get("total_queries", 0) > 0:
                    success_rate = (
                        stats.get("successful_queries", 0) /
                        stats.get("total_queries", 1) * 100
                    )
                st.metric(
                    "Success Rate",
                    f"{success_rate:.1f}%",
                    help="Percentage of successful responses"
                )
            
            with col4:
                st.metric(
                    "Avg Sources",
                    f"{stats.get('avg_sources_per_query', 0):.1f}",
                    help="Average sources per query"
                )
    
    def render(self):
        """Main render method for the GUI."""

        # Header with title
        st.title("📚 Technical Support Assistant")
        st.caption("Powered by AI • Ask me anything about your products and services")
        
        # Check if this is first interaction
        if len(st.session_state.messages) == 1:  # Only welcome message
            # Show suggestions for new users
            self._render_query_suggestions()
        
        # Display chat messages
        for idx, message in enumerate(st.session_state.messages):
            self._display_message(message, idx)
        
        # Handle user input
        prompt = self._render_input_area()
        
        if prompt:
            # Display user message
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Get assistant response
            with st.chat_message("ai"):
                # Show processing status
                with st.spinner("Thinking..."):
                    try:
                        response, sources = self.assistant.ask(prompt)
                        
                        # Display response
                        formatted_response = self._format_message_content(response)
                        st.markdown(formatted_response)
                        
                        # Display sources
                        if sources:
                            self._display_sources(sources, show_full_content=False)
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        st.info("Please try rephrasing your question or contact support.")
                        response = f"Error: {str(e)}"
                        sources = []
            
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "ai", "content": response})
            
            # Rerun to show feedback buttons
            st.rerun()
        
        # Show stats at bottom (collapsible)
        st.markdown("---")
        with st.expander("📊 View Session Statistics"):
            self._render_stats_panel()
        
        # Footer
        st.markdown("---")
        st.caption(
            "💡 Tip: Be specific in your questions for better results. "
            "You can ask about products, troubleshooting, specifications, and procedures."
        )