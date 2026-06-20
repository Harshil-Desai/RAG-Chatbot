"""
Enhanced Assistant with better retrieval, query processing, and response validation.
"""

from langchain.chains import RetrievalQA, LLMChain
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from typing import List, Tuple, Optional, Dict
import hashlib

from rag_cache import RAGCache
import logging
import re
from datetime import datetime

from prompts import (
    SYSTEM_PROMPT,
    WELCOME_MESSAGE,
    QUERY_REFORMULATION_PROMPT,
    VALIDATION_PROMPT,
    QUERY_TYPE_CLASSIFIER,
    format_sources_for_prompt,
    format_chat_history,
    build_dynamic_prompt,
    ERROR_MESSAGES
)

logger = logging.getLogger(__name__)


class Assistant:
    """Enhanced RAG assistant with query preprocessing and response validation."""
    
    def __init__(
        self,
        system_prompt: str,
        llm,
        message_history: List[Dict],
        vector_store,
        retriever=None,
        enable_query_expansion: bool = False,
        enable_validation: bool = False,
        min_confidence_score: float = 0.5
    ):
        """
        Initialize the assistant.
        
        Args:
            system_prompt: Main system prompt template
            llm: Language model instance
            message_history: List of conversation messages
            vector_store: Vector store for retrieval
            retriever: Optional custom retriever (if None, creates default)
            enable_query_expansion: Expand queries for better retrieval
            enable_validation: Validate responses against context
            min_confidence_score: Minimum confidence for retrieval results
        """
        self.system_prompt = system_prompt
        self.llm = llm
        self.message_history = message_history
        self.vector_store = vector_store
        self.enable_query_expansion = enable_query_expansion
        self.enable_validation = enable_validation
        self.min_confidence_score = min_confidence_score
        # Optional RAG cache will be attached later by caller if desired
        self.cache: Optional[RAGCache] = None
        
        # Use provided retriever or create default
        if retriever:
            self.retriever = retriever
        else:
            self.retriever = self._create_default_retriever()
        
        # Set up QA chain
        self.qa_chain = self._setup_qa_chain()
        
        # Statistics tracking
        self.stats = {
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_sources_per_query": 0,
        }
        
        logger.info("Assistant initialized with enhanced features")

    def attach_cache(self, cache: RAGCache):
        """Attach a RAGCache instance to the assistant."""
        self.cache = cache
        logger.info("RAGCache attached to Assistant")
    
    def _create_default_retriever(self):
        """Create a default retriever with MMR search."""
        return self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10}
        )
    
    def _setup_qa_chain(self) -> RetrievalQA:
        """Set up the QA chain with custom prompt."""
        prompt = PromptTemplate(
            template=self.system_prompt,
            input_variables=["context", "question", "chat_history"]
        )
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
        
        return qa_chain
    
    def preprocess_query(self, query: str) -> str:
        """
        Clean and normalize the user query.
        
        Args:
            query: Raw user input
            
        Returns:
            Cleaned query string
        """
        # Remove extra whitespace
        query = " ".join(query.split())
        
        # Remove special characters that might interfere with search
        query = re.sub(r'[^\w\s\-\?\.]', '', query)
        
        # Truncate very long queries
        if len(query) > 500:
            query = query[:500] + "..."
            logger.warning("Query truncated due to length")
        
        return query.strip()
    
    def classify_query(self, query: str) -> str:
        """
        Simple keyword-based query classification (no LLM calls).

        Args:
            query: User query

        Returns:
            Query type classification
        """
        query_lower = query.lower()

        if any(w in query_lower for w in ["hi", "hello", "hey"]):
            return "GREETING"
        if any(w in query_lower for w in ["error", "problem", "issue", "fix", "not working"]):
            return "TROUBLESHOOTING"
        if any(w in query_lower for w in ["compare", "vs", "difference"]):
            return "COMPARISON"
        if any(w in query_lower for w in ["how", "setup", "install", "configure"]):
            return "PROCEDURE"

        return "GENERAL"
    
    def expand_query(self, query: str) -> List[str]:
        """
        DISABLED for local models - returns original query only.

        Args:
            query: Original query

        Returns:
            List containing only original query
        """
        # Query expansion disabled for local models (saves LLM calls)
        return [query]
    
    def retrieve_documents(
        self,
        query: str,
        k: int = 5
    ) -> Tuple[List[Document], List[float]]:
        """
        Retrieve relevant documents using the configured retriever.
        Scores are approximated via a lightweight similarity search for display.
        """
        try:
            # Use the configured retriever (supports BM25 ensemble, MMR, etc.)
            docs = self.retriever.invoke(query)

            if not docs:
                return [], []

            # Approximate scores for display purposes (lighter than full scored search)
            try:
                scored = self.vector_store.similarity_search_with_score(query, k=min(k, len(docs)))
                score_map = {d.page_content[:120]: round(1 / (1 + s), 3) for d, s in scored}
                scores = [score_map.get(d.page_content[:120], 0.8) for d in docs]
            except Exception:
                scores = [1.0] * len(docs)

            logger.info(f"Retrieved {len(docs)} documents")
            return docs, scores

        except Exception as e:
            logger.error(f"Document retrieval failed: {e}")
            return [], []

    def _expand_to_parent_context(self, documents: List[Document]) -> List[Document]:
        """
        Replace child chunk content with its stored parent text so the LLM
        receives a wider context window (~1600 chars) instead of a tiny snippet.
        """
        expanded = []
        for doc in documents:
            parent_text = doc.metadata.get("parent_text", "")
            if doc.metadata.get("chunk_type") == "child" and parent_text:
                expanded.append(
                    Document(page_content=parent_text, metadata=doc.metadata)
                )
            else:
                expanded.append(doc)
        return expanded
    
    def deduplicate_documents(self, documents: List[Document]) -> List[Document]:
        """Remove duplicate or highly similar documents."""
        if not documents:
            return []
        
        unique_docs = []
        seen_content = set()
        
        for doc in documents:
            # Create a normalized version for comparison
            normalized = doc.page_content.lower().strip()
            # Use first 200 chars as signature
            signature = normalized[:200]
            
            if signature not in seen_content:
                seen_content.add(signature)
                unique_docs.append(doc)
        
        logger.info(f"Deduplicated {len(documents)} to {len(unique_docs)} documents")
        return unique_docs
    
    def format_context(self, documents: List[Document], scores: List[float] = None) -> str:
        """
        Format retrieved documents concisely for local models.

        Args:
            documents: Retrieved documents
            scores: Optional relevance scores

        Returns:
            Formatted context string
        """
        if not documents:
            return "No relevant documentation found."

        context_parts = []

        # Limit to 3 most relevant documents for local models
        for i, doc in enumerate(documents[:3], 1):
            source = doc.metadata.get("source", "Unknown")
            context_parts.append(f"[{source}]\n{doc.page_content}\n")

        return "\n".join(context_parts)
    
    def validate_response(
        self,
        question: str,
        answer: str,
        context: str
    ) -> Tuple[bool, str]:
        """
        DISABLED for local models - saves LLM inference.

        Args:
            question: User question
            answer: Generated answer
            context: Retrieved context

        Returns:
            Tuple of (is_valid, explanation)
        """
        # Validation disabled for local models (saves LLM calls)
        return True, "Validation disabled"
    
    def post_process_response(self, response: str) -> str:
        """
        Clean and format the response.
        
        Args:
            response: Raw LLM response
            
        Returns:
            Cleaned response
        """
        # Remove any mentions of "context" or "documents"
        response = re.sub(
            r'\b(based on|according to|from) the (context|documents?|retrieved information)\b',
            '',
            response,
            flags=re.IGNORECASE
        )
        
        # Clean up extra whitespace
        response = re.sub(r'\n{3,}', '\n\n', response)
        response = " ".join(response.split())
        
        # Ensure proper ending
        if response and not response[-1] in '.!?':
            response += '.'
        
        return response.strip()
    
    def ask(self, question: str) -> Tuple[str, List[Document]]:
        """
        Process a user question and generate a response.
        
        Args:
            question: User's question
            
        Returns:
            Tuple of (answer, source_documents)
        """
        start_time = datetime.now()
        self.stats["total_queries"] += 1
        
        try:
            # 1. Preprocess query
            cleaned_query = self.preprocess_query(question)
            logger.info(f"Processing query: {cleaned_query[:100]}")
            
            # 2. Classify query type
            query_type = self.classify_query(cleaned_query)
            logger.info(f"Query classified as: {query_type}")
            
            # 3. Handle greetings directly
            if query_type == "GREETING":
                self.stats["successful_queries"] += 1
                return WELCOME_MESSAGE, []
            
            # 4. Retrieve documents (check retrieval cache first)
            documents = []
            scores = []

            if self.cache:
                cached = self.cache.get_cached_retrieval(cleaned_query)
                if cached:
                    try:
                        documents, scores = cached
                        logger.info("Retrieved %d documents from retrieval cache", len(documents))
                    except Exception:
                        # Unexpected format; drop through to real retrieval
                        documents, scores = [], []

            if not documents:
                documents, scores = self.retrieve_documents(cleaned_query, k=5)
                # store in cache
                if self.cache and documents:
                    try:
                        self.cache.cache_retrieval(cleaned_query, (documents, scores))
                    except Exception:
                        logger.debug("Failed to write retrieval cache", exc_info=True)
            
            # Handle no documents found
            if not documents:
                logger.warning("No relevant documents found")
                return ERROR_MESSAGES["no_context"], []
            
            # 5. Expand child chunks to parent context, then deduplicate
            documents = self._expand_to_parent_context(documents)
            documents = self.deduplicate_documents(documents)

            # 6. Format context
            context = self.format_context(documents, scores)
            
            # 7. Build chat history (reduced to 2 turns for local models)
            chat_history = format_chat_history(self.message_history, max_turns=2)
            
            # 8. Build dynamic prompt based on query type
            full_prompt = build_dynamic_prompt(
                question=cleaned_query,
                context=context,
                chat_history=chat_history,
                query_type=query_type
            )

            # Compute a context hash (stable fingerprint of returned docs)
            try:
                doc_ids = [d.metadata.get("chunk_id", "") for d in documents]
                context_hash = hashlib.md5("|".join(sorted(doc_ids)).encode()).hexdigest()
            except Exception:
                context_hash = hashlib.md5(context.encode()).hexdigest()

            # 9. Check response cache (query + context)
            if self.cache:
                cached_response = self.cache.get_cached_response(cleaned_query, context_hash)
                if cached_response:
                    logger.info("Serving response from cache for query")
                    # Update stats and return
                    self.stats["successful_queries"] += 1
                    return cached_response, documents

            # 10. Generate response
            response = self.llm.invoke(full_prompt)
            
            # 10. Post-process response
            response = self.post_process_response(response)
            
            # 11. Validate response (optional)
            if self.enable_validation:
                is_valid, validation_msg = self.validate_response(
                    cleaned_query,
                    response,
                    context
                )
                if not is_valid:
                    logger.warning(f"Response validation failed: {validation_msg}")
            
            # Cache the response for query+context
            if self.cache:
                try:
                    self.cache.cache_response(cleaned_query, context_hash, response)
                except Exception:
                    logger.debug("Failed to write response cache", exc_info=True)

            # 12. Update stats
            self.stats["successful_queries"] += 1
            self.stats["avg_sources_per_query"] = (
                (self.stats["avg_sources_per_query"] * (self.stats["total_queries"] - 1) + len(documents))
                / self.stats["total_queries"]
            )
            
            elapsed = (datetime.now() - start_time).total_seconds()
            logger.info(f"Query processed in {elapsed:.2f}s with {len(documents)} sources")
            
            return response, documents
            
        except Exception as e:
            self.stats["failed_queries"] += 1
            logger.error(f"Error processing query: {str(e)}", exc_info=True)
            return f"Sorry, I encountered an error: {str(e)}", []
    
    def get_stats(self) -> Dict:
        """Return assistant statistics."""
        return self.stats.copy()
    
    def reset_stats(self):
        """Reset statistics counters."""
        self.stats = {
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_sources_per_query": 0,
        }
        logger.info("Statistics reset")