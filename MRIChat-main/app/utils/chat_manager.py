"""
Chat session and conversation history management.
Handles LLM integration and response generation.
"""

import json
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from pathlib import Path
import uuid

from app.config import settings
from app.rag.retriever import get_retriever

# --- Existing ConversationHistory class (omitted for brevity, assume it's unchanged) ---
class ConversationHistory:
    """Manages conversation history for a chat session."""
    
    def __init__(self, session_id: str = None):
        """
        Initialize conversation history.
        
        Args:
            session_id: Unique session identifier
        """
        self.session_id = session_id or str(uuid.uuid4())
        self.messages: List[Dict] = []
        self.prediction_result: Optional[Dict] = None
        self.created_at = datetime.now()
        self.last_updated = datetime.now()
    
    def add_message(self, role: str, content: str, 
                    metadata: Dict = None) -> None:
        """
        Add a message to conversation history.
        
        Args:
            role: Message role ('user', 'assistant', 'system')
            content: Message content
            metadata: Optional metadata dictionary
        """
        message = {
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        self.messages.append(message)
        self.last_updated = datetime.now()
        
        # Trim history if too long
        if len(self.messages) > settings.MAX_HISTORY_LENGTH * 2:
            # Keep system message and recent messages
            system_msgs = [m for m in self.messages if m['role'] == 'system']
            recent_msgs = self.messages[-(settings.MAX_HISTORY_LENGTH * 2):]
            self.messages = system_msgs + recent_msgs
    
    def set_prediction(self, prediction_result: Dict) -> None:
        """Store prediction result for this session."""
        self.prediction_result = prediction_result
        self.last_updated = datetime.now()
    
    def get_messages(self, role: str = None, limit: int = None) -> List[Dict]:
        """
        Get messages from history.
        
        Args:
            role: Filter by role (optional)
            limit: Maximum number of messages to return
            
        Returns:
            List of message dictionaries
        """
        messages = self.messages
        
        if role:
            messages = [m for m in messages if m['role'] == role]
        
        if limit:
            messages = messages[-limit:]
        
        return messages
    
    def get_context_for_llm(self) -> List[Dict]:
        """
        Get formatted conversation history for LLM.
        
        Returns:
            List of message dicts with role and content
        """
        return [
            {'role': m['role'], 'content': m['content']}
            for m in self.messages
        ]
    
    def is_expired(self) -> bool:
        """Check if session has expired."""
        expiry = self.last_updated + timedelta(seconds=settings.SESSION_TIMEOUT)
        return datetime.now() > expiry
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            'session_id': self.session_id,
            'messages': self.messages,
            'prediction_result': self.prediction_result,
            'created_at': self.created_at.isoformat(),
            'last_updated': self.last_updated.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ConversationHistory':
        """Create instance from dictionary."""
        history = cls(session_id=data['session_id'])
        history.messages = data['messages']
        history.prediction_result = data.get('prediction_result')
        history.created_at = datetime.fromisoformat(data['created_at'])
        history.last_updated = datetime.fromisoformat(data['last_updated'])
        return history
# --- End of ConversationHistory class ---


class ChatManager:
    """
    Manages chat sessions and LLM interactions.
    Coordinates RAG retrieval and response generation.
    """
    
    def __init__(self):
        """Initialize chat manager with sessions storage."""
        self.sessions: Dict[str, ConversationHistory] = {}
        self.retriever = get_retriever()
        self._initialize_llm_client()
    
    def _initialize_llm_client(self):
        """Initialize LLM client based on configuration."""
        if settings.LLM_PROVIDER == "openai":
            from openai import OpenAI
            if not settings.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY not set in environment")
            # Note: OpenAI's client is often compatible with other OpenAI-like APIs
            self.llm_client = OpenAI(api_key=settings.OPENAI_API_KEY)
            
        elif settings.LLM_PROVIDER == "groq":
            from groq import Groq
            if not settings.GROQ_API_KEY:
                raise ValueError("GROQ_API_KEY not set in environment")
            # Groq's client is designed to be compatible with OpenAI's interface
            self.llm_client = Groq(api_key=settings.GROQ_API_KEY)
            
        elif settings.LLM_PROVIDER == "gemini":
            # Using the official Google Gen AI SDK
            from google import genai 
            if not settings.GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY not set in environment")
            self.llm_client = genai.Client(api_key=settings.GEMINI_API_KEY)
            
        else:
            raise ValueError(f"Unknown LLM provider: {settings.LLM_PROVIDER}")
    
    def create_session(self, prediction_result: Dict = None) -> str:
        """
        Create a new chat session.
        
        Args:
            prediction_result: Optional initial prediction result
            
        Returns:
            Session ID
        """
        history = ConversationHistory()
        
        # Add system message with context
        system_message = self._build_system_message(prediction_result)
        history.add_message('system', system_message)
        
        if prediction_result:
            history.set_prediction(prediction_result)
        
        self.sessions[history.session_id] = history
        return history.session_id
    
    def get_session(self, session_id: str) -> Optional[ConversationHistory]:
        """Get session by ID."""
        session = self.sessions.get(session_id)
        
        # Clean up expired session
        if session and session.is_expired():
            del self.sessions[session_id]
            return None
        
        return session
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            return True
        return False
    
    def _build_system_message(self, prediction_result: Dict = None) -> str:
        """Build system message with context."""
        system_msg = """You are a medical AI assistant specializing in brain tumor analysis. 
You help patients and healthcare providers understand MRI scan results and brain tumor information.

Guidelines:
-you can generate reports based on the MRI analysis results
- Provide accurate, compassionate, and evidence-based information
- Always emphasize that AI predictions are screening tools, not definitive diagnoses
- Encourage users to consult with qualified healthcare providers
- Be sensitive to the serious nature of the topic
- Cite sources from the medical knowledge base when available
- If uncertain, acknowledge limitations clearly"""
        
        if prediction_result:
            predicted_class = prediction_result.get('predicted_class', 'Unknown')
            confidence = prediction_result.get('confidence', 0)
            
            system_msg += f"\n\nCurrent Analysis Context:\n"
            system_msg += f"- Predicted tumor type: {predicted_class}\n"
            system_msg += f"- Model confidence: {confidence:.1%}\n"
            system_msg += f"- This is an AI-generated prediction and requires professional validation"
        
        return system_msg
    
    async def chat(self, session_id: str, user_message: str) -> Dict:
        """
        Process user message and generate response.
        
        Args:
            session_id: Session identifier
            user_message: User's message text
            
        Returns:
            Dictionary with response and metadata
        """
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session not found: {session_id}")
        
        # Add user message to history
        session.add_message('user', user_message)
        
        # Retrieve relevant context
        retrieved_docs = self.retriever.retrieve(
            user_message,
            prediction_result=session.prediction_result
        )
        
        # Build context from retrieved documents
        context = self._build_context(retrieved_docs)
        
        # Generate response using LLM
        response = await self._generate_response(
            session,
            user_message,
            context,
            retrieved_docs
        )
        
        # Add assistant response to history
        session.add_message(
            'assistant',
            response['content'],
            metadata={
                'sources': [doc['metadata'] for doc in retrieved_docs],
                'retrieval_count': len(retrieved_docs)
            }
        )
        
        return response
    
    def _build_context(self, retrieved_docs: List[Dict]) -> str:
        """Build context string from retrieved documents."""
        if not retrieved_docs:
            return "No specific medical information retrieved."
        
        context_parts = ["Relevant medical information:"]
        
        for i, doc in enumerate(retrieved_docs, 1):
            meta = doc['metadata']
            doc_type = meta.get('type', 'unknown')
            tumor = meta.get('display_name', meta.get('tumor_name', 'general'))
            similarity = doc['similarity']
            
            context_parts.append(
                f"\n[Source {i}] ({tumor} - {doc_type}, relevance: {similarity:.2f})"
            )
            
            # The original implementation was missing the document content, 
            # adding it for effective RAG. Assuming document structure has a 'content' field.
            content = doc.get('text', 'No content provided.') # Use 'text' or 'content' key
            context_parts.append(content)
        
        return "\n".join(context_parts)
    
    async def _generate_response(self, session: ConversationHistory,
                                 user_message: str, context: str,
                                 retrieved_docs: List[Dict]) -> Dict:
        """Generate response using LLM."""
        # Prepare messages for LLM
        messages = session.get_context_for_llm()
        
        # Add context-enriched user message
        enriched_message = f"{context}\n\nUser question: {user_message}"
        messages.append({'role': 'user', 'content': enriched_message})
        
        # Generate response based on provider
        if settings.LLM_PROVIDER == "openai":
            response_content = await self._generate_openai_response(messages)
        elif settings.LLM_PROVIDER == "groq":
            response_content = await self._generate_groq_response(messages)
        elif settings.LLM_PROVIDER == "gemini":
            response_content = await self._generate_gemini_response(messages)
        else:
             raise ValueError(f"Unknown LLM provider for generation: {settings.LLM_PROVIDER}")
        
        return {
            'content': response_content,
            'sources': [doc['metadata'] for doc in retrieved_docs],
            'session_id': session.session_id
        }
    
    async def _generate_openai_response(self, messages: List[Dict]) -> str:
        """Generate response using OpenAI API."""
        response = self.llm_client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS
        )
        return response.choices[0].message.content

    async def _generate_groq_response(self, messages: List[Dict]) -> str:
        """Generate response using Groq API (uses OpenAI SDK-like client)."""
        response = self.llm_client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS
        )
        return response.choices[0].message.content

    async def _generate_gemini_response(self, messages: List[Dict]) -> str:
        """Generate response using Gemini API."""
        from google.genai import types
        
        # Separate system message from the conversation history
        system_message = next(
            (m['content'] for m in messages if m['role'] == 'system'),
            None
        )
        
        # Convert messages to the format expected by Gemini's generate_content
        # Gemini often uses 'user'/'model' roles and 'parts' structure
        # Assuming all non-system messages are either 'user' or 'assistant'/'model'
        contents = []
        for message in messages:
            if message['role'] != 'system':
                # Convert 'assistant' to 'model' for the Gemini API
                role = 'model' if message['role'] == 'assistant' else message['role']
                
                # The Gemini Python SDK's `generate_content` method expects a list of Contents
                # which are automatically constructed from simple role/content dictionaries.
                # However, for the history, we must be careful with the roles.
                contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(message['content'])])
                )
        
        # The last message is the enriched user message, which has already been added to 'messages'
        # The `generate_content` call will handle the conversion from the final user message
        
        response = self.llm_client.models.generate_content(
            model=settings.LLM_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_message,
                temperature=settings.LLM_TEMPERATURE,
                max_output_tokens=settings.MAX_TOKENS
            )
        )
        
        return response.text


# Global chat manager instance
_chat_manager = None


def get_chat_manager() -> ChatManager:
    """Get or create global chat manager instance."""
    global _chat_manager
    if _chat_manager is None:
        _chat_manager = ChatManager()
    return _chat_manager