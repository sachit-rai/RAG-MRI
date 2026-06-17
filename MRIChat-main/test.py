"""
Example script demonstrating API usage for Brain Tumor MRI Analysis.
Shows the complete workflow: prediction → chat → history retrieval.
"""

import requests
import json
import time
from pathlib import Path
from typing import Optional


class BrainTumorAPI:
    """Client wrapper for Brain Tumor MRI Analysis API."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize API client.
        
        Args:
            base_url: Base URL of the API server
        """
        self.base_url = base_url
        self.session_id: Optional[str] = None
    
    def health_check(self) -> dict:
        """Check if API is healthy."""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def predict(self, image_path: str) -> dict:
        """
        Upload MRI scan and get prediction.
        
        Args:
            image_path: Path to MRI image file
            
        Returns:
            Prediction results dictionary
        """
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        with open(image_path, 'rb') as f:
            files = {'file': (Path(image_path).name, f, 'image/jpeg')}
            response = requests.post(
                f"{self.base_url}/api/v1/predict",
                files=files
            )
        
        response.raise_for_status()
        result = response.json()
        self.session_id = result['session_id']
        return result
    
    def chat(self, message: str, session_id: str = None) -> dict:
        """
        Send chat message about prediction results.
        
        Args:
            message: User's question
            session_id: Session ID (uses last prediction if not provided)
            
        Returns:
            Chat response dictionary
        """
        sid = session_id or self.session_id
        if not sid:
            raise ValueError("No active session. Run predict() first.")
        
        response = requests.post(
            f"{self.base_url}/api/v1/chat",
            json={'session_id': sid, 'message': message}
        )
        
        response.raise_for_status()
        return response.json()
    
    def get_history(self, session_id: str = None) -> dict:
        """
        Get conversation history.
        
        Args:
            session_id: Session ID (uses last prediction if not provided)
            
        Returns:
            Conversation history dictionary
        """
        sid = session_id or self.session_id
        if not sid:
            raise ValueError("No active session. Run predict() first.")
        
        response = requests.get(f"{self.base_url}/api/v1/history/{sid}")
        response.raise_for_status()
        return response.json()
    
    def delete_session(self, session_id: str = None) -> dict:
        """
        Delete chat session.
        
        Args:
            session_id: Session ID (uses last prediction if not provided)
            
        Returns:
            Success message
        """
        sid = session_id or self.session_id
        if not sid:
            raise ValueError("No active session.")
        
        response = requests.delete(f"{self.base_url}/api/v1/session/{sid}")
        response.raise_for_status()
        
        if sid == self.session_id:
            self.session_id = None
        
        return response.json()
    
    def get_tumor_types(self) -> dict:
        """Get list of tumor types the model can classify."""
        response = requests.get(f"{self.base_url}/api/v1/tumor-types")
        response.raise_for_status()
        return response.json()


def print_section(title: str):
    """Print formatted section header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_prediction(result: dict):
    """Pretty print prediction results."""
    print(f"\n🎯 Prediction Results:")
    print(f"   Session ID: {result['session_id']}")
    print(f"   Predicted Class: {result['predicted_class']}")
    print(f"   Confidence: {result['confidence']:.2%}")
    
    print(f"\n📊 Top 3 Predictions:")
    for i, (tumor_type, confidence) in enumerate(result['top_3_predictions'], 1):
        print(f"   {i}. {tumor_type}: {confidence:.2%}")
    
    print(f"\n💬 {result['message']}")


def print_chat_response(response: dict):
    """Pretty print chat response."""
    print(f"\n🤖 Assistant Response:")
    print(f"   {response['message']}")
    
    if response.get('sources'):
        print(f"\n📚 Sources ({len(response['sources'])}):")
        for i, source in enumerate(response['sources'][:3], 1):
            print(f"   {i}. {source.get('type', 'unknown')} - "
                  f"{source.get('display_name', 'N/A')}")


def main():
    """Run complete API demonstration."""
    
    print_section("Brain Tumor MRI Analysis API Demo")
    
    # Initialize client
    api = BrainTumorAPI()
    
    # Step 1: Health Check
    print_section("1. Health Check")
    try:
        health = api.health_check()
        print(f"✓ API Status: {health['status']}")
        print(f"✓ Version: {health['version']}")
        print(f"✓ Model Loaded: {health['model_loaded']}")
        print(f"✓ Vector Store Loaded: {health['vector_store_loaded']}")
    except Exception as e:
        print(f"✗ Health check failed: {e}")
        print("Make sure the API server is running!")
        return
    
    # Step 2: Get Tumor Types
    print_section("2. Available Tumor Classifications")
    try:
        types = api.get_tumor_types()
        print(f"\nThe model can classify {types['count']} tumor types:")
        for tumor_type in types['tumor_types']:
            print(f"  • {tumor_type['display_name']}")
    except Exception as e:
        print(f"✗ Failed to get tumor types: {e}")
    
    # Step 3: Make Prediction
    print_section("3. MRI Scan Analysis")
    
    # You'll need to provide an actual image path
    image_path ="/home/ansh-tyagi/Documents/extraa/Minors/image.png"
    if not image_path or not Path(image_path).exists():
        print("\n⚠️  No valid image provided. Using demo mode...")
        print("    To test with real images, run the script again with a valid image path.")
        return
    
    try:
        print(f"\n📤 Uploading: {Path(image_path).name}")
        result = api.predict(image_path)
        print_prediction(result)
    except Exception as e:
        print(f"✗ Prediction failed: {e}")
        return
    
    # Step 4: Chat Interaction
    print_section("4. Interactive Chat")
    
    questions = [
        "what is my test report?",
        "what was my first question i asked exactly?" 
        ]
    
    print("\n💬 Asking questions about the diagnosis...\n")
    
    for i, question in enumerate(questions, 1):
        print(f"\n[Question {i}] {question}")
        time.sleep(0.5)  # Brief pause for readability
        
        try:
            response = api.chat(question)
            print_chat_response(response)
        except Exception as e:
            print(f"✗ Chat failed: {e}")
            break
    
    # Step 5: Conversation History
    print_section("5. Conversation History")
    
    try:
        history = api.get_history()
        print(f"\n📜 Session: {history['session_id']}")
        print(f"📅 Created: {history['created_at']}")
        print(f"🔄 Last Updated: {history['last_updated']}")
        print(f"💬 Total Messages: {len(history['messages'])}")
        
        print("\n📝 Conversation Transcript:")
        for i, msg in enumerate(history['messages'], 1):
            role = msg['role'].upper()
            content = msg['content'][:100] + "..." if len(msg['content']) > 100 else msg['content']
            print(f"\n   [{i}] {role}:")
            print(f"       {content}")
    except Exception as e:
        print(f"✗ Failed to get history: {e}")
    
    # Step 6: Cleanup
    print_section("6. Session Cleanup")
    
    cleanup = input("\n🗑️  Delete session? (y/N): ").strip().lower()
    if cleanup == 'y':
        try:
            result = api.delete_session()
            print(f"✓ {result['message']}")
        except Exception as e:
            print(f"✗ Failed to delete session: {e}")
    else:
        print("ℹ️  Session retained. You can continue chatting using the session ID.")
    
    # Summary
    print_section("Demo Complete!")
    print("\n✨ Summary:")
    print("   • Successfully analyzed MRI scan")
    print("   • Generated AI-powered prediction")
    print("   • Had interactive medical consultation")
    print("   • Retrieved conversation history")
    print("\n📚 For more information, visit: http://localhost:8000/docs")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
    except Exception as e:
        print(f"\n\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()