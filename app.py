import os
import json
from datetime import datetime
from typing import Optional, List, Dict
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from dotenv import load_dotenv
import chromadb

# Import functions from run.py
from run import (
    load_json, load_events, build_knowledge_chunks, semantic_chunk,
    build_vectorstore, get_chroma_client, retrieve_cached, preprocess_query,
    generate, handle_temporal, is_greeting, is_thanks,
    BASE_MODEL, FINETUNED_DIR, EVENTS_FILE, MASTER_FILE, HISTORY_FILE, CACHE_FILE,
    EMBED_MODEL, COLLECTION_NAME, REFUSAL, load_cache, warm_cache
)

# Load environment variables
load_dotenv()
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Global variables for model and data
model = None
tokenizer = None
embedder = None
collection = None
events = None
master = None

# In-memory session storage (use Redis/DB for production)
sessions = {}

class SessionMemory:
    """Simple in-memory conversation memory per session"""
    def __init__(self):
        self.turns = []
        self.last_event = None
        self.max_turns = 5
    
    def add(self, user_msg, bot_msg):
        self.turns.append({"user": user_msg, "bot": bot_msg})
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]
    
    def build_messages(self, system_content, user_content):
        messages = [{"role": "system", "content": system_content}]
        for t in self.turns[-self.max_turns:]:
            messages.append({"role": "user", "content": t["user"]})
            messages.append({"role": "assistant", "content": t["bot"]})
        messages.append({"role": "user", "content": user_content})
        return messages
    
    def track_event(self, answer, events_list):
        for e in events_list:
            if e["name"].lower() in answer.lower():
                self.last_event = e["name"]
                return
    
    def resolve_followup(self, query):
        # Simplified version - full implementation in run.py
        if not self.last_event:
            return query
        q = query.lower().strip()
        if any(kw in q for kw in ["it", "this", "that"]) and len(q.split()) <= 8:
            return q.replace("it", self.last_event).replace("this", self.last_event).replace("that", self.last_event)
        return query

def get_session_memory(session_id: str) -> SessionMemory:
    """Get or create session memory"""
    if session_id not in sessions:
        sessions[session_id] = SessionMemory()
    return sessions[session_id]

# Lifespan context manager for startup and shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # STARTUP
    global model, tokenizer, embedder, collection, events, master
    
    print("=" * 55)
    print("  DJS NSS CHATBOT API — INITIALIZING")
    print("=" * 55)
    
    print("\n[1/6] Loading data...")
    master = load_json(MASTER_FILE)
    events = load_events()
    print(f"       {len(events)} events loaded")
    
    print(f"[2/6] Loading embedding model ({EMBED_MODEL})...")
    embedder = SentenceTransformer(EMBED_MODEL)
    
    print("[3/6] Building knowledge base...")
    raw_chunks = build_knowledge_chunks(master, events)
    chunks = semantic_chunk(raw_chunks, embedder, threshold=0.80)
    collection = build_vectorstore(chunks, embedder)
    print(f"       {len(raw_chunks)} raw → {len(chunks)} semantic chunks → {collection.count()} vectors")
    
    print("[4/6] Loading fine-tuned model...")
    print(f"       Base: {BASE_MODEL}")
    print(f"       LoRA adapter: {FINETUNED_DIR}")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(FINETUNED_DIR, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, FINETUNED_DIR)
    model.eval()
    print(f"       Model loaded successfully")
    
    print("[5/6] Loading cache from disk...")
    cache_loaded = load_cache()
    
    print("[6/6] Warming cache with hot questions...")
    dummy_memory = SessionMemory()
    warm_cache(collection, embedder, dummy_memory, cache_loaded)
    
    print("\n[API READY] FastAPI server is ready to accept requests!\n")
    
    yield  # Server runs here
    
    # SHUTDOWN
    print("\n" + "=" * 55)
    print("  SHUTTING DOWN - CLEANING UP")
    print("=" * 55)
    
    # Delete cache file
    if os.path.exists(CACHE_FILE):
        try:
            os.remove(CACHE_FILE)
            print("[CACHE] Cleared cache file")
        except Exception as e:
            print(f"[CACHE] Warning: Failed to delete cache: {e}")
    
    # Delete chat history file
    if os.path.exists(HISTORY_FILE):
        try:
            os.remove(HISTORY_FILE)
            print("[HISTORY] Cleared chat history file")
        except Exception as e:
            print(f"[HISTORY] Warning: Failed to delete history: {e}")
    
    print("[CLEANUP] All session data cleared ✓")
    print("=" * 55 + "\n")

# Initialize FastAPI app with lifespan
app = FastAPI(
    title="DJS NSS Chatbot API",
    description="REST API for DJS NSS chatbot with RAG and fine-tuned LLM",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"

class ChatResponse(BaseModel):
    response: str
    timestamp: str
    session_id: str

class HistoryResponse(BaseModel):
    history: List[Dict[str, str]]
    total_messages: int

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "DJS NSS Chatbot API",
        "version": "1.0.0"
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint - send a message and get a response
    
    Args:
        request: ChatRequest with message and optional session_id
    
    Returns:
        ChatResponse with bot's reply
    """
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    
    user_input = request.message.strip()
    session_id = request.session_id
    memory = get_session_memory(session_id)
    
    # Handle greetings
    if is_greeting(user_input):
        response = "Hello! 👋 I'm the DJS NSS chatbot. How can I help you with NSS-related queries?"
        memory.add(user_input, response)
        return ChatResponse(
            response=response,
            timestamp=datetime.now().isoformat(),
            session_id=session_id
        )
    
    # Handle thanks
    if is_thanks(user_input):
        response = "You're welcome! Let me know if you have any other NSS questions. 😊"
        memory.add(user_input, response)
        return ChatResponse(
            response=response,
            timestamp=datetime.now().isoformat(),
            session_id=session_id
        )
    
    # Handle temporal queries
    temporal = handle_temporal(user_input, events)
    if temporal:
        memory.add(user_input, temporal)
        memory.track_event(temporal, events)
        return ChatResponse(
            response=temporal,
            timestamp=datetime.now().isoformat(),
            session_id=session_id
        )
    
    # Preprocess → Retrieve → Generate
    processed = preprocess_query(user_input, memory)
    docs = retrieve_cached(processed, collection, embedder)
    
    if not docs:
        memory.add(user_input, REFUSAL)
        return ChatResponse(
            response=REFUSAL,
            timestamp=datetime.now().isoformat(),
            session_id=session_id
        )
    
    answer = generate(processed, docs, memory, model, tokenizer)
    memory.add(user_input, answer)
    memory.track_event(answer, events)
    
    return ChatResponse(
        response=answer,
        timestamp=datetime.now().isoformat(),
        session_id=session_id
    )

@app.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str):
    """
    Get conversation history for a session
    
    Args:
        session_id: Session identifier
    
    Returns:
        HistoryResponse with conversation history
    """
    memory = get_session_memory(session_id)
    
    return HistoryResponse(
        history=memory.turns,
        total_messages=len(memory.turns)
    )

@app.delete("/history/{session_id}")
async def clear_history(session_id: str):
    """
    Clear conversation history for a session
    
    Args:
        session_id: Session identifier
    
    Returns:
        Success message
    """
    if session_id in sessions:
        del sessions[session_id]
        return {"message": f"History cleared for session {session_id}"}
    else:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")

@app.get("/sessions")
async def list_sessions():
    """
    List all active sessions
    
    Returns:
        List of session IDs and their message counts
    """
    return {
        "sessions": [
            {
                "session_id": sid,
                "message_count": len(memory.turns)
            }
            for sid, memory in sessions.items()
        ],
        "total_sessions": len(sessions)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
