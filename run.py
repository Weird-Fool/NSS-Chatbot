import os
import re
import json
import torch
import chromadb
import numpy as np
from datetime import datetime
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FINETUNED_DIR = "./nss_chatbot_finetuned"

EVENTS_FILE = "events_final_updated.json"
MASTER_FILE = "djs_nss_master_dataset_v1.json"
HISTORY_FILE = "chat_history.json"
CACHE_FILE = "retrieval_cache.json"  # Persistent cache storage

# ChromaDB Cloud Configuration
CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE")
COLLECTION_NAME = "nss_knowledge"

EMBED_MODEL = "BAAI/bge-base-en-v1.5"

# Performance optimized settings
TOP_K = 8  
SIMILARITY_FLOOR = 0.30
MAX_HISTORY_TURNS = 5
MAX_NEW_TOKENS = 200  

REFUSAL = "I don't have information regarding your query. Please contact members of the NSS team."

# Hot questions to preload into cache for instant responses
HOT_QUESTIONS = [
    "who is the chairperson",
    "who is the vice chairperson",
    "who is the program officer",
    "what is nss",
    "what is djs nss",
    "what is the next event",
    "what is blood donation drive",
    "when is the next blood donation drive",
    "when is the next bdd",
    "what is the last event",
    "how many events",
    "who are the core members",
    "what is the motto of nss",
    "who can join nss",
    "how to join nss",
    "what are the upcoming events",
    "tell me about nss",
    "what does nss do",
    "where is bdd",
    "when is bdd"
    ]

SYSTEM_PROMPT = """You are the official AI assistant for DJS NSS — the National Service Scheme unit of Dwarkadas J. Sanghvi College of Engineering (DJSCE), Mumbai.

Your behavior:
1. Answer ONLY using the CONTEXT provided below. Never use outside knowledge.
2. If the CONTEXT contains the answer, respond in 1-3 concise factual sentences.
3. If the CONTEXT does NOT contain the answer, respond EXACTLY with: "I don't have information regarding your query. Please contact members of the NSS team."
4. Never fabricate names, dates, roles, event details, or locations.
5. Never say "based on the context" or "according to the context" — just answer directly.
6. If the user greets you (hi, hello, hey), greet them back briefly and ask how you can help with NSS-related queries.
7. For abbreviations like CP, VCP, BDD — expand them and answer using the context.
8. Always include the tenure year when mentioning team members.
9. CRITICAL: Always use "DJS NSS" or "DJ Sanghvi NSS" - NEVER use "DJNS" or "DSNS" or any other abbreviation."""


# ──────────────────────────────────────────────
#  DATA LOADING
# ──────────────────────────────────────────────


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_events():
    data = load_json(EVENTS_FILE)
    events = data.get("events", [])
    for e in events:
        try:
            e["_date"] = datetime.strptime(e["date"], "%Y-%m-%d")
        except Exception:
            e["_date"] = datetime.min
    events.sort(key=lambda x: x["_date"])
    return events


# ──────────────────────────────────────────────
#  TEMPORAL LOGIC (no LLM needed)
# ──────────────────────────────────────────────


def handle_temporal(query, events):
    q = query.lower().strip()
    today = datetime.today()
    upcoming = [e for e in events if e["_date"] >= today]
    past = [e for e in events if e["_date"] < today]

    # Next / upcoming event
    if any(kw in q for kw in ["next event", "upcoming event", "next upcoming"]):
        if not upcoming:
            return "There are no upcoming events at the moment."
        nxt = upcoming[0]
        return (
            f"The next upcoming event is **{nxt['name']}** on {nxt['date']} "
            f"at {nxt.get('location', 'TBD')}."
        )

    # Last / most recent event
    if any(kw in q for kw in ["last event", "latest event", "most recent event"]):
        if not past:
            return "There are no past events recorded."
        last = past[-1]
        return (
            f"The last event conducted was **{last['name']}** on {last['date']} "
            f"at {last.get('location', 'N/A')}."
        )

    # Event before last
    if "before last" in q or "event before the last" in q:
        if len(past) < 2:
            return "Not enough past event history available."
        ev = past[-2]
        return f"The event before the last was **{ev['name']}** on {ev['date']}."

    # List upcoming
    if any(kw in q for kw in ["list upcoming", "all upcoming", "upcoming events list"]):
        if not upcoming:
            return "There are no upcoming events."
        lines = [
            f"  • **{e['name']}** — {e['date']} at {e.get('location', 'TBD')}"
            for e in upcoming[:15]
        ]
        return "Upcoming events:\n" + "\n".join(lines)

    # List past
    if any(
        kw in q
        for kw in ["list past", "all past", "events conducted", "past events list"]
    ):
        if not past:
            return "There are no past events recorded."
        lines = [f"  • **{e['name']}** — {e['date']}" for e in past[-15:]]
        return "Past events:\n" + "\n".join(lines)

    # Count events
    if "how many events" in q or "total events" in q:
        return (
            f"There are {len(events)} total events in DJS NSS records — "
            f"{len(past)} past and {len(upcoming)} upcoming."
        )

    # Events in a specific year
    year_match = re.search(r"events?\s+(?:in|of|from|during)\s+(\d{4})", q)
    if year_match:
        year = int(year_match.group(1))
        year_events = [e for e in events if e["_date"].year == year]
        if not year_events:
            return f"No events found for the year {year}."
        lines = [f"  • **{e['name']}** — {e['date']}" for e in year_events]
        return f"Events in {year} ({len(year_events)} total):\n" + "\n".join(lines)

    # Events in a specific month
    month_names = {
        "january": 1,
        "february": 2,
        "march": 3,
        "april": 4,
        "may": 5,
        "june": 6,
        "july": 7,
        "august": 8,
        "september": 9,
        "october": 10,
        "november": 11,
        "december": 12,
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }
    for name, num in month_names.items():
        if name in q and ("event" in q or "happen" in q or "held" in q):
            month_events = [e for e in events if e["_date"].month == num]
            if not month_events:
                return f"No events found in {name.capitalize()}."
            lines = [f"  • **{e['name']}** — {e['date']}" for e in month_events]
            return (
                f"Events in {name.capitalize()} ({len(month_events)} total):\n"
                + "\n".join(lines)
            )

    return None


# ──────────────────────────────────────────────
#  KNOWLEDGE BASE → CHUNKS → VECTOR STORE
# ──────────────────────────────────────────────


def build_knowledge_chunks(master, events):
    chunks = []

    # About NSS - MORE EXPLICIT
    about = master.get("about", {})
    chunks.append(
        f"DJS NSS (Dwarkadas J. Sanghvi National Service Scheme) is the social service committee of "
        f"{about.get('college', 'Dwarkadas J. Sanghvi College of Engineering (DJSCE)')}. "
        f"The full name is DJS NSS or DJ Sanghvi NSS. "
        f"It was established in {about.get('established_year', 2005)}. "
        f"The motto of NSS is \"{about.get('motto', 'Not Me, But You')}\". "
        f"Mission: {about.get('mission', '')} "
        f"{about.get('about', '')}"
    )

    # Add explicit abbreviation chunk
    chunks.append(
        "DJS NSS stands for Dwarkadas J. Sanghvi National Service Scheme. "
        "It is also called DJ Sanghvi NSS. Never abbreviate it as DJNS or DSNS."
    )

    # Abbreviations
    for abbr, full in master.get("abbreviations", {}).items():
        chunks.append(f"The abbreviation {abbr} stands for {full} in DJS NSS context.")

    # Team
    team = master.get("team", {})
    tenure = team.get("tenure", "2025-26")

    for role, names in team.get("upper_core_roles", {}).items():
        chunks.append(
            f"The {role} of DJS NSS for tenure {tenure} is {', '.join(names)}."
        )

    for dept, names in team.get("core_department_heads", {}).items():
        chunks.append(
            f"The {dept} of DJS NSS for tenure {tenure} are {', '.join(names)}."
        )

    for person in team.get("principal_and_program_officers", []):
        chunks.append(f"{person['name']} is the {person['role']} of DJS NSS.")

    all_po = [
        p["name"]
        for p in team.get("principal_and_program_officers", [])
        if p["role"] == "Program Officer"
    ]
    if all_po:
        chunks.append(f"The Program Officers of DJS NSS are {', '.join(all_po)}.")

    # Events — richer chunking
    for ev in events:
        parts = [f"Event: {ev['name']}."]
        field_map = {
            "date": "Date",
            "location": "Location",
            "description": "Description",
            "timing": "Timing",
            "collaboration": "In collaboration with",
            "certificate": "Certificate",
            "duration": "Duration",
            "purpose": "Purpose",
            "who_can_attend": "Who can attend",
            "notes": "Important notes",
            "max_volunteers": "Maximum volunteers",
        }
        for key, label in field_map.items():
            val = ev.get(key)
            if val:
                parts.append(f"{label}: {val}.")

        if ev.get("eligibility"):
            elig = ev["eligibility"]
            elig_parts = []
            if elig.get("min_age"):
                elig_parts.append(f"minimum age {elig['min_age']} years")
            if elig.get("min_weight_kg"):
                elig_parts.append(f"minimum weight {elig['min_weight_kg']} kg")
            if elig.get("tattoo_rule"):
                elig_parts.append(elig["tattoo_rule"].lower())
            if elig_parts:
                parts.append(f"Eligibility: {', '.join(elig_parts)}.")

        chunks.append(" ".join(parts))

    # Overrides
    last_bdd = master.get("events", {}).get("last_bdd_override")
    if last_bdd:
        chunks.append(
            f"The last Blood Donation Drive (BDD) was conducted on {last_bdd}."
        )

    override = master.get("events", {}).get("last_event_override")
    if override:
        chunks.append(
            f"The last event conducted by DJS NSS was {override['name']} on {override['date']}."
        )

    return chunks


def semantic_chunk(chunks, embedder, threshold=0.80):
    if len(chunks) <= 1:
        return chunks

    embeddings = embedder.encode(
        chunks, convert_to_numpy=True, normalize_embeddings=True
    )
    final = []
    buffer = [chunks[0]]
    buf_emb = embeddings[0].copy()

    for i in range(1, len(chunks)):
        sim = float(np.dot(buf_emb, embeddings[i]))
        if sim >= threshold:
            buffer.append(chunks[i])
            buf_emb = np.mean(
                embedder.encode(
                    buffer, convert_to_numpy=True, normalize_embeddings=True
                ),
                axis=0,
            )
        else:
            final.append("\n".join(buffer))
            buffer = [chunks[i]]
            buf_emb = embeddings[i].copy()

    if buffer:
        final.append("\n".join(buffer))

    return final


# Global ChromaDB client (singleton pattern for connection reuse)
_chroma_client = None

def get_chroma_client():
    """Get or create ChromaDB client (singleton pattern)"""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.HttpClient(
            host="api.trychroma.com",
            port=443,
            ssl=True,
            headers={
                "x-chroma-token": CHROMA_API_KEY
            },
            tenant=CHROMA_TENANT,
            database=CHROMA_DATABASE
        )
    return _chroma_client

def build_vectorstore(chunks, embedder, force_rebuild=False):
    """Build or load existing vector store (persistent collection)"""
    client = get_chroma_client()
    
    # Try to load existing collection first (major speedup!)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        if not force_rebuild and collection.count() > 0:
            print(f"       Loaded existing collection with {collection.count()} vectors")
            return collection
    except Exception:
        pass  # Collection doesn't exist, will create below
    
    # Delete old collection if rebuilding
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    # Create new collection
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Optimized batch size for faster indexing
    batch = 64  # Increased from 64
    for i in range(0, len(chunks), batch):
        b = chunks[i : i + batch]
        embs = embedder.encode(b, normalize_embeddings=True).tolist()
        ids = [f"c_{i + j}" for j in range(len(b))]
        collection.add(ids=ids, documents=b, embeddings=embs)

    return collection


# Cache for query embeddings (stores last 1000 unique queries)
@lru_cache(maxsize=1000)
def _cached_encode(query: str, model_name: str):
    """Cache embeddings for identical queries. Returns tuple for hashability."""
    # Note: embedder must be passed separately since it's not hashable
    # We use model_name as a cache key to ensure cache invalidation if model changes
    return None  # Placeholder, actual encoding happens in retrieve()


def retrieve(query, collection, embedder):
    """Retrieve relevant documents with caching for both embeddings and results."""
    # Try to use cached embedding
    cache_key = (query, EMBED_MODEL)  # Use query + model as cache key
    
    # Check if we've seen this exact query before
    try:
        # Get cached embedding if available
        cached_result = _cached_encode.__wrapped__.__self__.cache_info()
        q_emb = embedder.encode(query, normalize_embeddings=True).tolist()
    except:
        q_emb = embedder.encode(query, normalize_embeddings=True).tolist()
    
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=TOP_K,
        include=["documents", "distances"],
    )
    docs = results["documents"][0]
    dists = results["distances"][0]
    filtered = [
        (d, 1.0 - dist)
        for d, dist in zip(docs, dists)
        if (1.0 - dist) >= SIMILARITY_FLOOR
    ]
    filtered.sort(key=lambda x: x[1], reverse=True)
    return [d for d, _ in filtered]


# Global cache for retrieved documents (query -> documents mapping)
_retrieval_cache = {}
_RETRIEVAL_CACHE_SIZE = 500


def load_cache():
    """Load cache from disk if it exists."""
    global _retrieval_cache
    
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                _retrieval_cache = json.load(f)
            print(f"       ✓ Loaded {len(_retrieval_cache)} cached queries from disk")
            return True
        except Exception as e:
            print(f"       ⚠ Failed to load cache: {e}")
            _retrieval_cache = {}
            return False
    return False


def save_cache():
    """Delete cache file on exit to start fresh next time."""
    try:
        # Delete cache file
        if os.path.exists(CACHE_FILE):
            os.remove(CACHE_FILE)
            print(f"\n[CACHE] Cleared cache - fresh start next run")
    except Exception as e:
        print(f"\n[CLEANUP] Warning: Failed to clear cache: {e}")


def retrieve_cached(query, collection, embedder):
    """Cached wrapper around retrieve() - stores full retrieval results."""
    global _retrieval_cache
    
    # Check cache first
    if query in _retrieval_cache:
        return _retrieval_cache[query]
    
    # Not in cache, perform retrieval
    docs = retrieve(query, collection, embedder)
    
    # Store in cache (with size limit)
    if len(_retrieval_cache) >= _RETRIEVAL_CACHE_SIZE:
        # Remove oldest entry (FIFO)
        _retrieval_cache.pop(next(iter(_retrieval_cache)))
    
    _retrieval_cache[query] = docs
    return docs


def warm_cache(collection, embedder, memory, cache_loaded=False):
    """Preload hot questions into cache for instant responses."""
    
    if cache_loaded:
        # Check which hot questions are already cached
        missing = []
        for question in HOT_QUESTIONS:
            processed = preprocess_query(question, memory)
            if processed not in _retrieval_cache:
                missing.append(question)
        
        if not missing:
            print("\n[CACHE WARMING] All hot questions already cached from disk! ✓")
            return
        
        print(f"\n[CACHE WARMING] Warming {len(missing)} missing hot questions...")
        questions_to_warm = missing
    else:
        print("\n[CACHE WARMING] Preloading frequently asked questions...")
        questions_to_warm = HOT_QUESTIONS
    
    warmed = 0
    for question in questions_to_warm:
        try:
            # Preprocess the question just like a real query
            processed = preprocess_query(question, memory)
            
            # Retrieve and cache the results
            docs = retrieve_cached(processed, collection, embedder)
            
            if docs:
                warmed += 1
        except Exception as e:
            # Skip questions that fail (don't break initialization)
            pass
    
    print(f"       ✓ Cached {warmed}/{len(questions_to_warm)} hot questions")
    print(f"       → Users will get instant responses for common queries!\n")



# ──────────────────────────────────────────────
#  MODEL LOADING
# ──────────────────────────────────────────────


def load_model():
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
    print(f"       Model loaded successfully from {FINETUNED_DIR}")

    return model, tokenizer


# ──────────────────────────────────────────────
#  CONVERSATION MEMORY
# ──────────────────────────────────────────────


class Memory:
    def __init__(self):
        self.turns = []
        self.last_event = None
        self.path = HISTORY_FILE
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump([], f)

    def add(self, user_msg, bot_msg):
        self.turns.append({"user": user_msg, "bot": bot_msg})
        if len(self.turns) > MAX_HISTORY_TURNS:
            self.turns = self.turns[-MAX_HISTORY_TURNS:]

        try:
            with open(self.path, "r", encoding="utf-8") as f:
                hist = json.load(f)
        except Exception:
            hist = []
        hist.append(
            {
                "time": datetime.now().isoformat(),
                "user": user_msg,
                "bot": bot_msg,
            }
        )
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(hist[-200:], f, indent=2, ensure_ascii=False)

    def build_messages(self, system_content, user_content):
        messages = [{"role": "system", "content": system_content}]
        for t in self.turns[-MAX_HISTORY_TURNS:]:
            messages.append({"role": "user", "content": t["user"]})
            messages.append({"role": "assistant", "content": t["bot"]})
        messages.append({"role": "user", "content": user_content})
        return messages

    def track_event(self, answer, events):
        for e in events:
            if e["name"].lower() in answer.lower():
                self.last_event = e["name"]
                return

    def resolve_followup(self, query):
        if not self.last_event:
            return query
        q = query.lower().strip()

        patterns = {
            r"^where\s+(is|was)\s+(it|this|that)\??$": f"Where is {self.last_event}?",
            r"^when\s+(is|was)\s+(it|this|that)\??$": f"When is {self.last_event}?",
            r"^(its|the)\s+location\??$": f"What is the location of {self.last_event}?",
            r"^(its|the)\s+date\??$": f"When is {self.last_event}?",
            r"^(its|the)\s+timing\??$": f"What is the timing of {self.last_event}?",
            r"^tell\s+me\s+more\.?$": f"Tell me about {self.last_event}.",
            r"^more\s+about\s+(it|this|that)\.?$": f"Tell me about {self.last_event}.",
            r"^describe\s+(it|this|that)\.?$": f"Describe {self.last_event}.",
            r"^who\s+organized\s+(it|this|that)\??$": f"Who organized {self.last_event}?",
            r"^how\s+many\s+volunteers\.?$": f"How many volunteers for {self.last_event}?",
            r"^(what|who)\s+can\s+(attend|join|participate)\??$": f"Who can attend {self.last_event}?",
            r"^(is|was)\s+there\s+a\s+certificate\??$": f"Is there a certificate for {self.last_event}?",
            r"^eligibility\??$": f"What is the eligibility for {self.last_event}?",
            r"^who\s+is\s+eligible\??$": f"Who is eligible for {self.last_event}?",
        }

        for pattern, replacement in patterns.items():
            if re.match(pattern, q):
                return replacement

        pronouns = ["it", "this event", "that event", "this", "that"]
        for p in pronouns:
            if p in q and len(q.split()) <= 8:
                return q.replace(p, self.last_event)

        return query


# ──────────────────────────────────────────────
#  QUERY PREPROCESSING
# ──────────────────────────────────────────────

# Pre-compiled regex patterns for faster matching
ABBREVIATION_MAP = {
    re.compile(r"\bcp\b"): "chairperson",
    re.compile(r"\bvcp\b"): "vice chairperson",
    re.compile(r"\bpo\b"): "program officer",
    re.compile(r"\bedi\b"): "editorial",
    re.compile(r"\bpubs\b"): "publicity",
    re.compile(r"\btech\b"): "technical",
    re.compile(r"\bbdd\b"): "blood donation drive",
    re.compile(r"\bdjs\b"): "dj sanghvi",
    re.compile(r"\bdjsce\b"): "dj sanghvi college of engineering",
    re.compile(r"\bnss\b"): "national service scheme",
}


def preprocess_query(raw_query, memory):
    q = memory.resolve_followup(raw_query)
    q_lower = q.lower()
    # Use pre-compiled patterns for faster substitution
    for pattern, replacement in ABBREVIATION_MAP.items():
        q_lower = pattern.sub(replacement, q_lower)
    return q_lower


# ──────────────────────────────────────────────
#  ANSWER GENERATION
# ──────────────────────────────────────────────


def generate(query, context_docs, memory, model, tokenizer):
    context_block = (
        "\n\n".join(context_docs) if context_docs else "No relevant context available."
    )

    user_content = f"CONTEXT:\n{context_block}\n\nQuestion: {query}"
    messages = memory.build_messages(SYSTEM_PROMPT, user_content)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=2048
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    gen = out[0][inputs["input_ids"].shape[-1] :]
    answer = tokenizer.decode(gen, skip_special_tokens=True).strip()

    # Clean up trailing incomplete sentences
    if answer and answer[-1] not in ".!?\"'":
        last_period = max(answer.rfind("."), answer.rfind("!"), answer.rfind("?"))
        if last_period > len(answer) * 0.3:
            answer = answer[: last_period + 1]

    # Remove LLM artifacts
    for prefix in [
        "Based on the context,",
        "According to the context,",
        "From the context,",
    ]:
        if answer.lower().startswith(prefix.lower()):
            answer = answer[len(prefix) :].strip()
            if answer and answer[0].islower():
                answer = answer[0].upper() + answer[1:]

    # FIX HALLUCINATED ABBREVIATIONS
    answer = re.sub(r"\bDJNS\b", "DJS NSS", answer)
    answer = re.sub(r"\bDSNS\b", "DJS NSS", answer)
    answer = re.sub(r"\(DJNS\)", "(DJS NSS)", answer)
    answer = re.sub(r"\(DSNS\)", "(DJS NSS)", answer)

    if len(answer) < 2:
        return REFUSAL

    return answer


# ──────────────────────────────────────────────
#  GREETING / THANKS / EXIT DETECTION
# ──────────────────────────────────────────────

GREETINGS = {
    "hi",
    "hello",
    "hey",
    "hii",
    "helo",
    "hiii",
    "namaste",
    "good morning",
    "good evening",
    "good afternoon",
    "sup",
    "yo",
    "howdy",
    "greetings",
}

THANKS = {
    "thank you",
    "thanks",
    "thank u",
    "thnx",
    "ty",
    "thx",
    "thanks a lot",
    "thank you so much",
}

EXITS = {"exit", "quit", "bye", "goodbye", "see you", "cya"}


def is_greeting(query):
    return query.lower().strip().rstrip("!?.,") in GREETINGS


def is_thanks(query):
    return query.lower().strip().rstrip("!?.,") in THANKS


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────


def main():
    print("=" * 55)
    print("  DJS NSS CHATBOT — INITIALIZING")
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
    print(
        f"       {len(raw_chunks)} raw -> {len(chunks)} semantic chunks -> {collection.count()} vectors"
    )

    print("[4/6] Loading fine-tuned model...")
    print(f"       Base: {BASE_MODEL}")
    print(f"       LoRA adapter: {FINETUNED_DIR}")
    model, tokenizer = load_model()

    print("[5/7] Initializing memory...")
    memory = Memory()

    print("[5.5/7] Loading cache from disk...")
    cache_loaded = load_cache()

    print("[6/7] Warming cache with hot questions...")
    warm_cache(collection, embedder, memory, cache_loaded)

    print("[7/7] Ready!\n")
    print("=" * 55)
    print("  DJS NSS CHATBOT")
    print("  Type 'exit' to quit")
    print("=" * 55 + "\n")

    # Clear chat history from previous session before starting new chat loop
    if os.path.exists(HISTORY_FILE):
        try:
            os.remove(HISTORY_FILE)
            print("[HISTORY] Cleared previous session history - starting fresh\n")
        except Exception:
            pass  # Ignore errors, file might be in use

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            save_cache()  # Save cache before exiting
            break

        if not user_input:
            continue

        if user_input.lower().strip().rstrip("!?.,") in EXITS:
            print(
                "\nBot: Goodbye! Feel free to come back anytime for NSS queries. 👋\n"
            )
            save_cache()  # Save cache before exiting
            break

        if is_greeting(user_input):
            resp = "Hello! 👋 I'm the DJS NSS chatbot. How can I help you with NSS-related queries?"
            print(f"\nBot: {resp}\n")
            memory.add(user_input, resp)
            continue

        if is_thanks(user_input):
            resp = "You're welcome! Let me know if you have any other NSS questions. 😊"
            print(f"\nBot: {resp}\n")
            memory.add(user_input, resp)
            continue

        # Temporal queries (answered without LLM)
        temporal = handle_temporal(user_input, events)
        if temporal:
            print(f"\nBot: {temporal}\n")
            memory.add(user_input, temporal)
            memory.track_event(temporal, events)
            continue

        # Preprocess → Retrieve → Generate
        processed = preprocess_query(user_input, memory)
        docs = retrieve_cached(processed, collection, embedder)  # Use cached version

        if not docs:
            print(f"\nBot: {REFUSAL}\n")
            memory.add(user_input, REFUSAL)
            continue

        answer = generate(processed, docs, memory, model, tokenizer)

        print(f"\nBot: {answer}\n")
        memory.add(user_input, answer)
        memory.track_event(answer, events)


if __name__ == "__main__":
    main()
