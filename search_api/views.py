# search_api/views.py
import hashlib, os, json, torch, re, math, platform
from dotenv import load_dotenv
from groq import Groq
from langdetect import detect, DetectorFactory
from sentence_transformers import SentenceTransformer, CrossEncoder

from django.shortcuts import render
from django.core.cache import cache
from django.db.models import Q
from django.http import JsonResponse
from django.contrib.postgres.search import SearchVector, SearchQuery, SearchRank
from pgvector.django import CosineDistance

from .models import LegalStatute
from .utils import get_language_display

# 1. Configuration & Hardware Setup
load_dotenv()
DetectorFactory.seed = 0
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

_bi_encoder = None
_reranker = None
_hardware_info = {"device": None, "label": None}
_latest_llm = {
    "versatile": "llama-3.3-70b-versatile", 
    "instant": "llama-3.1-8b-instant"
}  # Default fallback

def resolve_latest_model(family="llama"):
    """
    Get the latest versions of 2 Llama tiers from Groq API.
    Versatile: more reasoning power, ~100k tokens per day
    Instant: faster, ~500k tokens per day
    """
    tiers = {"versatile": None, "instant": None}
    try:
        models = client.models.list()
        for m in models.data:
            model_id = m.id.lower()
            if family not in model_id or "preview" in model_id:
                continue

            # Identify Tier
            current_tier = None
            if "versatile" in model_id: current_tier = "versatile"
            elif "instant" in model_id: current_tier = "instant"

            if current_tier:
                # Version comparison logic
                version_match = re.search(r'(\d+\.\d+)', model_id)
                version = float(version_match.group(1)) if version_match else 0.0
                
                # Update if this is a newer version than what we found
                if not tiers[current_tier] or version > tiers[current_tier][0]:
                    tiers[current_tier] = (version, m.id)

        # Finalize selected IDs
        return {
            "versatile": tiers["versatile"][1] if tiers["versatile"] else "llama-3.3-70b-versatile",
            "instant": tiers["instant"][1] if tiers["instant"] else "llama-3.1-8b-instant"
        }
    except Exception as e:
        print(f"[Model Discovery Error] {e}")
        return {
            "versatile": "llama-3.3-70b-versatile", 
            "instant": "llama-3.1-8b-instant"
        }

def call_llm_with_fallback(messages, response_format=None, temperature=0.2):
    """
    Executes Groq calls with Tier 1 (Versatile) -> Tier 2 (Instant) -> Fail logic.
    """
    _, _, _, model_dict = get_ai_models()
    
    # Attempt 1: Versatile (top priority)
    try:
        return client.chat.completions.create(
            model=model_dict["versatile"],
            messages=messages,
            temperature=temperature,
            response_format=response_format
        )
    except Exception as e:
        if "rate_limit_exceeded" in str(e).lower():
            print(f"⚠️ Versatile Limit Reached. Falling back to Instant...")
            # Attempt 2: Instant
            try:
                return client.chat.completions.create(
                    model=model_dict["instant"],
                    messages=messages,
                    temperature=temperature,
                    response_format=response_format
                )
            except Exception as e2:
                print(f"🚨 All Groq Tiers exhausted: {e2}")
                return None
        else:
            print(f"❌ Groq Connection Error: {e}")
            return None

def get_ai_models():
    """
    Lazy-loads hardware info and models only when needed.
    Prevents PyTorch from initializing during migrations.
    """
    global _bi_encoder, _reranker, _hardware_info, _latest_llm

    if _bi_encoder is None:
        # Detect Hardware
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            label = torch.cuda.get_device_name(0)
        else:
            label = f"System CPU ({platform.processor() or 'Generic'})"
        
        _hardware_info["device"] = device
        _hardware_info["label"] = label

        print(f"--- System Boot: Using {label} for Legal AI ---")

        # Load Bi-Encoder (Local files suggested to avoid timeouts)
        _bi_encoder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device=device)

        # Load Reranker
        _reranker = CrossEncoder(
            'BAAI/bge-reranker-v2-m3', 
            device=device, 
            max_length=512,
            model_kwargs={"dtype": torch.float16} if device == "cuda" else {}
        )

        # Resolve the latest LLM from Groq API
        _latest_llm = resolve_latest_model(family="llama")
        print(f"--- AI model: {_latest_llm['versatile']} ---")

    return _bi_encoder, _reranker, _hardware_info, _latest_llm

def get_german_legal_context(user_query):
    """
    Translates the query AND extracts keywords in one call.
    Uses JSON mode to prevent 'counting' hallucinations.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a German legal expert. "
                "Process the user query: 1. Translate it to professional German. "
                "2. Identify the 5-8 most relevant German legal keywords/statutes. "
                "CRITICAL: Do not list sequential paragraphs (e.g., §1, §2, §3). "
                "Output ONLY a JSON object with keys 'translation' and 'keywords'."
            )
        },
        {"role": "user", "content": user_query}
    ]

    # Use the fallback helper instead of direct client call
    response = call_llm_with_fallback(messages, response_format={"type": "json_object"})
    
    if response:
        try:
            data = json.loads(response.choices[0].message.content)
            german_text = data.get('translation', user_query)
            
            # --- ROBUST KEYWORD HANDLING ---
            raw_kws = data.get('keywords', '')
            
            if isinstance(raw_kws, list):
                # If AI returned a list: ["A", "B"]
                kw_list = [str(k).strip() for k in raw_kws]
            else:
                # If AI returned a string: "A, B"
                kw_list = [k.strip() for k in str(raw_kws).split(',')]
                
            clean_keywords = ", ".join(list(dict.fromkeys(kw_list))[:8])
            return german_text, clean_keywords

        except Exception as e:
            print(f"[Groq Integrated Error] {e}")
            return user_query, ""
        
    # FINAL FALLBACK: If Groq is totally offline or JSON failed
    print("🛠️ System Offline: Using Local Keyword Extraction.")
    # Extract words longer than 5 chars as basic keywords
    local_kws = re.findall(r'\b\w{6,}\b', user_query)
    return user_query, ", ".join(local_kws[:5])

def _run_groq_translation(text, target_lang, section_name):
    """Internal helper to handle the actual Groq API call."""
    messages = [
        {
            "role": "system", 
            "content": (
                f"You are a legal expert translating a provision of the **German Federal Code** into {target_lang}, which is the target language. "
                "The following text is from the official statute: {section_name}. Use formal legal terminology appropriate for the target language's judicial context. "
                "CRITICAL INSTRUCTION: You must preserve the EXACT structural formatting. "
                "If the source text has a list (1., 2., 3.), the translation MUST keep each item on a new line. "
                "Include the translated section name. Do not merge sentences. Do not combine paragraphs. "
                "Provide the exact translation without any personal advice or notes. Do not summarize nor omit details. "
            )
        },
        {"role": "user", "content": f"Context: {section_name}\n\nContent to translate:\n{text}"}
    ]

    # Use the fallback helper
    response = call_llm_with_fallback(messages)
    
    if response:
        try:
            # Standardize bold tags (Markdown ** to HTML <b>)
            answer = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', response.choices[0].message.content)
            return answer.strip()
        except Exception as e:
            print(f"[Groq Paragraph Error] {e}")
            return text # Fallback to original German if API fails
        
    # If all AI tiers fail, return the original German text
    print(f"🚨 Translation failed for {section_name}. Returning original.")
    return text

def translate_law(law_content, target_lang, section_name):
    """
    Chunks law by paragraphs (1), (2), (3) and translates them individually.
    Ensures long laws like § 6 StVG don't hit context limits or lose detail.
    """
    # 1. Split the text into paragraphs starting with (1), (2), etc.
    # The regex looks for a digit inside parentheses at the start of a line.
    # We use a 'lookahead' split to keep the (n) markers with their following text.
    chunks = re.split(r'\n(?=\(\d+\))', f"\n{law_content}")
    chunks = [c.strip() for c in chunks if c.strip()]

    # If the law has no (1) (2) markers or is very short, process normally
    if len(chunks) <= 1 or len(law_content) < 1500:
        return _run_groq_translation(law_content, target_lang, section_name)

    # 2. Process each chunk
    translated_chunks = []
    for chunk in chunks:
        # We pass the section name (e.g., § 6 StVG) to every call so AI has context
        translated_text = _run_groq_translation(chunk, target_lang, section_name)
        translated_chunks.append(translated_text)

    # 3. Join back with double newlines for clear UI reading
    return "\n\n".join(translated_chunks)

def format_law_result(law_obj, score, target_lang):
    """
    Standardizes how a law is translated and formatted for the UI.
    Works for both initial search and AJAX 'load more'.
    """
    raw_content = law_obj.content or ""

    # 1. Standardize to lowercase for comparison
    lang_str = str(target_lang).lower() if target_lang else "german"

    # 2. Check if the string contains any German identifiers
    # This catches "german", "german 🇩🇪", "deutsch", "de", etc.
    is_german = any(word in lang_str for word in ['german', 'deutsch', 'de'])
    
    # 3. Only translate if a target exists and it ISN'T German
    if target_lang and not is_german:
        try:
            final_content = translate_law(raw_content, target_lang, law_obj.section)
        except Exception as e:
            print(f"[Translation Error] {e}")
            final_content = raw_content
    else:
        print("[Translation Skipped] Target language is German or not specified.")
        final_content = raw_content

    # Console Logging
    print(f"[Result] Score: {score:.2f} | Law: {law_obj.law_name} | Section: {law_obj.section} | Link: {law_obj.official_url}")

    # 2. UI Progress Bar calculation
    display_score = round(score, 1) # e.g. 98.2%
    ui_width = min(max(score, 10), 100) # Minimum 10% width for visibility

    return {
        'law_name': law_obj.law_name,
        'section': law_obj.section,
        'content': final_content,
        'score': display_score,
        'width': ui_width,
        'url': law_obj.official_url
    }

def search_view(request):
    # 1. Get and clean the query
    query = request.GET.get('q', '').strip()

    # 2. IMMEDIATE CHECK: If no query, just show the empty search page
    if not query:
        return render(request, 'search_api/search.html', {
            'results': [], 
            'query': '', 
            'device': None,
            'detected_lang': None
        })

    # Initialize default values to avoid UnboundLocalError
    results_list = []
    display_lang = "None"
    bi_encoder, reranker, hardware, model_dict = get_ai_models()
    current_device = hardware["label"]
    
    # Generate a unique key for this query
    query_hash = hashlib.md5(query.encode('utf-8')).hexdigest()
    cache_key = f"search_res_{query_hash}"
    lock_key = f"lock_{query_hash}"

    # CHECK CACHE FIRST: If we already did this in the last 10 mins, just show it
    cached_payload = cache.get(cache_key)
    if cached_payload:
        print(f"[Cache Hit] Serving existing results for: {query[:20]}")
        cached_payload['device'] = current_device
        return render(request, 'search_api/search.html', cached_payload)

    # CHECK LOCK: Is someone else currently working on this?
    if cache.get(lock_key):
        print(f"[Blocking] Another thread is already processing this.")
        return render(request, 'search_api/search.html', {
            'error_message': "Legal AI is thinking... please refresh in 5 seconds.",
            'query': query
        })

    # 4. SET LOCK (valid for 2 minutes)
    cache.set(lock_key, True, 120)

    try:
        print(f"\n[Search Start] Query: {query}")

        # Step 1: Language Handling
        try:
            user_lang = detect(query)
            display_lang = get_language_display(user_lang)
        except:
            user_lang = 'en'
        print(f"[Language Detection] User's language: {user_lang}")
        print(f"[Language Detection] Display language set to: {display_lang}")

        # Step 2: Integrated Translation & Expansion
        if user_lang != 'de':
            search_query_de, legal_concepts = get_german_legal_context(query)
        else:
            # If already German, just get the keywords
            search_query_de = query
            _, legal_concepts = get_german_legal_context(query)

        print(f"[Groq Integrated] German: {search_query_de}")
        print(f"[Groq Integrated] Keywords: {legal_concepts}")

        # Step 3: Hybrid Candidate Retrieval
        # --- HYBRID SEARCH START ---
    
        # 1. LEXICAL SEARCH (Word Matching)
        # We create a query that looks for the keywords specifically
        lexical_query = SearchQuery(legal_concepts, config='german')
        lexical_candidates = LegalStatute.objects.annotate(
            lex_rank=SearchRank(SearchVector('section', 'content'), lexical_query)
        ).filter(lex_rank__gt=0.01).order_by('-lex_rank')[:100]

        # 2. VECTOR SEARCH (Semantic Meaning)
        query_vector = bi_encoder.encode(f"{legal_concepts} {search_query_de}").tolist()
        vector_candidates = LegalStatute.objects.annotate(
            vec_dist=CosineDistance('embedding', query_vector)
        ).order_by('vec_dist')[:100]

        # 3. RECIPROCAL RANK FUSION (RRF)
        # We merge both lists into a single dictionary
        combined_results = {}
        k = 60  # RRF constant

        # Process Lexical Ranks
        for rank, obj in enumerate(lexical_candidates, 1):
            combined_results[obj.id] = {'obj': obj, 'rrf_score': 1 / (k + rank)}

        # Process Vector Ranks (Add to score if already exists, else create)
        for rank, obj in enumerate(vector_candidates, 1):
            score = 1 / (k + rank)
            if obj.id in combined_results:
                combined_results[obj.id]['rrf_score'] += score
            else:
                combined_results[obj.id] = {'obj': obj, 'rrf_score': score}

        # Sort by the new RRF score
        sorted_candidates = sorted(
            combined_results.values(), 
            key=lambda x: x['rrf_score'], 
            reverse=True
        )
        unique_candidates = [item['obj'] for item in sorted_candidates[:150]]

        # --- HYBRID SEARCH END ---

        # Step 4: Reranking
        if unique_candidates:
            print(f"[Hybrid Retrieval] Found {len(unique_candidates)} candidates via RRF")
            pairs = [[search_query_de, f"Gesetz: {c.law_name} | Titel: {c.section} | Inhalt: {c.content}"] for c in unique_candidates]
            rerank_scores = reranker.predict(pairs, batch_size=32)
            
            # Step 5: Scoring Logic (The "Smart" Way)
            final_scored_list = []

            # The reranker output is usually a 'logit'. 
            # We apply a sigmoid-like scaling to turn it into a 0-100% confidence score.
            for rerank_logit, res in zip(rerank_scores, unique_candidates):
                logit = float(rerank_logit)

                # Genuine Sigmoid: maps raw model confidence to a 0.0 - 1.0 probability
                # Shifting by +0.8 ensures that "good-but-neutral" matches feel like a passing grade (~70%)
                probability = 1 / (1 + math.exp(-(logit + 0.8))) 
                display_score = probability * 100

                # --- SMART NOISE REDUCTION ---
                noise_keywords = ['forschung', 'statistik', 'begriffsbestimmung', 'verwaltung']

                # Only penalize if the LAW is administrative AND the USER didn't ask for administrative info
                is_administrative_law = any(p in res.section.lower() for p in noise_keywords)
                user_asked_for_admin = any(p in query.lower() for p in noise_keywords)

                if is_administrative_law and not user_asked_for_admin:
                    display_score -= 30.0

                # Safety clamp: Ensure score is between 10% and 99.9% for UI consistency
                display_score = min(max(display_score, 10.0), 99.9)

                final_scored_list.append((display_score, res))

            # CRITICAL: Sort by the display_score (which is now based on the Reranker)
            scored_results = sorted(final_scored_list, key=lambda x: x[0], reverse=True)

            # SAVE FULL RESULTS TO CACHE (Store everything, not just top 5)
            # We store the IDs and metadata so we can fetch them later
            serializable_results = []
            for score, res in scored_results:
                serializable_results.append({
                    'id': res.id,
                    'score': round(float(score), 2),
                    'law_name': res.law_name,
                    'section': res.section,
                    'url': res.official_url
                })
            
            # Store the full list of IDs for the "Load More" function
            cache.set(f"full_res_{query_hash}", serializable_results, 600)

            # Step 6: Formatting            
            results_list = [
                format_law_result(res, score, display_lang) 
                for score, res in scored_results[:5]
            ]
            
        context_payload = {
            'results': results_list, 
            'query': query,
            'device': current_device,
            'detected_lang': display_lang,
            'query_hash': query_hash,  # Pass this to the template
            'next_offset': 5           # Start offset for the next batch
        }

        # 5. SAVE TO CACHE (Store results for 10 minutes)
        cache.set(cache_key, context_payload, 600)
        
        # 6. RELEASE LOCK
        cache.delete(lock_key)
            
        return render(request, 'search_api/search.html', context_payload)

    except Exception as e:
        cache.delete(lock_key) # Clean up on failure
        return render(request, 'search_api/search.html', {'error_message': str(e), 'query': query})

# Load and translate the next 5 results 
def load_more_laws(request):
    query_hash = request.GET.get('hash')
    offset = int(request.GET.get('offset', 5))
    target_lang = request.GET.get('lang', 'English')
    _, _, hardware, _ = get_ai_models()

    full_results = cache.get(f"full_res_{query_hash}")
    if not full_results:
        return JsonResponse({'error': 'Session expired'}, status=404)

    batch = full_results[offset : offset + 5]
    translated_batch = []

    print(f"[Load More] Processing next batch for language: {target_lang}")

    for item in batch:
        law_obj = LegalStatute.objects.get(id=item['id'])
        # Use the same helper!
        formatted = format_law_result(law_obj, item['score'], target_lang)
        translated_batch.append(formatted)

    return JsonResponse({
        'results': translated_batch,
        'next_offset': offset + 5,
        'has_more': len(full_results) > (offset + 5)
    })