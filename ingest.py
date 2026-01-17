# ingest.py
'''
Script to ingest German legal statutes into the database with embeddings
Uses SentenceTransformer for embedding generation
Fetches XML data from official government sources
Cleans and processes the text, then stores it in the Django model LegalStatute
'''
import os, django, re, requests, io, zipfile
from sentence_transformers import SentenceTransformer
import xml.etree.ElementTree as ET

from search_api.models import LegalStatute

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'law_project.settings')
django.setup()

def get_law_paragraphs(xml_url):
    r = requests.get(xml_url)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        xml_filename = [f for f in z.namelist() if f.endswith('.xml')][0]
        xml_content = z.read(xml_filename)

    root = ET.fromstring(xml_content)
    law_name = root.find('.//jurabk').text
    
    paragraphs = []
    for norm in root.findall('.//norm'):
        enbez = norm.find('.//enbez')
        titel = norm.find('.//titel')
        text_content = norm.find('.//textdaten')
        
        if enbez is not None and text_content is not None:
            p_tags = text_content.findall('.//P')
            raw_text = "\n".join([" ".join(p.itertext()).strip() for p in p_tags]) if p_tags else " ".join(text_content.itertext()).strip()
            
            # --- STRENGTHENED FILTER ---
            check_text = raw_text.lower().strip()
            # Skip if repealed, empty, or purely administrative (like table of contents)
            if not check_text or len(check_text) < 10 or "(weggefallen)" in check_text or "geändert durch" in check_text:
                continue 
            # ---------------------------

            section_label = enbez.text
            # If there is a title (e.g. "Sachbeschädigung"), we MUST keep it
            section_title = titel.text if (titel is not None and titel.text) else ""
            full_label = f"{section_label} {section_title}".strip()

            paragraphs.append({
                "law": law_name,
                "section": full_label,
                "content": raw_text
            })
    return paragraphs

def run_ingestion():
    print("--- Loading Sentence Transformer Model ---")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    
    LAW_SOURCES = [
        {"name": "GG", "url": "https://www.gesetze-im-internet.de/gg/xml.zip"},
        {"name": "StGB", "url": "https://www.gesetze-im-internet.de/stgb/xml.zip"},
        {"name": "BGB", "url": "https://www.gesetze-im-internet.de/bgb/xml.zip"},
        {"name": "StVO", "url": "https://www.gesetze-im-internet.de/stvo_2013/xml.zip"},
        {"name": "StVG", "url": "https://www.gesetze-im-internet.de/stvg/xml.zip"},
        {"name": "ZPO", "url": "https://www.gesetze-im-internet.de/zpo/xml.zip"},
        {"name": "StPO", "url": "https://www.gesetze-im-internet.de/stpo/xml.zip"},
        {"name": "HGB", "url": "https://www.gesetze-im-internet.de/hgb/xml.zip"},
        {"name": "BDSG", "url": "https://www.gesetze-im-internet.de/bdsg_2018/xml.zip"},
        {"name": "AufenthG", "url": "https://www.gesetze-im-internet.de/aufenthg_2004/xml.zip"}
    ]
    
    for law in LAW_SOURCES:
        try:
            paragraphs = get_law_paragraphs(law['url'])
            for p in paragraphs:
                # 1. CLEAN TITLES & LAW NAMES
                safe_law = p['law'][:95]
                safe_section = p['section'][:450]

                if not LegalStatute.objects.filter(law_name=safe_law, section=safe_section).exists():
                    # 2. KEYWORD ANCHORING
                    # We add "Sachbeschädigung" keywords if it's StGB to help the Bi-Encoder
                    # SYNONYM BOOSTING: 
                    # If it's StGB, we add words like "Damage, Crime, Broken" 
                    # to help the English-to-German bridge.
                    if "StGB" in safe_law:
                        # We add 'Zerstörung' (Destruction) and 'Beschädigung' (Damage)
                        # These are the "legal bridges" the AI needs to see.
                        category = "Strafrecht Criminal Law Crime Offense Punishment Broken Destroyed Zerstörung Beschädigung"
                    elif "AufenthG" in safe_law:
                        category = "Ausländerrecht Immigration Law Residence Permit Visa Aufenthaltstitel Fiktionswirkung"
                    else:
                        category = "Zivilrecht Civil Law Neighbor Dispute Property Nachbarschaft"

                    # TRIPLE-WEIGHTING the section title:
                    # This makes "Sachbeschädigung" a much stronger signal than the content paragraphs.
                    text_to_embed = f"{category} | {safe_section} | {safe_section} | {safe_section} | {p['content']}"
                    
                    embedding_vector = model.encode(text_to_embed).tolist()
                    
                    # 3. Determine the correct URL folder name
                    # We map the internal name to the official URL slug
                    law_url_map = {
                        "GG": "gg",
                        "StVO": "stvo_2013",
                        "AufenthG": "aufenthg_2004",
                        "BDSG": "bdsg_2018"
                    }

                    # Get the slug from the map or default to lowercase law name
                    url_slug = law_url_map.get(law['name'], law['name'].lower())

                    # Extract the number (e.g., "303" from "§ 303")
                    match = re.search(r'(\d+[a-z]?)', safe_section)
                    section_id = match.group(1) if match else "index"

                    # Choose the prefix: 'art_' for GG, '__' for everything else
                    prefix = "art_" if law['name'] == "GG" else "__"

                    # Construct the final link
                    link = f"https://www.gesetze-im-internet.de/{url_slug}/{prefix}{section_id}.html"

                    LegalStatute.objects.create(
                        law_name=safe_law,
                        section=safe_section,
                        content=p['content'],
                        embedding=embedding_vector,
                        official_url=link
                    )
            print(f"✅ Ingested {len(paragraphs)} paragraphs for {law['name']}")
        except Exception as e:
            print(f"Error: {e}")

    print("\n✅ Ingestion complete.")

if __name__ == "__main__":
    run_ingestion()