# search_api/utils.py
import pycountry

def get_flag_emoji(country_code):
    """Converts 'es' to '🇪🇸' using unicode regional indicator symbols."""
    if not country_code or len(country_code) != 2:
        return "🌐"
    # Regional indicator symbol letter A is 127462
    return "".join(chr(127397 + ord(c.upper())) for c in country_code)

def get_language_display(lang_code):
    try:
        language = pycountry.languages.get(alpha_2=lang_code)
        lang_name = language.name
        
        # Map language codes to their primary representative country codes
        lang_to_country = {
            'en': 'GB', 'ja': 'JP', 'ko': 'KR', 'zh': 'CN', 
            'da': 'DK', 'sv': 'SE', 'nb': 'NO'
        }
        
        # If the code is the same (like 'es', 'de', 'fr', 'it'), use it directly
        country_code = lang_to_country.get(lang_code, lang_code).upper()
        flag = get_flag_emoji(country_code)
        
        return f"{lang_name} {flag}"
    except:
        return f"{lang_code.upper()} 🌐"