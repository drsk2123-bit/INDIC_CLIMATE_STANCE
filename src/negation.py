"""Conservative, transparent demo rules; not part of the research metrics."""
import re
import unicodedata

# Keep patterns narrow: a negation must modify the climate-related proposition,
# not just occur somewhere in the input. No general 'not -> Against' rule.
TOPIC = r'(?:\b(?:climate\s+(?:change|action|crisis|policy)|global\s+warming|jalvayu\s+(?:parivartan|badlav)|jalabayu\s+poriborton|jolobayu\s+poriborton)\b|जलवायु\s*(?:परिवर्तन|बदलाव|संकट|कार्रवाई)|ग्लोबल\s*वार्मिंग|জলবায়ু\s*(?:পরিবর্তন|সংকট|পদক্ষেপ)|জলবায়ু\s*(?:পরিবর্তন|সংকট|পদক্ষেপ))'
GAP = r'\s+(?:(?:is|are|was|really|actually|a|ek|koi|itna|bahut|कोई|एक|बहुत|इतना|একটি|খুব|আসলেই)\s+){0,4}'
NEG = r'(?:nahi+n?|nahin|nhi|nai|not|नहीं|नही|না|নয়|নয়|nei|noy)'
POS = r'(?:zar[ou]+ri|jar[ou]+ri|necessary|important|serious|essential|needed|real|गंभीर(?:\s+समस्या)?|ज़रूरी|जरूरी|आवश्यक|महत्वपूर्ण|গুরুতর(?:\s+সমস্যা)?|জরুরি|প্রয়োজনীয়|প্রয়োজনীয়|joruri|dorkar|gurutoro)'
END = r'(?=\s|$|[,.!?;।])'
# Dismissal idioms are distinct from negating the seriousness adjective.
DISMISS = r'(?:bahaana|bahana|bahaane|bahane|afwah|afwaah|dhong|hoax|myth|scam|excuse|rumou?r|बहाना|बहाने|अफवाह|अफ़वाह|ढोंग|धोखा|অজুহাত|গুজব|ধোঁকা|ojuhat|gujob)'
ONLY = r'(?:(?:just|only|merely|bas|sirf|keval|maatra|सिर्फ़|सिर्फ|बस|केवल|মাত্র|শুধু|shudhu|sudhu)\s+)?'
COP = r'(?:(?:is|are|was|really|actually|a|an|ek|koi|एक|कोई|একটি)\s+){0,4}'
TAIL = r'(?=\s*(?:(?:hai|hain|है|हैं|ache|আছে)\s*)?[.!।]*$)'
RULES = [
 ('Against', 'explicit dismissal as an excuse, myth or hoax', TOPIC+r'\s+'+COP+ONLY+COP+DISMISS+TAIL),
 ('Favour', 'explicit rejection of a climate denial or dismissal claim', TOPIC+r'\s+'+COP+NEG+r'\s+'+ONLY+COP+DISMISS+TAIL),
 ('Favour', 'explicit rejection of a climate denial or dismissal claim', TOPIC+r'\s+'+COP+ONLY+COP+DISMISS+r'\s+'+NEG+TAIL),

 ('Favour', 'not only construction affirms the need', TOPIC+GAP+r'not\s+only\s+'+POS+r'\s+but\s+(?:also\s+)?(?:urgent|essential|critical|vital)'+END),
 ('Against', 'explicit denial of seriousness, reality or necessity', TOPIC+GAP+NEG+r'\s+(?:a\s+)?'+POS+END),
 ('Against', 'explicit denial of seriousness, reality or necessity', TOPIC+GAP+POS+r'\s+'+NEG+END),
 ('Against', 'explicit denial of seriousness, reality or necessity', TOPIC+GAP+r'(?:isn[’\']t|aren[’\']t)\s+(?:a\s+)?'+POS+END),
 ('Against', 'explicit denial of seriousness, reality or necessity', TOPIC+r'\s+(?:is\s+)?not\s+a\s+(?:serious\s+)?(?:problem|concern|threat)'+END),
 ('Against', 'explicit denial of seriousness, reality or necessity', TOPIC+r'\s+(?:is\s+)?(?:a\s+)?(?:serious\s+)?(?:problem|concern|threat)\s+'+NEG+END),
 ('Favour', 'explicit rejection of ignoring climate change', TOPIC+r'\s+(?:ko\s+|को\s+|কে\s+)?(?:ignore|nazarandaaz|nazarandaz|नज़रअंदाज़|नजरअंदाज|नज़रअंदाज|उपेक्षा|উপেক্ষা)\s+(?:kar\s+|कर\s+|করা\s+)?'+NEG+END),
 ('Favour', 'explicit rejection of ignoring climate change', r'(?:cannot|can[’\']t|must\s+not|should\s+not|do\s+not)\s+ignore\s+'+TOPIC),
 ('Favour', 'explicit rejection of ignoring climate change', TOPIC+r'\s+(?:cannot|can[’\']t|must\s+not|should\s+not)\s+be\s+ignored'+END),
 ('Favour', 'explicit affirmation of seriousness or necessity', TOPIC+GAP+POS+r'(?:\s+(?:hai|hain|हे|है|हैं|ache|আছে|সমস্যা|problem|concern))?\s*'+r'(?=$|[.!;।])'),
]
COMPILED = [(label, desc, re.compile(pattern, re.I)) for label,desc,pattern in RULES]
# Questions, reported opinions, and metalinguistic/double-negation contexts are
# outside these rules' scope; the classifier remains responsible for them.
GUARD = re.compile(r'\?|[“”\"]|\b(?:according\s+to|said|says|claims|claimed|believes|believed|quote|quoted|log\s+kehte|kya|galat|wrong|false|untrue|jhooth)\b|कहा|कहते|गलत|বলেছেন|বলছে|ভুল',re.I)

def scoped_stance(text):
    text=unicodedata.normalize('NFC',text).casefold()
    text=' '.join(text.split())
    if GUARD.search(text):
        return None
    hits=[]
    for label,reason,pattern in COMPILED:
        for m in pattern.finditer(text):
            # Avoid embedded propositions with trailing negation or attribution.
            after=text[m.end():].lstrip()
            if re.match(r'(?:hai\s+)?(?:nahi+n?|nahin|nhi|not|नहीं|नही|না|নয়|নয়|nei|noy)(?=\s|$|[,.!?;।])',after):
                continue
            hits.append((label,reason,m.group().strip()))
    if not hits or len({h[0] for h in hits})!=1:
        return None
    label,reason,evidence=max(hits,key=lambda h:len(h[2]))
    return {'stance':label,'reason':reason,'evidence':evidence}


def decisive_rule(text, rule):
    """Only let a narrow, explicit final assertion win over a contextual answer.

    Avoid quoted/reported speech, sarcasm markers, embedded negation, and
    conditionals. This is not a general semantic parser.
    """
    if not rule:
        return False
    text=' '.join(unicodedata.normalize('NFC',text).casefold().split())
    if re.search(r"[?\"“”‘’😂🤣🙄]|\b(?:if|unless|suppose|imagine|sarcasm|sarcastic|yeah\s+right|as\s+if|agar|kaash|joking|joke|pretend|kehta|kehti|kehte|bola|bolta|bolti|matlab|lagta|lagti|sochta|sochti)\b|अगर|यदि|कहा|कहता|कहती|মনে|যদি",text,re.I):
        return False
    evidence=rule['evidence']
    start=text.rfind(evidence)
    if start<0:
        return False
    prefix=text[:start].strip()
    suffix=text[start+len(evidence):].strip()
    # A complete final clause, not an embedded or quoted proposition.
    if prefix and not re.search(r'(?:[,;.!।]|\b(?:but|lekin|magar|par|however|लेकिन|मगर|पर|কিন্তু))$',prefix,re.I):
        return False
    if not re.fullmatch(r'(?:hai|hain|है|हैं|ache|আছে)?\s*[.!।]*',suffix,re.I):
        return False
    return True
