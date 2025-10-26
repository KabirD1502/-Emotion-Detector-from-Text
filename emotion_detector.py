import re
import sys
from collections import Counter, defaultdict

# Try to import optional libraries
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    nltk_available = True
except Exception:
    nltk_available = False

try:
    import emoji
    emoji_available = True
except Exception:
    emoji_available = False

# If nltk is available, ensure required data exists (download if missing)
if nltk_available:
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        nltk.download('averaged_perceptron_tagger', quiet=True)

# emotion keyword(Predefined)
EMOTION_KEYWORDS = {
    "happiness": {
        "happy", "joy", "excited", "cheerful", "delighted", "smile", "smiling", 
        "glad", "pleased", "well", "good", "fantastic", "awesome", "amazing",
        "thrilled", "content", "satisfied", "ecstatic", "jolly", "joyful"
    },
    "sadness": {
        "sad", "cry", "crying", "unhappy", "depressed", "sorrow", "down", "heartbroken",
        "bad", "terrible", "miserable", "gloomy", "lonely", "melancholy", "upset",
        "disappointed", "hopeless", "grief"
    },
    "anger": {
        "angry", "mad", "furious", "rage", "annoyed", "irritated", "hate", "frustrated",
        "resentful", "offended", "outraged", "bitter", "provoked", "enraged"
    },
    "fear": {
        "afraid", "scared", "fear", "terrified", "anxious", "nervous", "worried",
        "panicked", "uneasy", "frightened", "apprehensive", "shaken", "alarmed"
    },
    "love": {
        "love", "adore", "fond", "caring", "affection", "cherish", "devoted", "romantic",
        "passionate", "affectionate", "admire"
    },
   
}


# Fallback emoji mapping if emoji package not installed
EMOJI_MAP = {
    "happiness": "😄",
    "sadness": "😢",
    "anger": "😠",
    "fear": "😨",
    "love": "😍",
    "unknown": "🤔"
}

# Lowercase mapping for quick lookup
keyword_to_emotion = {}
for emotion, keywords in EMOTION_KEYWORDS.items():
    for kw in keywords:
        keyword_to_emotion[kw.lower()] = emotion

# Simple punctuation removal & tokenizer
def simple_tokenize(text: str):
    # remove punctuation (keep apostrophes optional)
    text = re.sub(r"[^\w\s']", " ", text)
    tokens = text.lower().split()
    return tokens

# If nltk available, use word_tokenize and lemmatize
lemmatizer = None
stop_words = set()
if nltk_available:
    lemmatizer = WordNetLemmatizer()
    try:
        stop_words = set(stopwords.words('english'))
    except Exception:
        stop_words = set()

def preprocess(text: str, use_nltk: bool = True, remove_stopwords: bool = True):
    if use_nltk and nltk_available:
        from nltk.tokenize import word_tokenize
        tokens = word_tokenize(text.lower())
        # simple lemmatization
        tokens = [lemmatizer.lemmatize(t) for t in tokens if re.match(r"[A-Za-z0-9']+", t)]
        if remove_stopwords:
            tokens = [t for t in tokens if t not in stop_words]
        return tokens
    else:
        # fallback: simple tokenizer + optional stopword filtering with a small built-in set
        tokens = simple_tokenize(text)
        if remove_stopwords:
            # small local stopword set (used only if nltk not installed)
            local_stopwords = {
                "the", "is", "in", "and", "a", "an", "to", "of", "for", "on", "with",
                "this", "that", "it", "i", "you", "we", "they", "he", "she", "was", "are", "be"
            }
            tokens = [t for t in tokens if t not in local_stopwords]
        return tokens

def detect_emotions(tokens):
    """
    tokens: list of str
    returns: dict emotion -> count, total matched tokens
    """
    emotion_counts = Counter()
    matched_tokens = []
    for t in tokens:
        # Try direct match
        if t in keyword_to_emotion:
            emotion = keyword_to_emotion[t]
            emotion_counts[emotion] += 1
            matched_tokens.append((t, emotion))
        else:
            # also attempt a simple substring match (e.g., 'smiling' -> 'smile')
            for kw, emo in keyword_to_emotion.items():
                if kw in t or t in kw:
                    emotion_counts[emo] += 1
                    matched_tokens.append((t, emo))
                    break
    return emotion_counts, matched_tokens

def format_emotion_output(emotions_counter: Counter, total_matches: int):
    if not emotions_counter or total_matches == 0:
        # Unknown / neutral
        emo = "unknown"
        emoji_char = (emoji.emojize(":thinking_face:") if emoji_available else EMOJI_MAP["unknown"])
        return f"Detected Emotion: Neutral / Unknown {emoji_char}\nConfidence: 0%"
    # find highest count(s)
    max_count = max(emotions_counter.values())
    top_emotions = [e for e, c in emotions_counter.items() if c == max_count]
    # confidence: ratio of top emotion matches over total emotion matches (as %)
    confidence = round((max_count / total_matches) * 100) if total_matches > 0 else 0

    # Build output string
    parts = []
    for e in top_emotions:
        # prefer emoji.emojize if available (maps some text aliases)
        if emoji_available:
            # try mapping to a simple alias -> if unknown, fallback to EMOJI_MAP
            emoji_char = EMOJI_MAP.get(e, "")
            try:
                # map by common text alias if you want: e.g., ":smile:" but we'll use fallback mapping
                # Emoji library could also find emoji for short names but we keep simple mapping
                emoji_char = emoji_char or emoji.emojize(f":{e}:", language="alias")
            except Exception:
                emoji_char = EMOJI_MAP.get(e, "")
        else:
            emoji_char = EMOJI_MAP.get(e, "")
        parts.append(f"{e.capitalize()} {emoji_char}")
    if len(parts) == 1:
        emo_str = parts[0]
    else:
        emo_str = ", ".join(parts)
    return f"Detected Emotion: {emo_str}\nConfidence: {confidence}% (based on {total_matches} emotion-related word(s))"

def main():
    print("=== Emotion Detector (CLI) ===")
    print("Type a sentence and press Enter. Type 'exit' to quit.")
    print("Optional: install nltk and emoji for better preprocessing and nicer emojis.")
    print()

    # Configurable options (you can toggle these)
    use_nltk_preprocessing = True  # set False if you want the simple fallback no-nltk mode
    remove_stopwords = True

    # If nltk not available, warn and switch to fallback
    if use_nltk_preprocessing and not nltk_available:
        print("[Info] nltk not available — using simple tokenizer and built-in stopwords.")
        use_nltk_preprocessing = False

    while True:
        try:
            text = input("Enter sentence> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            print("Exiting. Bye! 👋")
            break

        tokens = preprocess(text, use_nltk=use_nltk_preprocessing, remove_stopwords=remove_stopwords)
        emotion_counts, matched = detect_emotions(tokens)
        total_matches = sum(emotion_counts.values())

        # Debug: show matched words (comment out if not needed)
        # if matched:
        #     print("Matched tokens:", matched)

        output = format_emotion_output(emotion_counts, total_matches)
        print(output)
        print("-" * 40)

if __name__ == "__main__":
    main()
