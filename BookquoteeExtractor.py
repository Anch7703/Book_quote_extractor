
import fitz  # PyMuPDF
import nltk
from sentence_transformers import SentenceTransformer, util
import numpy as np

nltk.download('punkt')
nltk.download('punkt_tab') # Added to resolve LookupError

# ---------------------------------------------------
# STEP 1: Extract text from PDF
# ---------------------------------------------------
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# ---------------------------------------------------
# STEP 2: Split text into sentences
# ---------------------------------------------------
def split_text_into_sentences(text):
    from nltk.tokenize import sent_tokenize
    return sent_tokenize(text)

# ---------------------------------------------------
# STEP 3: Filter sentences using length and poetic flair
# ---------------------------------------------------
def filter_sentences(sentences, min_len=40, max_len=200):
    poetic_keywords = [
        "love", "dream", "life", "heart", "soul", "truth", "beauty",
        "dark", "light", "hope", "destiny", "fear", "freedom", "eternity"
    ]

    filtered = []
    for s in sentences:
        if min_len < len(s) < max_len:
            score = sum(word.lower() in s.lower() for word in poetic_keywords)
            if score > 0:
                filtered.append((s, score))
    return filtered

# ---------------------------------------------------
# STEP 4: Rank sentences using semantic meaning
# ---------------------------------------------------
def rank_sentences(sentences_with_scores, top_k=30):
    sentences = [s[0] for s in sentences_with_scores]
    poetic_scores = [s[1] for s in sentences_with_scores]

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences, convert_to_tensor=True)

    summary_embedding = np.mean(embeddings.cpu().numpy(), axis=0)
    scores = util.cos_sim(summary_embedding, embeddings)[0].cpu().numpy()

    # Combine semantic + poetic scores
    combined_scores = scores + (np.array(poetic_scores) * 0.1)

    ranked_idx = np.argsort(combined_scores)[::-1]
    return [(sentences[i], combined_scores[i]) for i in ranked_idx[:top_k]]

# ---------------------------------------------------
# STEP 5: Main pipeline function
# ---------------------------------------------------
def extract_poetic_quotes(pdf_path, num_quotes=30):
    text = extract_text_from_pdf(pdf_path)
    sentences = split_text_into_sentences(text)
    filtered = filter_sentences(sentences)
    ranked = rank_sentences(filtered, top_k=num_quotes)
    return ranked

# ---------------------------------------------------
# STEP 6: Save extracted quotes into a text file
# ---------------------------------------------------
def save_quotes_to_file(quotes_with_scores, filename="poetic_quotes.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        for i, (quote, score) in enumerate(quotes_with_scores, 1):
            f.write(f"{i}. {quote}  [Poetic Score: {score:.2f}]\n")
    print(f"Quotes saved to '{filename}'")

# ---------------------------------------------------
# EXECUTION
# ---------------------------------------------------
pdf_path = "C:/Users/Anchal/Downloads/dps.pdf"   # Change this to your file path

quotes = extract_poetic_quotes(pdf_path, num_quotes=30)

print("\n=== Extracted Poetic Quotes ===")
for i, (q, score) in enumerate(quotes, 1):
    print(f"{i}. {q}  [Score: {score:.2f}]")

save_quotes_to_file(quotes, "poetic2_quotes.txt")