from pathlib import Path
import streamlit as st

from src.autocorrect import SpellChecker

ROOT = Path(__file__).parent
CORPUS = ROOT / "data" / "sample_corpus.txt"

@st.cache_resource
def get_checker():
    return SpellChecker(CORPUS)

st.set_page_config(page_title="Smart Autocorrect", page_icon="⌨️", layout="centered")
st.title("⌨️ Smart Autocorrect")
st.caption("An explainable NLP spell-correction demo using edit distance, character n-grams, frequency and local context.")

checker = get_checker()
text = st.text_area("Enter a sentence", "Ths is a smple sentnce about machne learnng.", height=130)

if st.button("Check spelling", type="primary"):
    corrected, details = checker.correct_text(text)
    st.subheader("Suggested text")
    st.write(corrected)
    if details:
        st.subheader("Word-level suggestions")
        for original, suggestions in details.items():
            st.markdown(f"**{original}**")
            st.dataframe([
                {
                    "candidate": s.word,
                    "total score": round(s.score, 4),
                    "edit": round(s.edit_similarity, 4),
                    "Jaccard": round(s.jaccard_similarity, 4),
                    "frequency": round(s.frequency_score, 4),
                    "context": round(s.context_score, 6),
                } for s in suggestions
            ], use_container_width=True, hide_index=True)
    else:
        st.success("No out-of-vocabulary words were detected.")
st.info("Demo note: the bundled corpus is intentionally small. Add a larger licensed corpus for meaningful results.")
