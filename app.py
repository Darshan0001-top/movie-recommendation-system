import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="CineMatch AI", page_icon="🎬", layout="wide")

# ─── White Theme CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global ───────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    color: #111111 !important;
}

.stApp {
    background: #ffffff !important;
}

/* ── Sidebar ──────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #fafafa !important;
    border-right: 1px solid #e5e5e5 !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
    color: #111111 !important;
    font-weight: 700 !important;
    font-size: 1.15em !important;
    letter-spacing: -0.3px;
}

[data-testid="stSidebar"] label {
    color: #333333 !important;
    font-weight: 500 !important;
    font-size: 0.88em !important;
}

/* ── Sidebar Buttons ──────────────────────────────────── */
[data-testid="stSidebar"] .stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.9em !important;
    padding: 10px 20px !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}

/* ── Chat Messages ────────────────────────────────────── */
[data-testid="stChatMessage"] {
    background: #ffffff !important;
    border: 1px solid #e8e8e8 !important;
    border-radius: 14px !important;
    padding: 18px !important;
    margin-bottom: 10px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

/* ── Headings inside chat ─────────────────────────────── */
[data-testid="stChatMessage"] h3 {
    color: #111111 !important;
    font-weight: 700 !important;
    font-size: 1.1em !important;
    border-bottom: 1px solid #eeeeee;
    padding-bottom: 6px;
}

/* ── Blockquotes (Why you'll love it) ─────────────────── */
[data-testid="stChatMessage"] blockquote {
    background: #f7f7f7 !important;
    border-left: 3px solid #222222 !important;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px !important;
    margin: 8px 0 !important;
    color: #333333 !important;
    font-size: 0.92em;
}

/* ── Code badges ──────────────────────────────────────── */
[data-testid="stChatMessage"] code {
    background: #f2f2f2 !important;
    color: #333333 !important;
    border-radius: 6px !important;
    padding: 2px 8px !important;
    font-size: 0.82em !important;
    font-family: 'Inter', sans-serif !important;
    border: 1px solid #e0e0e0;
}

/* ── HR separators ────────────────────────────────────── */
[data-testid="stChatMessage"] hr {
    border: none !important;
    border-top: 1px solid #eeeeee !important;
    margin: 14px 0 !important;
}

/* ── Chat Input ───────────────────────────────────────── */
[data-testid="stChatInput"] {
    border-top: 1px solid #e8e8e8 !important;
}

[data-testid="stChatInput"] textarea {
    background: #ffffff !important;
    border: 1.5px solid #dddddd !important;
    border-radius: 12px !important;
    color: #111111 !important;
    font-size: 0.95em !important;
}

[data-testid="stChatInput"] textarea:focus {
    border-color: #111111 !important;
    box-shadow: 0 0 0 2px rgba(0, 0, 0, 0.06) !important;
}

/* ── Header ───────────────────────────────────────────── */
.main-header {
    text-align: center;
    padding: 28px 0 12px 0;
}

.main-header h1 {
    font-size: 2.6em;
    font-weight: 800;
    color: #111111;
    letter-spacing: -1.5px;
    margin-bottom: 2px;
    line-height: 1.1;
}

.main-header h1 span {
    color: #111111;
    -webkit-text-fill-color: #111111;
}

.main-header p {
    color: #888888;
    font-size: 1.05em;
    font-weight: 400;
    margin-top: 4px;
}

/* ── Filter Banner ────────────────────────────────────── */
.filter-banner {
    background: #f7f7f7;
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 14px 20px;
    margin: 10px 0 20px 0;
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 0.9em;
    color: #555555;
}

.filter-banner strong {
    color: #111111;
}

/* ── Dropdowns & Multiselect ──────────────────────────── */
[data-testid="stSidebar"] [data-testid="stMultiSelect"] > div > div {
    background: #ffffff !important;
    border: 1px solid #dddddd !important;
    border-radius: 8px !important;
}

[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #ffffff !important;
    border: 1px solid #dddddd !important;
    border-radius: 8px !important;
}

/* ── Scrollbar ────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #f5f5f5; }
::-webkit-scrollbar-thumb { background: #cccccc; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #aaaaaa; }
</style>
""", unsafe_allow_html=True)


# ─── Load Data ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('movies_dataset.csv')
    return df

df = load_data()


# ─── Recommendation Engine ───────────────────────────────────────────────────
def recommend(df, fav_movies, genres, disliked_genres, mood, language,
              age_group, decade, runtime_pref, style_pref, exclude_titles, n=5):
    """
    Intelligent hybrid recommender:
    - Content-based filtering (TF-IDF on genres + mood + description)
    - Collaborative signal (IMDb rating as proxy)
    - Hard filters: language, age_group, disliked genres, runtime
    - Soft boosts: decade match, hidden gem mixing, style preference
    """
    pool = df.copy()

    # ── Hard Filters ──────────────────────────────────────────────────────
    if language and language != "Any":
        pool = pool[pool['language'].str.contains(language, case=False, na=False)]
    if age_group and age_group != "Any":
        pool = pool[pool['age_group'].str.contains(age_group, case=False, na=False)]
    if disliked_genres:
        for dg in disliked_genres:
            pool = pool[~pool['genres'].str.contains(dg, case=False, na=False)]
    if runtime_pref == "Short (< 2 hrs)":
        pool = pool[pool['runtime_min'] < 120]
    elif runtime_pref == "Medium (2–2.5 hrs)":
        pool = pool[(pool['runtime_min'] >= 120) & (pool['runtime_min'] <= 150)]
    elif runtime_pref == "Long (2.5+ hrs)":
        pool = pool[pool['runtime_min'] > 150]

    # Exclude already recommended
    if exclude_titles:
        pool = pool[~pool['title'].isin(exclude_titles)]

    if pool.empty:
        return pd.DataFrame()

    # ── Content-Based Score (TF-IDF) ──────────────────────────────────────
    pool = pool.copy()
    pool['combined'] = (pool['genres'] + " " + pool['mood'] + " " +
                        pool['description'] + " " + pool['decade'].astype(str))

    user_profile = " ".join(fav_movies) + " " + " ".join(genres) + " " + mood
    texts = pool['combined'].tolist() + [user_profile]

    tfidf = TfidfVectorizer(stop_words='english')
    try:
        matrix = tfidf.fit_transform(texts)
        sims = cosine_similarity(matrix[-1:], matrix[:-1]).flatten()
    except ValueError:
        sims = np.zeros(len(pool))

    pool['content_score'] = sims

    # ── Collaborative Score (IMDb as proxy) ───────────────────────────────
    min_r, max_r = pool['imdb_rating'].min(), pool['imdb_rating'].max()
    rng = max_r - min_r if max_r != min_r else 1
    pool['collab_score'] = (pool['imdb_rating'] - min_r) / rng

    # ── Decade Boost ──────────────────────────────────────────────────────
    pool['decade_boost'] = 0.0
    if decade and decade != "Any":
        pool.loc[pool['decade'] == decade, 'decade_boost'] = 0.15

    # ── Style Preference (Critic vs Audience) ─────────────────────────────
    if style_pref == "Critic darling (hidden gems)":
        pool['style_score'] = pool['hidden_gem'].apply(lambda x: 0.2 if x == "Yes" else 0.0)
    elif style_pref == "Audience favorite (popular)":
        pool['style_score'] = pool['hidden_gem'].apply(lambda x: 0.0 if x == "Yes" else 0.1)
    else:
        pool['style_score'] = 0.0

    # ── Final Blended Score ───────────────────────────────────────────────
    pool['final_score'] = (
        pool['content_score']  * 0.45 +
        pool['collab_score']   * 0.25 +
        pool['decade_boost']   +
        pool['style_score']
    )

    # ── Genre Match % ─────────────────────────────────────────────────────
    def genre_match(movie_genres):
        if not genres:
            return 100
        m = [g.strip().lower() for g in movie_genres.split(',')]
        u = [g.strip().lower() for g in genres]
        hits = sum(1 for g in u if any(g in mg for mg in m))
        return int((hits / len(u)) * 100)

    pool['genre_match_pct'] = pool['genres'].apply(genre_match)

    # Sort, then ensure at least 1 hidden gem in top-N if available
    pool = pool.sort_values('final_score', ascending=False)

    top = pool.head(n).copy()
    has_gem = (top['hidden_gem'] == 'Yes').any()
    if not has_gem:
        gems = pool[pool['hidden_gem'] == 'Yes']
        if not gems.empty:
            gem = gems.iloc[:1]
            top = pd.concat([top.iloc[:-1], gem])

    return top.head(n)


def generate_why(row, fav_movies, mood, genres):
    """Generate a personalized explanation for each recommendation."""
    parts = []

    # Mood alignment
    movie_moods = [m.strip().lower() for m in row['mood'].split(',')]
    user_moods = [m.strip().lower() for m in mood.split(',')] if mood else []
    mood_overlap = [m for m in user_moods if any(m in mm for mm in movie_moods)]
    if mood_overlap:
        parts.append(f"It nails the **{', '.join(mood_overlap)}** tone you're after")

    # Genre alignment
    if genres:
        movie_g = [g.strip().lower() for g in row['genres'].split(',')]
        matched = [g for g in genres if g.strip().lower() in [mg for mg in movie_g]]
        if matched:
            parts.append(f"a perfect **{'/'.join(matched)}** pick")

    # Similarity to favourites
    if fav_movies and row['content_score'] > 0.08:
        parts.append(f"fans of **{fav_movies[0]}** consistently love this")

    # Rating signal
    if row['imdb_rating'] >= 8.5:
        parts.append(f"universally acclaimed at **{row['imdb_rating']}/10** on IMDb")
    elif row['imdb_rating'] >= 8.0:
        parts.append(f"highly rated at **{row['imdb_rating']}/10**")

    # Hidden gem callout
    if row.get('hidden_gem') == 'Yes':
        parts.append("a **hidden gem** most people haven't discovered yet")

    if not parts:
        parts.append(f"it matches your preferences with a solid **{row['imdb_rating']}/10** rating")

    return ". ".join(parts).capitalize() + "."


def render_movie_card(row, rank, fav_movies, mood, genres):
    """Render a single movie as clean markdown."""
    why = generate_why(row, fav_movies, mood, genres)
    gem_badge = " 💎 *Hidden Gem*" if row.get('hidden_gem') == 'Yes' else ''

    card = f"""
---

### #{rank} — {row['title']} ({int(row['year'])}) ⭐ {row['imdb_rating']}/10

🎭 `{row['genres']}` · ⏱ `{int(row['runtime_min'])} min` · 📺 `{row['streaming_on']}` · 🎯 `{row['genre_match_pct']}% match`{gem_badge}

> **Why you'll love it:** {why}

*{row['description']}*
"""
    return card


# ─── Chat Intent Parser ─────────────────────────────────────────────────────
def parse_chat_intent(text, base_genres, base_mood, base_lang):
    """Extract genres, mood, and language hints from conversational text."""
    t = text.lower()
    genres = list(base_genres)
    mood = base_mood
    lang = base_lang

    genre_map = {
        "action": "Action", "comedy": "Comedy", "funny": "Comedy",
        "horror": "Horror", "scary": "Horror", "thriller": "Thriller",
        "suspense": "Thriller", "drama": "Drama", "romance": "Romance",
        "romantic": "Romance", "sci-fi": "Sci-Fi", "scifi": "Sci-Fi",
        "science fiction": "Sci-Fi", "fantasy": "Fantasy",
        "adventure": "Adventure", "mystery": "Mystery",
        "crime": "Crime", "animation": "Animation", "animated": "Animation",
        "music": "Music", "musical": "Musical", "biography": "Biography",
        "biopic": "Biography", "sport": "Sport", "sports": "Sport",
        "family": "Family", "documentary": "Documentary",
        "western": "Western", "cowboy": "Western",
        "war": "War", "military": "War",
        "superhero": "Superhero", "superheroes": "Superhero",
        "history": "History", "historical": "History", "period": "History",
    }
    for key, val in genre_map.items():
        if key in t and val not in genres:
            genres.append(val)

    mood_map = {
        "happy": "Lighthearted, Joyful", "sad": "Emotional, Poignant",
        "cry": "Emotional", "dark": "Dark, Intense",
        "intense": "Intense", "thrilling": "Thrilling",
        "mind-bending": "Mind-bending", "mindbending": "Mind-bending",
        "trippy": "Mind-bending", "inspiring": "Inspiring",
        "motivating": "Inspiring", "uplifting": "Inspiring, Feel-good",
        "feel good": "Feel-good, Lighthearted", "feel-good": "Feel-good",
        "emotional": "Emotional", "quirky": "Quirky",
        "epic": "Epic", "magical": "Magical",
        "heartwarming": "Heartwarming", "tense": "Tense",
        "atmospheric": "Atmospheric, Dark", "eerie": "Eerie, Suspenseful",
        "fun": "Fun, Lighthearted", "lighthearted": "Lighthearted",
    }
    for key, val in mood_map.items():
        if key in t:
            mood = (mood + " " + val).strip() if mood else val

    lang_map = {
        "kannada": "Kannada", "hindi": "Hindi", "english": "English",
        "japanese": "Japanese", "korean": "Korean", "french": "French",
        "tamil": "Tamil", "telugu": "Telugu", "malayalam": "Malayalam",
        "bengali": "Bengali", "spanish": "Spanish", "german": "German",
        "mandarin": "Mandarin", "chinese": "Mandarin",
        "bollywood": "Hindi", "sandalwood": "Kannada",
        "kollywood": "Tamil", "tollywood": "Telugu",
        "mollywood": "Malayalam", "hollywood": "English",
        "anime": "Japanese",
    }
    for key, val in lang_map.items():
        if key in t:
            lang = val
            break

    return genres, mood, lang


# ─── Helper: Run Recommendation & Format ─────────────────────────────────────
def run_and_display(fav_movies, genres, disliked_genres, mood, language,
                    age_group, decade, runtime_pref, style_pref, num_recs, source_label):
    """Shared logic: run engine, render cards, save to chat history."""
    recs = recommend(
        df,
        fav_movies=fav_movies,
        genres=genres,
        disliked_genres=disliked_genres,
        mood=mood,
        language=language,
        age_group=age_group,
        decade=decade,
        runtime_pref=runtime_pref,
        style_pref=style_pref,
        exclude_titles=st.session_state.recommended,
        n=num_recs
    )

    with st.chat_message("assistant"):
        if recs.empty:
            response = ("I've exhausted my recommendations for those exact filters. "
                        "Try broadening your language, genre, or decade preferences! 🎞️")
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
        else:
            new_titles = recs['title'].tolist()
            st.session_state.recommended.extend(new_titles)

            cards_md = f"Here are **{len(recs)}** picks tailored to your taste:\n\n"
            for rank, (_, row) in enumerate(recs.iterrows(), 1):
                cards_md += render_movie_card(row, rank, fav_movies, mood, genres)

            cards_md += f"\n---\n🎯 *{len(st.session_state.recommended)} movies recommended so far — I won't repeat any.*"

            st.markdown(cards_md)
            st.session_state.messages.append({"role": "assistant", "content": cards_md})


# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎬 <span>CineMatch AI</span></h1>
    <p>Your intelligent movie companion — powered by taste, not trends</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Your Taste Profile")

    fav_movies = st.multiselect("🎬 Favorite Movies", sorted(df['title'].unique()),
                                help="Pick movies you love — we'll find similar vibes")

    all_genres = sorted(set(g.strip() for gs in df['genres'].str.split(',') for g in gs))
    sel_genres = st.multiselect("🎭 Preferred Genres", all_genres)

    disliked_genres = st.multiselect("🚫 Disliked Genres", all_genres,
                                     help="We'll exclude these entirely")

    mood_input = st.text_input("💭 Mood / Vibe",
                               placeholder="e.g. dark, inspiring, mind-bending")

    languages = ["Any"] + sorted(df['language'].unique().tolist())
    sel_lang = st.selectbox("🌍 Language", languages)

    age_groups = ["Any", "Kids", "Family", "Teen", "Adult"]
    sel_age = st.selectbox("👤 Age Group", age_groups)

    decades = ["Any"] + sorted(df['decade'].dropna().unique().tolist(), reverse=True)
    sel_decade = st.selectbox("📅 Decade", decades)

    runtime_opts = ["Any", "Short (< 2 hrs)", "Medium (2–2.5 hrs)", "Long (2.5+ hrs)"]
    sel_runtime = st.selectbox("⏱ Runtime", runtime_opts)

    style_opts = ["Balanced", "Critic darling (hidden gems)", "Audience favorite (popular)"]
    sel_style = st.selectbox("🎨 Style", style_opts)

    st.markdown("---")
    num_recs = st.slider("📊 Recommendations per query", 5, 15, 5)

    # ── Apply Filters Button ──────────────────────────────────────────────
    apply_clicked = st.button("🎬 Apply Filters & Recommend", use_container_width=True, type="primary")

    st.markdown("")  # spacer

    col1, col2 = st.columns(2)
    with col1:
        reset_filters = st.button("🔄 Reset", use_container_width=True)
    with col2:
        clear_chat = st.button("🗑️ Clear", use_container_width=True)


# ─── Session State ───────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant",
        "content": ("👋 Welcome to **CineMatch AI**!\n\n"
                    "Set your preferences in the sidebar and click **Apply Filters & Recommend**, "
                    "or just type what you're looking for below.\n\n"
                    "Try: *\"Give me a dark Kannada thriller\"* or *\"Something inspiring like 3 Idiots\"*")}]

if "recommended" not in st.session_state:
    st.session_state.recommended = []

# ── Handle Reset / Clear ──────────────────────────────────────────────────────
if reset_filters:
    st.session_state.recommended = []
    st.session_state.messages = [{"role": "assistant",
        "content": "🔄 Filters and recommendation history reset! Set new preferences and hit **Apply Filters & Recommend**."}]
    st.rerun()

if clear_chat:
    st.session_state.messages = [{"role": "assistant",
        "content": "Chat cleared! Set your filters or type below. 🍿"}]
    st.session_state.recommended = []
    st.rerun()

# ── Display Chat History ──────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Handle Apply Filters Button ──────────────────────────────────────────────
if apply_clicked:
    # Build a summary of active filters for the chat log
    active = []
    if sel_genres:
        active.append(f"Genres: {', '.join(sel_genres)}")
    if disliked_genres:
        active.append(f"Excluding: {', '.join(disliked_genres)}")
    if mood_input:
        active.append(f"Mood: {mood_input}")
    if sel_lang != "Any":
        active.append(f"Language: {sel_lang}")
    if sel_age != "Any":
        active.append(f"Age: {sel_age}")
    if sel_decade != "Any":
        active.append(f"Decade: {sel_decade}")
    if sel_runtime != "Any":
        active.append(f"Runtime: {sel_runtime}")
    if fav_movies:
        active.append(f"Like: {', '.join(fav_movies[:3])}{'...' if len(fav_movies) > 3 else ''}")

    filter_summary = " · ".join(active) if active else "No specific filters — showing top picks"

    # Add as a user message in chat
    user_msg = f"🎬 **Apply Filters** → {filter_summary}"
    st.session_state.messages.append({"role": "user", "content": user_msg})
    with st.chat_message("user"):
        st.markdown(user_msg)

    run_and_display(
        fav_movies=fav_movies,
        genres=sel_genres,
        disliked_genres=disliked_genres,
        mood=mood_input,
        language=sel_lang,
        age_group=sel_age,
        decade=sel_decade,
        runtime_pref=sel_runtime,
        style_pref=sel_style,
        num_recs=num_recs,
        source_label="filter"
    )

# ── Handle Chat Input ────────────────────────────────────────────────────────
if prompt := st.chat_input("e.g. 'Recommend me a mind-bending sci-fi' or 'Something like Kantara'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Parse intent from chat
    chat_genres, chat_mood, chat_lang = parse_chat_intent(
        prompt, sel_genres, mood_input, sel_lang
    )

    run_and_display(
        fav_movies=fav_movies,
        genres=chat_genres,
        disliked_genres=disliked_genres,
        mood=chat_mood,
        language=chat_lang,
        age_group=sel_age,
        decade=sel_decade,
        runtime_pref=sel_runtime,
        style_pref=sel_style,
        num_recs=num_recs,
        source_label="chat"
    )
