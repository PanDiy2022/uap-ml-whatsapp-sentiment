import html
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from lime.lime_text import LimeTextExplainer

# ==========================================================
# KONFIGURASI HALAMAN & GAYA VISUAL
# ==========================================================
st.set_page_config(
    page_title="Analisis Sentimen Ulasan WhatsApp",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet dark slate + aksen emerald kalem
BG_MAIN = "#0C100F"
BG_CARD = "#131917"
BG_SUBTLE = "#19211E"
BORDER = "#242E2A"
TEXT_MAIN = "#E6ECE9"
TEXT_MUTED = "#8FA099"
ACCENT_POS = "#1FA971"
ACCENT_NEG = "#D95D5D"
ACCENT_NEU = "#D69E3B"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    code, pre, .mono {{
        font-family: 'JetBrains Mono', monospace;
    }}

    /* Ruang utama & bersihkan chrome bawaan yang mengganggu */
    .stApp {{
        background-color: {BG_MAIN};
        color: {TEXT_MAIN};
    }}
    header[data-testid="stHeader"] {{
        background: transparent;
    }}
    .stAppDeployButton, footer, #MainMenu {{
        display: none;
    }}
    .block-container {{
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }}

    /* Sidebar rapi */
    section[data-testid="stSidebar"] {{
        background-color: {BG_CARD};
        border-right: 1px solid {BORDER};
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 2rem;
    }}
    .sidebar-label {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {TEXT_MUTED};
        margin-bottom: 0.5rem;
        margin-top: 0.25rem;
    }}
    .sidebar-brand {{
        padding-bottom: 1rem;
        margin-bottom: 1.1rem;
        border-bottom: 1px solid {BORDER};
    }}
    .sidebar-brand-title {{
        font-size: 0.98rem;
        font-weight: 700;
        color: {TEXT_MAIN};
        letter-spacing: -0.01em;
    }}
    .sidebar-brand-sub {{
        font-size: 0.78rem;
        color: {TEXT_MUTED};
        margin-top: 0.15rem;
    }}

    /* Header minimalis (tanpa banner gradien) */
    .page-header {{
        padding-bottom: 1.35rem;
        margin-bottom: 1.4rem;
        border-bottom: 1px solid {BORDER};
    }}
    .page-eyebrow {{
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {ACCENT_POS};
        margin-bottom: 0.45rem;
    }}
    .page-title {{
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.2;
        color: {TEXT_MAIN};
        margin: 0 0 0.5rem 0;
    }}
    .page-desc {{
        font-size: 0.94rem;
        color: {TEXT_MUTED};
        line-height: 1.55;
        max-width: 760px;
        margin: 0 0 0.9rem 0;
    }}
    .meta-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }}
    .meta-chip {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: {TEXT_MUTED};
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 6px;
        padding: 0.25rem 0.6rem;
    }}
    .meta-chip strong {{
        color: {TEXT_MAIN};
        font-weight: 500;
    }}

    /* Navigasi Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 1.6rem;
        border-bottom: 1px solid {BORDER};
        margin-bottom: 1.2rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        padding: 0.6rem 0 0.75rem 0;
        font-size: 0.9rem;
        font-weight: 500;
        color: {TEXT_MUTED};
        background: transparent;
        border-bottom: 2px solid transparent;
    }}
    .stTabs [aria-selected="true"] {{
        color: {TEXT_MAIN} !important;
        font-weight: 600;
        border-bottom-color: {ACCENT_POS} !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        background-color: {ACCENT_POS} !important;
    }}

    /* Heading bagian */
    .section-head {{
        font-size: 1.05rem;
        font-weight: 600;
        color: {TEXT_MAIN};
        letter-spacing: -0.01em;
        margin: 0.2rem 0 0.25rem 0;
    }}
    .section-sub {{
        font-size: 0.85rem;
        color: {TEXT_MUTED};
        margin: 0 0 1rem 0;
    }}

    /* Tombol */
    .stButton > button {{
        border-radius: 8px;
        font-size: 0.84rem;
        font-weight: 500;
        border: 1px solid {BORDER};
        background-color: {BG_CARD};
        color: {TEXT_MAIN};
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }}
    .stButton > button:hover {{
        border-color: #3A4B44;
        background-color: {BG_SUBTLE};
        color: {TEXT_MAIN};
    }}
    .stButton > button[kind="primary"] {{
        background-color: {ACCENT_POS};
        border-color: {ACCENT_POS};
        color: #06150E;
        font-weight: 600;
    }}
    .stButton > button[kind="primary"]:hover {{
        background-color: #25BE80;
        border-color: #25BE80;
        color: #06150E;
    }}

    /* Input teks */
    textarea {{
        background-color: {BG_CARD} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 10px !important;
        color: {TEXT_MAIN} !important;
        font-size: 0.92rem !important;
        line-height: 1.55 !important;
    }}
    textarea:focus {{
        border-color: {ACCENT_POS} !important;
        box-shadow: 0 0 0 1px {ACCENT_POS} !important;
    }}

    /* Kartu hasil prediksi */
    .pred-card {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin-top: 0.5rem;
    }}
    .pred-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.9rem;
    }}
    .pred-model {{
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: {TEXT_MUTED};
    }}
    .pill {{
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
    }}
    .pill-pos {{ background: rgba(31, 169, 113, 0.14); color: #3FD196; border: 1px solid rgba(31, 169, 113, 0.35); }}
    .pill-neg {{ background: rgba(217, 93, 93, 0.14); color: #EB8181; border: 1px solid rgba(217, 93, 93, 0.35); }}
    .pill-neu {{ background: rgba(214, 158, 59, 0.14); color: #E8B85F; border: 1px solid rgba(214, 158, 59, 0.35); }}
    .pred-score {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.75rem;
        font-weight: 600;
        color: {TEXT_MAIN};
        line-height: 1.1;
        margin-bottom: 0.15rem;
    }}
    .pred-caption {{
        font-size: 0.8rem;
        color: {TEXT_MUTED};
        margin-bottom: 0.85rem;
    }}
    .bar-track {{
        width: 100%;
        height: 6px;
        background: {BG_SUBTLE};
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 0.65rem;
    }}
    .bar-fill-pos {{ height: 100%; background: {ACCENT_POS}; border-radius: 999px; }}
    .bar-fill-neg {{ height: 100%; background: {ACCENT_NEG}; border-radius: 999px; }}
    .bar-fill-neu {{ height: 100%; background: {ACCENT_NEU}; border-radius: 999px; }}
    .pred-split {{
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: {TEXT_MUTED};
    }}
    .pred-split span strong {{
        color: {TEXT_MAIN};
        font-weight: 500;
    }}

    /* Kartu KPI */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 1.35rem;
    }}
    .kpi-card {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 1rem 1.1rem;
    }}
    .kpi-label {{
        font-size: 0.76rem;
        color: {TEXT_MUTED};
        margin-bottom: 0.35rem;
    }}
    .kpi-val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.45rem;
        font-weight: 600;
        color: {TEXT_MAIN};
        line-height: 1.15;
    }}
    .kpi-delta {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #3FD196;
        margin-top: 0.3rem;
    }}
    .kpi-note {{
        font-size: 0.74rem;
        color: {TEXT_MUTED};
        margin-top: 0.3rem;
    }}

    /* Kotak highlight LIME */
    .lime-box {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 1rem 1.15rem;
        line-height: 2.15;
        font-size: 0.92rem;
        margin-bottom: 0.85rem;
    }}

    /* Bingkai rapi untuk dataframe & gambar */
    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 10px;
        overflow: hidden;
    }}
    [data-testid="stImage"] img {{
        border-radius: 10px;
        border: 1px solid {BORDER};
    }}
    .divider {{
        height: 1px;
        background: {BORDER};
        margin: 1.4rem 0;
    }}

    /* Footer sederhana */
    .app-foot {{
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid {BORDER};
        font-size: 0.78rem;
        color: {TEXT_MUTED};
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }}

    @media (max-width: 900px) {{
        .kpi-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# ==========================================================
# PREPROCESSING (IDENTIK DENGAN NOTEBOOK TRAINING)
# ==========================================================
CONTRACTIONS = [
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bshan't\b", "shall not"),
    (r"\bit's\b", "it is"),
    (r"\bthat's\b", "that is"),
    (r"\bthere's\b", "there is"),
    (r"\bwhat's\b", "what is"),
    (r"n't\b", " not"),
    (r"'re\b", " are"),
    (r"'ve\b", " have"),
    (r"'m\b", " am"),
    (r"'ll\b", " will"),
    (r"'d\b", " would"),
    (r"'s\b", ""),
]


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    for pattern, repl in CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def encode_texts(texts, vocab: dict, max_len: int) -> np.ndarray:
    arr = np.zeros((len(texts), max_len), dtype=np.int32)
    for i, t in enumerate(texts):
        cleaned = clean_text(t)
        toks = [vocab.get(w, 1) for w in cleaned.split()[:max_len]]
        if toks:
            arr[i, -len(toks) :] = toks
    return arr


# ==========================================================
# LOADER MODEL & ARTEFAK (FALLBACK AMAN LINTAS VERSI KERAS)
# ==========================================================
def build_binary_rnn(cell_type: str, arch: dict):
    rnn_layer = (
        tf.keras.layers.LSTM(
            arch["rnn_units"],
            kernel_regularizer=tf.keras.regularizers.l2(arch["l2_reg"]),
        )
        if cell_type == "LSTM"
        else tf.keras.layers.GRU(
            arch["rnn_units"],
            kernel_regularizer=tf.keras.regularizers.l2(arch["l2_reg"]),
        )
    )
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(arch["max_len"],)),
            tf.keras.layers.Embedding(
                input_dim=arch["max_words"], output_dim=arch["embed_dim"]
            ),
            tf.keras.layers.SpatialDropout1D(arch["spatial_dropout"]),
            rnn_layer,
            tf.keras.layers.Dropout(arch["dropout_rnn"]),
            tf.keras.layers.Dense(
                arch["dense_units"],
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(arch["l2_reg"]),
            ),
            tf.keras.layers.Dropout(arch["dropout_dense"]),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ],
        name=f"{cell_type}_Binary_Sentiment",
    )
    model(tf.zeros((1, arch["max_len"]), dtype=tf.int32))
    return model


@st.cache_resource(show_spinner="Memuat model dan artefak...")
def load_assets():
    meta_path = ARTIFACTS_DIR / "model_metadata.json"
    vocab_path = ARTIFACTS_DIR / "word_index.json"
    if not meta_path.exists() or not vocab_path.exists():
        raise FileNotFoundError(
            f"Artefak belum lengkap di '{ARTIFACTS_DIR}'. "
            "Pastikan hasil ekstrak ZIP sudah berada di folder artifacts/."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    word_index = json.loads(vocab_path.read_text(encoding="utf-8"))
    arch = metadata["architecture"]

    models = {}
    load_notes = {}
    for name in ("LSTM", "GRU"):
        prefix = name.lower()
        keras_file = ARTIFACTS_DIR / f"model_{prefix}.keras"
        weights_file = ARTIFACTS_DIR / f"model_{prefix}.weights.h5"

        loaded = None
        if keras_file.exists():
            try:
                loaded = tf.keras.models.load_model(keras_file, compile=False)
                load_notes[name] = keras_file.name
            except Exception as err:
                load_notes[name] = f"weights fallback ({type(err).__name__})"

        if loaded is None:
            if not weights_file.exists():
                raise FileNotFoundError(
                    f"Tidak menemukan {keras_file.name} maupun {weights_file.name}."
                )
            loaded = build_binary_rnn(name, arch)
            loaded.load_weights(weights_file)
            load_notes[name] = load_notes.get(name, weights_file.name)

        models[name] = loaded

    comp_df = pd.read_csv(ARTIFACTS_DIR / "model_comparison.csv")
    sample_path = ARTIFACTS_DIR / "sample_test_reviews.csv"
    sample_df = pd.read_csv(sample_path) if sample_path.exists() else pd.DataFrame()
    return metadata, word_index, models, load_notes, comp_df, sample_df


def classify_prob(prob_pos: float, low: float, high: float, use_neutral_band: bool):
    if use_neutral_band and (low <= prob_pos <= high):
        return "Netral / Ragu", "pill-neu", "bar-fill-neu", max(prob_pos, 1.0 - prob_pos)
    if prob_pos >= 0.5:
        return "Positif", "pill-pos", "bar-fill-pos", prob_pos
    return "Negatif", "pill-neg", "bar-fill-neg", 1.0 - prob_pos


def make_predict_proba(model, vocab: dict, max_len: int):
    def predict_proba(texts):
        X = encode_texts(texts, vocab, max_len)
        probs_pos = model.predict(X, batch_size=64, verbose=0).ravel()
        probs_pos = np.clip(probs_pos, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - probs_pos, probs_pos])

    return predict_proba


def render_highlighted_tokens(cleaned_text: str, weight_map: dict) -> str:
    tokens_html = []
    max_abs = max((abs(v) for v in weight_map.values()), default=1.0) or 1.0
    for tok in cleaned_text.split():
        safe_tok = html.escape(tok)
        w = weight_map.get(tok, 0.0)
        if abs(w) < 1e-4:
            tokens_html.append(f'<span style="color:{TEXT_MAIN};margin-right:7px;">{safe_tok}</span>')
        else:
            alpha = min(0.55, 0.16 + 0.39 * (abs(w) / max_abs))
            if w > 0:
                bg = f"rgba(31, 169, 113, {alpha:.2f})"
                border = "rgba(31, 169, 113, 0.45)"
            else:
                bg = f"rgba(217, 93, 93, {alpha:.2f})"
                border = "rgba(217, 93, 93, 0.45)"
            tokens_html.append(
                f'<span title="Bobot LIME: {w:+.4f}" style="background:{bg};'
                f'border:1px solid {border};color:{TEXT_MAIN};padding:2px 7px;'
                f'border-radius:5px;margin-right:6px;display:inline-block;">{safe_tok}</span>'
            )
    return f'<div class="lime-box">{"".join(tokens_html)}</div>'


# ==========================================================
# HELPER GRAFIK DARK THEME (MATPLOTLIB)
# ==========================================================
def style_dark_ax(ax, fig):
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)
    ax.title.set_color(TEXT_MAIN)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BORDER)
    ax.grid(color=BORDER, linewidth=0.8, alpha=0.85)


def plot_lime_bars(items):
    items_sorted = sorted(items, key=lambda x: x[1])
    words = [w for w, _ in items_sorted]
    vals = [v for _, v in items_sorted]
    colors = [ACCENT_POS if v > 0 else ACCENT_NEG for v in vals]

    fig, ax = plt.subplots(figsize=(6.4, max(2.8, 0.42 * len(words) + 0.9)))
    style_dark_ax(ax, fig)
    ax.barh(words, vals, color=colors, height=0.62)
    ax.axvline(0, color="#4A5A53", linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Kontribusi ke kelas Positif (kiri: Negatif, kanan: Positif)", fontsize=8.5)
    ax.set_title("Bobot Kata — LIME", fontsize=10, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def plot_training_curves_dark(histories: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8))
    fig.patch.set_facecolor(BG_CARD)
    palette = {"LSTM": ACCENT_POS, "GRU": "#6BA3E5"}

    for name, hist in histories.items():
        if not hist:
            continue
        ep = range(1, len(hist["accuracy"]) + 1)
        c = palette.get(name, ACCENT_POS)
        axes[0].plot(ep, hist["accuracy"], marker="o", ms=4, lw=1.8, color=c, label=f"{name} Train")
        axes[0].plot(ep, hist["val_accuracy"], marker="s", ms=3.5, lw=1.6, ls="--", color=c, alpha=0.85, label=f"{name} Val")
        axes[1].plot(ep, hist["loss"], marker="o", ms=4, lw=1.8, color=c, label=f"{name} Train")
        axes[1].plot(ep, hist["val_loss"], marker="s", ms=3.5, lw=1.6, ls="--", color=c, alpha=0.85, label=f"{name} Val")

    titles = ["Kurva Accuracy", "Kurva Binary Cross-Entropy Loss"]
    ylabels = ["Accuracy", "Loss"]
    for ax, t, yl in zip(axes, titles, ylabels):
        style_dark_ax(ax, fig)
        ax.set_title(t, fontsize=10, fontweight="bold", pad=9)
        ax.set_xlabel("Epoch", fontsize=8.5)
        ax.set_ylabel(yl, fontsize=8.5)
        leg = ax.legend(frameon=False, fontsize=8)
        for text in leg.get_texts():
            text.set_color(TEXT_MUTED)

    fig.tight_layout(pad=1.6)
    return fig


def plot_confusion_matrices_dark(cms: dict):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    fig.patch.set_facecolor(BG_CARD)
    labels = ["Negatif", "Positif"]

    for ax, name in zip(axes, ["LSTM", "GRU"]):
        mat = np.array(cms[name])
        vmax = mat.max() or 1
        cmap = plt.cm.Greens if name == "LSTM" else plt.cm.Blues
        ax.set_facecolor(BG_CARD)
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax * 1.15, alpha=0.88)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, color=TEXT_MUTED, fontsize=8.8)
        ax.set_yticklabels(labels, color=TEXT_MUTED, fontsize=8.8)
        ax.set_xlabel("Prediksi", color=TEXT_MUTED, fontsize=8.5)
        ax.set_ylabel("Aktual", color=TEXT_MUTED, fontsize=8.5)
        ax.set_title(f"Confusion Matrix — {name}", color=TEXT_MAIN, fontsize=10, fontweight="bold", pad=9)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_color(BORDER)
        for i in range(2):
            for j in range(2):
                val = int(mat[i, j])
                txt_color = "#08120E" if val > vmax * 0.55 else TEXT_MAIN
                ax.text(j, i, f"{val:,}", ha="center", va="center", color=txt_color,
                        fontsize=12, fontweight="bold", family="monospace")

    fig.tight_layout(pad=1.6)
    return fig


def plot_baseline_comparison_dark(base_info: dict, comp_df: pd.DataFrame):
    lstm_row = comp_df[comp_df["Model"] == "LSTM"].iloc[0]
    gru_row = comp_df[comp_df["Model"] == "GRU"].iloc[0]
    cats = ["LSTM\nAccuracy", "GRU\nAccuracy", "LSTM\nF1-Weighted", "GRU\nF1-Weighted"]
    base_vals = [
        base_info["LSTM"]["accuracy"] * 100,
        base_info["GRU"]["accuracy"] * 100,
        base_info["LSTM"]["f1_weighted"] * 100,
        base_info["GRU"]["f1_weighted"] * 100,
    ]
    imp_vals = [
        lstm_row["Accuracy"] * 100,
        gru_row["Accuracy"] * 100,
        lstm_row["F1-Score (Weighted)"] * 100,
        gru_row["F1-Score (Weighted)"] * 100,
    ]

    x = np.arange(len(cats))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    style_dark_ax(ax, fig)
    b1 = ax.bar(x - w / 2, base_vals, w, label="Baseline 3 Kelas (75k)", color="#3D4B45")
    b2 = ax.bar(x + w / 2, imp_vals, w, label="Improved Biner (120k + Tuning)", color=ACCENT_POS)
    ax.grid(axis="x", visible=False)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5, color=TEXT_MUTED)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Skor (%)", fontsize=8.5)
    ax.set_title("Peningkatan Performa: Baseline vs Improved", fontsize=10, fontweight="bold", pad=10)
    leg = ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    for text in leg.get_texts():
        text.set_color(TEXT_MUTED)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.2f}%",
                ha="center", va="bottom", fontsize=8, color=TEXT_MAIN, family="monospace")

    fig.tight_layout()
    return fig


def show_prediction_card(model_name: str, prob_pos: float, low: float, high: float, use_neutral: bool):
    label, pill_cls, bar_cls, conf = classify_prob(prob_pos, low, high, use_neutral)
    prob_neg = 1.0 - prob_pos
    bar_width = max(2.0, min(100.0, prob_pos * 100.0))
    st.markdown(
        f'<div class="pred-card">'
        f'<div class="pred-top">'
        f'<span class="pred-model">Model {model_name}</span>'
        f'<span class="pill {pill_cls}">{label}</span>'
        f'</div>'
        f'<div class="pred-score">{conf*100:.1f}%</div>'
        f'<div class="pred-caption">Tingkat keyakinan pada kelas terpilih</div>'
        f'<div class="bar-track"><div class="{bar_cls}" style="width:{bar_width:.1f}%;"></div></div>'
        f'<div class="pred-split">'
        f'<span>Negatif <strong>{prob_neg*100:.2f}%</strong></span>'
        f'<span>Positif <strong>{prob_pos*100:.2f}%</strong></span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def set_example_text(val: str):
    st.session_state["review_input"] = val


# ==========================================================
# MUAT ARTEFAK
# ==========================================================
try:
    metadata, word_index, models, load_notes, comp_df, sample_df = load_assets()
except Exception as exc:
    st.error(f"Gagal memuat artefak proyek: {exc}")
    st.stop()

arch = metadata["architecture"]
neutral_low = float(metadata.get("neutral_low", 0.40))
neutral_high = float(metadata.get("neutral_high", 0.60))
lstm_metrics = comp_df[comp_df["Model"] == "LSTM"].iloc[0]
gru_metrics = comp_df[comp_df["Model"] == "GRU"].iloc[0]

# ==========================================================
# SIDEBAR
# ==========================================================
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-title">WhatsApp Sentiment Lab</div>'
        '<div class="sidebar-brand-sub">UAP Machine Learning — Kelas C</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-label">Model Prediksi</div>', unsafe_allow_html=True)
    model_mode = st.radio(
        "Model Prediksi",
        ["Bandingkan LSTM vs GRU", "LSTM", "GRU"],
        index=0,
        label_visibility="collapsed",
    )
    use_neutral = st.checkbox(
        f"Zona netral/ragu ({neutral_low:.2f}–{neutral_high:.2f})",
        value=True,
        help="Ulasan dengan probabilitas positif di rentang ini ditandai Netral / Ragu.",
    )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">Explainable AI (LIME)</div>', unsafe_allow_html=True)
    lime_target = st.selectbox("Model analisis LIME", ["LSTM", "GRU"], index=0)
    lime_samples = st.slider("Sampel perturbasi", 100, 500, 250, step=50)
    lime_features = st.slider("Jumlah kata ditampilkan", 4, 12, 8)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    with st.expander("Detail Teknis"):
        st.caption(
            f"**Data:** {metadata['dataset']['total_balanced_binary']:,} ulasan seimbang "
            f"({metadata['dataset']['train_size']:,} train, {metadata['dataset']['val_size']:,} val, "
            f"{metadata['dataset']['test_size']:,} test)\n\n"
            f"**Sekuens / Vocab:** {arch['max_len']} kata / {arch['max_words']:,} token\n\n"
            f"**File Model:** `{load_notes['LSTM']}`, `{load_notes['GRU']}`"
        )

# ==========================================================
# HEADER MINIMALIS
# ==========================================================
st.markdown(
    f'<div class="page-header">'
    f'<span class="page-eyebrow">Text Classification · Deep Learning</span>'
    f'<h1 class="page-title">Analisis Sentimen Ulasan WhatsApp</h1>'
    f'<p class="page-desc">Perbandingan arsitektur LSTM dan GRU pada ulasan Google Play Store WhatsApp '
    f'berbahasa Inggris, dilengkapi interpretasi prediksi tingkat kata berbasis LIME.</p>'
    f'<div class="meta-row">'
    f'<span class="meta-chip">Dataset <strong>{metadata["dataset"]["total_balanced_binary"]:,} ulasan</strong></span>'
    f'<span class="meta-chip">LSTM Acc <strong>{lstm_metrics["Accuracy"]*100:.2f}%</strong></span>'
    f'<span class="meta-chip">GRU Acc <strong>{gru_metrics["Accuracy"]*100:.2f}%</strong></span>'
    f'<span class="meta-chip">ROC-AUC <strong>{lstm_metrics["ROC-AUC"]:.4f}</strong></span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ==========================================================
# TABS
# ==========================================================
tab_pred, tab_batch, tab_eval = st.tabs(
    ["Prediksi & LIME", "Uji Batch CSV", "Evaluasi Model"]
)

# ----------------------------------------------------------
# TAB 1: PREDIKSI & LIME
# ----------------------------------------------------------
with tab_pred:
    st.markdown('<div class="section-head">Uji ulasan satuan</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Masukkan ulasan berbahasa Inggris atau pilih salah satu contoh di bawah.</div>',
        unsafe_allow_html=True,
    )

    examples = {
        "Contoh Positif": "Very reliable app for video calls with family, fast and easy to use every day.",
        "Contoh Negatif": "Worst update ever, the app keeps crashing and messages are not sending at all.",
        "Ulasan Campuran": "Good app for chatting, but recent updates make it slow and drain my battery quickly.",
        "Negasi Ganda": "It is not disappointing, actually I am okay with the new interface.",
    }
    if "review_input" not in st.session_state:
        st.session_state["review_input"] = examples["Contoh Positif"]

    ex_cols = st.columns(len(examples))
    for col, (label, txt) in zip(ex_cols, examples.items()):
        col.button(label, on_click=set_example_text, args=(txt,), use_container_width=True)

    user_text = st.text_area(
        "Teks ulasan",
        key="review_input",
        height=115,
        label_visibility="collapsed",
        placeholder="Tulis ulasan dalam bahasa Inggris, misalnya: Great app for messaging, but notifications are sometimes delayed.",
    )

    act_c1, act_c2, act_c3 = st.columns([1.05, 1.35, 2.2])
    run_pred = act_c1.button("Analisis Sentimen", type="primary", use_container_width=True)
    run_lime = act_c2.checkbox("Sertakan penjelasan LIME", value=True)

    if run_pred:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("Teks setelah preprocessing kosong. Masukkan ulasan berbahasa Inggris yang memuat huruf.")
        else:
            tokens = cleaned.split()
            oov_count = sum(1 for t in tokens if t not in word_index)
            X_in = encode_texts([user_text], word_index, arch["max_len"])

            selected_models = ["LSTM", "GRU"] if model_mode == "Bandingkan LSTM vs GRU" else [model_mode]
            pred_cols = st.columns(len(selected_models))
            for col, m_name in zip(pred_cols, selected_models):
                prob_pos = float(models[m_name].predict(X_in, verbose=0).ravel()[0])
                with col:
                    show_prediction_card(m_name, prob_pos, neutral_low, neutral_high, use_neutral)

            with st.expander("Lihat hasil preprocessing & token"):
                st.markdown(f"**Clean text:** `{cleaned}`")
                st.caption(
                    f"{len(tokens)} kata diproses (maks. {arch['max_len']} kata) · "
                    f"{oov_count} kata di luar kosakata latih (OOV)"
                )
                if len(tokens) > 0 and (oov_count / len(tokens)) > 0.5:
                    st.info("Sebagian besar kata tidak ditemukan pada kosakata latih. Pastikan ulasan berbahasa Inggris.")

            if run_lime:
                st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="section-head">Interpretasi kata (LIME) — Model {lime_target}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="section-sub">Sorotan hijau mendorong prediksi ke Positif, sedangkan merah mendorong ke Negatif.</div>',
                    unsafe_allow_html=True,
                )
                with st.spinner(f"Menghitung kontribusi kata ({lime_samples} perturbasi)..."):
                    explainer = LimeTextExplainer(class_names=["Negatif", "Positif"], random_state=42)
                    exp = explainer.explain_instance(
                        cleaned,
                        make_predict_proba(models[lime_target], word_index, arch["max_len"]),
                        num_features=lime_features,
                        num_samples=lime_samples,
                        labels=(1,),
                    )
                    items = exp.as_list(label=1)
                    weight_map = dict(items)

                l_col1, l_col2 = st.columns([1.05, 1.15])
                with l_col1:
                    st.markdown(render_highlighted_tokens(cleaned, weight_map), unsafe_allow_html=True)
                    lime_df = pd.DataFrame(items, columns=["Kata", "Bobot"]).assign(
                        Bobot=lambda d: d["Bobot"].round(4),
                        Arah=lambda d: np.where(d["Bobot"] > 0, "Positif", "Negatif"),
                    )
                    st.dataframe(lime_df, use_container_width=True, hide_index=True)
                with l_col2:
                    fig = plot_lime_bars(items)
                    st.pyplot(fig)
                    plt.close(fig)

# ----------------------------------------------------------
# TAB 2: UJI BATCH CSV
# ----------------------------------------------------------
with tab_batch:
    st.markdown('<div class="section-head">Uji banyak ulasan sekaligus</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Jalankan inferensi LSTM dan GRU secara bersamaan pada sampel test set atau file CSV sendiri.</div>',
        unsafe_allow_html=True,
    )

    batch_source = st.radio(
        "Sumber data uji",
        ["Sampel test set bawaan", "Upload file CSV"],
        horizontal=True,
        label_visibility="collapsed",
    )
    df_batch = None
    text_col = None

    if batch_source == "Sampel test set bawaan":
        if sample_df.empty:
            st.warning("File `sample_test_reviews.csv` tidak ditemukan di folder `artifacts/`.")
        else:
            n_pick = st.slider("Jumlah sampel yang diuji", 5, min(100, len(sample_df)), 20)
            df_batch = sample_df.head(n_pick).copy()
            text_col = "raw_text"
            preview = pd.DataFrame({
                "Ulasan": df_batch["raw_text"].head(5),
                "Label Aktual": df_batch["label"].head(5).map({0: "Negatif", 1: "Positif"}),
            })
            st.dataframe(preview, use_container_width=True, hide_index=True)
    else:
        up = st.file_uploader("Upload CSV (minimal satu kolom teks ulasan)", type=["csv"])
        if up is not None:
            df_up = pd.read_csv(up)
            text_col = st.selectbox("Kolom teks ulasan", df_up.columns.tolist())
            max_rows = min(200, len(df_up))
            n_pick = st.slider("Batasi jumlah baris", 1, max_rows, min(30, max_rows))
            df_batch = df_up.head(n_pick).copy()

    if df_batch is not None and text_col is not None:
        if st.button("Jalankan Prediksi Batch", type="primary"):
            texts = df_batch[text_col].fillna("").astype(str).tolist()
            X_b = encode_texts(texts, word_index, arch["max_len"])
            p_lstm = models["LSTM"].predict(X_b, batch_size=128, verbose=0).ravel()
            p_gru = models["GRU"].predict(X_b, batch_size=128, verbose=0).ravel()

            out_df = pd.DataFrame({
                "Ulasan": texts,
                "LSTM Prob Positif": np.round(p_lstm, 4),
                "LSTM Prediksi": [classify_prob(float(p), neutral_low, neutral_high, use_neutral)[0] for p in p_lstm],
                "GRU Prob Positif": np.round(p_gru, 4),
                "GRU Prediksi": [classify_prob(float(p), neutral_low, neutral_high, use_neutral)[0] for p in p_gru],
            })
            if "label" in df_batch.columns:
                out_df.insert(1, "Aktual", df_batch["label"].map({0: "Negatif", 1: "Positif"}).values)
                acc_l = float(np.mean((p_lstm >= 0.5).astype(int) == df_batch["label"].values) * 100)
                acc_g = float(np.mean((p_gru >= 0.5).astype(int) == df_batch["label"].values) * 100)
                st.markdown(
                    f'<div class="kpi-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));margin-top:0.8rem;">'
                    f'<div class="kpi-card"><div class="kpi-label">Sampel Diuji</div>'
                    f'<div class="kpi-val">{len(out_df)}</div></div>'
                    f'<div class="kpi-card"><div class="kpi-label">Akurasi LSTM</div>'
                    f'<div class="kpi-val">{acc_l:.2f}%</div></div>'
                    f'<div class="kpi-card"><div class="kpi-label">Akurasi GRU</div>'
                    f'<div class="kpi-val">{acc_g:.2f}%</div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.dataframe(out_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Unduh hasil CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_batch_whatsapp.csv",
                mime="text/csv",
            )

# ----------------------------------------------------------
# TAB 3: EVALUASI MODEL
# ----------------------------------------------------------
with tab_eval:
    st.markdown('<div class="section-head">Ringkasan evaluasi pada test set</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-sub">Evaluasi menggunakan {metadata["dataset"]["test_size"]:,} ulasan seimbang yang tidak pernah dilihat saat training.</div>',
        unsafe_allow_html=True,
    )

    base_info = metadata["baseline_3class"]
    delta_lstm = (lstm_metrics["Accuracy"] - base_info["LSTM"]["accuracy"]) * 100
    delta_gru = (gru_metrics["Accuracy"] - base_info["GRU"]["accuracy"]) * 100

    st.markdown(
        f'<div class="kpi-grid">'
        f'<div class="kpi-card">'
        f'<div class="kpi-label">LSTM Accuracy</div>'
        f'<div class="kpi-val">{lstm_metrics["Accuracy"]*100:.2f}%</div>'
        f'<div class="kpi-delta">+{delta_lstm:.2f} pp vs baseline</div>'
        f'</div>'
        f'<div class="kpi-card">'
        f'<div class="kpi-label">GRU Accuracy</div>'
        f'<div class="kpi-val">{gru_metrics["Accuracy"]*100:.2f}%</div>'
        f'<div class="kpi-delta">+{delta_gru:.2f} pp vs baseline</div>'
        f'</div>'
        f'<div class="kpi-card">'
        f'<div class="kpi-label">LSTM ROC-AUC</div>'
        f'<div class="kpi-val">{lstm_metrics["ROC-AUC"]:.4f}</div>'
        f'<div class="kpi-note">GRU: {gru_metrics["ROC-AUC"]:.4f}</div>'
        f'</div>'
        f'<div class="kpi-card">'
        f'<div class="kpi-label">Waktu Train (T4 GPU)</div>'
        f'<div class="kpi-val">{gru_metrics["Train Time (s)"]:.2f}s</div>'
        f'<div class="kpi-note">GRU · LSTM: {lstm_metrics["Train Time (s)"]:.2f}s</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-head">Perbandingan metrik lengkap</div>', unsafe_allow_html=True)
    comp_display = comp_df.copy()
    for col in ("Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1-Score (Weighted)", "F1-Score (Macro)"):
        if col in comp_display.columns:
            comp_display[col] = (comp_display[col] * 100).map(lambda v: f"{v:.2f}%")
    if "Parameters" in comp_display.columns:
        comp_display["Parameters"] = comp_display["Parameters"].map(lambda v: f"{int(v):,}")
    st.dataframe(comp_display, use_container_width=True, hide_index=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    fig_exp = plot_baseline_comparison_dark(base_info, comp_df)
    st.pyplot(fig_exp)
    plt.close(fig_exp)

    if metadata.get("histories"):
        fig_hist = plot_training_curves_dark(metadata["histories"])
        st.pyplot(fig_hist)
        plt.close(fig_hist)
    elif (ARTIFACTS_DIR / "training_history.png").exists():
        st.image(str(ARTIFACTS_DIR / "training_history.png"), use_container_width=True)

    if metadata.get("confusion_matrices"):
        fig_cm = plot_confusion_matrices_dark(metadata["confusion_matrices"])
        st.pyplot(fig_cm)
        plt.close(fig_cm)
    elif (ARTIFACTS_DIR / "confusion_matrix_comparison.png").exists():
        st.image(str(ARTIFACTS_DIR / "confusion_matrix_comparison.png"), use_container_width=True)

    with st.expander("Grafik tambahan dari notebook (ROC & distribusi data)"):
        g1, g2 = st.columns(2)
        if (ARTIFACTS_DIR / "roc_curve_comparison.png").exists():
            g1.image(str(ARTIFACTS_DIR / "roc_curve_comparison.png"), caption="ROC Curve Comparison", use_container_width=True)
        if (ARTIFACTS_DIR / "eda_before_after_balancing.png").exists():
            g2.image(str(ARTIFACTS_DIR / "eda_before_after_balancing.png"), caption="Balancing Data Biner", use_container_width=True)
        if (ARTIFACTS_DIR / "eda_distribution.png").exists():
            st.image(str(ARTIFACTS_DIR / "eda_distribution.png"), caption="Distribusi Mentah Rating 1–5", use_container_width=True)

    if metadata.get("error_samples"):
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-head">Error analysis (sampel salah prediksi LSTM)</div>', unsafe_allow_html=True)
        err_df = pd.DataFrame(metadata["error_samples"])
        err_df.columns = ["Aktual", "Pred LSTM", "Prob Pos LSTM", "Pred GRU", "Prob Pos GRU", "Teks Ulasan"]
        st.dataframe(err_df, use_container_width=True, hide_index=True)

    st.caption(
        "Sumber dataset: Kaggle — Whatssap Reviews Daily Updated "
        f"({metadata['dataset']['source_url']}) · total data mentah {metadata['dataset']['total_raw_rows']:,} baris."
    )

# ==========================================================
# FOOTER
# ==========================================================
st.markdown(
    '<div class="app-foot">'
    '<span>Fandy Rohman Sifa Aminulloh · 202310370311241</span>'
    '<span>Universitas Muhammadiyah Malang · UAP Machine Learning</span>'
    '</div>',
    unsafe_allow_html=True,
)
