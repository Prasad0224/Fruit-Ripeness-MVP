"""
app.py — Fruit Ripeness Detection System
Streamlined Pipeline: Preprocess → Advanced Detection → Identity & Ripeness
"""

import streamlit as st
from PIL import Image
import io
import pandas as pd


from preprocessor import run_pipeline
from detector import detect_fruit_region
from ripeness_analyzer import (
    identify_fruit, analyze_ripeness, get_supported_fruits,
    RIPENESS_EMOJIS, RIPENESS_DISPLAY, FRUIT_EMOJIS,
)

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fruit Ripeness Detector",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #0d0b21, #1e1e30); color: #f0f0f0; min-height: 100vh; }
[data-testid="stSidebar"] { display: none; }
.result-card { background: rgba(255,255,255,0.07); backdrop-filter: blur(10px); border-radius: 20px; padding: 40px; text-align: center; margin: 25px 0; border: 1px solid rgba(255,255,255,0.1); box-shadow: 0 8px 32px 0 rgba(0,0,0,0.3); }
.score-card { background: rgba(255,255,255,0.05); border-radius: 12px; padding: 15px; margin: 8px 0; border-left: 5px solid #555; transition: all 0.3s ease; }
.score-card:hover { background: rgba(255,255,255,0.1); transform: translateX(5px); }
.fruit-badge { background: rgba(255,255,255,0.1); border-radius: 25px; padding: 6px 16px; margin: 4px; display: inline-block; font-size: 0.95rem; border: 1px solid rgba(255,255,255,0.05); }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🍎 Fruit Ripeness Detection System")

try:
    fruits = get_supported_fruits()
    badges = "".join(f"<div class='fruit-badge'>{FRUIT_EMOJIS.get(f,'🍑')} {f.capitalize()}</div>" for f in fruits)
    st.markdown(f"<b>Supported:</b> {badges}", unsafe_allow_html=True)
except:
    st.info("Initializing models...")

st.markdown("---")

# ── File Upload ──────────────────────────────────────────────────────────────
up = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")

if up is None:
    st.info("👆 Upload an image to analyze its ripeness.")
else:
    # ── Pipeline ─────────────────────────────────────────────────────────────
    img = Image.open(io.BytesIO(up.read())).convert("RGB")
    
    with st.spinner("📦 Isolating fruit objects..."):
        steps, pre = run_pipeline(img)
        det_viz, crops_list, bboxes, mask, n = detect_fruit_region(pre)
        
    # ── Step 1: Preprocessing Filters ──
    with st.expander("📷 Step 1: Image Preprocessing Filters", expanded=True):
        cols = st.columns(len(steps))
        for col, step in zip(cols, steps):
            with col:
                st.image(step["image"], use_container_width=True)
                st.markdown(f"<div style='text-align:center; font-size:0.8rem; color:#888; margin-top:5px;'><b>{step['name']}</b></div>", unsafe_allow_html=True)
                with st.popover("ℹ️", use_container_width=False): st.write(step["description"])

    # ── Step 2: Advanced Detection ──
    with st.expander("📦 Step 2: Object Isolation & Masking", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1: st.image(pre, caption="Final Preprocessed", use_container_width=True)
        with c2: st.image(mask, caption="Detection Mask", use_container_width=True)
        with c3: st.image(det_viz, caption=f"Found {n} candidate region(s)", use_container_width=True)

    with st.spinner("🧠 Analyzing identity and ripeness..."):
        from collections import Counter
        
        fruit_votes = []
        ripe_votes = []
        avg_f_scores = {}
        avg_r_scores = {}
        
        for crop in crops_list:
            fruit, f_conf, f_scores = identify_fruit(crop)
            ripe, r_conf, r_scores, r_desc = analyze_ripeness(crop, fruit)
            
            fruit_votes.append(fruit)
            ripe_votes.append(ripe)
            
            for k, v in f_scores.items(): avg_f_scores[k] = avg_f_scores.get(k, 0) + v
            for k, v in r_scores.items(): avg_r_scores[k] = avg_r_scores.get(k, 0) + v

        n_crops = max(1, len(crops_list))
        avg_f_scores = {k: v / n_crops for k, v in avg_f_scores.items()}
        avg_r_scores = {k: v / n_crops for k, v in avg_r_scores.items()}

        # Core unified identity (Ensemble voting)
        main_fruit = Counter(fruit_votes).most_common(1)[0][0] if fruit_votes else "apple"
        main_ripe = Counter(ripe_votes).most_common(1)[0][0] if ripe_votes else "ripe"

    # ── MAIN RESULT ──────────────────────────────────────────────────────────
    f_emoji = FRUIT_EMOJIS.get(main_fruit, "🍑")
    
    # Construct output string
    color = {"ripe":"#40c070", "unripe":"#f0c040", "overripe":"#e05050"}.get(main_ripe, "#fff")
    
    if n_crops == 1:
        title_text = f"It is {RIPENESS_DISPLAY.get(main_ripe, main_ripe.capitalize())} {main_fruit.capitalize()} {f_emoji}"
        subtitle_text = "Scores reflect confidence from the detected element."
    else:
        title_text = f"They are {RIPENESS_DISPLAY.get(main_ripe, main_ripe.capitalize())} {main_fruit.capitalize()}s {f_emoji}"
        subtitle_text = f"Scores reflect ensemble averages across all ({n_crops}) detected elements."
    
    st.markdown(f"""
        <div class="result-card">
            <div style="color:#bbb; font-size:1.2rem; margin-bottom:10px; font-weight: 300;">
                PRIMARY CLASSIFICATION
            </div>
            <h1 style="color:{color}; margin:0; font-size: 2.8rem;">{title_text}</h1>
            <p style="margin-top:15px; font-size: 1rem; opacity: 0.8;">{subtitle_text}</p>
        </div>
    """, unsafe_allow_html=True)

    # ── Probability Breakdown (Always Visible) ───────────────────────────────
    st.markdown("### 📊 Ensemble Classification Probabilities")
    cf, cr = st.columns(2)
    
    with cf:
        st.markdown("**Unified Fruit Identity**")
        for fn, sc in sorted(avg_f_scores.items(), key=lambda x: -x[1]):
            bg_color = "#40c070" if fn == main_fruit else "rgba(255,255,255,0.1)"
            st.markdown(f"""
                <div class='score-card'>
                    <div style='display:flex; justify-content:between;'>
                        <span>{FRUIT_EMOJIS.get(fn,'🍑')} <b>{fn.capitalize()}</b></span>
                        <span style='margin-left:auto;'>{sc:.1f}%</span>
                    </div>
                    <div style='background:rgba(255,255,255,0.05); height:4px; border-radius:2px; margin-top:8px;'>
                        <div style='background:{bg_color}; height:100%; width:{sc}%; border-radius:2px;'></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
    with cr:
        st.markdown("**Average Ripeness State**")
        for r in ["ripe", "unripe", "overripe"]:
            sc = avg_r_scores.get(r, 0)
            st.markdown(f"""
                <div class='score-card'>
                    <div style='display:flex; justify-content:between;'>
                        <span>{RIPENESS_EMOJIS[r]} <b>{RIPENESS_DISPLAY[r]}</b></span>
                        <span style='margin-left:auto;'>{sc:.1f}%</span>
                    </div>
                    <div style='background:rgba(255,255,255,0.05); height:4px; border-radius:2px; margin-top:8px;'>
                        <div style='background:#888; height:100%; width:{sc}%; border-radius:2px;'></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

