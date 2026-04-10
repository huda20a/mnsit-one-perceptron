"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          MNIST DIGIT CLASSIFIER — Single Layer Perceptron                   ║
║          Built with Streamlit · scikit-learn · OpenCV · Seaborn             ║
╚══════════════════════════════════════════════════════════════════════════════╝

Math of the Perceptron (Single Layer):
  - Given input vector x ∈ ℝ^784 (28×28 flattened image)
  - Weights matrix W ∈ ℝ^{10×784}, bias b ∈ ℝ^10
  - Net input:   z = W·x + b
  - Activation:  ŷ = argmax(z)   (hard threshold / winner-takes-all)
  - Update rule: w_i += η·(y - ŷ)·x_i  when prediction is wrong
    where η is the learning rate (default 1.0 for sklearn Perceptron)
"""

# ─── Standard Library ────────────────────────────────────────────────────────
import io
import time
import warnings

warnings.filterwarnings("ignore")

# ─── Third-Party ─────────────────────────────────────────────────────────────
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image
from scipy import ndimage
from sklearn.datasets import fetch_openml
from sklearn.linear_model import Perceptron
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from streamlit_drawable_canvas import st_canvas

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="MNIST Perceptron Classifier",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

      html, body, [class*="css"] {
          font-family: 'DM Sans', sans-serif;
      }
      h1, h2, h3 { font-family: 'Space Mono', monospace; }

      /* Metric cards */
      div[data-testid="metric-container"] {
          background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 100%);
          border: 1px solid #2d2d4e;
          border-radius: 12px;
          padding: 1rem 1.5rem;
      }
      div[data-testid="metric-container"] label { color: #8888aa; font-size: 0.8rem; }
      div[data-testid="metric-container"] [data-testid="stMetricValue"] {
          color: #a0e0ff; font-family: 'Space Mono', monospace; font-size: 2rem;
      }

      /* Expander */
      details summary { font-family: 'Space Mono', monospace; font-weight: 700; }

      /* Prediction badge */
      .pred-badge {
          display: inline-block;
          background: linear-gradient(135deg, #6c63ff, #a78bfa);
          color: white;
          font-family: 'Space Mono', monospace;
          font-size: 3rem;
          font-weight: 700;
          padding: 0.5rem 2rem;
          border-radius: 16px;
          text-align: center;
          margin: 0.5rem 0;
      }
      .confidence-bar-wrap {
          background: #1a1a2e;
          border-radius: 8px;
          height: 12px;
          width: 100%;
          margin-bottom: 4px;
          overflow: hidden;
      }
      .confidence-bar-fill {
          height: 100%;
          background: linear-gradient(90deg, #6c63ff, #a78bfa);
          border-radius: 8px;
      }
      .section-divider {
          border: none;
          border-top: 1px solid #2d2d4e;
          margin: 2rem 0;
      }
      .requirements-box {
          background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
          border: 1px solid #30363d;
          border-left: 4px solid #6c63ff;
          border-radius: 8px;
          padding: 1rem 1.5rem;
          font-size: 0.85rem;
      }
      .requirements-box code {
          background: #21262d;
          padding: 2px 6px;
          border-radius: 4px;
          font-family: 'Space Mono', monospace;
          font-size: 0.8rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  DATA & MODEL (cached so we only load/train once per session)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_and_split_mnist():
    """
    Fetch MNIST (mnist_784) from OpenML and split into:
        • Train: 80%  → used to fit the Perceptron
        • Test:  20%  → held-out evaluation set
    Pixel values are normalised: x ∈ [0, 255] → [0, 1]
    """
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = mnist.data.astype(np.float32) / 255.0   # normalise to [0, 1]
    y = mnist.target.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


@st.cache_resource(show_spinner=False)
def train_perceptron(X_train, y_train):
    """
    Single Layer Perceptron — sklearn wrapper around the classic Rosenblatt (1958) model.

    Hyperparameters:
      • max_iter  = 40   — epochs through training data
      • tol       = 1e-3 — stop early if loss doesn't improve
      • eta0      = 0.1  — initial learning rate (η)
      • random_state = 42
    """
    clf = Perceptron(max_iter=40, tol=1e-3, eta0=0.1, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf


# ══════════════════════════════════════════════════════════════════════════════
#  PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """
    Full preprocessing pipeline for real-world digit images:

    1. Grayscale Conversion  — collapse RGB channels → single luminance channel
    2. Resize to 28×28       — match MNIST spatial resolution (bilinear)
    3. Otsu's Thresholding   — binarise using the auto-optimal threshold T*
                               T* = argmax σ²_between(T)
                               Maximises between-class variance of pixel intensities
    4. Auto-Inversion        — ensure WHITE digit on BLACK background
                               (MNIST convention: digit pixels ≈ 1, background ≈ 0)
    5. Center-of-Mass Align  — shift digit to centroid of mass to match MNIST
                               normalisation; critical for Perceptron since weights
                               encode position-sensitive patterns

    Returns a flattened float32 vector of shape (784,) in [0, 1].
    """
    # 1. Grayscale
    img_gray = np.array(pil_img.convert("L"))

    # 2. Resize to 28×28
    img_resized = cv2.resize(img_gray, (28, 28), interpolation=cv2.INTER_LINEAR)

    # 3. Otsu's Thresholding — automatically finds optimal binary threshold
    _, img_bin = cv2.threshold(img_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Auto-Inversion: if more white pixels than black, the digit is dark-on-light
    #    → invert so digit is white on black (MNIST convention)
    if np.mean(img_bin) > 127:
        img_bin = cv2.bitwise_not(img_bin)

    # 5. Center-of-Mass Alignment using scipy ndimage
    #    Compute centroid (cy, cx) and shift by (14-cy, 14-cx) to centre in 28×28 frame
    cy, cx = ndimage.center_of_mass(img_bin)
    if not (np.isnan(cy) or np.isnan(cx)):
        shift_y = int(round(14.0 - cy))
        shift_x = int(round(14.0 - cx))
        img_bin = ndimage.shift(img_bin, (shift_y, shift_x), cval=0)

    # Normalise to [0, 1] float32
    img_norm = img_bin.astype(np.float32) / 255.0
    return img_norm  # shape: (28, 28)


def flatten_image(img_2d: np.ndarray) -> np.ndarray:
    """Flatten 28×28 → (784,) vector for Perceptron input."""
    return img_2d.flatten().reshape(1, -1)


# ══════════════════════════════════════════════════════════════════════════════
#  ANALYTICS HELPERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def compute_analytics(_clf, X_test, y_test):
    """
    Pre-compute all analytics on the test set (cached after first call).
    Returns accuracy, confusion matrix, classification report dict, wrong indices.
    """
    y_pred = _clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    wrong_idx = np.where(y_pred != y_test)[0]
    return acc, cm, report, wrong_idx, y_pred


def plot_confusion_matrix(cm: np.ndarray) -> plt.Figure:
    """Interactive confusion matrix heatmap using Seaborn."""
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.4,
        linecolor="#2d2d4e",
        ax=ax,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 9, "color": "white"},
    )
    ax.set_xlabel("Predicted Label", color="#8888aa", fontsize=11)
    ax.set_ylabel("True Label", color="#8888aa", fontsize=11)
    ax.set_title("Confusion Matrix", color="white", fontsize=13, pad=12)
    ax.tick_params(colors="white")

    for spine in ax.spines.values():
        spine.set_edgecolor("#2d2d4e")

    plt.tight_layout()
    return fig


def plot_score_bars(report: dict) -> plt.Figure:
    """Per-class precision / recall / F1 bar chart."""
    classes = [str(i) for i in range(10)]
    metrics = ["precision", "recall", "f1-score"]
    colors = ["#6c63ff", "#a78bfa", "#38bdf8"]
    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 4))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = [report[cls][m] for cls in classes]
        ax.bar(x + i * width, vals, width, label=m, color=c, alpha=0.85)

    ax.set_xticks(x + width)
    ax.set_xticklabels(classes, color="white")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Digit Class", color="#8888aa")
    ax.set_ylabel("Score", color="#8888aa")
    ax.set_title("Per-Class Metrics", color="white", fontsize=13)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#1a1a2e", edgecolor="#2d2d4e", labelcolor="white")
    ax.grid(axis="y", color="#2d2d4e", linestyle="--", linewidth=0.5)

    for spine in ax.spines.values():
        spine.set_edgecolor("#2d2d4e")

    plt.tight_layout()
    return fig


def show_prediction_result(processed_img: np.ndarray, pred: int, decision_scores=None):
    """Render the prediction badge + class score bar chart."""
    col_img, col_pred = st.columns([1, 2])

    with col_img:
        st.caption("🔍 Processed Image (what the model sees)")
        fig, ax = plt.subplots(figsize=(3, 3))
        fig.patch.set_facecolor("#0f0f1a")
        ax.imshow(processed_img.reshape(28, 28), cmap="hot", interpolation="nearest")
        ax.axis("off")
        st.pyplot(fig, width='stretch')
        plt.close(fig)

    with col_pred:
        st.caption("🎯 Prediction")
        st.markdown(f'<div class="pred-badge">{pred}</div>', unsafe_allow_html=True)

        if decision_scores is not None:
            scores = decision_scores[0]
            # Softmax-style normalisation for display (not true probability)
            shifted = scores - scores.min()
            total = shifted.sum() if shifted.sum() > 0 else 1
            probs = shifted / total

            st.caption("Class confidence scores (normalised decision function)")
            for digit in range(10):
                pct = int(probs[digit] * 100)
                bar_color = "#6c63ff" if digit == pred else "#2d2d4e"
                st.markdown(
                    f"""
                    <div style='display:flex;align-items:center;gap:8px;margin-bottom:3px'>
                      <span style='width:16px;font-family:Space Mono;font-size:0.8rem;color:#ccc'>{digit}</span>
                      <div class='confidence-bar-wrap' style='flex:1'>
                        <div class='confidence-bar-fill' style='width:{pct}%;background:{"#6c63ff" if digit == pred else "#2d2d4e"}'></div>
                      </div>
                      <span style='width:36px;font-size:0.75rem;color:#aaa'>{pct}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔢 MNIST Classifier")
    st.markdown("**Single Layer Perceptron**")
    st.markdown("---")

    st.markdown(
        """
        <div class='requirements-box'>
        <b>Project Requirements</b><br><br>
        📦 Dataset: <code>mnist_784</code> via OpenML<br>
        🔢 Pixels normalised to <code>[0, 1]</code><br>
        🧠 Model: <code>sklearn.Perceptron</code><br>
        ✂️ Split: <code>80% train / 20% test</code><br><br>
        <b>Preprocessing Pipeline</b><br>
        ✅ Grayscale + resize to 28×28<br>
        ✅ Otsu's Thresholding<br>
        ✅ Auto-Inversion (white on black)<br>
        ✅ Center-of-Mass Alignment<br><br>
        <b>Analytics</b><br>
        ✅ Accuracy + Error Rate<br>
        ✅ Confusion Matrix (Seaborn)<br>
        ✅ Classification Report<br>
        ✅ Hard Examples Gallery<br>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("**Perceptron Math**")
    st.latex(r"z = W \cdot x + b")
    st.latex(r"\hat{y} = \arg\max(z)")
    st.latex(r"w_i \mathrel{+}= \eta (y - \hat{y}) x_i")
    st.markdown(
        "<small style='color:#666'>Update only fires on misclassification</small>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("# 🔢 MNIST Digit Classifier")
st.markdown(
    "**Single Layer Perceptron** trained on 80% of MNIST · Evaluated on 20% held-out test set"
)
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# ─── Load & Train ─────────────────────────────────────────────────────────────
with st.spinner("📦 Loading MNIST dataset from OpenML (first run only)…"):
    X_train, X_test, y_train, y_test = load_and_split_mnist()

with st.spinner("🧠 Training Perceptron…"):
    clf = train_perceptron(X_train, y_train)

with st.spinner("📊 Computing analytics…"):
    acc, cm, report, wrong_idx, y_pred_all = compute_analytics(clf, X_test, y_test)

# ─── KPI Strip ────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("✅ Accuracy", f"{acc*100:.2f}%")
c2.metric("❌ Error Rate", f"{(1-acc)*100:.2f}%")
c3.metric("📐 Train Samples", f"{len(X_train):,}")
c4.metric("🧪 Test Samples", f"{len(X_test):,}")

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════════════════════════

tab_predict, tab_analytics, tab_hardest = st.tabs(
    ["🖊 Predict a Digit", "📊 Analytics Dashboard", "🔥 Hardest Examples"]
)

# ─────────────────────────────────────────────────────────────────────────────
#  TAB 1: PREDICT
# ─────────────────────────────────────────────────────────────────────────────
with tab_predict:
    st.subheader("Input Method")

    input_mode = st.radio(
        "Choose input source:",
        ["🎲 MNIST Test Set (random)", "✏️ Drawable Canvas", "📷 Image Upload / Camera"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Mode 1: Random MNIST sample ──────────────────────────────────────────
    if input_mode == "🎲 MNIST Test Set (random)":
        st.markdown("### Random Sample from MNIST Test Set")
        if st.button("🎲 Draw Random Digit", width='stretch'):
            idx = np.random.randint(0, len(X_test))
            sample = X_test[idx]
            true_label = y_test[idx]

            pred = clf.predict(sample.reshape(1, -1))[0]
            scores = clf.decision_function(sample.reshape(1, -1))

            st.markdown(f"**True Label:** `{true_label}` | **Correct?** {'✅' if pred == true_label else '❌'}")
            show_prediction_result(sample, pred, scores)

    # ── Mode 2: Drawable Canvas ───────────────────────────────────────────────
    elif input_mode == "✏️ Drawable Canvas":
        st.markdown("### Draw a Digit (0–9)")
        st.caption("Draw your digit in the canvas below, then click **Predict**.")

        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 1)",
            stroke_width=22,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas",
        )

        if st.button("🔍 Predict Canvas Digit", width='stretch'):
            if canvas_result.image_data is not None:
                canvas_arr = canvas_result.image_data[:, :, :3]  # drop alpha
                pil_img = Image.fromarray(canvas_arr.astype(np.uint8))

                processed = preprocess_image(pil_img)
                flat = flatten_image(processed)

                pred = clf.predict(flat)[0]
                scores = clf.decision_function(flat)

                show_prediction_result(processed, pred, scores)
            else:
                st.warning("Please draw a digit on the canvas first.")

    # ── Mode 3: Upload / Camera ───────────────────────────────────────────────
    else:
        st.markdown("### Upload an Image or Take a Photo")

        upload_source = st.radio("Source:", ["Upload file", "Camera"], horizontal=True)

        uploaded = None
        if upload_source == "Upload file":
            uploaded = st.file_uploader(
                "Upload image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"]
            )
        else:
            uploaded = st.camera_input("Take a photo of a handwritten digit")

        if uploaded is not None:
            pil_img = Image.open(uploaded)
            st.image(pil_img, caption="Original Image", width=200)

            processed = preprocess_image(pil_img)
            flat = flatten_image(processed)

            pred = clf.predict(flat)[0]
            scores = clf.decision_function(flat)

            show_prediction_result(processed, pred, scores)


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 2: ANALYTICS DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
with tab_analytics:
    st.subheader("📊 Model Analytics — 20% Test Set")

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    st.markdown("#### Confusion Matrix")
    st.caption(
        "Row = True label · Column = Predicted label · "
        "Diagonal = correct classifications"
    )
    fig_cm = plot_confusion_matrix(cm)
    st.pyplot(fig_cm, width='stretch')
    plt.close(fig_cm)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Per-Class Score Bars ──────────────────────────────────────────────────
    st.markdown("#### Per-Class Precision / Recall / F1")
    fig_bars = plot_score_bars(report)
    st.pyplot(fig_bars, width='stretch')
    plt.close(fig_bars)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Classification Report Table ───────────────────────────────────────────
    st.markdown("#### Classification Report")
    classes = [str(i) for i in range(10)]
    df_report = pd.DataFrame(
        {
            "Digit": classes,
            "Precision": [f"{report[c]['precision']:.4f}" for c in classes],
            "Recall": [f"{report[c]['recall']:.4f}" for c in classes],
            "F1-Score": [f"{report[c]['f1-score']:.4f}" for c in classes],
            "Support": [int(report[c]["support"]) for c in classes],
        }
    )
    st.dataframe(
        df_report.style.highlight_max(
            subset=["Precision", "Recall", "F1-Score"], color="#1a2e4a"
        ),
        hide_index=True,
        width='stretch',
    )

    macro = report["macro avg"]
    st.markdown(
        f"**Macro Avg** — Precision: `{macro['precision']:.4f}` · "
        f"Recall: `{macro['recall']:.4f}` · F1: `{macro['f1-score']:.4f}`"
    )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Weight Visualisation ──────────────────────────────────────────────────
    st.markdown("#### Perceptron Weight Visualisation")
    st.caption(
        "Each panel shows the weight vector W_i ∈ ℝ^784 reshaped to 28×28 for digit class i. "
        "Bright regions = pixels that *push* toward this class; dark = pixels that *push away*."
    )

    fig_w, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig_w.patch.set_facecolor("#0f0f1a")
    fig_w.suptitle("Learned Weight Maps (one per digit class)", color="white", fontsize=12)

    for digit in range(10):
        ax = axes[digit // 5][digit % 5]
        w_img = clf.coef_[digit].reshape(28, 28)
        ax.imshow(w_img, cmap="RdBu_r", interpolation="nearest")
        ax.set_title(f"Digit {digit}", color="white", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    st.pyplot(fig_w, width='stretch')
    plt.close(fig_w)


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 3: HARDEST EXAMPLES
# ─────────────────────────────────────────────────────────────────────────────
with tab_hardest:
    st.subheader("🔥 Hardest Examples — What the Model Got Wrong")
    st.caption(
        f"The Perceptron misclassified **{len(wrong_idx):,}** out of **{len(X_test):,}** "
        f"test images ({len(wrong_idx)/len(X_test)*100:.1f}%). "
        "Browse below to understand failure modes."
    )

    # ── Filter controls ───────────────────────────────────────────────────────
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        filter_true = st.multiselect(
            "Filter by TRUE label:", list(range(10)), default=list(range(10))
        )
    with col_f2:
        filter_pred = st.multiselect(
            "Filter by PREDICTED label:", list(range(10)), default=list(range(10))
        )

    n_show = st.slider("Number of examples to display:", 10, 100, 40, 10)

    # Filter wrong indices
    mask = np.array(
        [y_test[i] in filter_true and y_pred_all[i] in filter_pred for i in wrong_idx]
    )
    filtered = wrong_idx[mask][:n_show]

    if len(filtered) == 0:
        st.info("No misclassified examples match your filters.")
    else:
        COLS = 8
        rows = (len(filtered) + COLS - 1) // COLS

        fig_hard, axes = plt.subplots(rows, COLS, figsize=(COLS * 1.6, rows * 1.8))
        fig_hard.patch.set_facecolor("#0f0f1a")

        if rows == 1:
            axes = [axes]

        for idx_pos, test_idx in enumerate(filtered):
            r, c = divmod(idx_pos, COLS)
            ax = axes[r][c]
            ax.imshow(X_test[test_idx].reshape(28, 28), cmap="hot", interpolation="nearest")
            ax.set_title(
                f"T:{y_test[test_idx]} P:{y_pred_all[test_idx]}",
                color=("#ff6b6b" if y_pred_all[test_idx] != y_test[test_idx] else "#6bffb8"),
                fontsize=7,
            )
            ax.axis("off")

        # Hide empty subplots
        for idx_pos in range(len(filtered), rows * COLS):
            r, c = divmod(idx_pos, COLS)
            axes[r][c].axis("off")

        plt.tight_layout(pad=0.4)
        st.pyplot(fig_hard, width='stretch')
        plt.close(fig_hard)

        st.caption(
            "**T** = True label  ·  **P** = Predicted label  ·  "
            "Red title = wrong prediction (all shown here are wrong)"
        )

        # ── Most confused pairs ────────────────────────────────────────────────
        st.markdown("##### Most Confused Digit Pairs")
        pair_counts: dict = {}
        for i in wrong_idx:
            pair = (int(y_test[i]), int(y_pred_all[i]))
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

        top_pairs = sorted(pair_counts.items(), key=lambda x: -x[1])[:10]
        df_pairs = pd.DataFrame(
            [
                {"True": p[0][0], "Predicted": p[0][1], "Count": p[1]}
                for p in top_pairs
            ]
        )
        st.dataframe(df_pairs, hide_index=True, width='stretch')
