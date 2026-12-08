"""Professional Streamlit interface for the Digital Evidence GenAI framework."""

from __future__ import annotations

import sys
import base64
import time
import json
import os
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from src.ae_inference import AutoencoderInference
from src.document_parser import DocumentParseError, MAX_EVIDENCE_BYTES, parse_evidence_file
from src.evidence_lens_generation import EvidenceLensDDPM, EvidenceLensGAN
from src.evidence_transformer import DEFAULT_PROMPT, EvidenceModelError, EvidenceTransformer
from src.transformer_inference import TransformerInference
from src.vae_inference import VAEInference
from src.diffusion_service import apply_synthetic_watermark
from src.gan_service import slerp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024

st.set_page_config(page_title="Digital Evidence GenAI", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root {--navy:#071b2d;--cyan:#11a8c7;--ink:#122333;--muted:#5d7182;--line:#dbe7ef;--soft:#f4f8fb;}
.block-container{max-width:1380px;padding-top:1.35rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#061525 0%,#0a2540 50%,#051322 100%) !important;border-right:1px solid rgba(0,212,255,.18) !important}
[data-testid="stSidebar"] *{color:#edf7fb}[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.12)}
.sidebar-brand-card{background:linear-gradient(135deg,rgba(0,212,255,.12) 0%,rgba(11,79,120,.35) 100%);border:1px solid rgba(0,212,255,.35);border-radius:14px;padding:1rem 1.1rem;margin-bottom:1.1rem;box-shadow:0 8px 24px rgba(0,0,0,.4),inset 0 1px 1px rgba(255,255,255,.2)}
.sidebar-brand-title{font-size:1.25rem;font-weight:850;color:#ffffff;line-height:1.2;margin:0;letter-spacing:-.01em;text-shadow:0 0 18px rgba(0,212,255,.35)}
.sidebar-brand-sub{font-size:.78rem;color:#a4d4ea;margin-top:.25rem;line-height:1.35;font-weight:500}
.sidebar-kicker{font-size:.70rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:#00d4ff;margin:1.1rem 0 .45rem .2rem;display:flex;align-items:center;gap:.4rem}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:.35rem}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label{background:rgba(255,255,255,.035) !important;border:1px solid rgba(255,255,255,.07) !important;border-radius:12px !important;padding:.58rem .95rem !important;margin:.12rem 0 !important;cursor:pointer !important;box-shadow:0 2px 6px rgba(0,0,0,.2) !important;display:flex !important;align-items:center !important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover{background:linear-gradient(90deg,rgba(0,212,255,.15) 0%,rgba(11,79,120,.2) 100%) !important;border-color:rgba(0,212,255,.5) !important;box-shadow:0 4px 16px rgba(0,212,255,.25) !important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked){background:linear-gradient(90deg,rgba(0,212,255,.28) 0%,rgba(10,60,95,.45) 100%) !important;border:1px solid #00d4ff !important;border-left:4px solid #00d4ff !important;box-shadow:0 4px 18px rgba(0,212,255,.35),inset 0 1px 1px rgba(255,255,255,.2) !important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child{display:none !important}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{color:#d1ecf8 !important;font-size:.91rem !important;font-weight:600 !important;line-height:1.35 !important;margin:0 !important;letter-spacing:.01em !important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:#ffffff !important;font-weight:800 !important;text-shadow:0 0 10px rgba(0,212,255,.4) !important}
.sidebar-status-box{background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.09);border-radius:12px;padding:.85rem 1rem;margin-top:1rem;box-shadow:0 4px 12px rgba(0,0,0,.25)}
.sidebar-status-pill{display:flex;align-items:center;gap:.45rem;font-size:.70rem;font-weight:800;color:#38ef7d;margin-bottom:.35rem;letter-spacing:.08em}
.pulse-dot{width:8px;height:8px;border-radius:50%;background-color:#38ef7d;box-shadow:0 0 8px #38ef7d;}
.hero{position:relative;overflow:hidden;padding:2rem 2.2rem;border-radius:22px;background:linear-gradient(125deg,#071b2d 0%,#0b4f78 58%,#0b8298 100%);box-shadow:0 18px 45px rgba(7,27,45,.18);color:white;margin-bottom:1.4rem}
.hero:after{content:"";position:absolute;width:280px;height:280px;right:-70px;top:-120px;border-radius:50%;border:45px solid rgba(255,255,255,.07)}
.eyebrow,.section-kicker,.small-label{font-size:.75rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
.eyebrow{color:#8fe8f2}.hero h1{font-size:2.25rem;line-height:1.14;margin:.45rem 0 .7rem;max-width:920px}.hero p{font-size:1rem;line-height:1.65;max-width:880px;color:#d9edf5;margin:0}
.section-kicker{color:#0b7890;margin-bottom:.2rem}.section-title{font-size:1.65rem;font-weight:750;color:var(--ink);margin:0 0 .35rem}.section-copy{color:var(--muted);max-width:900px;line-height:1.6;margin-bottom:1.1rem}
.model-card{border:1px solid var(--line);border-radius:16px;padding:1.15rem 1.2rem;background:white;box-shadow:0 7px 22px rgba(16,52,77,.07);min-height:182px}.model-card .tag{display:inline-block;padding:.22rem .58rem;border-radius:999px;background:#e5f7f8;color:#08758b;font-size:.72rem;font-weight:700;text-transform:uppercase}.model-card h3{color:var(--ink);margin:.7rem 0 .35rem;font-size:1.25rem}.model-card p{color:var(--muted);line-height:1.5;margin:0}
.workflow{border:1px solid var(--line);border-radius:16px;background:var(--soft);padding:1rem 1.2rem;color:#24445b;font-weight:600;text-align:center}.guardrail{border-left:5px solid #e59a2f;background:#fff8eb;border-radius:10px;padding:.9rem 1rem;color:#68420c;line-height:1.55;margin:.8rem 0 1rem}.success-note{border-left:5px solid #18a37a;background:#ecfbf5;border-radius:10px;padding:.8rem 1rem;color:#155d49}.upload-guide{border:1px dashed #9ab6c8;border-radius:15px;padding:1.2rem;background:#f7fafc;color:#526c7d;text-align:center;margin:.5rem 0}.small-label{color:#668091}
[data-testid="stSidebar"] label:focus-within{outline:2px solid #8fe8f2;outline-offset:2px}
div[data-testid="stMetric"] {
    border: 1px solid #cbdce3;
    border-top: 3px solid #188296;
    border-radius: 12px;
    padding: .75rem 1rem;
    background: linear-gradient(145deg, #fff, #f2f8fa);
    box-shadow: 0 2px 8px rgba(16, 52, 77, .07);
}
[data-testid="stMetricLabel"] p { color: #425c68; font-weight: 600; }
[data-testid="stMetricValue"] {
    color: #102f40;
    font-size: 1.2rem;
    font-weight: 650;
    font-variant-numeric: tabular-nums;
}
[data-testid="stMetricValue"] > div { white-space: normal; overflow-wrap: anywhere; }
.stButton>button{border-radius:10px;min-height:2.7rem;font-weight:700}@media(max-width:800px){.hero{padding:1.4rem}.hero h1{font-size:1.7rem}}
</style>""", unsafe_allow_html=True)


def configured_checkpoint(environment_name: str, default_path: str) -> Path:
    configured = Path(os.getenv(environment_name, default_path))
    return configured if configured.is_absolute() else ROOT / configured


@st.cache_resource
def load_evidence_lens_gan(path: Path) -> EvidenceLensGAN:
    return EvidenceLensGAN(path, DEVICE)


@st.cache_resource
def load_evidence_lens_ddpm(path: Path) -> EvidenceLensDDPM:
    return EvidenceLensDDPM(path, DEVICE)


@st.cache_data
def notebook_figures(path: Path, modified_ns: int, cell_id: str) -> list[bytes]:
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    for cell in notebook["cells"]:
        if cell.get("metadata", {}).get("id") == cell_id:
            return [
                base64.b64decode(output["data"]["image/png"])
                for output in cell.get("outputs", [])
                if "image/png" in output.get("data", {})
            ]
    return []


def show_notebook_figure(path: Path, cell_id: str, caption: str, output_index: int = 0) -> None:
    try:
        figures = notebook_figures(path, path.stat().st_mtime_ns, cell_id)
        st.image(figures[output_index], caption=caption)
    except (OSError, ValueError, KeyError, IndexError):
        st.info(f"Saved figure unavailable in {path.name}.")


def show_gan_interpolation(path: Path) -> None:
    if not path.is_file():
        st.info("Add the trained generator checkpoint to enable latent interpolation.")
        return
    left, right = st.columns(2)
    seed_a = int(left.number_input("Start seed", 0, 2**31 - 1, 42))
    seed_b = int(right.number_input("End seed", 0, 2**31 - 1, 99))
    if st.button("Generate interpolation"):
        gan, error = safe_load(lambda: load_evidence_lens_gan(path), "Evidence Lens DCGAN")
        if error:
            st.error(error)
            return
        vectors = [
            torch.randn(1, 100, generator=torch.Generator(device=DEVICE).manual_seed(seed), device=DEVICE)
            for seed in (seed_a, seed_b)
        ]
        fractions = (0.0, 0.25, 0.5, 0.75, 1.0)
        latents = torch.cat([slerp(fraction, *vectors) for fraction in fractions])
        with torch.inference_mode():
            pixels = ((gan.model(latents[:, :, None, None]).clamp(-1, 1) + 1) * 127.5)
            pixels = pixels.round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        for column, fraction, sample in zip(st.columns(len(fractions)), fractions, pixels):
            preview = Image.fromarray(sample).resize((384, 384), Image.Resampling.NEAREST)
            column.image(apply_synthetic_watermark(preview, text="SYNTHETIC IMAGE"), caption=f"{fraction:.0%}")


def show_evidence_lens_generator(is_diffusion: bool) -> None:
    if is_diffusion:
        title = "CASIA Class-Conditioned DDPM"
        path = configured_checkpoint("EVIDENCE_LENS_DDPM_CHECKPOINT", "checkpoints/best_checkpoint.pth")
        loader = load_evidence_lens_ddpm
        description = "Generate a 64×64 image from noise using a CASIA class label and 1,000 denoising steps."
    else:
        title = "Evidence Lens DCGAN"
        path = configured_checkpoint("EVIDENCE_LENS_GAN_CHECKPOINT", "checkpoints/dcgan_G_300.pth")
        loader = load_evidence_lens_gan
        description = "Generate a 64×64 image from a 100-dimensional noise vector."

    model_number = "05" if is_diffusion else "04"
    heading(f"Model {model_number} · Synthetic image generation", title, description)

    log_key = "evidence_lens_ddpm_runs" if is_diffusion else "evidence_lens_gan_runs"
    notebook = (
        ROOT / "notebooks/5_Difffusion/Custom_Denoising_Diffusion_Probabilistic_Model_(DDPM).ipynb"
        if is_diffusion else ROOT / "notebooks/4_GAN/Evidence Lens GAN.ipynb"
    )
    metrics = (
        [("Resolution", "64 × 64 RGB"), ("Training epochs", "150"),
         ("Best checkpoint", "Epoch 92"), ("Parameters", "3,438,659")]
        if is_diffusion else
        [("Resolution", "64 × 64 RGB"), ("Training epochs", "300"),
         ("Latent dimension", "100"), ("Generator parameters", "3,576,704")]
    )
    for column, (label, value) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, value)

    st.warning("Generated images are synthetic research samples. CASIA labels guide DDPM generation.")
    consent = processing_consent(log_key)
    labels = [
        "Generate Synthetic Images",
        "Saved Gallery" if is_diffusion else "Latent Interpolation",
        "Training History & Evaluation",
        "Architecture",
        "Generation Log",
    ]
    generation, examples, training, architecture, log = st.tabs(labels)

    with generation:
        if consent:
            render_evidence_lens_controls(is_diffusion, path, loader, title, log_key)
        else:
            st.info("Confirm consent to generate synthetic images.")

    with examples:
        if is_diffusion:
            show_notebook_figure(notebook, "XwvoLe3KdtD8", "Saved notebook samples for both CASIA conditions.")
        elif consent:
            show_gan_interpolation(path)
        else:
            st.info("Confirm consent to generate interpolated samples.")

    with training:
        if is_diffusion:
            st.write("CASIA v2.0 split: 10,091 training, 1,261 validation, 1,262 test. "
                     "Training ran for 150 epochs on a Tesla T4. The best validation checkpoint was epoch 92.")
            st.metric("Best validation noise MSE", "0.02313")
            st.caption("The notebook's separate EMA evaluation measured noise MSE 0.02820 on the validation loader.")
            show_notebook_figure(notebook, "Krqvx-3cObik", "Saved training and validation noise-prediction losses.")
        else:
            st.write("The notebook trained on 12,614 CASIA images at 64 × 64. Saved training logs reach epoch 300.")
            for column, label, value in zip(st.columns(3), ("FID", "KID", "Inception Score"),
                                            ("130.04", "0.0621", "4.18 ± 0.32")):
                column.metric(label, value)
            st.caption("Saved notebook results use 1,000 generated and 1,000 authentic reference images. "
                       "The reference images come from the training collection.")
            show_notebook_figure(notebook, "on432XXvKkfo", "Saved GAN loss and discriminator curves.")
            show_notebook_figure(notebook, "RxC7yxIHD-ZE", "Saved samples from the 300-epoch generator.")

    with architecture:
        rows = (
            [("Network", "Residual U-Net with timestep and CASIA class embeddings"),
             ("Training objective", "MSE between predicted and injected Gaussian noise"),
             ("Optimizer", "AdamW · learning rate 0.00005 · batch size 32"),
             ("Sampling", "EMA weights · 1,000 reverse steps · linear beta schedule"),
             ("Condition", "Authentic or Tampered CASIA class"),
             ("Checkpoint", path.name)]
            if is_diffusion else
            [("Generator", "Five transposed convolution stages with BatchNorm, ReLU and final Tanh"),
             ("Discriminator", "Convolutional binary real-versus-generated classifier"),
             ("Training objective", "Binary cross-entropy with logits"),
             ("Optimizer", "Adam · learning rate 0.0002 · batch size 128"),
             ("Input", "100-dimensional Gaussian noise"),
             ("Checkpoint", path.name)]
        )
        model_specification(rows)

    with log:
        rows = st.session_state.get(log_key, [])
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("Generated images from this session will appear here.")


def render_evidence_lens_controls(is_diffusion: bool, path: Path, loader, title: str, log_key: str) -> None:
    if not path.is_file():
        st.warning(f"Checkpoint missing. Copy the trained weights exported from Colab to `{path}`, then rerun this page.")
        return

    if is_diffusion:
        condition = st.selectbox("CASIA generation condition", ("Authentic", "Tampered"))
        st.caption("The label guides generation. Every output is synthetic. Sampling may take a while on CPU.")
    seed = int(st.number_input("Seed", min_value=0, max_value=2**31 - 1, value=42))
    if st.button("Generate synthetic image", type="primary"):
        started = time.perf_counter()
        model, error = safe_load(lambda: loader(path), title)
        if error:
            st.error(error)
            return
        try:
            with st.spinner("Generating synthetic image…"):
                if is_diffusion:
                    progress = st.progress(0)
                    try:
                        image = model.generate(int(condition == "Tampered"), seed, progress.progress)
                    finally:
                        progress.empty()
                    caption = f"Synthetic DDPM image · {condition} condition · epoch {model.epoch} · seed {seed}"
                else:
                    image = model.generate(seed)
                    caption = f"Synthetic DCGAN image · seed {seed}"
            preview = image.resize((384, 384), Image.Resampling.NEAREST)
            preview = apply_synthetic_watermark(preview, text="SYNTHETIC IMAGE")
            st.session_state.setdefault(log_key, []).append({
                "Seed": seed, "Condition": condition if is_diffusion else "Unconditional",
                "Seconds": round(time.perf_counter() - started, 2),
            })
            st.image(preview, caption=caption, width=384)
            buffer = BytesIO()
            preview.save(buffer, format="PNG")
            st.download_button(
                "Download synthetic PNG", buffer.getvalue(), "synthetic.png", "image/png",
                on_click="ignore",
            )
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(f"Generation failed: {exc}")


@st.cache_resource(show_spinner="Loading Autoencoder…")
def load_ae():
    return AutoencoderInference(
        configured_checkpoint("AE_CHECKPOINT_PATH", "checkpoints/best_quality_autoencoder_v1.pth"),
        DEVICE,
    )


@st.cache_resource(show_spinner="Loading Variational Autoencoder…")
def load_vae():
    return VAEInference(
        configured_checkpoint("VAE_CHECKPOINT_PATH", "checkpoints/VAE_V5_FINAL.pth"), DEVICE, 256
    )


@st.cache_resource(show_spinner="Loading Vision Transformer…")
def load_transformer():
    return TransformerInference(
        configured_checkpoint("VISION_TRANSFORMER_CHECKPOINT_PATH", "checkpoints/transformer_v2_final.pth"),
        DEVICE,
    )


@st.cache_resource(show_spinner="Loading pretrained evidence Transformer…")
def load_evidence_transformer():
    return EvidenceTransformer(device=DEVICE)


@st.cache_data
def load_image_comparison() -> pd.DataFrame:
    result_path = ROOT / "results" / "image_model_comparison.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    rows = payload["models"]
    return pd.DataFrame(
        {
            "Model": [{"Quality Autoencoder V1": "Autoencoder", "VAE V5 Final": "Variational Autoencoder", "Vision Transformer V2": "Vision Transformer"}.get(row["model"], row["model"]) for row in rows],
            "Primary role": [row["primary_role"] for row in rows],
            "Test images": [f"{int(row['test_images']):,}" for row in rows],
            "MSE ↓": [f"{float(row['mse']):.4f}" for row in rows],
            "PSNR ↑": [f"{float(row['psnr_db']):.4f} dB" for row in rows],
            "SSIM ↑": [f"{float(row['ssim']):.4f}" for row in rows],
            "Parameters": [f"{int(row['parameters']):,}" for row in rows],
            "Epoch": [int(row["checkpoint_epoch"]) for row in rows],
        }
    )


@st.cache_data
def load_result(filename: str) -> dict:
    return json.loads((ROOT / "results" / filename).read_text(encoding="utf-8"))


@st.cache_data
def load_demo_manifest() -> list[dict[str, str]]:
    manifest_path = ROOT / "data" / "splits" / "test.csv"
    if not manifest_path.is_file():
        return []
    frame = pd.read_csv(manifest_path)
    selected = pd.concat(
        [frame[frame["class_name"] == class_name].head(12) for class_name in ("authentic", "tampered")],
        ignore_index=True,
    )
    records: list[dict[str, str]] = []
    for _, row in selected.iterrows():
        image_path = Path(str(row["image_path"]))
        resolved = image_path if image_path.is_absolute() else ROOT / image_path
        if resolved.is_file():
            records.append(
                {
                    "label": f"{str(row['class_name']).title()} · {resolved.name}",
                    "path": str(resolved),
                }
            )
    return records


def safe_load(loader, label):
    try:
        return loader(), None
    except FileNotFoundError as exc:
        return None, f"{label} checkpoint is missing: {exc}"
    except Exception as exc:
        return None, f"{label} could not be loaded: {exc}"


def uploaded_image(uploaded):
    if uploaded is None:
        return None
    if Path(uploaded.name).suffix.lower() not in SUPPORTED_SUFFIXES:
        st.error("Unsupported format. Upload JPG, JPEG, PNG, BMP, TIF, or TIFF.")
        return None
    if uploaded.size > MAX_IMAGE_BYTES:
        st.error(f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB in-memory limit.")
        return None
    try:
        image = Image.open(uploaded)
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"This image could not be read safely: {exc}")
        return None


def heading(kicker, title, copy):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{copy}</div>', unsafe_allow_html=True)


def metrics_cards(metrics):
    columns = st.columns(3)
    columns[0].metric("MSE", f"{metrics['mse']:.4f}", help="Lower means less pixel error.")
    columns[1].metric("PSNR", f"{metrics['psnr']:.3f} dB", help="Higher generally means better reconstruction.")
    columns[2].metric("SSIM", f"{metrics['ssim']:.4f}", help="Closer to 1 means stronger structural similarity.")


def compare_images(original, reconstructed, caption):
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="small-label">Original Image</div>', unsafe_allow_html=True)
        st.image(original, caption="Original Image", width="stretch")
    with right:
        st.markdown('<div class="small-label">Reconstructed Image</div>', unsafe_allow_html=True)
        st.image(reconstructed, caption=caption, width="stretch", clamp=True)


def model_specification(rows: list[tuple[str, str]]) -> None:
    """Render the faculty-requested model description in a compact, consistent form."""
    with st.expander("Architecture, objective, and role", expanded=False):
        st.dataframe(
            pd.DataFrame(rows, columns=["Aspect", "Current implementation"]),
            hide_index=True,
            width="stretch",
        )


def image_input(key):
    demo_records = load_demo_manifest()
    choices = ["Upload image"] + (["Canonical test demo"] if demo_records else [])
    source = st.radio("Image source", choices, horizontal=True, key=f"{key}_source")
    if source == "Canonical test demo":
        with st.expander(f"Browse available held-out gallery ({len(demo_records)} samples)"):
            gallery_columns = st.columns(6)
            for index, record in enumerate(demo_records):
                with gallery_columns[index % 6]:
                    st.image(record["path"], width="stretch")
                    st.caption(record["label"])
        labels = [record["label"] for record in demo_records]
        selected_label = st.selectbox(
            f"Choose one of {len(demo_records)} reproducible held-out examples",
            labels,
            key=f"{key}_demo",
        )
        selected = demo_records[labels.index(selected_label)]
        try:
            with Image.open(selected["path"]) as opened:
                image = opened.convert("RGB").copy()
            st.caption(f"{selected_label} · canonical test manifest · {image.width}×{image.height} · RGB")
            return image
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"The selected demo image could not be read: {exc}")
            return None

    if not demo_records:
        st.caption(
            "The local CASIA files are unavailable, so the held-out gallery is disabled. "
            "Manual upload remains available; the full dataset is intentionally not committed."
        )

    upload = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        key=key,
        help=f"Supported images up to {MAX_IMAGE_BYTES // (1024 * 1024)} MB; processed in memory.",
    )
    image = uploaded_image(upload)
    if image is None:
        st.markdown(
            '<div class="upload-guide">Upload a supported image to begin reconstruction and metric analysis.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"{upload.name} · original size {image.width}×{image.height} · RGB")
    return image


def verified_test_cards(filename: str, count_key: str) -> None:
    try:
        result = load_result(filename)
        overall = result["overall"]
        cards = st.columns(4)
        cards[0].metric("Test images", f"{int(result[count_key]):,}")
        cards[1].metric("Test MSE", f"{float(overall['mse_mean']):.4f}")
        cards[2].metric("Test PSNR", f"{float(overall['psnr_mean']):.4f} dB")
        cards[3].metric("Test SSIM", f"{float(overall['ssim_mean']):.4f}")
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        st.warning(f"Verified test summary is unavailable: {exc}")


def processing_consent(key: str) -> bool:
    return st.checkbox(
        "I am authorized to process this evidence and consent to in-session analysis.",
        key=f"{key}_processing_consent",
        help="Only submit evidence you are permitted to use. This prototype does not establish legal authority.",
    )


def clear_session_evidence() -> int:
    prefixes = ("ae_", "vae_", "gan_", "transformer_", "evidence_", "diffusion_")
    keys = [key for key in st.session_state if key.startswith(prefixes)]
    for key in keys:
        del st.session_state[key]
    return len(keys)


model_pages = {
    "1. 🔬 Autoencoder": "Reconstruct an image through a compressed representation.",
    "2. 🎲 Variational Autoencoder": "Compare a reconstruction with samples from its latent distribution.",
    "3. 🤖 Transformer": "Inspect image attention or analyse a text document.",
    "4. ⚡ GAN": "Generate synthetic image patches from random noise.",
    "5. 🌊 Diffusion": "Generate a 64×64 image using a CASIA class label.",
}


def open_model(destination: str) -> None:
    st.session_state["navigation"] = destination


with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand-card">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.4rem;">
            <span style="font-size:0.68rem;color:#38ef7d;font-weight:750;letter-spacing:0.06em;">● ACTIVE</span>
        </div>
        <h2 class="sidebar-brand-title">🔬 Digital Evidence AI</h2>
        <div class="sidebar-brand-sub">Multi-Model GenAI Framework</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-kicker">✦ Core Models (1–5) & Modules</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigate",
        [
            "📊 Project Overview",
            *model_pages,
            "📈 Model Evaluation",
            "🛡️ Privacy & Ethical AI",
            "ℹ️ Project Information",
        ],
        key="navigation",
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-kicker">Engine & Dataset Status</div>', unsafe_allow_html=True)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Host CPU"
    device_sub = "⚡ CUDA FP16 Acceleration Active" if torch.cuda.is_available() else "💻 32-bit Host CPU Inference"
    st.markdown(f"""
    <div class="sidebar-status-box">
        <div class="sidebar-status-pill">
            <span class="pulse-dot"></span>
            <span>PIPELINE OPERATIONAL</span>
        </div>
        <div style="font-weight:700;color:#ffffff;font-size:0.86rem;">{device_name}</div>
        <div style="font-size:0.75rem;color:#8fe8f2;margin-top:2px;">{device_sub}</div>
        <div style="border-top:1px solid rgba(255,255,255,0.09);margin:0.5rem 0;padding-top:0.4rem;font-size:0.74rem;color:#9ec9dd;">
            📁 <b>Evidence Split:</b> CASIA v2.0 (12,614 images)
        </div>
    </div>
    """, unsafe_allow_html=True)

if "Project Overview" in page:
    st.markdown("""
    <div class="hero"><h1>Digital Evidence Analysis and Intelligence Generation</h1>
    <p>Explore image reconstruction, synthetic image generation and document analysis.</p></div>
    """, unsafe_allow_html=True)
    st.markdown("### CASIA dataset")
    counts = st.columns(4)
    for column, label, value in zip(counts, ["CASIA images", "Authentic", "Tampered", "Held-out test"], ["12,614", "7,491", "5,123", "1,892"]):
        column.metric(label, value)
    st.markdown("### Explore models")
    for column, (destination, description) in zip(st.columns(5), model_pages.items()):
        with column.container(border=True):
            st.button(
                destination, on_click=open_model, args=(destination,),
                width="stretch",
            )
            st.caption(description)
    st.markdown("### Analysis workflow")
    st.markdown('<div class="workflow">Upload → RGB preprocessing → reconstruction → MSE · PSNR · SSIM → exploratory interpretation</div>', unsafe_allow_html=True)
    st.markdown('<div class="guardrail"><b>Interpretation boundary:</b> reconstruction error, thresholds, difference maps, and attention are not proof of manipulation and must not be treated as legal or forensic conclusions.</div>', unsafe_allow_html=True)
    with st.expander("Dataset safeguards and reproducibility"):
        st.write("Fixed stratified split: 70% train, 15% validation, 15% test; seed 42.")
        st.write("Ground-truth mask PNG files are excluded from normal model inputs.")
        st.write("All inputs are RGB 128×128 tensors normalized to [0,1].")


elif "Autoencoder" in page and "Variational" not in page:
    heading("Model 01 · deterministic reconstruction", "Autoencoder", "Examine high-fidelity deterministic reconstruction from a residual Autoencoder with a genuine 6× latent bottleneck. Metrics compare input and reconstruction; the model does not predict a label.")
    info = st.columns(4)
    for column, label, value in zip(info, ["Input", "Latent", "Compression", "Parameters"], ["3×128×128", "32×16×16", "6×", "2,371,715"]):
        column.metric(label, value)
    st.markdown('<div class="workflow">RGB image → residual encoder → 6× latent bottleneck → resize-convolution decoder → reconstruction</div>', unsafe_allow_html=True)
    st.markdown("#### Verified canonical test result")
    verified_test_cards("quality_ae_v1_test_metrics.json", "number_of_test_images")
    model_specification(
        [
            ("Architecture", "Residual convolutional Autoencoder without encoder-decoder skip bypasses"),
            ("Input", "128×128 RGB image normalized to [0, 1]"),
            ("Processing", "Residual encoder → 32×16×16 bottleneck → resize-convolution decoder"),
            ("Output", "Deterministic 128×128 RGB reconstruction"),
            ("Loss/objective", "0.65 L1 + 0.25 (1 − SSIM) + 0.10 edge-preservation loss"),
            ("Evaluation", "MSE, PSNR, and SSIM on the canonical 1,892-image test split"),
            ("Role", "High-fidelity deterministic compression/reconstruction; not a forgery classifier"),
        ]
    )
    model, error = safe_load(load_ae, "Autoencoder")
    if error:
        st.error(error)
    else:
        image = image_input("ae_upload") if processing_consent("ae") else None
        if image is None and not st.session_state.get("ae_processing_consent", False):
            st.info("Confirm authorization and consent to enable evidence input.")
        if image is not None:
            try:
                with st.spinner("Reconstructing image…"):
                    original, reconstructed, result = model.reconstruct(image)
                compare_images(original, reconstructed, "Autoencoder reconstruction")
                metrics_cards(result)
                st.markdown('<div class="success-note">Reconstruction fidelity only—no authenticity or tampering class was produced.</div>', unsafe_allow_html=True)
            except Exception as exc:
                st.error(f"Autoencoder inference failed: {exc}")
    with st.expander("Architecture and interpretation"):
        st.write("The residual encoder compresses 49,152 RGB values into an 8,192-value latent tensor. The decoder uses bilinear resize-convolution blocks and Sigmoid output; no encoder-to-decoder skip connection bypasses the bottleneck.")
        st.write("Lower MSE is better; higher PSNR is better; SSIM closer to 1 indicates stronger structural similarity.")
        st.write("Current checkpoint: epoch 79 selected by validation SSIM 0.9427 · validation MSE 0.0010.")
        st.write("Complete held-out test: MSE 0.0009 · PSNR 31.1951 dB · SSIM 0.9387.")
        st.caption("The preserved RTX-80 model used a stronger 24× compression ratio; this quality-focused model trades compression for substantially better reconstruction fidelity.")


elif "Variational Autoencoder" in page:
    heading("Model 02 · probabilistic reconstruction", "Variational Autoencoder", "Compare the deterministic posterior mean with genuine image-conditioned samples from the learned 256-dimensional latent distribution.")
    info = st.columns(4)
    for column, label, value in zip(info, ["Input", "Latent", "Parameters", "Checkpoint epoch"], ["3×128×128", "256", "17,599,971", "79"]):
        column.metric(label, value)
    st.markdown('<div class="workflow">Encoder → μ and log variance → latent z → skip-connected decoder → reconstruction</div>', unsafe_allow_html=True)
    st.markdown("#### Verified canonical test result")
    verified_test_cards("vae_v5_final_test_metrics.json", "test_images")
    model_specification(
        [
            ("Architecture", "Residual VAE with GroupNorm, SiLU, 256-D latent space, and decoder skips"),
            ("Input", "128×128 RGB image normalized to [0, 1]"),
            ("Processing", "Encoder → μ/log variance → reparameterized z → skip-connected decoder"),
            ("Output", "Deterministic posterior-mean reconstruction and three posterior samples"),
            ("Loss/objective", "0.5 MSE + 0.5 L1 reconstruction loss + beta-weighted KL divergence"),
            ("Evaluation", "MSE, PSNR, SSIM, and mean KL on the canonical held-out test split"),
            ("Role", "Probabilistic latent representation and reconstruction; not a tampering verdict"),
        ]
    )
    model, error = safe_load(load_vae, "Variational Autoencoder")
    if error:
        st.error(error)
    else:
        reconstruction_tab, generation_tab = st.tabs(["Probabilistic reconstructions", "Prior-only limitation"])
        with reconstruction_tab:
            controls = st.columns(2)
            temperature = controls[0].slider(
                "Sampling temperature", 0.25, 3.0, 2.0, 0.25,
                help="Scales posterior uncertainty; higher values produce larger latent changes.",
            )
            sample_seed = controls[1].number_input(
                "Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1
            )
            image = image_input("vae_upload") if processing_consent("vae") else None
            if image is None and not st.session_state.get("vae_processing_consent", False):
                st.info("Confirm authorization and consent to enable evidence input.")
            if image is not None:
                try:
                    with st.spinner("Sampling the image-conditioned VAE posterior…"):
                        original, reconstructed, variations, result = model.reconstruct_variations(
                            image,
                            n_samples=3,
                            temperature=float(temperature),
                            seed=int(sample_seed),
                        )
                    compare_images(original, reconstructed, "Deterministic Reconstruction (z = μ)")
                    metrics_cards(result)
                    st.markdown("#### Probabilistic latent variations")
                    variation_columns = st.columns(len(variations))
                    for index, (column, variation) in enumerate(zip(variation_columns, variations), 1):
                        with column:
                            st.markdown(
                                f'<div class="small-label">Stochastic Variation {index}</div>',
                                unsafe_allow_html=True,
                            )
                            st.image(
                                variation["image"],
                                caption=f"z = μ + {temperature:.2f}σε",
                                width="stretch",
                                clamp=True,
                            )
                            st.caption(
                                "Mean |pixel delta| from deterministic: "
                                f"{variation['mean_abs_delta_from_deterministic']:.4f}"
                            )
                    st.markdown("#### Difference maps: stochastic variation − deterministic reconstruction")
                    difference_columns = st.columns(3)
                    for index, (column, variation) in enumerate(zip(difference_columns, variations), 1):
                        with column:
                            figure, axis = plt.subplots(figsize=(4, 3.3))
                            heatmap = axis.imshow(variation["difference_map"], cmap="magma")
                            axis.set_title(f"Variation {index} · absolute RGB difference")
                            axis.axis("off")
                            figure.colorbar(heatmap, ax=axis, fraction=0.046, pad=0.04)
                            figure.tight_layout()
                            st.pyplot(figure)
                            plt.close(figure)
                            st.caption(
                                f"Maximum mean-channel difference: {variation['difference_map_max']:.4f}"
                            )
                    st.caption(
                        "Each heatmap uses its own measured color scale so subtle posterior effects remain "
                        "visible. The reconstructed images themselves are not enhanced or modified."
                    )
                    st.caption(
                        f"Reproducible posterior samples · seed {int(sample_seed)} · "
                        f"temperature {temperature:.2f}. Small visual differences may reflect the "
                        "checkpoint's strong skip connections."
                    )
                    st.markdown('<div class="guardrail"><b>Exploratory indicator:</b> MSE is reconstruction error—not a tampering probability or standalone decision.</div>', unsafe_allow_html=True)
                    st.info(
                        "These are probabilistic latent reconstructions conditioned on the uploaded image. "
                        "They are model samples—not newly discovered forensic features or evidence of manipulation."
                    )
                except Exception as exc:
                    st.error(f"VAE posterior sampling failed: {exc}")
        with generation_tab:
            st.info("VAE was optimized with encoder skip features. Random prior samples lack those features and may appear dark or visually degenerate.")
            if st.button("Generate experimental latent sample", type="primary"):
                try:
                    with st.spinner("Sampling z ~ N(0,I)…"):
                        generated = model.generate()
                    st.image(generated, caption="Synthetic VAE research output", width=430, clamp=True)
                    st.warning("Synthetic research output—not genuine forensic evidence. Weak prior generation is a documented limitation.")
                except Exception as exc:
                    st.error(f"VAE generation failed: {exc}")
    with st.expander("Current evaluation context"):
        st.write("Canonical test: MSE 0.0007 · PSNR 32.9535 dB · SSIM 0.9611.")
        st.write("MSE ROC-AUC 0.5154 indicates almost no useful tampering ranking by reconstruction error alone.")


elif "GAN" in page:
    show_evidence_lens_generator(is_diffusion=False)


elif "Transformer" in page:
    heading(
        "Model 03 · Multimodal Transformer Intelligence",
        "Transformer",
        "Dual-modality Transformer suite: custom patch-token self-attention for digital evidence image reconstruction and attention analysis, paired with a tokenized Small Language Model (SLM) for text and PDF forensic intelligence.",
    )

    t_meta1, t_meta2, t_meta3, t_meta4 = st.columns(4)
    t_meta1.metric("Vision Transformer", "ViT Autoencoder")
    t_meta2.metric("ViT Parameters", "3,591,168 (Custom)")
    t_meta3.metric("Language Model", "FLAN-T5 Small (Pretrained)")
    t_meta4.metric("SLM Parameters", "76,961,152 (Seq2Seq)")

    flan_tab, vit_tab, theory_tab = st.tabs([
        "📄 Text/PDF Evidence Intelligence (FLAN-T5 — Document Analysis)",
        "👁️ Vision Transformer (ViT — Image Reconstruction)",
        "📐 Architecture & Multimodal Attention Theory",
    ])

    with vit_tab:
        st.markdown("#### Patch Attention Image Reconstruction")
        st.caption("The image is divided into 64 patch tokens (16×16 pixels each). Self-attention models pairwise patch relationships while all encoded spatial tokens are retained for reconstruction.")

        info = st.columns(4)
        for column, label, value in zip(info, ["Input", "Patch size", "Patch tokens", "Embedding"], ["3×128×128", "16×16", "64", "256"]):
            column.metric(label, value)
        layers = st.columns(3)
        for column, label, value in zip(layers, ["Attention heads", "Encoder layers", "Decoder layers"], ["8", "4", "2"]):
            column.metric(label, value)
        st.markdown('<div class="workflow">Image → 8×8 patch grid → attention encoder → token decoder → reconstruction + attention view</div>', unsafe_allow_html=True)
        st.markdown("##### Verified canonical test result")
        verified_test_cards("transformer_v2_test_metrics.json", "test_images")
        model_specification(
            [
                ("Architecture", "Vision Transformer autoencoder: 64 patch tokens, 256-D embeddings, 8 heads"),
                ("Input", "128×128 RGB image split into an 8×8 grid of 16×16 patches"),
                ("Processing", "Patch embedding + position embedding → 4 encoder layers → 2 decoder layers"),
                ("Output", "RGB reconstruction plus exploratory 8×8 attention visualization"),
                ("Loss/objective", "Mean squared reconstruction error"),
                ("Evaluation", "MSE, PSNR, SSIM, and exploratory ROC-AUC on the canonical test split"),
                ("Role", "Patch-relationship reconstruction and attention exploration; not manipulation proof"),
            ]
        )
        model, error = safe_load(load_transformer, "Vision Transformer")
        if error:
            st.error(error)
        else:
            image = image_input("transformer_upload") if processing_consent("transformer") else None
            if image is None and not st.session_state.get("transformer_processing_consent", False):
                st.info("Confirm authorization and consent to enable evidence input.")
            if image is not None:
                try:
                    with st.spinner("Running patch-attention reconstruction…"):
                        original, reconstructed, result, latent, attention = model.reconstruct(image)
                    compare_images(original, reconstructed, "Vision Transformer reconstruction")
                    metrics_cards(result)
                    st.markdown("##### Exploratory reconstruction indicator")
                    indicator = st.columns(3)
                    indicator[0].metric("Reconstruction error", f"{result['reconstruction_error']:.4f}")
                    indicator[1].metric("Reference threshold", f"{result['anomaly_threshold']:.4f}")
                    status = "Above reference range" if result["reconstruction_error"] > result["anomaly_threshold"] else "Within reference range"
                    indicator[2].metric("Indicator", status)
                    st.markdown("##### Patch-attention visualization")
                    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
                    axes[0].imshow(attention, cmap="viridis"); axes[0].set_title("8×8 patch attention")
                    overlay = Image.fromarray((attention * 255).astype("uint8")).resize((128, 128), Image.Resampling.BILINEAR)
                    axes[1].imshow(original.resize((128, 128))); axes[1].imshow(overlay, cmap="jet", alpha=.45); axes[1].set_title("Attention overlay")
                    for axis in axes:
                        axis.axis("off")
                    figure.tight_layout(); st.pyplot(figure); plt.close(figure)
                    st.markdown('<div class="guardrail"><b>Do not over-interpret:</b> this is not a tampering probability. Attention shows learned patch relationships and does not definitively localize manipulation.</div>', unsafe_allow_html=True)
                except Exception as exc:
                    st.error(f"Transformer inference failed: {exc}")
        with st.expander("Checkpoint and evaluation context"):
            st.write("Epoch 50 · final training MSE 0.0026 · best validation MSE 0.0021.")
            st.write("Saved reconstruction-error ROC-AUC 0.5455 indicates limited separation.")

    with flan_tab:
        st.markdown("#### Text & PDF Evidence Intelligence Assistant")
        st.caption("Extract text, inspect tokenization, and use a no-key pretrained FLAN-T5 model to generate review-oriented observations. This language module complements the spatial image Transformer.")
        st.markdown(
            '<div class="workflow">TXT or digital PDF → in-memory extraction → token-aware chunks → tokenizer → pretrained Transformer → evidence-oriented output</div>',
            unsafe_allow_html=True,
        )
        st.info(
            "The language model is pretrained and integrated for this project; it was not trained from scratch by the team. "
            "Inference runs locally using standard PyTorch sequence-to-sequence beam search."
        )
        model_specification(
            [
                ("Architecture", "Pretrained google/flan-t5-small encoder-decoder Transformer integration"),
                ("Input", "Pasted text, UTF-8 TXT, or digitally extractable PDF up to 10 MB"),
                ("Processing", "In-memory extraction → token-aware overlapping chunks → prompt → tokenizer/model"),
                ("Output", "Structured evidence summary, entities, observations, relevance, and limitations"),
                ("Loss/objective", "Pretrained seq2seq objective; no project fine-tuning or training claim"),
                ("Evaluation", "Input/output tokens, processed chunks, truncation status, and inference time"),
                ("Role", "AI-assisted evidence intelligence for human review; never a legal/forensic verdict"),
            ]
        )
        evidence_consent = processing_consent("evidence")

        source_tab, upload_tab = st.tabs(["Paste evidence text", "Upload TXT or PDF"])
        evidence_text = ""
        source_description = "Pasted text"
        with source_tab:
            pasted_text = st.text_area(
                "Evidence text",
                height=220,
                placeholder="Paste a transcript, incident narrative, extracted message log, or other text evidence…",
                key="evidence_pasted_text",
                disabled=not evidence_consent,
            )
            if evidence_consent and pasted_text.strip():
                evidence_text = pasted_text.strip()
        with upload_tab:
            evidence_upload = st.file_uploader(
                "Choose evidence",
                type=["txt", "pdf"],
                key="evidence_document_upload",
                help=f"TXT or digitally extractable PDF, up to {MAX_EVIDENCE_BYTES // (1024 * 1024)} MB.",
                disabled=not evidence_consent,
            )
            if evidence_consent and evidence_upload is not None:
                try:
                    parsed = parse_evidence_file(evidence_upload.name, evidence_upload.getvalue())
                    evidence_text = parsed.text
                    source_description = evidence_upload.name
                    page_detail = f" · {parsed.page_count} page(s)" if parsed.page_count is not None else ""
                    st.success(f"Extracted {parsed.character_count:,} characters{page_detail} in memory.")
                except DocumentParseError as exc:
                    st.error(str(exc))

        if evidence_text:
            with st.expander("Extracted evidence preview", expanded=True):
                st.text(evidence_text[:4_000])
                if len(evidence_text) > 4_000:
                    st.caption(f"Preview shows 4,000 of {len(evidence_text):,} characters; generation uses token-aware chunks.")
            prompt = st.text_area(
                "Analyst prompt",
                value=DEFAULT_PROMPT,
                height=180,
                help="The default six-line prompt requests facts, entities, cautious observations, and limitations.",
            )
            max_new_tokens = st.slider("Maximum generated tokens", 64, 384, 192, 32)
            if st.button("Generate evidence intelligence", type="primary", disabled=not evidence_consent):
                model, error = safe_load(load_evidence_transformer, "Evidence Transformer")
                if error:
                    st.error(error)
                else:
                    try:
                        with st.spinner("Tokenizing evidence and generating observations…"):
                            result = model.generate(evidence_text, prompt, int(max_new_tokens))
                        st.markdown("### Generated evidence intelligence")
                        st.markdown(result.output)
                        st.caption(
                            "The Evidence Summary is generated by the pretrained Transformer. Entity and "
                            "observation indicators are conservative source-text pattern matches added to "
                            "reduce unsupported invention by the compact model."
                        )
                        if result.truncated:
                            st.warning(
                                f"Document limit reached: processed {result.chunks_processed} of "
                                f"{result.chunks_available} chunks ({result.processed_tokens:,} of "
                                f"{result.input_tokens:,} evidence tokens)."
                            )
                        metadata = st.columns(4)
                        metadata[0].metric("Input tokens", f"{result.input_tokens:,}")
                        metadata[1].metric("Processed chunks", f"{result.chunks_processed}/{result.chunks_available}")
                        metadata[2].metric("Output tokens", f"{result.output_tokens:,}")
                        metadata[3].metric("Inference time", f"{result.inference_seconds:.2f} s")
                        st.caption(
                            f"Source: {source_description} · Model: {result.model_id} · deterministic beam search"
                        )
                    except (EvidenceModelError, ValueError) as exc:
                        st.error(f"Evidence generation could not continue: {exc}")
                    except Exception as exc:
                        st.error(f"Unexpected evidence-generation failure: {exc}")
        else:
            st.markdown(
                '<div class="upload-guide">Confirm authorization, then paste evidence text or upload a UTF-8 TXT/digitally extractable PDF.</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="guardrail"><b>Responsible use:</b> Research/educational use only. Verify generated observations against original evidence. Generated text may contain errors and must not be the sole legal or forensic basis.</div>',
            unsafe_allow_html=True,
        )

    with theory_tab:
        st.markdown("#### Transformer Attention Mechanics: Vision vs. Language")
        st.markdown(
            """
            Both architectures share the foundational **Scaled Dot-Product Attention** mechanism formulated by Vaswani et al. (2017):
            $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$
            where Query ($Q$), Key ($K$), and Value ($V$) are linear projections of the input sequence tokens, scaled by the square root of the head dimension $d_k$ to preserve gradient stability.
            """
        )
        t_comp_cols = st.columns(2, gap="large")
        with t_comp_cols[0]:
            st.info(
                "**👁️ Vision Transformer (ViT)**\n\n"
                "* **Sequence Element:** 2D spatial patches ($16 \\times 16$ pixels, $N=64$ tokens).\n"
                "* **Position Representation:** 1D learnable spatial positional embeddings added to patch tokens.\n"
                "* **Attention Field:** Global bidirectional self-attention across all image patches simultaneously.\n"
                "* **Objective:** Mean squared error pixel reconstruction: $\\mathcal{L} = \\frac{1}{C \\times H \\times W} \\|x - \\hat{x}\\|^2$.\n"
                "* **Forensic Utility:** Explores spatial structural anomalies and patches with elevated reconstruction deviations."
            )
        with t_comp_cols[1]:
            st.success(
                "**📄 Evidence Intelligence Transformer (FLAN-T5)**\n\n"
                "* **Sequence Element:** SentencePiece subword BPE tokens (vocabulary size 32,100).\n"
                "* **Position Representation:** Relative positional bias buckets between token positions.\n"
                "* **Attention Field:** Bidirectional self-attention in Encoder + Causal masked self-attention and Cross-attention in Decoder.\n"
                "* **Objective:** Pretrained sequence-to-sequence cross-entropy loss $\\mathcal{L} = -\\sum \\log P(y_t | y_{<t}, x)$.\n"
                "* **Forensic Utility:** Synthesizes timeline facts, entities, and investigative leads from raw forensic text and digital PDFs."
            )

        st.markdown("##### Multimodal Architecture Comparison")
        theory_df = pd.DataFrame([
            {"Feature": "Modality", "Vision Transformer (ViT)": "Visual RGB (Image patches)", "Evidence Transformer (FLAN-T5)": "Natural Language (Text & PDF)"},
            {"Feature": "Input Shape", "Vision Transformer (ViT)": "3 × 128 × 128 RGB tensor", "Evidence Transformer (FLAN-T5)": "Sequence of subword token IDs (up to 512 tokens/chunk)"},
            {"Feature": "Token Count", "Vision Transformer (ViT)": "64 patch tokens (8 × 8 grid)", "Evidence Transformer (FLAN-T5)": "Dynamic token-aware chunks (up to 2,048 tokens total)"},
            {"Feature": "Embedding Dimension", "Vision Transformer (ViT)": "256", "Evidence Transformer (FLAN-T5)": "512 (d_model)"},
            {"Feature": "Attention Heads", "Vision Transformer (ViT)": "8 heads", "Evidence Transformer (FLAN-T5)": "8 heads"},
            {"Feature": "Layers", "Vision Transformer (ViT)": "4 Encoder layers + 2 Decoder layers", "Evidence Transformer (FLAN-T5)": "6 Encoder blocks + 6 Decoder blocks"},
            {"Feature": "Total Parameters", "Vision Transformer (ViT)": "3,591,168 (Trained by team on CASIA)", "Evidence Transformer (FLAN-T5)": "76,961,152 (Pretrained google/flan-t5-small)"},
            {"Feature": "Inference Output", "Vision Transformer (ViT)": "Reconstructed RGB image + 8×8 attention heatmap", "Evidence Transformer (FLAN-T5)": "Structured intelligence narrative + entity extraction"},
        ])
        st.dataframe(theory_df, hide_index=True, width="stretch")


elif "Diffusion" in page:
    show_evidence_lens_generator(is_diffusion=True)


elif "Model Evaluation" in page:
    st.info("The master matrix lists the active checkpoints. The Generative Synthesis tab contains historical benchmarks for the original DCGAN and Stable Diffusion.")
    heading(
        "Evidence-based comparison",
        "Multi-Model Evaluation & Benchmarking Suite",
        "Rigorous comparative evaluation across all 5 Generative AI architectures. Quantitative reconstruction metrics, generative distribution distances (FID/IS), and multimodal sequence throughput are reported from verified test runs.",
    )

    # 5 KPI Cards for the 5 Core Model Families
    kpi_cols = st.columns(5)
    kpi_cols[0].metric("01 · Autoencoder", "31.20 dB PSNR", "SSIM 0.9387 · 6× Bottleneck")
    kpi_cols[1].metric("02 · Variational AE", "32.95 dB PSNR", "SSIM 0.9611 · 256-D Latent")
    kpi_cols[3].metric("04 · GAN", "64 × 64", "Evidence Lens DCGAN")
    kpi_cols[2].metric("03 · Transformer", "27.27 dB PSNR", "ViT + FLAN-T5 SLM")
    kpi_cols[4].metric("05 · Diffusion", "64 × 64", "Class-conditioned DDPM")

    eval_tab_master, eval_tab_rec, eval_tab_gen, eval_tab_multi, eval_tab_roc = st.tabs([
        "🌐 Master 5-Model Evaluation Matrix",
        "🔬 Image Reconstruction (AE · VAE · ViT)",
        "🎨 Generative Synthesis (DCGAN · Diffusion)",
        "📄 Multimodal & Document Intelligence",
        "⚖️ Anomaly & ROC-AUC Analysis",
    ])

    with eval_tab_master:
        st.markdown("### Master Multi-Model Forensic Benchmarking Matrix")
        st.caption(
            "Side-by-side technical comparison of all 5 operational generative AI model families within our digital evidence framework:"
        )

        master_df = pd.DataFrame([
            {
                "Model Architecture": "1. Autoencoder",
                "Primary Input": "128×128 RGB Image",
                "Paradigm": "Deterministic Bottleneck (6× compression)",
                "Evaluated Benchmark": "1,892 CASIA Held-Out Test Images",
                "Key Evaluation Metrics": "PSNR: 31.20 dB · SSIM: 0.9387 · MSE: 0.0009",
                "Parameters": "2,371,715",
                "Inference Latency": "12–25 ms",
                "Primary Forensic Role": "Deterministic compression & high-fidelity baseline reconstruction",
            },
            {
                "Model Architecture": "2. Variational Autoencoder",
                "Primary Input": "128×128 RGB Image",
                "Paradigm": "Probabilistic Latent Sampling (z ~ N(μ, σ²))",
                "Evaluated Benchmark": "1,892 CASIA Held-Out Test Images",
                "Key Evaluation Metrics": "PSNR: 32.95 dB · SSIM: 0.9611 · MSE: 0.0007",
                "Parameters": "17,599,971",
                "Inference Latency": "18–35 ms",
                "Primary Forensic Role": "Probabilistic latent representation & stochastic uncertainty sampling",
            },
            {
                "Model Architecture": "3. Transformer",
                "Primary Input": "128×128 RGB Image + Text/PDF Documents",
                "Paradigm": "Scaled Dot-Product Self-Attention + Seq2Seq",
                "Evaluated Benchmark": "1,892 CASIA Images + Forensic Case Records",
                "Key Evaluation Metrics": "ViT PSNR: 27.27 dB | SSIM: 0.8449 | SLM: 5.4s CPU",
                "Parameters": "3,591,168 (ViT) + 76,961,152 (FLAN-T5)",
                "Inference Latency": "20 ms (ViT) / 5.4 s (SLM)",
                "Primary Forensic Role": "Patch-token self-attention & evidence text intelligence extraction",
            },
            {
                "Model Architecture": "4. Generative Adversarial Network",
                "Primary Input": "100-D Gaussian Noise z",
                "Paradigm": "Adversarial Minimax (Transposed Convolutions)",
                "Evaluated Benchmark": "Notebook comparison of 1,000 authentic and 1,000 synthetic images",
                "Key Evaluation Metrics": "Notebook FID: 130.04 · Inception Score: 4.18",
                "Parameters": "3,576,704 (G) / 2,765,568 (D)",
                "Inference Latency": "Not benchmarked in this app",
                "Primary Forensic Role": "Synthetic CASIA-style image generation",
            },
            {
                "Model Architecture": "5. Class-Conditioned DDPM",
                "Primary Input": "CASIA class label + Gaussian noise",
                "Paradigm": "1,000-step reverse denoising",
                "Evaluated Benchmark": "Notebook CASIA validation split",
                "Key Evaluation Metrics": "Epoch 92 validation noise MSE: 0.02313",
                "Parameters": "3,438,659",
                "Inference Latency": "Not benchmarked in this app",
                "Primary Forensic Role": "Class-conditioned synthetic image generation",
            },
        ])
        st.dataframe(master_df, hide_index=True, width="stretch")

        st.markdown("#### Functional Roles Across the 5 Core Model Families")
        roles1 = st.columns(3, gap="medium")
        roles1[0].success("**01 · Autoencoder (AE)**\n\nDeterministic compression and high-fidelity baseline reconstruction.")
        roles1[1].info("**02 · Variational AE (VAE)**\n\nProbabilistic latent representation and image-conditioned stochastic sampling.")
        roles1[2].info("**03 · Transformer**\n\nDual-modality: ViT patch self-attention reconstruction + FLAN-T5 text/PDF document intelligence.")

        roles2 = st.columns(2, gap="medium")
        roles2[0].warning("**04 · GAN**\n\nAdversarial synthetic patch generation from random latent noise vectors.")
        roles2[1].success("**05 · Class-Conditioned DDPM**\n\nSynthetic image generation guided by a CASIA class label.")

    with eval_tab_rec:
        st.markdown("### 1. Image Reconstruction Benchmark (Canonical Held-Out Split)")
        st.caption("Reconstruction fidelity evaluated on the canonical 1,892 held-out CASIA test images (seed 42):")
        try:
            comparison = load_image_comparison()
            st.dataframe(comparison, hide_index=True, width="stretch")
        except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            st.error(f"Verified comparison results are unavailable: {exc}")

        chart_path = ROOT / "docs" / "results" / "image_model_comparison.png"
        if chart_path.is_file():
            st.markdown("##### Reconstruction Metrics Distribution")
            st.image(str(chart_path), caption="Canonical 1,892-Image Reconstruction Comparison (MSE ↓, PSNR ↑, SSIM ↑)", width="stretch")

        st.markdown("##### Architectural Trade-Off Analysis")
        st.write(
            "- **Autoencoder:** Achieves strong reconstruction fidelity (PSNR 31.20 dB, SSIM 0.9387) by preserving spatial topology through a 6× bottleneck (32×16×16) without skip bypasses."
        )
        st.write(
            "- **Variational Autoencoder:** Outperforms all image models on PSNR (32.95 dB) and SSIM (0.9611) due to feature-preserving decoder skip connections, while enabling probabilistic sampling."
        )
        st.write(
            "- **Vision Transformer:** Splits the image into 64 patch tokens (16×16 pixels) with 8 attention heads. It trades pure pixel MSE (0.0022) for global self-attention modeling and spatial interpretability."
        )

    with eval_tab_gen:
        st.markdown("### 2. Generative Evidence Synthesis Benchmark (Adversarial vs. Diffusion)")
        st.caption("Distribution fidelity, sample diversity, and generative mechanics comparing DCGAN and Stable Diffusion 1.5:")
        gen_comp_df = pd.DataFrame([
            {
                "Model": "DCGAN Generator (Ours)",
                "Paradigm": "Adversarial Minimax (G vs D)",
                "Input Conditioning": "Unconditioned latent noise z ∈ R^100",
                "Native Output": "64 × 64 RGB",
                "Evaluated Metric (FID) ↓": "169.88 (1,892 CASIA test images)",
                "Inception Score ↑": "2.95 ± 0.13",
                "Inference Latency": "10–40 ms (instantaneous)",
                "Parameters": "3,576,704 (G) / 2,765,568 (D)",
                "Training": "30 epochs on CASIA (Tesla T4)",
            },
            {
                "Model": "Stable Diffusion 1.5 (Pretrained)",
                "Paradigm": "Latent Reverse Denoising (LDM)",
                "Input Conditioning": "BPE Text tokens (CLIP) + Gaussian noise",
                "Native Output": "512 × 512 RGB",
                "Evaluated Metric (FID) ↓": "Foundation SOTA benchmark",
                "Inception Score ↑": "High multimodal fidelity",
                "Inference Latency": "2.7–8.1 s (Tesla T4) / 1–3 min (CPU)",
                "Parameters": "1,066,235,307 (~1.07B)",
                "Training": "LAION-5B foundation weights",
            },
        ])
        st.dataframe(gen_comp_df, hide_index=True, width="stretch")

        st.markdown("##### Stable Diffusion 1.5 Step Profiling (Tesla T4 Benchmark)")
        perf_data = pd.DataFrame([
            {"Inference Steps": 10, "Generation Time (s)": 2.731, "Peak GPU Memory (MB)": 5929.44, "Hardware": "NVIDIA Tesla T4 (FP16)"},
            {"Inference Steps": 20, "Generation Time (s)": 5.013, "Peak GPU Memory (MB)": 5929.44, "Hardware": "NVIDIA Tesla T4 (FP16)"},
            {"Inference Steps": 25, "Generation Time (s)": 6.760, "Peak GPU Memory (MB)": 5929.44, "Hardware": "NVIDIA Tesla T4 (FP16)"},
            {"Inference Steps": 30, "Generation Time (s)": 8.130, "Peak GPU Memory (MB)": 5929.44, "Hardware": "NVIDIA Tesla T4 (FP16)"},
        ])
        st.dataframe(perf_data, hide_index=True, width="stretch")

    with eval_tab_multi:
        st.markdown("### 3. Multimodal & Language Intelligence Evaluation")
        st.caption("Quantitative performance metrics for our dual-modality Transformer implementations:")
        multi_eval_df = pd.DataFrame([
            {
                "Module": "Vision Transformer (ViT)",
                "Modality": "Visual RGB (Image patches)",
                "Sequence Architecture": "64 patch tokens (16×16 pixels), 256-D embedding, 8 heads",
                "Evaluated Performance": "MSE: 0.0022 · PSNR: 27.27 dB · SSIM: 0.8449",
                "Inference Latency": "20–45 ms (CPU/GPU)",
                "Evaluation Scope": "1,892 canonical held-out test images",
            },
            {
                "Module": "Evidence Intelligence Transformer (FLAN-T5)",
                "Modality": "Natural Language (Text & PDF)",
                "Sequence Architecture": "Encoder-Decoder Seq2Seq, 512-D hidden, 8 heads, 32k vocab",
                "Evaluated Performance": "52 in / 359 out tokens, 0 hallucinated patterns via extraction constraints",
                "Inference Latency": "5.417 s (CPU inference)",
                "Evaluation Scope": "Digital evidence case documents & incident narratives",
            },
        ])
        st.dataframe(multi_eval_df, hide_index=True, width="stretch")

    with eval_tab_roc:
        st.markdown("### 4. Forensic Anomaly & Tampering Separation Analysis")
        st.caption("ROC-AUC evaluation on the canonical test split (authentic vs. tampered images):")
        roc_df = pd.DataFrame([
            {
                "Model": "Autoencoder",
                "Evaluated Metric": "Reconstruction MSE",
                "ROC-AUC": "~0.50 (0.498)",
                "Scientific Interpretation": "Random ranking. Reconstruction fidelity does not separate authentic from tampered images.",
            },
            {
                "Model": "Variational Autoencoder",
                "Evaluated Metric": "Posterior Mean MSE",
                "ROC-AUC": "0.5154",
                "Scientific Interpretation": "Negligible separation. High-fidelity VAE reconstructs spliced and authentic regions equally well.",
            },
            {
                "Model": "Vision Transformer",
                "Evaluated Metric": "Patch Reconstruction MSE",
                "ROC-AUC": "0.5455",
                "Scientific Interpretation": "Marginal statistical separation; insufficient for forensic classification or verdict issuance.",
            },
        ])
        st.dataframe(roc_df, hide_index=True, width="stretch")

        st.markdown('<div class="guardrail"><b>Critical Forensic Conclusion:</b> None of these models is validated as a standalone tampering classifier or forgery detector. High reconstruction fidelity (low MSE / high SSIM) measures pixel representation, NOT legal authenticity. Outputs are strictly research assistance and must never serve as the sole evidentiary basis in legal proceedings.</div>', unsafe_allow_html=True)
        with st.expander("Why evaluation metrics are mathematically distinct"):
            st.write("• **MSE, PSNR, and SSIM** measure pairwise pixel/structural fidelity between an input and its reconstruction.")
            st.write("• **FID and Inception Score** measure distribution distance and generative diversity in Inception-V3 feature space.")
            st.write("• **ROC-AUC** measures rank-order classification separation across authentic and tampered classes.")
            st.write("• Different evaluation objectives describe different properties and must never be conflated.")


elif "Privacy" in page:
    heading(
        "Deployment safeguards",
        "Privacy-oriented and responsible-use controls",
        "Operational safeguards and GDPR-oriented design principles are documented here. Formal compliance is not claimed.",
    )
    controls = st.columns(3, gap="large")
    controls[0].markdown(
        '<div class="model-card"><span class="tag">Minimize</span><h3>Input controls</h3><p>Explicit authorization gate, allowlisted extensions, 10 MB limits, readable-content validation, and no OCR overreach.</p></div>',
        unsafe_allow_html=True,
    )
    controls[1].markdown(
        '<div class="model-card"><span class="tag">Retain briefly</span><h3>Session processing</h3><p>Uploaded content is processed in memory/session state. Project code does not automatically save evidence or generated text to repository files.</p></div>',
        unsafe_allow_html=True,
    )
    controls[2].markdown(
        '<div class="model-card"><span class="tag">Human review</span><h3>Decision boundary</h3><p>Outputs are research assistance only. They cannot establish authenticity, guilt, admissibility, or a legal conclusion.</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Evidence data flow")
    st.markdown(
        '<div class="workflow">Authorized input → validated in memory → local model inference → on-screen result → explicit clear or session end</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "The pretrained language model runs locally after its public weights are downloaded; this project does not "
        "send evidence text to a paid API. On a hosted Streamlit deployment, evidence necessarily travels to that "
        "host, so HTTPS, access control, host logging, regional hosting, and organizational retention policy must be "
        "configured by the deployer."
    )

    st.markdown("### GDPR-oriented design principles")
    principles = pd.DataFrame(
        [
            {"Principle": "Data minimization", "Implemented measure": "Only the evidence needed for the selected analysis is requested; input size and type are constrained."},
            {"Principle": "Purpose limitation", "Implemented measure": "The interface states research/educational evidence analysis as the purpose and prohibits verdict claims."},
            {"Principle": "Transparency", "Implemented measure": "Model identity, pretrained status, processed-token limits, uncertainty, and output limitations are shown."},
            {"Principle": "Storage limitation", "Implemented measure": "No automatic permanent evidence save; users can clear evidence state and should end the session after use."},
            {"Principle": "Integrity/confidentiality", "Implemented measure": "Allowlisting and parsing reduce malformed inputs; production deployment still requires HTTPS, authentication, authorization, and secured logs."},
        ]
    )
    st.dataframe(principles, hide_index=True, width="stretch")
    st.warning(
        "These are privacy-oriented engineering measures and principles, not a claim of formal GDPR compliance. "
        "A production deployment requires legal review, documented lawful basis, data-subject procedures, security "
        "assessment, retention policy, and governance appropriate to its jurisdiction and use."
    )
    if st.button("Clear evidence from this app session", type="secondary"):
        cleared = clear_session_evidence()
        st.success(f"Cleared {cleared} evidence-related session value(s).")


else:
    heading(
        "Digital Evidence AI",
        "Project Information",
        "Generative models for image reconstruction, synthetic image generation and document analysis.",
    )
    details = st.columns(3)
    details[0].metric("Integrated model families", "5")
    details[1].metric("Canonical test images", "1,892")
    details[2].metric("Demo samples", "24")
    st.markdown("### Implemented scope")
    st.write(
        "Five operational model architectures: (1) Autoencoder, (2) Variational Autoencoder, (3) Transformer (ViT and FLAN-T5), "
        "(4) Generative Adversarial Network, and "
        "(5) a CASIA class-conditioned DDPM."
    )
    st.markdown("### Current boundaries")
    st.write(
        "No model is validated as a standalone forgery detector or tampering verdict system. "
        "All generated outputs (DCGAN and Diffusion) are synthetic educational demonstrations and "
        "must never be treated as verified real-world digital evidence."
    )
    st.markdown("### Runtime")
    st.code(f"Python · PyTorch {torch.__version__} · Streamlit {st.__version__} · device {DEVICE}")

st.divider()
left, right = st.columns([3, 1])
left.caption("Multi-Model Generative AI Framework for Digital Evidence Analysis and Intelligence Generation")
right.caption("CASIA v2.0 · Research use only")
