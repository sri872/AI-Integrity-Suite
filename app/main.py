"""AI Integrity Suite — Unified Streamlit Application."""
from pathlib import Path
import sys
import tempfile

from PIL import Image
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/main.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="AI Integrity Suite", page_icon="🛡️", layout="wide")
st.title("🛡️ AI Integrity Suite")
st.caption(
    "Unified demonstration suite: MNIST Digit Recognition, VoxDetect Audio Analysis, "
    "Voice Anti-Spoofing Pipeline, and NLP Context Analysis."
)

tab_overview, tab_digit, tab_voice, tab_nlp, tab_about = st.tabs([
    "Overview",
    "Digit Recognition",
    "VoxDetect Audio",
    "NLP Context Analysis",
    "About",
])

with tab_overview:
    st.header("System & Model Status")
    st.write(
        "This dashboard reflects the live status of each module on this machine. "
        "Trained models, heuristic indicators, and demonstration datasets are clearly distinguished."
    )

    from app.modules.digit_recognition import get_model_status as get_digit_status
    from app.modules.voice_detector import get_model_status as get_voice_status
    from app.modules.context_nlp import get_dataset_summary

    digit_status = get_digit_status()
    voice_status = get_voice_status()
    nlp_summary = get_dataset_summary()

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("1. MNIST Digit Recognition (CNN)")
            if digit_status["trained"]:
                st.success("Status: Trained model saved locally")
                meta = digit_status.get("metadata") or {}
                if meta.get("accuracy") is not None:
                    st.metric("Recorded Test Accuracy", f"{meta['accuracy']:.2%}")
                st.caption(f"Model path: `{digit_status['model_path']}`")
            else:
                st.warning("Status: Not trained yet")
                st.caption("Open the **Digit Recognition** tab to train the CNN on MNIST.")

        with st.container(border=True):
            st.subheader("3. Voice Anti-Spoofing Baseline (MFCC + RF)")
            if voice_status["trained"]:
                st.success("Status: Trained baseline available")
                meta = voice_status.get("metadata") or {}
                if meta.get("dev_accuracy") is not None:
                    st.metric("Recorded Dev Accuracy", f"{meta['dev_accuracy']:.2%}")
            elif voice_status["manifest_available"]:
                st.info("Status: Manifest ready, model not trained yet")
                st.caption("Run `python scripts/train_voice_detector.py` to train.")
            else:
                st.warning("Status: Dataset & model not present locally")
                st.caption("See `data/voice/README.md` for ASVspoof 2019 LA setup.")

    with col2:
        with st.container(border=True):
            st.subheader("2. VoxDetect Audio Signal Analysis")
            st.info("Status: Active (Signal Measurements + Heuristics)")
            st.write(
                "- **Measured:** Duration, sample rate, channels, RMS, silence ratio, "
                "pitch variation, speaking-rate proxy, spectral centroid, spectrogram.\n"
                "- **Heuristic:** Prosody & call-context indicators.\n"
                "- **Unavailable:** Wav2Vec2 deepfake & voiceprint weights (not bundled)."
            )

        with st.container(border=True):
            st.subheader("4. NLP Context Analysis (TF-IDF + LogReg)")
            st.info("Status: Demonstration Model Ready")
            counts = nlp_summary["class_counts"]
            st.write(
                f"Trained on **{nlp_summary['total_samples']} synthetic samples** "
                f"({counts.get('legitimate', 0)} legitimate, {counts.get('suspicious', 0)} suspicious)."
            )
            st.caption("Intended for educational demonstration only — not a production fraud detector.")

with tab_digit:
    st.header("MNIST Handwritten Digit Recognition")
    st.write("Convolutional Neural Network (TensorFlow/Keras) trained on 28x28 grayscale MNIST digits.")

    from app.modules.digit_recognition import (
        get_model_status,
        get_top_predictions,
        load_model,
        predict_digit,
        preprocess_digit_image,
        train_model,
    )

    digit_status = get_model_status()
    if digit_status["trained"]:
        meta = digit_status.get("metadata") or {}
        acc_text = f" | Recorded test accuracy: {meta['accuracy']:.2%}" if meta.get("accuracy") is not None else ""
        st.success(f"Saved model ready (`{Path(digit_status['model_path']).name}`){acc_text}")
    else:
        st.warning("No trained digit model found. Train the model below before running predictions.")

    with st.expander("Model Training Controls", expanded=not digit_status["trained"]):
        t_col1, t_col2 = st.columns([2, 1])
        epochs = t_col1.slider("Training epochs", min_value=1, max_value=5, value=2, key="mnist_epochs")
        force_retrain = t_col2.checkbox(
            "Force re-train if model exists",
            value=not digit_status["trained"],
            key="mnist_force_retrain",
        )
        if st.button("Train MNIST model", key="train_mnist"):
            if digit_status["trained"] and not force_retrain:
                st.info("Saved model already exists. Check 'Force re-train' to train a new model.")
            else:
                progress_bar = st.progress(0, text="Starting MNIST training…")
                with st.spinner("Loading MNIST dataset and training CNN…"):
                    try:
                        def _on_epoch(epoch, total, logs):
                            val_acc = logs.get("val_accuracy")
                            suffix = f" (val_acc: {val_acc:.2%})" if val_acc is not None else ""
                            progress_bar.progress(
                                min(1.0, epoch / total),
                                text=f"Epoch {epoch}/{total} complete{suffix}",
                            )

                        _, _, metrics = train_model(
                            epochs=epochs,
                            force_retrain=force_retrain,
                            progress_callback=_on_epoch,
                        )
                        progress_bar.progress(1.0, text="Training complete!")
                        st.success(f"Training complete. Test accuracy: {metrics['accuracy']:.2%}")
                        m1, m2 = st.columns(2)
                        m1.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
                        m2.metric("Test Loss", f"{metrics['loss']:.4f}")
                    except Exception as exc:
                        progress_bar.empty()
                        st.error(f"Training failed: {exc}")

    st.divider()
    uploaded_image = st.file_uploader(
        "Upload a handwritten digit image (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
        key="digit_upload",
    )
    if uploaded_image:
        try:
            image = Image.open(uploaded_image)
            preview_arr = preprocess_digit_image(image)
            img_col1, img_col2 = st.columns(2)
            img_col1.image(image, caption="Uploaded Image", width=220)
            img_col2.image(
                preview_arr,
                caption="Normalized 28x28 MNIST Input",
                width=220,
                clamp=True,
            )

            if st.button("Predict digit", key="predict_digit", type="primary"):
                with st.spinner("Running CNN inference…"):
                    try:
                        model = load_model()
                        digit, confidence, probabilities = predict_digit(model, image)
                        top_preds = get_top_predictions(probabilities, top_k=3)

                        r_col1, r_col2 = st.columns(2)
                        r_col1.metric("Predicted Digit", str(digit))
                        r_col2.metric("Model Confidence", f"{confidence:.2%}")

                        st.subheader("Top 3 Predictions")
                        for rank, (cand_digit, cand_prob) in enumerate(top_preds, start=1):
                            st.write(f"**#{rank} — Digit {cand_digit}:** {cand_prob:.2%}")
                            st.progress(float(min(1.0, max(0.0, cand_prob))))
                    except FileNotFoundError as exc:
                        st.warning(str(exc))
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")
        except Exception as exc:
            st.error(f"Could not read uploaded image: {exc}")

with tab_voice:
    st.header("VoxDetect — Voice Signal & Anti-Spoofing Analysis")
    st.warning(
        "Honest status: Wav2Vec2 deepfake weights and voiceprint enrollment data from the reference "
        "presentation are not bundled. This module reports measured audio signals, transparent "
        "heuristics, and (when locally trained) the MFCC + Random Forest baseline."
    )

    from app.modules.voice_detector import get_model_status as get_voice_status

    voice_status = get_voice_status()
    st.subheader("Dataset-trained voice anti-spoofing model")
    if voice_status["trained"]:
        meta = voice_status.get("metadata") or {}
        acc_note = f" (Recorded dev accuracy: {meta['dev_accuracy']:.2%})" if meta.get("dev_accuracy") is not None else ""
        st.success(f"Voice anti-spoof baseline is trained and available{acc_note}.")
    else:
        st.info(
            "Voice anti-spoof baseline is not trained yet. "
            "Place ASVspoof 2019 LA files per `data/voice/README.md`, then run:\n"
            "`python scripts/prepare_voice_dataset.py` and `python scripts/train_voice_detector.py`."
        )

    audio = st.file_uploader(
        "Upload an audio clip (WAV, MP3, M4A, OGG, FLAC)",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
        key="audio_upload",
    )
    if audio:
        st.audio(audio.getvalue())

    st.subheader("Call context indicators (user-supplied)")
    c1, c2 = st.columns(2)
    unknown = c1.checkbox("Unknown caller")
    urgent = c1.checkbox("Urgent / pressure tactics")
    financial = c2.checkbox("Financial request")
    sensitive = c2.checkbox("Requests sensitive information")

    if audio and st.button("Analyze audio", key="analyze_audio", type="primary"):
        with st.spinner("Extracting audio features and generating visualizations…"):
            try:
                import matplotlib.pyplot as plt
                from app.modules.voxdetect import (
                    combine_available_signals,
                    context_risk,
                    create_audio_visualizations,
                    extract_metrics,
                    prosody_risk,
                )

                audio_bytes = audio.getvalue()
                metrics = extract_metrics(audio_bytes, filename=audio.name)
                p_score = prosody_risk(metrics)
                c_score = context_risk(unknown, urgent, financial, sensitive)
                result = combine_available_signals(
                    deepfake_score=None,
                    prosody_score=p_score,
                    voiceprint_score=None,
                    context_score=c_score,
                )

                for warn in metrics.quality_warnings:
                    st.warning(warn)

                st.subheader("Measured Audio Signals")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Duration", f"{metrics.duration_seconds:.2f} s")
                m2.metric("Sample Rate", f"{metrics.sample_rate:,} Hz")
                m3.metric("Channels", str(metrics.channels))
                m4.metric("RMS Energy", f"{metrics.rms:.4f}")

                m5, m6, m7, m8 = st.columns(4)
                m5.metric("Silence Ratio", f"{metrics.silence_ratio:.1%}")
                m6.metric(
                    "Pitch Variation",
                    f"{metrics.pitch_variation:.3f}" if metrics.pitch_variation is not None else "N/A",
                )
                m7.metric(
                    "Speaking Rate Proxy",
                    f"{metrics.speaking_rate_proxy:.2f} /s" if metrics.speaking_rate_proxy is not None else "N/A",
                )
                m8.metric("Spectral Centroid", f"{metrics.spectral_centroid_hz:.0f} Hz")

                fig = create_audio_visualizations(audio_bytes, filename=audio.name)
                st.pyplot(fig)
                plt.close(fig)

                st.subheader("Heuristic & Combined Signal Status")
                h1, h2 = st.columns(2)
                h1.metric("Prosody Heuristic Score", f"{p_score:.1f}/100" if p_score is not None else "N/A")
                h2.metric("Call Context Score", f"{c_score}/100")
                st.info(f"{result['classification']}: {result['note']}")
                st.caption("Unavailable signals: " + ", ".join(result["missing_signals"]))

                if voice_status["trained"]:
                    from app.modules.voice_detector import predict_file

                    suffix = Path(audio.name).suffix or ".wav"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(audio_bytes)
                        temp_audio_path = tmp.name
                    try:
                        trained_result = predict_file(temp_audio_path)
                        st.subheader("Dataset-Trained Anti-Spoof Baseline")
                        b1, b2 = st.columns(2)
                        b1.metric("Predicted Class", trained_result["label"].upper())
                        b2.metric("Spoof (Fake) Probability", f"{trained_result['fake_probability']:.1%}")
                        st.json(trained_result["probabilities"])
                        st.caption(trained_result["note"])
                    finally:
                        Path(temp_audio_path).unlink(missing_ok=True)
            except ImportError:
                st.error("Audio analysis dependencies are missing. Install `requirements.txt` and try again.")
            except Exception as exc:
                st.error(f"Audio analysis failed: {exc}")

with tab_nlp:
    st.header("NLP — Voice / Message Context Analysis")
    st.write(
        "Classifies text transcripts or messages as `suspicious` or `legitimate` using TF-IDF "
        "and Logistic Regression."
    )
    st.caption(
        "Demonstration model trained on the bundled 60-sample synthetic dataset (`data/voice_context_dataset.csv`). "
        "Do not rely on it for real-world fraud detection."
    )

    transcript = st.text_area(
        "Paste a transcript or message",
        placeholder="Example: Send the money immediately and do not tell anyone…",
        height=140,
        key="nlp_input",
    )
    if st.button("Analyze text", key="analyze_context_text", type="primary"):
        with st.spinner("Analyzing transcript…"):
            try:
                from app.modules.context_nlp import analyze_text

                result = analyze_text(transcript)
                for warn in result.get("warnings", []):
                    st.warning(warn)

                label = result["label"].upper()
                if label == "SUSPICIOUS":
                    st.warning(f"Prediction: **{label}** — {result['confidence']:.1%} model confidence")
                else:
                    st.success(f"Prediction: **{label}** — {result['confidence']:.1%} model confidence")

                p_col1, p_col2 = st.columns(2)
                p_col1.metric("Legitimate Probability", f"{result['probabilities'].get('legitimate', 0.0):.1%}")
                p_col2.metric("Suspicious Probability", f"{result['probabilities'].get('suspicious', 0.0):.1%}")

                indicators = result.get("risk_indicators", [])
                st.subheader("Detected Linguistic Risk Indicators")
                if indicators:
                    for item in indicators:
                        matched = ", ".join(f"`{m}`" for m in item["matches"])
                        st.write(f"- **{item['category']}:** {matched}")
                else:
                    st.write("No rule-based suspicious keyword patterns matched.")

                top_terms = result.get("top_contributing_terms", [])
                if top_terms:
                    st.subheader("Top Model-Contributing Terms")
                    for term, weight in top_terms:
                        direction = "suspicious" if weight > 0 else "legitimate"
                        st.write(f"- `{term}` → pushes toward **{direction}** (weight: {weight:+.3f})")

                st.info(result["note"])
            except Exception as exc:
                st.error(f"NLP analysis failed: {exc}")

with tab_about:
    st.header("About AI Integrity Suite")
    st.markdown(
        """
        ### Project Modules
        - **Digit Recognition (`app/modules/digit_recognition.py`):** TensorFlow/Keras CNN trained on MNIST
          with aspect-preserving 28x28 centering, alpha-channel compositing, and polarity normalization.
        - **VoxDetect Audio (`app/modules/voxdetect.py`):** Extracts real acoustic measurements (duration,
          sample rate, channels, RMS, silence ratio, pitch variation, speaking-rate proxy, spectral centroid,
          log-mel spectrogram) and transparent prosody/context heuristics.
        - **Voice Anti-Spoofing (`app/modules/voice_detector.py`):** Reproducible MFCC + Random Forest baseline
          for ASVspoof 2019 LA (`scripts/prepare_voice_dataset.py` and `scripts/train_voice_detector.py`).
        - **NLP Context Analysis (`app/modules/context_nlp.py`):** TF-IDF + Logistic Regression demonstration
          classifier trained on a 60-sample synthetic dataset, paired with transparent risk-pattern indicators.

        ### Honest Limitations
        - **No fabricated metrics:** Accuracy and confidence values are reported only from actual model runs.
        - **Unavailable deepfake/voiceprint models:** Wav2Vec2 weights and speaker enrollment data are not
          included, so combined overall risk is reported as `INCOMPLETE ANALYSIS`.
        - **Educational scope:** The NLP classifier and voice baseline are student/research demonstrations,
          not production fraud-prevention systems.
        """
    )
