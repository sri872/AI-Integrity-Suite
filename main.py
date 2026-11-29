import streamlit as st
from PIL import Image

st.set_page_config(page_title="AI Integrity Suite", page_icon="🛡️", layout="wide")
st.title("🛡️ AI Integrity Suite")
st.caption("Unified application: handwritten digit recognition + VoxDetect voice-risk analysis")

tab_digit, tab_voice, tab_nlp, tab_about = st.tabs(["Digit Recognition", "VoxDetect", "NLP Context Analysis", "About"])

with tab_digit:
    st.header("MNIST Handwritten Digit Recognition")
    st.write("CNN digit classifier based on the uploaded TensorFlow notebook.")
    if st.button("Train / Re-train MNIST model", key="train_mnist"):
        with st.spinner("Downloading MNIST and training the CNN…"):
            try:
                from app.modules.digit_recognition import train_model
                model, history, metrics = train_model(epochs=2)
                st.success(f"Training complete. Test accuracy: {metrics['accuracy']:.2%}")
                st.metric("Test accuracy", f"{metrics['accuracy']:.2%}")
            except Exception as e:
                st.error(f"Training failed: {e}")
    uploaded_image = st.file_uploader("Upload a handwritten digit image", type=["png", "jpg", "jpeg"], key="digit_upload")
    if uploaded_image:
        image = Image.open(uploaded_image)
        st.image(image, caption="Uploaded image", width=250)
        if st.button("Predict digit", key="predict_digit"):
            try:
                from app.modules.digit_recognition import load_model, predict_digit
                model = load_model()
                digit, confidence, probabilities = predict_digit(model, image)
                st.success(f"Predicted digit: **{digit}**")
                st.metric("Model confidence", f"{confidence:.2%}")
            except FileNotFoundError as e:
                st.warning(str(e))
            except Exception as e:
                st.error(f"Prediction failed: {e}")

with tab_voice:
    st.header("VoxDetect — Voice Impersonation Risk Analysis")
    st.warning("The supplied VoxDetect presentation describes trained Wav2Vec2 and voiceprint components, but their model weights and enrollment data were not included. This prototype does not claim to detect deepfakes reliably.")
    audio = st.file_uploader("Upload an audio clip", type=["wav", "mp3", "m4a", "ogg", "flac"], key="audio_upload")
    st.subheader("Call context")
    c1, c2 = st.columns(2)
    unknown = c1.checkbox("Unknown caller")
    urgent = c1.checkbox("Urgent / pressure tactics")
    financial = c2.checkbox("Financial request")
    sensitive = c2.checkbox("Requests sensitive information")
    from pathlib import Path
    voice_model_path = Path(__file__).resolve().parents[1] / "models" / "voice_antispoof_baseline.pkl"
    voice_manifest = Path(__file__).resolve().parents[1] / "data" / "voice" / "manifest.csv"
    st.subheader("Dataset-trained voice anti-spoofing model")
    if voice_model_path.exists():
        st.success("Voice anti-spoof baseline is trained and available.")
    else:
        st.warning("Voice deepfake classifier is not trained yet. The dataset setup guide and training pipeline are included in the project.")
        st.markdown("Run `python scripts/prepare_voice_dataset.py` after placing the ASVspoof dataset, then `python scripts/train_voice_detector.py`. See `data/voice/README.md`.")
    if audio and st.button("Analyze audio", key="analyze_audio"):
        try:
            from app.modules.voxdetect import extract_metrics, prosody_risk, context_risk, combine_available_signals
            metrics = extract_metrics(audio.getvalue())
            p_score = prosody_risk(metrics)
            c_score = context_risk(unknown, urgent, financial, sensitive)
            result = combine_available_signals(deepfake_score=None, prosody_score=p_score,
                                              voiceprint_score=None, context_score=c_score)
            st.subheader("Audio measurements")
            st.json({"duration_seconds": round(metrics.duration_seconds, 2),
                     "sample_rate": metrics.sample_rate, "rms": round(metrics.rms, 5),
                     "silence_ratio": round(metrics.silence_ratio, 3),
                     "pitch_variation": metrics.pitch_variation,
                     "speaking_rate_proxy": metrics.speaking_rate_proxy,
                     "prosody_heuristic_score": p_score,
                     "context_score": c_score})
            st.info(result["note"])
            st.write("Unavailable signals:", ", ".join(result["missing_signals"]))
            if voice_model_path.exists():
                import tempfile
                from app.modules.voice_detector import predict_file
                with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
                    tmp.write(audio.getvalue())
                    temp_audio_path = tmp.name
                try:
                    trained_result = predict_file(temp_audio_path)
                    st.subheader("Dataset-trained anti-spoof baseline")
                    st.metric("Predicted class", trained_result["label"].upper())
                    st.metric("Fake probability", f"{trained_result['fake_probability']:.1%}")
                    st.json(trained_result["probabilities"])
                    st.caption(trained_result["note"])
                finally:
                    Path(temp_audio_path).unlink(missing_ok=True)
        except ImportError:
            st.error("Audio analysis dependencies are missing. Install requirements.txt and try again.")
        except Exception as e:
            st.error(f"Audio analysis failed: {e}")

with tab_nlp:
    st.header("NLP — Voice / Message Context Analysis")
    st.write("Classifies text transcripts or messages as suspicious or legitimate using TF-IDF and Logistic Regression.")
    st.caption("The bundled dataset is synthetic and intended for demonstration/learning. This is not a production fraud detector.")
    transcript = st.text_area("Paste a transcript or message", placeholder="Example: Send the money immediately and do not tell anyone…", height=140)
    if st.button("Analyze text", key="analyze_context_text"):
        try:
            from app.modules.context_nlp import analyze_text
            result = analyze_text(transcript)
            label = result["label"].upper()
            if label == "SUSPICIOUS":
                st.warning(f"Prediction: {label} — {result['confidence']:.1%} model confidence")
            else:
                st.success(f"Prediction: {label} — {result['confidence']:.1%} model confidence")
            st.json(result["probabilities"])
            st.info(result["note"])
        except Exception as e:
            st.error(f"NLP analysis failed: {e}")


with tab_about:
    st.header("Combined project")
    st.markdown("""
    **Module A — Digit Recognition:** CNN architecture from the notebook, MNIST training,
    evaluation, model saving, and uploaded-image inference.

    **Module B — VoxDetect:** audio measurements, prosody heuristics, call-context rules,
    and an optional dataset-trained MFCC + Random Forest anti-spoof baseline.

    **Module C — NLP Context Analysis:** TF-IDF + Logistic Regression trained on a bundled synthetic suspicious/legitimate text dataset. The presentation's trained deepfake model
    and voiceprint verification are pending their source code, weights, and enrollment data.
    """)
