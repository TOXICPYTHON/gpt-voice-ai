import os
import uuid
import subprocess
from pathlib import Path
from threading import Lock

import gradio as gr
import soundfile as sf
from voxcpm import VoxCPM
import imageio_ffmpeg


# ==========================================
# GPT VOICE AI - Configuration
# ==========================================

APP_NAME = "GPT VOICE AI"
MODEL_ID = "openbmb/VoxCPM2"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

model = None
model_lock = Lock()
generation_lock = Lock()


# ==========================================
# Load AI Model
# ==========================================

def load_model():
    global model

    with model_lock:
        if model is None:
            model = VoxCPM.from_pretrained(
                MODEL_ID,
                load_denoiser=False,
                device="auto",
            )

    return model


# ==========================================
# FFmpeg Helper
# ==========================================

def run_ffmpeg(source, destination, extra_args):

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-i", str(source),
        *extra_args,
        str(destination)
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


# ==========================================
# Generate Cloned Voice
# ==========================================

def generate_voice(
    text,
    reference_audio,
    style,
    cfg,
    steps,
    normalize,
    permission,
    progress=gr.Progress()
):

    if not permission:
        return None, None, "Please confirm that you own this voice or have permission."

    if not text or not text.strip():
        return None, None, "Please enter some text."

    if len(text) > 1200:
        return None, None, "Please keep your text under 1200 characters."

    if not reference_audio:
        return None, None, "Please upload or record reference audio."

    if not Path(reference_audio).is_file():
        return None, None, "Reference audio file not found."

    job_id = uuid.uuid4().hex

    reference_wav = OUTPUT_DIR / f"reference_{job_id}.wav"
    output_wav = OUTPUT_DIR / f"voice_{job_id}.wav"
    output_mp3 = OUTPUT_DIR / f"voice_{job_id}.mp3"

    try:
        progress(0.05, desc="Preparing reference audio...")

        # Convert mobile audio to standard WAV
        run_ffmpeg(
            reference_audio,
            reference_wav,
            [
                "-vn",
                "-ac", "1",
                "-ar", "24000",
                "-c:a", "pcm_s16le",
            ],
        )

        progress(0.15, desc="Loading VoxCPM2...")

        ai = load_model()

        # Add optional voice style instruction
        final_text = text.strip()

        if style and style.strip():
            final_text = f"({style.strip()}){final_text}"

        progress(0.25, desc="Generating your voice...")

        # Keep GPU inference sequential
        with generation_lock:

            audio = ai.generate(
                text=final_text,
                reference_wav_path=str(reference_wav),
                cfg_value=float(cfg),
                inference_timesteps=int(steps),
                normalize=bool(normalize),
            )

        progress(0.85, desc="Creating MP3 audio...")

        # Save generated WAV
        sf.write(
            str(output_wav),
            audio,
            ai.tts_model.sample_rate,
        )

        # Convert WAV to MP3
        run_ffmpeg(
            output_wav,
            output_mp3,
            [
                "-codec:a", "libmp3lame",
                "-b:a", "192k",
            ],
        )

        # Remove intermediate files
        reference_wav.unlink(missing_ok=True)
        output_wav.unlink(missing_ok=True)

        progress(1.0, desc="Completed!")

        return (
            str(output_mp3),
            str(output_mp3),
            "Your AI voice has been generated successfully!"
        )

    except Exception as error:

        reference_wav.unlink(missing_ok=True)
        output_wav.unlink(missing_ok=True)
        output_mp3.unlink(missing_ok=True)

        return (
            None,
            None,
            f"Generation failed: {type(error).__name__}: {error}"
        )


# ==========================================
# Mobile Responsive Design
# ==========================================

CSS = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
}

#main-title {
    text-align: center;
    padding: 24px 10px;
    border-radius: 18px;
    background: linear-gradient(120deg, #5654db, #863fba);
    color: white;
}

#main-title h1 {
    font-size: 32px;
    font-weight: 800;
}

.primary-btn {
    min-height: 52px !important;
    font-weight: bold !important;
}

@media(max-width: 600px) {
    .gradio-container {
        padding: 10px !important;
    }

    #main-title h1 {
        font-size: 25px;
    }

    .gradio-container button {
        min-height: 48px;
    }
}
"""


# ==========================================
# Gradio Interface
# ==========================================

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="blue",
    ),
    css=CSS,
    title=APP_NAME,
) as demo:

    gr.HTML("""
    <div id="main-title">
        <h1>🎙️ GPT VOICE AI</h1>
        <p>AI Voice Cloning & Multilingual Text-to-Speech</p>
        <small>Powered by VoxCPM2</small>
    </div>
    """)

    gr.Markdown(
        "### 🎤 Voice Cloning Studio\n"
        "Upload your own voice recording, enter text, "
        "and generate speech using your reference voice."
    )

    with gr.Row():

        with gr.Column():

            gr.Markdown("### 🎧 Reference Audio")

            reference_audio = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Upload or Record Your Voice",
            )

            gr.Markdown(
                "Recommended reference recording: "
                "5–30 seconds, clear speech, minimal background noise."
            )

            text_input = gr.Textbox(
                label="Text to Synthesize",
                placeholder="Enter your English text here...",
                lines=5,
                max_lines=10,
            )

            style_input = gr.Textbox(
                label="Voice Style (Optional)",
                placeholder="Example: slightly faster, cheerful tone",
            )

        with gr.Column():

            gr.Markdown("### 🎚️ Voice Settings")

            cfg_input = gr.Slider(
                minimum=0.5,
                maximum=3.0,
                value=2.0,
                step=0.1,
                label="CFG Scale",
            )

            steps_input = gr.Slider(
                minimum=4,
                maximum=30,
                value=10,
                step=1,
                label="Inference Steps",
            )

            normalize_input = gr.Checkbox(
                value=True,
                label="Normalize Text",
            )

            permission_input = gr.Checkbox(
                value=False,
                label="I own this voice or have permission to use it.",
            )

            generate_button = gr.Button(
                "🎙️ Clone Voice",
                variant="primary",
                elem_classes=["primary-btn"],
            )

    gr.Markdown("---")

    gr.Markdown("### 🎵 Generated Audio")

    audio_output = gr.Audio(
        label="Listen to Your Generated Voice",
        type="filepath",
    )

    download_output = gr.File(
        label="Download MP3 Audio",
    )

    status_output = gr.Textbox(
        label="Generation Status",
        interactive=False,
    )

    generate_button.click(
        fn=generate_voice,
        inputs=[
            text_input,
            reference_audio,
            style_input,
            cfg_input,
            steps_input,
            normalize_input,
            permission_input,
        ],
        outputs=[
            audio_output,
            download_output,
            status_output,
        ],
    )

    gr.Markdown("""
    ---

    **GPT VOICE AI**

    Powered by VoxCPM2 & Gradio.

    Use only your own voice or recordings you have permission to use.
    AI-generated audio should be identified as synthetic when shared.
    """)


# ==========================================
# Launch Application
# ==========================================

if __name__ == "__main__":

    demo.queue(default_concurrency_limit=1)

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "0") == "1",
    )
