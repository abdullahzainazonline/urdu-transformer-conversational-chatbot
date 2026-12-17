"""Interactive Gradio web interface for the Urdu Transformer Chatbot."""

import gradio as gr

from src.inference.engine import ChatbotEngine


CUSTOM_CSS = """
.rtl-box textarea, .rtl-box input {
    direction: rtl;
    text-align: right;
    font-size: 1.1rem;
}
"""


def build_gradio_interface(engine: ChatbotEngine) -> gr.Blocks:
    """Create a Gradio Blocks interface with RTL support and decoding controls."""
    with gr.Blocks(title="Urdu Transformer Chatbot", css=CUSTOM_CSS) as demo:
        gr.Markdown(
            "# 💬 Urdu Transformer Conversational Chatbot\n"
            "Interactive interface powered by a PyTorch Transformer Encoder-Decoder built from scratch."
        )

        with gr.Row():
            with gr.Column(scale=3):
                user_input = gr.Textbox(
                    label="Urdu Input (اردو پیغام)",
                    placeholder="یہاں اردو میں لکھیں...",
                    lines=2,
                    elem_classes=["rtl-box"],
                )
                output_box = gr.Textbox(
                    label="Chatbot Response (جواب)",
                    lines=3,
                    interactive=False,
                    elem_classes=["rtl-box"],
                )
            with gr.Column(scale=1):
                strategy = gr.Radio(
                    choices=["beam", "nucleus", "greedy"],
                    value="beam",
                    label="Decoding Strategy",
                )
                beam_width = gr.Slider(2, 10, value=5, step=1, label="Beam Width")
                temperature = gr.Slider(0.2, 1.5, value=0.8, step=0.1, label="Temperature")
                top_p = gr.Slider(0.5, 1.0, value=0.9, step=0.05, label="Top-p (Nucleus)")
                submit_btn = gr.Button("Generate Response", variant="primary")

        gr.Examples(
            examples=[
                ["آپ کا نام کیا ہے؟", "beam", 5, 0.8, 0.9],
                ["اس سے ہم کیا نتیجہ اخذ کر ٭ ٭", "greedy", 5, 0.8, 0.9],
                ["آج موسم کیسا ہے؟", "nucleus", 5, 0.8, 0.9],
            ],
            inputs=[user_input, strategy, beam_width, temperature, top_p],
        )

        submit_btn.click(
            fn=lambda txt, strat, bw, temp, tp: engine.generate(
                txt, strategy=strat, beam_width=int(bw), temperature=temp, top_p=tp
            ),
            inputs=[user_input, strategy, beam_width, temperature, top_p],
            outputs=output_box,
        )

    return demo


def launch_gradio(share: bool = False) -> None:
    """Load the pretrained engine and launch the Gradio server."""
    engine = ChatbotEngine.from_pretrained()
    demo = build_gradio_interface(engine)
    demo.launch(share=share)


if __name__ == "__main__":
    launch_gradio()
