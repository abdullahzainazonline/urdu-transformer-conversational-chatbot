"""Interactive terminal REPL for the Urdu Transformer Chatbot."""

import argparse
import sys

from src.inference.engine import ChatbotEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive CLI for the Urdu Transformer Chatbot"
    )
    parser.add_argument(
        "--strategy",
        choices=["beam", "greedy", "nucleus"],
        default="beam",
        help="Decoding strategy (default: beam)",
    )
    parser.add_argument("--beam-width", type=int, default=5, help="Beam width for beam search")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus top-p threshold")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    print("Loading Urdu Transformer Chatbot...")
    engine = ChatbotEngine.from_pretrained()
    print(f"Ready on {engine.device} (strategy={args.strategy}). Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You (آپ): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAllah Hafiz!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Allah Hafiz!")
            break

        reply = engine.generate(
            user_input,
            strategy=args.strategy,
            beam_width=args.beam_width,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        print(f"Bot (بوٹ): {reply}\n")


if __name__ == "__main__":
    main()
