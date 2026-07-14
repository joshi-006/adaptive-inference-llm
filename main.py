# CLI version of Adaptive AI Study Assistant

from controller.strategy_selector import choose_strategy
from inference.baseline import generate_baseline
from inference.kv_cache import generate_kv_cache
from inference.quantized import generate_quantized
from inference.speculative import generate_speculative
from utils.text_formatter import format_response


def run_cli():
    print("\n[Adaptive AI Study Assistant - CLI Mode]")
    print("Type 'exit' to quit\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        # Choose strategy
        strategy = choose_strategy(user_input)

        # Run inference
        if strategy == "baseline":
            answer, latency = generate_baseline(user_input)

        elif strategy == "kv_cache":
            answer, latency = generate_kv_cache(user_input)

        elif strategy == "quantized":
            answer, latency = generate_quantized(user_input)

        else:
            answer, latency = generate_speculative(user_input)

        # Format response
        answer = format_response(answer)

        # Output
        print("\nAssistant:")
        print(answer)

        print(f"\n- Strategy: {strategy}")
        print(f"- Latency: {latency:.2f} ms\n")


if __name__ == "__main__":
    run_cli()