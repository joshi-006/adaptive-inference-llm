def choose_strategy(user_input, memory_limit=800, has_gemini_api_key=False):
    """
    Select best inference strategy based on input characteristics
    """

    prompt_length = len(user_input)
    user_input_lower = user_input.lower()

    # Define complex factual question triggers
    complex_triggers = [
        "explain", "what is", "how does", "who is", "who was", 
        "difference between", "describe", "write a", "compare", 
        "why is", "why does", "role of"
    ]

    # 🔥 Rule 0: Gemini API Cloud Offloading
    if has_gemini_api_key:
        if any(trigger in user_input_lower for trigger in complex_triggers):
            return "gemini"
        if memory_limit < 400:
            return "gemini"

    # 🔥 Rule 1: Long queries → KV Cache
    if prompt_length > 150:
        return "kv_cache"

    # 🔥 Rule 2: Medium queries → Speculative (fast)
    elif 50 < prompt_length <= 150:
        return "speculative"

    # 🔥 Rule 3: Very low memory → Quantized
    elif memory_limit < 400:
        return "quantized"

    # 🔥 Rule 4: Short/simple queries → Baseline
    else:
        return "baseline"