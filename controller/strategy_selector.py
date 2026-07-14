def choose_strategy(user_input, memory_limit=800):
    """
    Select best inference strategy based on input characteristics
    """

    prompt_length = len(user_input)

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