PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.0, 0.0),            
    "gemini-3.5-flash-lite": (0.0, 0.0),
    "extractive-v1": (0.0, 0.0),               
    "example-paid-model": (1.00, 4.00),        
}


def cost_usd(model: str | None, tokens_in: int, tokens_out: int, prices=None):
    table = PRICES if prices is None else prices
    if not model or model not in table:
        return None
    p_in, p_out = table[model]
    return tokens_in / 1e6 * p_in + tokens_out / 1e6 * p_out