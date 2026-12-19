"""The prompts used for every set-up, so all set-ups ask exactly the same question."""

PROMPT = ('Read this receipt. Return ONLY a JSON object in this format: '
          '{"items": [{"name": "...", "price": "..."}], "total": "..."}. '
          'Copy names and numbers exactly as printed on the receipt. No other text.')

PROMPT_V2 = PROMPT + (' Rules: do not include the quantity in the item name; '
                      'copy item names exactly as printed, even if they are cut off or misspelled; '
                      'list only purchased items, not tax, service charge, discounts, subtotal or payment lines; '
                      'the price is the line total for that item.')


def messages_for(prompt):
    """The chat message for a vision-language model: an image placeholder, then the instruction."""
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
