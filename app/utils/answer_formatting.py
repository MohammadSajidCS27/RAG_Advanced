import re


# Only use SAFE Unicode subscripts (digits only) - letters cause square boxes in PDF
_SUBSCRIPT_MAP = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
    "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
}

# Superscripts - only digits (letters often render as boxes)
_SUPERSCRIPT_MAP = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
}

_SYMBOL_MAP = {
    "\\alpha": "α",
    "\\beta": "β",
    "\\gamma": "γ",
    "\\delta": "δ",
    "\\epsilon": "ε",
    "\\varepsilon": "ε",
    "\\zeta": "ζ",
    "\\eta": "η",
    "\\theta": "θ",
    "\\vartheta": "ϑ",
    "\\iota": "ι",
    "\\kappa": "κ",
    "\\lambda": "λ",
    "\\mu": "μ",
    "\\nu": "ν",
    "\\xi": "ξ",
    "\\pi": "π",
    "\\varpi": "ϖ",
    "\\rho": "ρ",
    "\\sigma": "σ",
    "\\tau": "τ",
    "\\upsilon": "υ",
    "\\phi": "φ",
    "\\varphi": "φ",
    "\\chi": "χ",
    "\\psi": "ψ",
    "\\omega": "ω",
    "\\Gamma": "Γ",
    "\\Delta": "Δ",
    "\\Theta": "Θ",
    "\\Lambda": "Λ",
    "\\Xi": "Ξ",
    "\\Pi": "Π",
    "\\Sigma": "Σ",
    "\\Phi": "Φ",
    "\\Psi": "Ψ",
    "\\Omega": "Ω",
    "\\pm": "±",
    "\\mp": "∓",
    "\\times": "×",
    "\\cdot": "·",
    "\\div": "÷",
    "\\neq": "≠",
    "\\leq": "≤",
    "\\geq": "≥",
    "\\approx": "≈",
    "\\sim": "∼",
    "\\propto": "∝",
    "\\infty": "∞",
    "\\partial": "∂",
    "\\nabla": "∇",
    "\\sum": "∑",
    "\\prod": "∏",
    "\\int": "∫",
    "\\sqrt": "√",
    "\\degree": "°",
    "\\circ": "∘",
    "\\rightarrow": "→",
    "\\leftarrow": "←",
    "\\Rightarrow": "⇒",
    "\\Leftarrow": "⇐",
    "\\leftrightarrow": "↔",
    "\\to": "→",
}


def _replace_symbols(text: str) -> str:
    for latex, symbol in _SYMBOL_MAP.items():
        text = text.replace(latex, symbol)
    return text


def _clean_group(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"\\text\{([^{}]+)\}", r"\1", cleaned)
    return _replace_symbols(cleaned)


def _replace_fraction(match: re.Match[str]) -> str:
    numerator = _clean_group(match.group(1))
    denominator = _clean_group(match.group(2))
    if re.search(r"[+\-*/ ]", numerator):
        numerator = f"({numerator})"
    if re.search(r"[+\-*/ ]", denominator):
        denominator = f"({denominator})"
    # Format as: (numerator) / (denominator) - simple slash format
    return f"{numerator}/{denominator}"


def _convert_power_to_superscript(text: str) -> str:
    """Convert x^(n) to x with superscript exponent."""
    
    def convert_simple_power(match: re.Match[str]) -> str:
        base = match.group(1)
        exponent = match.group(2)
        
        # Only convert simple numeric exponents (single digit or simple expressions)
        # Skip fractions and complex expressions
        if "/" in exponent or "+" in exponent or len(exponent) > 3:
            return f"{base}^({exponent})"
        
        # Convert each digit to superscript
        result = base
        for char in exponent:
            if char in _SUPERSCRIPT_MAP:
                result += _SUPERSCRIPT_MAP[char]
            elif char in "()":
                # Skip parentheses
                continue
            else:
                result += char
        return result
    
    # Convert x^(2) -> x²,  x^(3) -> x³, etc.
    text = re.sub(r"([A-Za-z0-9)\]])\^\(([0-9]+)\)", convert_simple_power, text)
    # Also handle x^2 format
    text = re.sub(r"([A-Za-z0-9)\]])\^([0-9])", 
                  lambda m: m.group(1) + _SUPERSCRIPT_MAP.get(m.group(2), m.group(2)), text)
    
    return text


def _convert_subscript(match: re.Match[str]) -> str:
    """Convert _{digits} to subscript Unicode characters. Letters are skipped to avoid square boxes."""
    content = match.group(1)
    # Only convert digits - letters cause rendering issues
    result = ""
    for char in content:
        result += _SUBSCRIPT_MAP.get(char, char)
    return result


def _convert_superscript(match: re.Match[str]) -> str:
    """Convert ^{text} or ^text to superscript Unicode characters (fallback format)."""
    content = match.group(1)
    # For now, keep the caret format for complex expressions
    # This prevents breaking scientific notation
    return f"^{content}"


def _replace_power(base: str, exponent: str) -> str:
    cleaned_exponent = _clean_group(exponent)
    return f"{base}^({cleaned_exponent})"


def _replace_braced_power(match: re.Match[str]) -> str:
    return _replace_power(match.group(1), match.group(2))


def _replace_simple_power(match: re.Match[str]) -> str:
    return _replace_power(match.group(1), match.group(2))


def format_answer_text(text: str) -> str:
    formatted = text.replace("\r\n", "\n").strip()

    # Normalize odd whitespace/encoding artifacts that sometimes appear in model output.
    formatted = formatted.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2009", " ").replace("\ufeff", " ")
    formatted = formatted.replace("202f", " ").replace("2009", " ").replace("00a0", " ")
    
    # Step 0: Remove LaTeX equation tags and labels (these cause "tag{...}" to appear)
    formatted = re.sub(r"\\tag\{[^}]+\}", "", formatted)
    formatted = re.sub(r"\\label\{[^}]+\}", "", formatted)
    formatted = re.sub(r"\\eqref\{[^}]+\}", "", formatted)
    formatted = re.sub(r"\\ref\{[^}]+\}", "", formatted)
    
    # Step 1: Handle fractions - both \frac and frac variants
    formatted = re.sub(r"\\frac\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", _replace_fraction, formatted)
    formatted = re.sub(r"frac\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", _replace_fraction, formatted)
    
    # Step 2: Convert subscripts - only digits to avoid square boxes
    # Handle _{digit} format
    formatted = re.sub(r"_\{([0-9]+)\}", lambda m: "".join(_SUBSCRIPT_MAP.get(d, d) for d in m.group(1)), formatted)
    # Handle single digit subscripts like _0, _1
    formatted = re.sub(r"_([0-9])", lambda m: _SUBSCRIPT_MAP.get(m.group(1), m.group(1)), formatted)
    # Convert other subscripts to plain text (don't convert letters)
    formatted = re.sub(r"_\{([^}]+)\}", r"_{\1}", formatted)  # Keep as-is for non-digits
    
    # Step 3: Handle powers/superscripts
    formatted = re.sub(r"([A-Za-z0-9)\]])\^\{([^{}]+)\}", _replace_braced_power, formatted)
    formatted = re.sub(r"([A-Za-z0-9)\]])\^([A-Za-z0-9+\-=]+)", _replace_simple_power, formatted)
    
    # Step 4: Convert simple digit powers to Unicode superscripts
    formatted = _convert_power_to_superscript(formatted)
    
    # Step 5: Clean up text commands
    formatted = re.sub(r"\\text\{([^{}]+)\}", r"\1", formatted)
    formatted = re.sub(r"\\rm\{([^{}]+)\}", r"\1", formatted)
    formatted = re.sub(r"\\mathbf\{([^{}]+)\}", r"\1", formatted)
    formatted = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", formatted)
    
    # Step 6: Replace LaTeX symbols (Greek letters, operators, etc.)
    formatted = _replace_symbols(formatted)
    
    # Step 7: Remove remaining LaTeX commands
    formatted = re.sub(r"\\[A-Za-z]+\{[^}]*\}", "", formatted)  # Remove commands with args
    formatted = re.sub(r"\\[A-Za-z]+", "", formatted)  # Remove standalone commands
    
    # Step 8: Clean up LaTeX spacing and control sequences
    formatted = re.sub(r"\\[!,;:\\/|`'\"=\-~^_]", "", formatted)
    formatted = re.sub(r"\\[\(\)\[\]]", "", formatted)
    formatted = re.sub(r"\\(?=[^A-Za-z0-9{}\[\]()\\])", "", formatted)
    
    # Step 9: Remove remaining braces and clean up
    formatted = re.sub(r"\{([^}]*)\}", r"\1", formatted)  # Remove all remaining braces
    
    # Step 10: Clean up excessive whitespace and newlines
    formatted = re.sub(r" +", " ", formatted)  # Collapse multiple spaces
    formatted = re.sub(r"\n{3,}", "\n\n", formatted)  # Collapse excessive newlines
    formatted = re.sub(r"\s*×\s*", " × ", formatted)
    formatted = re.sub(r"\s+/\s+", "/", formatted)
    formatted = re.sub(r"\s+([,.;:])", r"\1", formatted)
    formatted = re.sub(r"([,;:])(?=\S)", r"\1 ", formatted)
    
    return formatted