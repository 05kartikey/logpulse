"""LLM helpers: Groq + Gemini with automatic fallback. Keys come from .env."""
import os

from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL = "openai/gpt-oss-20b"
GEMINI_MODEL = "gemini-3.5-flash-lite"


def ask_groq(prompt: str, system: str = "You are a helpful assistant.") -> str:
    from groq import Groq

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


def ask_gemini(prompt: str, system: str = "You are a helpful assistant.") -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system),
    )
    return resp.text


PROVIDERS = {"groq": ask_groq, "gemini": ask_gemini}


def ask(prompt: str, system: str = "You are a helpful assistant.", prefer: str = "groq") -> str:
    """Call the preferred provider; fall back to the other if it fails."""
    order = [prefer] + [p for p in PROVIDERS if p != prefer]
    errors = []
    for name in order:
        try:
            return PROVIDERS[name](prompt, system)
        except Exception as e:  # noqa: BLE001 - hackathon: any failure triggers fallback
            errors.append(f"{name}: {e}")
    raise RuntimeError("All LLM providers failed:\n" + "\n".join(errors))


if __name__ == "__main__":
    print(ask("Say hello in five words."))
