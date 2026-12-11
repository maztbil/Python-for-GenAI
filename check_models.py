import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI, omit


def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key.startswith("sk-cs4-"):
        raise SystemExit("Isi OPENAI_API_KEY dengan kunci LLMSRelay di .env.")

    try:
        with OpenAI(
            api_key=api_key,
            base_url="https://api.llmsrelay.com/v1",
            timeout=15.0,
            max_retries=0,
        ) as client:
            models = client.models.list(extra_headers={"x-api-key": api_key, "Authorization": omit})
            model_ids = [model.id for model in models]
    except APIConnectionError:
        raise SystemExit("Tidak dapat terhubung ke LLMSRelay.") from None
    except APIStatusError as exc:
        raise SystemExit(f"LLMSRelay mengembalikan HTTP {exc.status_code}.") from None

    print("Available Models:")
    print("-" * 40)
    for model_id in model_ids:
        print(model_id)


if __name__ == "__main__":
    main()
