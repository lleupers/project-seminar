import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "Du übersetzt Glossen der Deutschen Gebärdensprache in natürliche, "
    "grammatikalisch korrekte deutsche Sätze. Glossen sind großgeschriebene "
    "Grundformen ohne Artikel und Beugung. Einzelne Glossen können durch "
    "Erkennungsfehler falsch sein oder fehlen. Antworte ausschließlich mit dem "
    "übersetzten Satz, ohne Erklärung. Bilde immer einen vollständigen Satz."
)

FEW_SHOT_EXAMPLES = [
    (["MORGEN", "REGEN", "NORD"], "Morgen regnet es im Norden."),
    # ...
]


class GlossTranslator:
    """Translates a sequence of DGS glosses into a German sentence using a local LLM."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B-Instruct-2507",
        device: str | None = None,
        max_new_tokens: int = 64,
    ):
        """Loads tokenizer and model once.

        Args:
            model_name: Hugging Face model id.
            device: "cuda" or "cpu". If None, uses CUDA when available.
            max_new_tokens: Upper bound on the length of the generated sentence.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto")
        self.model.to(self.device)
        self.model.eval()  # inference only, no dropout etc.

    def _build_messages(self, glosses: list[str]) -> list[dict]:
        """Builds the chat prompt: system instruction, few-shot pairs, current glosses.

        Args:
            glosses: List of glosses as strings to translate.
        Returns:
            list[dict]:
                List of a fake dialogue so the model knows all relevant information
        """
        messages = []
        messages.append({"role": "system", "content": SYSTEM_PROMPT})

        for ex_glosses, ex_sentence in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content" : " ".join(ex_glosses)})
            messages.append({"role": "assistant", "content" : ex_sentence})

        messages.append({"role": "user", "content": " ".join(glosses)})
        return messages

    def translate(self, glosses: list[str]) -> str:
        """Translates a sequence of DGS glosses into a German sentence.

        Builds a few-shot chat prompt, runs on the local LLM and returns only the newly generated text.

        Args:
            glosses: Recognized glosses for the current input, in order

        Returns:
            The generated German sentence. Returns an empty string if `glosses` is empty.
        """

        if not glosses:
            return ""

        messages = self._build_messages(glosses)

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        prompt_length = inputs["input_ids"].shape[1]
        new_tokens = output_ids[0, prompt_length:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


if __name__ == "__main__":
    translator = GlossTranslator()
    # print(translator.device, next(translator.model.parameters()).device)
    print(translator.translate(["HEUTE", "SONNE", "SUED"]))