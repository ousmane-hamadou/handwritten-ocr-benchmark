import torch
from PIL import Image
from transformers import AutoProcessor, GlmOcrForConditionalGeneration

# Identifiant Hugging Face du modele.
MODEL_ID = "zai-org/GLM-OCR"
PROMPT = "Text Recognition:"


def load_model() -> object:
    """Charge le processeur et le modele ; retourne un bundle d'inference."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = GlmOcrForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
    )
    model = model.to(device)
    model.eval()
    return {"processor": processor, "model": model, "device": device}


def predict(model: object, image: Image.Image) -> str:
    """Retourne le texte integral d'une page (lignes separees par '\\n')."""
    processor = model["processor"]

    # Gabarit de conversation : une image + le prompt documentaire.
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": image},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model["device"])

    # Generation
    output = model["model"].generate(**inputs, max_new_tokens=2048)

    # On ne decode que les jetons nouvellement generes (hors prompt).
    new_tokens = output[0][inputs["input_ids"].shape[-1]:]
    text = processor.decode(new_tokens, skip_special_tokens=True)
    return text.strip()


if __name__ == "__main__":
    import sys

    m = load_model()
    img = Image.open(sys.argv[1]).convert("RGB")
    print(predict(m, img))
