"""A tiny synthetic corpus so tests and `make smoke` run offline."""

import random

_WORDS = (
    "retrieval encoder decoder attention contrastive corpus benchmark annotation translation "
    "summarization parsing tokenizer alignment evaluation robustness inference sampling"
).split()


def page_texts(index: int, seed: int = 0) -> list[str]:
    """Raw per-page text imitating PDF extraction, with headers and a reference list."""
    rng = random.Random(f"{seed}:{index}")

    def prose(n: int) -> str:
        return "\n".join(" ".join(rng.choice(_WORDS) for _ in range(12)) for _ in range(n))

    head = f"Synthetic Workshop {2024 + index % 2}"
    return [
        f"{head}\nSynthetic Paper {index}\nAbstract\n{prose(12)}\n1 Introduction\n{prose(30)}\n1",
        f"{head}\n2 Method\n{prose(40)}\n2",
        f"{head}\n3 Results\n{prose(30)}\nReferences\nDoe, J. 2020. Unrelated reference.\n3",
    ]
