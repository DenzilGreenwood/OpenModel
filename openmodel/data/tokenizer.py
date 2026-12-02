"""Public-only Byte-Level BPE tokenizer for OpenModel v1.0."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from openmodel.governance.sentinel import PolicyViolationError

SPECIAL_TOKENS: list[str] = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


class OpenModelTokenizer:
    """Wrapper around Hugging Face tokenizers enforcing <BOS>=1 anchoring."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_token_id = self._tok.token_to_id("<PAD>")
        self.bos_token_id = self._tok.token_to_id("<BOS>")
        self.eos_token_id = self._tok.token_to_id("<EOS>")
        self.unk_token_id = self._tok.token_to_id("<UNK>")
        if (
            self.pad_token_id != PAD_ID
            or self.bos_token_id != BOS_ID
            or self.eos_token_id != EOS_ID
            or self.unk_token_id != UNK_ID
        ):
            raise ValueError("Special token IDs must match PAD=0, BOS=1, EOS=2, UNK=3")

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def encode_with_bos(self, text: str, max_len: int | None = None) -> list[int]:
        ids = self.encode(text, add_bos=True, add_eos=False)
        if max_len is not None and len(ids) > max_len:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))

    @classmethod
    def load(cls, path: str | Path) -> OpenModelTokenizer:
        tok = Tokenizer.from_file(str(path))
        return cls(tok)


def train_public_tokenizer(
    texts_iter: Iterable[str],
    vocab_size: int = 16384,
    save_path: str | Path | None = None,
    domain: str = "public",
) -> OpenModelTokenizer:
    """Train a Byte-Level BPE tokenizer strictly on the 'public' domain corpus."""
    if domain != "public":
        raise PolicyViolationError(
            f"Tokenizer training is restricted to 'public' corpus to prevent vocab leakage; got domain={domain!r}"
        )

    tok = Tokenizer(BPE(unk_token="<UNK>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts_iter, trainer=trainer)

    wrapped = OpenModelTokenizer(tok)
    if save_path is not None:
        wrapped.save(save_path)
    return wrapped
