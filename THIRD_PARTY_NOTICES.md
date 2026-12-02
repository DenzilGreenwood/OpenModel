# Third-Party Notices — OpenModel v1.0

OpenModel relies on third-party open-source libraries and public research datasets. Each remains governed strictly by its own original license; neither OpenModel's BUSL-1.1 core license nor CognitiveInsight's documentation notices alter upstream terms.

## Software Dependencies

| Package | Upstream Purpose | Typical Upstream License | Source |
| --- | --- | --- | --- |
| `torch` | Tensor computation, autograd, `torch.export` | BSD-3-Clause | https://github.com/pytorch/pytorch |
| `safetensors` | Safe per-compartment tensor checkpoint I/O | Apache-2.0 | https://github.com/huggingface/safetensors |
| `datasets` | Hugging Face Parquet streaming & loading | Apache-2.0 | https://github.com/huggingface/datasets |
| `tokenizers` | Fast public-only BPE tokenizer training | Apache-2.0 | https://github.com/huggingface/tokenizers |
| `numpy` | Numerical utilities & byte-view serialization | BSD-3-Clause | https://numpy.org |
| `pytest` | Verification & regression test runner | MIT | https://pytest.org |
| `python-docx` | Optional Word (`.docx`) manuscript exporter | MIT | https://python-docx.readthedocs.io |

## Third-Party Datasets Referenced by Ingestion Scripts

Datasets are **not** bundled inside this repository; when users run `--source hf`, datasets are streamed/cached directly from Hugging Face under their respective terms:

| Compartment | Dataset ID | Subset / Config | Upstream Reference |
| --- | --- | --- | --- |
| `public` | `HuggingFaceFW/fineweb-edu` | `sample-10BT` | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu |
| `medical` | `lavita/medical-qa-datasets` | `all-processed` | https://huggingface.co/datasets/lavita/medical-qa-datasets |
| `financial` | `gbharti/finance-alpaca` | default | https://huggingface.co/datasets/gbharti/finance-alpaca |
| `legal` | `coastalcph/lex_glue` | `ledgar` | https://huggingface.co/datasets/coastalcph/lex_glue |

Users are solely responsible for reviewing and complying with dataset-specific terms before downloading or redistributing data.
