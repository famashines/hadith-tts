# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub",
#     "ipykernel",
#     "nbclient",
#     "numpy",
#     "onnx",
#     "onnxruntime",
#     "pyarrow",
#     "soundfile",
#     "tiny-voca @ git+https://github.com/n4ze3m/tiny-voca@8ecb8f250ef9a7fea00a885662b80053e9de81ed",
#     "torch==2.6.0",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu124" }
#
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# explicit = true
# ///
import notebook

notebook.run()
