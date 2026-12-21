import platform
import torch
import quantize_smolvla as Q

from quantize_smolvla import X86Int8Linear, Int8Embedding

print("CPU architecture:", platform.machine())
print("PyTorch version:", torch.__version__)

print("Loading W8A8 model...")

policy = Q.load_quantized_file("w8a8_uniform")

print("Model loaded successfully!")
print("Policy type:", type(policy))