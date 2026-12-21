"""Use the original rollout runner with the optional read-only visual strategy.

Entrypoint globals resolve the two legacy checkpoint pickle class references.
No active visual correction is enabled by this script.
"""
from quantize_smolvla import Int8Embedding, X86Int8Linear  # checkpoint __main__ names
from correction.visual_strategy import VisualObserverStrategyConfig  # register strategy
from rollout_quant import main


if __name__ == "__main__":
    main()
