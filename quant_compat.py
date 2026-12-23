import sys
import lerobot.policies.utils as U
import quantize_smolvla as Q

def rename_legacy_vision_model_keys(
    module, state_dict, prefix, *args
):
    for key in list(state_dict):
        if "vision_tower.vision_model." in key:
            new_key = key.replace(
                "vision_tower.vision_model.",
                "vision_tower."
            )
            state_dict[new_key] = state_dict.pop(key)

if not hasattr(U, "rename_legacy_vision_model_keys"):
    U.rename_legacy_vision_model_keys = (
        rename_legacy_vision_model_keys
    )

sys.modules["__main__"].X86Int8Linear = Q.X86Int8Linear
sys.modules["__main__"].Int8Embedding = Q.Int8Embedding

print("[Compat] Compatibility patch loaded", flush=True)
