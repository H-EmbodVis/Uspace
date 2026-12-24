"""Reject incompatible training variants before using partially loaded weights."""


def validate_checkpoint(config, source):
    if config.get("depth_head_type", "dpt") != "dpt":
        raise ValueError(f"{source}: only DPT checkpoints are supported")
    for key in ("moe_ffn", "llm_full", "lora_iso", "geo_slots", "geo_adapter", "vision_lora",
                "cam_vit_refine", "sem_group_steps", "feat_anchor", "geo_adapter_from"):
        if config.get(key) not in (False, None, 0, "off", ""):
            raise ValueError(f"{source}: unsupported checkpoint option {key!r}")
