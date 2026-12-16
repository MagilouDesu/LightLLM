def get_maca_flash_attn():
    # 注册后端时跳过导入，仅在初始化 MetaX 后端时加载。
    try:
        import flash_attn
        import flash_attn_2_cuda
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"Failed to load MetaX FlashAttention ({exc}). Install the MetaX build of flash_attn "
            "that matches your MACA and PyTorch versions. It includes the flash_attn_2_cuda extension."
        ) from exc

    for name in ("flash_attn_varlen_func", "flash_attn_with_kvcache"):
        if not callable(getattr(flash_attn, name, None)):
            raise RuntimeError(f"MetaX FlashAttention requires flash_attn.{name}.")
    return flash_attn, flash_attn_2_cuda
