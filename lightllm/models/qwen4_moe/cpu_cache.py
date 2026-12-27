from lightllm.utils.envs_utils import get_page_size


def extra_page_bytes(model, linear, args):
    # PLE、Engram 和 QSA 在 TP 进程间相同，每个 CPU 页只保存一份。
    tokens = args.cpu_cache_token_page_size
    item = linear.full_att_dtype.itemsize
    size = 0
    ple_layers = len(set(model.get("ple_layer_ids", ())))
    if ple_layers:
        depth = (model["ple_conv_kernel_size"] - 1) * model["ngram_size"] + args.mtp_step + 1
        size += ple_layers * depth * model["hidden_size"] * model["hc_count"] * item
        size += tokens * 8  # Engram 按 KV 槽位保存 int64 token ID。
    if args.max_req_total_len > model["indexer_budget"]:
        layers = linear.get_full_att_kv_layer_num_with_draft_model()
        ratio = model["indexer_compress_ratio"]
        stride = ratio if get_page_size() % ratio == 0 else 1
        dim = model["indexer_head_dim"]
        size += layers * (tokens // stride) * dim * item
        if args.linear_att_hash_page_size % ratio:
            rope = model.get("rope_scaling") or model["rope_parameters"]
            rotary = int(model["head_dim"] * rope["partial_rotary_factor"])
            size += layers * (ratio + args.mtp_step + 1) * (dim + 2 * rotary) * item
    return size
