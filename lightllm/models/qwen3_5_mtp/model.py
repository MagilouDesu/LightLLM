from typing import List

import torch

from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel
from lightllm.models.draft_registry import DraftModelRegistry
from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import Qwen35TransformerLayerInfer
from lightllm.models.qwen3_5_mtp.layer_weights.pre_and_post_layer_weight import Qwen3_5MTPPreAndPostLayerWeight
from lightllm.models.qwen3_5_mtp.layer_weights.transformer_layer_weight import Qwen3_5MTPTransformerLayerWeight
from lightllm.models.qwen3_5_mtp.layer_infer.pre_layer_infer import Qwen3_5MTPPreLayerInfer


@DraftModelRegistry(
    model_type=("qwen3_5", "qwen3_5_text", "sensenova_loop"),
    spec_modes=("vanilla_with_att", "eagle_with_att"),
)
class Qwen3_5MTPModel(Qwen3_5TpPartModel):
    pre_and_post_weight_class = Qwen3_5MTPPreAndPostLayerWeight
    pre_layer_infer_class = Qwen3_5MTPPreLayerInfer
    transformer_weight_class = Qwen3_5MTPTransformerLayerWeight
    transformer_layer_infer_class = Qwen35TransformerLayerInfer

    # MTP draft model: reuses the main model's req/mem managers and rope caches, and is
    # marked so the decode CUDA-graph / padding paths detect it (is_mtp_draft_model).
    is_mtp_draft_model = True

    def __init__(self, kvargs: dict):
        self.main_model: TpPartBaseModel = kvargs.pop("main_model")
        self.mtp_previous_draft_models: List[TpPartBaseModel] = kvargs.pop("mtp_previous_draft_models")
        super().__init__(kvargs)
        return

    def _init_custom(self):
        self._cos_cached = self.main_model._cos_cached
        self._sin_cached = self.main_model._sin_cached

        # 局部 token ID 占 16 位，各卡按全局词表大小统一选路。
        tp = self.tp_world_size_
        self._draft_argmax = None
        if (
            self.platform_backend.name == "maca"
            and self.args.mtp_mode == "eagle_with_att"
            and not self.args.enable_tpsp_mix_mode
            and tp > 1
            and tp <= self.pre_post_weight.lm_head_weight_.vocab_size <= tp * 65536
        ):
            from .layer_infer.maca_draft_argmax import draft_argmax

            self._draft_argmax = draft_argmax
        return

    def _init_req_manager(self):
        self.req_manager = self.main_model.req_manager
        return

    def _init_mem_manager(self):
        self.mem_manager = self.main_model.mem_manager
        return

    def _init_config(self):
        super()._init_config()
        # MTP draft model: reuses the main model's config, but overrides the following:
        # 因为 qwen3.5 的 mtp 和 main 是存储在一起的，所以需要进行修复。
        self.config["full_attention_interval"] = 1
        self.config["num_hidden_layers"] = 1
        self.config["n_layer"] = 1
        return

    def _init_some_value(self):
        super()._init_some_value()
        self.layers_num = 1
        return

    def _init_weights(self, start_layer_index=None):
        assert start_layer_index is None
        mtp_index = len(self.mtp_previous_draft_models)
        self.pre_post_weight = self.pre_and_post_weight_class(
            self.data_type, network_config=self.config, quant_cfg=self.quant_cfg
        )
        self.trans_layers_weight = [
            self.transformer_weight_class(
                i,
                self.data_type,
                network_config=self.config,
                quant_cfg=self.quant_cfg,
            )
            for i in range(mtp_index, mtp_index + self.config["n_layer"])
        ]
        # Shared with the main Qwen3.5 model (mtp_use_dedicated_embeddings: false).
        self.pre_post_weight.wte_weight_ = self.main_model.pre_post_weight.wte_weight_
        self.pre_post_weight.lm_head_weight_ = self.main_model.pre_post_weight.lm_head_weight_
        self.pre_post_weight.main_norm_weight_ = self.main_model.pre_post_weight.final_norm_weight_
        return

    def _init_infer_layer(self, start_layer_index=None):
        assert start_layer_index is None
        total_pre_layers_num = len(self.main_model.layers_infer)
        total_pre_layers_num += sum(
            [len(previous_model.layers_infer) for previous_model in self.mtp_previous_draft_models]
        )
        super()._init_infer_layer(start_layer_index=total_pre_layers_num)
        return

    @torch.no_grad()
    def prefill_eagle_kv(self, model_input: ModelInput) -> None:
        if (
            self.platform_backend.name != "maca"
            or self.args.enable_tpsp_mix_mode
            or self.prefill_graph is not None
            or self.args.dp > 1
        ):
            self.forward(model_input)
            return

        # 主模型已写好共享槽位表，单层 EAGLE 只需填充草稿 KV。
        state = self._create_inferstate(model_input)
        state.init_some_extra_state(self)
        hidden = self.pre_infer.context_forward(state.input_ids, state, self.pre_post_weight)
        layer, weight = self.layers_infer[0], self.trans_layers_weight[0]
        normalized = layer._att_norm(hidden, state, weight)
        _, kv = layer._get_qkv(normalized, state, weight)
        layer._post_cache_kv(kv, state, weight)

    def _decode_output(self, last_input_embs, infer_state):
        # 动态验证还需要完整词表计算概率。
        if self._draft_argmax is None or self.args.mtp_dynamic_verify or last_input_embs.dtype != torch.bfloat16:
            return super()._decode_output(last_input_embs, infer_state)

        comm = infer_state.dist_group.pynccl_reduce
        if comm is None:
            return super()._decode_output(last_input_embs, infer_state)

        tail = infer_state.draft_tail_rows
        rows = last_input_embs.shape[0]
        head = self.pre_post_weight.lm_head_weight_
        hidden = self.post_infer._norm(last_input_embs, infer_state, self.pre_post_weight)
        if tail is not None:
            # 尾行按当前验证组宽度补齐。
            requests = tail.numel()
            pad = -requests % infer_state.decode_query_group_size
            hidden = hidden.index_select(0, torch.nn.functional.pad(tail, (0, pad)) if pad else tail)
        local = head(input=hidden.t(), alloc_func=self.post_infer.alloc_tensor)
        ids = self._draft_argmax(local, head.tp_vocab_start_id, comm)
        if tail is not None:
            ids = ids.new_full((rows,), -1).index_copy_(0, tail, ids[:requests])

        infer_state.hidden_collector.add_final_hidden(last_input_embs)
        collector = infer_state.hidden_collector.finish_output(infer_state=infer_state)
        collector.draft_token_ids = ids
        # 保留原始行数，便于图回放后去除填充。
        return ModelOutput(logits=last_input_embs.new_empty((rows, 1)), mtp_collector=collector)
