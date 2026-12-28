import torch

from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager
from lightllm.distributed.communication_op import dist_group_manager
from lightllm.models.draft_registry import DraftModelRegistry
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.utils.config_utils import QWEN4_MODEL_TYPES
from lightllm.utils.device_utils import is_corex
from .layer_infer.pre_layer_infer import Qwen4MoeMTPPreLayerInfer
from .layer_weights.pre_and_post_layer_weight import Qwen4MoeMTPPreAndPostLayerWeight
from .layer_weights.transformer_layer_weight import Qwen4MoeMTPTransformerLayerWeight


@DraftModelRegistry(QWEN4_MODEL_TYPES, "eagle_with_att")
class Qwen4MoeMTPModel(Qwen4MoeTpPartModel):
    pre_and_post_weight_class = Qwen4MoeMTPPreAndPostLayerWeight
    transformer_weight_class = Qwen4MoeMTPTransformerLayerWeight
    pre_layer_infer_class = Qwen4MoeMTPPreLayerInfer
    is_mtp_draft_model = True

    def __init__(self, kvargs):
        self.main_model = kvargs.pop("main_model")
        self.mtp_previous_draft_models = kvargs.pop("mtp_previous_draft_models")
        super().__init__(kvargs)

    def _init_custom(self):
        self._cos_cached = self.main_model._cos_cached
        self._sin_cached = self.main_model._sin_cached

    def _init_config(self):
        super()._init_config()
        self.config.update(
            full_attention_interval=1, num_hidden_layers=1, n_layer=1, ple_layer_ids=[], layer_types=["full_attention"]
        )

    def _init_req_manager(self):
        self.req_manager = self.main_model.req_manager

    def _init_mem_manager(self):
        self.mem_manager = self.main_model.mem_manager

    def _filter_hf_weight_keys(self, keys):
        return [name for name in keys if name.startswith("mtp.")]

    def _verify_params(self):
        super()._verify_params()
        assert not self.mtp_previous_draft_models, "Qwen4-MoE MTP uses one recurrent predictor"

    def _init_weights(self):
        self.pre_post_weight = self.pre_and_post_weight_class(self.data_type, self.config)
        self.pre_post_weight.wte_weight_ = self.main_model.pre_post_weight.wte_weight_
        self.pre_post_weight.lm_head_weight_ = self.main_model.pre_post_weight.lm_head_weight_
        self.trans_layers_weight = [self.transformer_weight_class(0, self.data_type, self.config, self.quant_cfg)]

    def _init_infer_layer(self):
        super()._init_infer_layer(start_layer_index=len(self.main_model.layers_infer))
        if self.post_infer.keep_decode_logits_sharded:
            self.sharded_draft_argmax = self._sharded_draft_argmax

    def _sharded_draft_argmax(self, output: ModelOutput) -> torch.Tensor:
        from lightllm.platform.sampling.corex import sharded_greedy_sample

        ids, _ = sharded_greedy_sample(
            output.logits, self.tp_world_size_, dist_group_manager.get_group(0), return_logprobs=False
        )
        return ids

    def _init_cudagraph(self):
        # EAGLE 首次前向会写入主模型的全部验证行。后续每次前向每个请求只有一行，
        # 因此可以使用更小的计算图。
        if is_corex() and not self.args.mtp_dynamic_verify:
            self.graph_max_batch_size = self.main_model.graph_max_batch_size
        super()._init_cudagraph()

    @torch.no_grad()
    def prefill_draft_kv(self, model_input: ModelInput) -> None:
        # 主模型已填好共享的请求到 KV 缓存槽位的映射表。
        # 草稿模型只有一层注意力，预填充时写入 KV 缓存即可，无需计算注意力输出。
        if model_input.input_ids.numel() == 0 or not is_corex():
            return super().prefill_draft_kv(model_input)
        model_input.to_device(self.target_device)
        state = self._create_inferstate(model_input)
        state.init_some_extra_state(self, kv_only=True)
        residual = self.pre_infer.context_forward(state.input_ids, state, self.pre_post_weight)
        layer, weight = self.layers_infer[0], self.trans_layers_weight[0]
        g_cache_manager.cache_env_in()
        try:
            hidden = layer._hc_attn_in(residual, state, weight, need_gates=False)
            if self.qsa_states:
                layer._prepare_qsa(hidden, state, weight)
            else:
                _, kv = layer._get_qkv(hidden, state, weight)
                layer._post_cache_kv(kv, state, weight)
        finally:
            g_cache_manager.cache_env_out()

    def _gen_special_model_input(self, token_num):
        return {
            "mtp_draft_input_hiddens": torch.randn(
                token_num,
                self.config["hidden_size"] * self.config["hc_count"],
                dtype=self.data_type,
                device=self.target_device,
            )
        }
