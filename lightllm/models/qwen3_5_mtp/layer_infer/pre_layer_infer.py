import torch

from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward
from lightllm.models.qwen3_vl.layer_infer.pre_layer_infer import Qwen3VLMultimodalPreLayerInfer
from lightllm.models.qwen3_5_mtp.layer_weights.pre_and_post_layer_weight import Qwen3_5MTPPreAndPostLayerWeight
from lightllm.models.llama.infer_struct import LlamaInferStateInfo


class Qwen3_5MTPPreLayerInfer(Qwen3VLMultimodalPreLayerInfer):
    def __init__(self, network_config):
        super().__init__(network_config)
        self.eps_ = network_config["rms_norm_eps"]
        self.hidden_size = network_config["hidden_size"]
        return

    def _mtp_fuse(
        self,
        input_embdings: torch.Tensor,
        infer_state: LlamaInferStateInfo,
        layer_weight: Qwen3_5MTPPreAndPostLayerWeight,
    ) -> torch.Tensor:
        tgt_embdings = infer_state.mtp_draft_input_hiddens
        expected_shape = (input_embdings.shape[0], self.hidden_size)
        assert input_embdings.shape == tgt_embdings.shape == expected_shape, (
            f"Expected MTP inputs of shape {expected_shape}, got {input_embdings.shape} and {tgt_embdings.shape}"
        )

        layer_weight.main_norm_weight_(input=tgt_embdings, eps=self.eps_, out=tgt_embdings)
        if self.platform_backend.name == "maca" and input_embdings.dtype == tgt_embdings.dtype:
            # 归一化算子支持行步长，可直接写入投影输入的两半。
            cat_embdings = input_embdings.new_empty((input_embdings.shape[0], 2 * self.hidden_size))
            left, right = cat_embdings.chunk(2, dim=-1)
            rmsnorm_forward(input_embdings, layer_weight.enorm_weight_.weight, self.eps_, out=left)
            rmsnorm_forward(tgt_embdings, layer_weight.hnorm_weight_.weight, self.eps_, out=right)
        else:
            layer_weight.enorm_weight_(input=input_embdings, eps=self.eps_, out=input_embdings)
            layer_weight.hnorm_weight_(input=tgt_embdings, eps=self.eps_, out=tgt_embdings)
            cat_embdings = torch.cat((input_embdings, tgt_embdings), dim=-1)

        return layer_weight.eh_proj_weight_.mm(cat_embdings)

    def context_forward(
        self, input_ids, infer_state: LlamaInferStateInfo, layer_weight: Qwen3_5MTPPreAndPostLayerWeight
    ):
        input_embdings = super().context_forward(input_ids, infer_state, layer_weight)
        return self._mtp_fuse(input_embdings, infer_state, layer_weight)

    def token_forward(self, input_ids, infer_state: LlamaInferStateInfo, layer_weight: Qwen3_5MTPPreAndPostLayerWeight):
        input_embdings = super().token_forward(input_ids, infer_state, layer_weight)
        return self._mtp_fuse(input_embdings, infer_state, layer_weight)
