import os

from transformers import PreTrainedTokenizerBase

from lightllm.utils.envs_utils import get_env_start_args


class Qwen4MoeTokenizer:
    """适配检查点自带的分词器，支持文本和视觉请求。"""

    def __init__(self, tokenizer, model_path: str, model_cfg: dict):
        self.tokenizer = tokenizer
        self._vision_tokenizer = None
        disable_vision = "LIGHTLLM_START_ARGS" in os.environ and get_env_start_args().get("disable_vision", False)
        if model_cfg.get("vision_config") is not None and not disable_vision:
            from lightllm.models.qwen2_vl.model import QWen2VLTokenizer
            from lightllm.models.qwen2_vl.vision_process import Qwen2VLImageProcessor

            # from_pretrained 记录日志时会尝试序列化处理器的插值方式枚举值。
            processor_config, overrides = Qwen2VLImageProcessor.get_image_processor_dict(model_path)
            processor_config.update(overrides)
            self._vision_tokenizer = QWen2VLTokenizer(
                tokenizer=tokenizer,
                image_processor=Qwen2VLImageProcessor(**processor_config),
                model_cfg=model_cfg,
            )

    @property
    def supports_thinking(self) -> bool:
        # 自定义 Jinja 模板是否支持思考模式，由通用模板检查逻辑判断。
        return not self.tokenizer.chat_template

    def __getattr__(self, name):
        return getattr(self._vision_tokenizer or self.tokenizer, name)

    def apply_chat_template(self, *args, tokenize=False, **kwargs):
        if self.tokenizer.chat_template:
            # 检查点自带的 Python 编码器会绕过配置的 Jinja 模板。
            return PreTrainedTokenizerBase.apply_chat_template(self.tokenizer, *args, tokenize=tokenize, **kwargs)

        kwargs.pop("thinking", None)
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        # 直接对消息片段编码，保留用户文本中控制符字符串的字面含义。
        return self.tokenizer.apply_chat_template(*args, tokenize=True, **kwargs)

    def encode(self, prompt: str | list[int], multimodal_params=None, **kwargs):
        if self._vision_tokenizer is not None:
            return self._vision_tokenizer.encode(prompt, multimodal_params, **kwargs)
        if isinstance(prompt, str):
            return self.tokenizer.encode(prompt, **kwargs)
        return list(prompt)
