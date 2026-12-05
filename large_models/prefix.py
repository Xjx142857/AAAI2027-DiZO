import logging
from typing import Optional, Tuple

import torch
from torch import nn

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def find_module(root_module: nn.Module, key: str):

    sub_keys = key.split(".")
    parent_module = root_module
    for sub_key in sub_keys[:-1]:
        parent_module = getattr(parent_module, sub_key)
    module = getattr(parent_module, sub_keys[-1])
    return parent_module, sub_keys[-1], module


def _get_model_dtype(model: nn.Module) -> torch.dtype:
    dtype = getattr(model, "dtype", None)
    if isinstance(dtype, torch.dtype):
        return dtype

    for p in model.parameters():
        return p.dtype
    return torch.float32


def _get_input_device(model: nn.Module) -> torch.device:
    """
    Robustly infer the device on which input_ids should be placed.
    This avoids hard-coded `.cuda()`, which is unsafe with device_map='auto'.
    """
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.device
    except Exception:
        pass

    for p in model.parameters():
        return p.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _get_module_dtype_device(module: nn.Module, fallback_dtype: torch.dtype) -> Tuple[torch.dtype, torch.device]:
    """
    Infer a module-local dtype/device. Prefix parameters must live on the same
    device as the attention projection weights when the model is sharded.
    """
    for p in module.parameters(recurse=True):
        return p.dtype, p.device
    return fallback_dtype, torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



def _to_legacy_cache(past_key_values):
    """
    Convert recent Transformers Cache/DynamicCache objects to the old
    tuple-of-(key, value) layout used by this prefix-tuning implementation.

    Old layout per layer:
        past_key_values[layer_id] = (key, value)
    where key/value are usually [batch, num_heads, seq_len, head_dim].
    """
    if past_key_values is None:
        return None

    if isinstance(past_key_values, (tuple, list)):
        return past_key_values

    to_legacy_cache = getattr(past_key_values, "to_legacy_cache", None)
    if callable(to_legacy_cache):
        legacy = to_legacy_cache()
        if legacy is not None:
            return legacy

    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        return tuple((key_cache[i], value_cache[i]) for i in range(len(key_cache)))

    layers = getattr(past_key_values, "layers", None)
    if layers is not None:
        converted = []
        for layer in layers:
            k = None
            v = None
            for k_name in ("keys", "key_cache", "k_cache", "key_states"):
                if hasattr(layer, k_name):
                    k = getattr(layer, k_name)
                    break
            for v_name in ("values", "value_cache", "v_cache", "value_states"):
                if hasattr(layer, v_name):
                    v = getattr(layer, v_name)
                    break
            if k is None or v is None:
                raise TypeError(
                    "Unsupported Cache layer format: cannot find key/value tensors. "
                    f"Layer type: {type(layer)}"
                )
            converted.append((k, v))
        return tuple(converted)

    raise TypeError(
        "Unsupported past_key_values format. Expected tuple/list or a Transformers "
        f"Cache/DynamicCache object, got {type(past_key_values)}."
    )


def _get_layer_key_value(past_key_values, layer_id: int):
    """Return (key, value) for one layer from either legacy tuple or DynamicCache."""
    legacy_cache = _to_legacy_cache(past_key_values)
    layer_cache = legacy_cache[layer_id]

    if isinstance(layer_cache, (tuple, list)) and len(layer_cache) >= 2:
        return layer_cache[0], layer_cache[1]

    if hasattr(layer_cache, "key_cache") and hasattr(layer_cache, "value_cache"):
        return layer_cache.key_cache, layer_cache.value_cache

    raise TypeError(
        f"Unsupported layer cache format at layer {layer_id}: {type(layer_cache)}"
    )

def _get_num_heads(module: nn.Module, model: Optional[nn.Module] = None) -> int:
    if hasattr(module, "num_heads"):
        return int(module.num_heads)
    if hasattr(module, "num_attention_heads"):
        return int(module.num_attention_heads)
    if model is not None and hasattr(model, "config") and hasattr(model.config, "num_attention_heads"):
        return int(model.config.num_attention_heads)
    raise AttributeError("Cannot infer num_heads for prefix tuning.")


def _get_num_key_value_heads(module: nn.Module, model: Optional[nn.Module] = None) -> int:
    if hasattr(module, "num_key_value_heads"):
        return int(module.num_key_value_heads)
    if model is not None and hasattr(model, "config") and hasattr(model.config, "num_key_value_heads"):
        return int(model.config.num_key_value_heads)
    return _get_num_heads(module, model)


def _get_head_dim(module: nn.Module, hidden_size: int, num_heads: int) -> int:
    if hasattr(module, "head_dim"):
        return int(module.head_dim)
    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size={hidden_size} is not divisible by num_heads={num_heads}.")
    return hidden_size // num_heads


def _prefix_attention_mask(am: torch.Tensor, num_prefix: int) -> torch.Tensor:
    """
    Add prefix length to the last dimension of an attention mask.

    - For additive masks, prefix positions should contribute 0.
    - For bool keep-masks, prefix positions should be True.
    """
    if num_prefix <= 0:
        return am

    fill_value = True if am.dtype == torch.bool else 0
    prefix_mask = torch.full(
        (*am.shape[:-1], num_prefix),
        fill_value=fill_value,
        dtype=am.dtype,
        device=am.device,
    )
    return torch.cat([prefix_mask, am], dim=-1)


def _prepare_attention_mask_for_prefix(
    attention_mask: Optional[torch.Tensor],
    *,
    bsz: int,
    tgt_len: int,
    src_len: int,
    num_prefix: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """
    Build an additive attention mask compatible with manual OPT attention.

    Modern Transformers constructs a 4D causal mask before each decoder layer,
    with shape [B, 1, T, T]. Prefix tuning prepends K/V states, so the source
    length becomes T + P while the query length remains T. Therefore the mask
    must become [B, 1, T, T + P].
    """
    if attention_mask is None:

        causal = torch.ones((tgt_len, src_len), dtype=torch.bool, device=device).tril(
            diagonal=src_len - tgt_len
        )
        additive = torch.zeros((1, 1, tgt_len, src_len), dtype=dtype, device=device)
        return additive.masked_fill(~causal.view(1, 1, tgt_len, src_len), torch.finfo(dtype).min)

    am = attention_mask.to(device=device)

    if am.dim() == 4:

        if am.size(-1) == src_len - num_prefix:
            am = _prefix_attention_mask(am, num_prefix)
        elif am.size(-1) != src_len:
            raise RuntimeError(
                f"Unexpected attention_mask shape {tuple(am.shape)} for prefix attention: "
                f"expected last dim {src_len - num_prefix} or {src_len}."
            )

        if am.dtype == torch.bool:
            additive = torch.zeros(am.shape, dtype=dtype, device=device)
            return additive.masked_fill(~am, torch.finfo(dtype).min)
        return am.to(dtype=dtype)


    if am.dim() == 2:
        if am.size(-1) == src_len - num_prefix:
            prefix_keep = torch.ones((am.size(0), num_prefix), dtype=am.dtype, device=device)
            am = torch.cat([prefix_keep, am], dim=-1)
        elif am.size(-1) != src_len:
            raise RuntimeError(
                f"Unexpected 2D attention_mask shape {tuple(am.shape)} for prefix attention: "
                f"expected width {src_len - num_prefix} or {src_len}."
            )

        keep = am if am.dtype == torch.bool else am > 0
        additive = torch.zeros((bsz, 1, tgt_len, src_len), dtype=dtype, device=device)
        additive = additive.masked_fill(~keep[:, None, None, :], torch.finfo(dtype).min)

        causal = torch.ones((tgt_len, src_len), dtype=torch.bool, device=device).tril(
            diagonal=src_len - tgt_len
        )
        additive = additive.masked_fill(~causal.view(1, 1, tgt_len, src_len), torch.finfo(dtype).min)
        return additive

    return am


def attn_forward_hook(self, *args, **kwargs):
    """
    Prefix-aware attention forward.

    Newer Transformers OPT no longer consumes the legacy `past_key_value` tuple
    inside OPTAttention; it uses `past_key_values` Cache objects and passes the
    final tensors to SDPA. The old hook therefore only enlarged the mask but did
    not enlarge K/V, causing errors such as 632 vs 637. To avoid that API drift,
    this hook computes OPT self-attention directly and prepends prefix K/V before
    attention.
    """

    hidden_states = kwargs.pop("hidden_states", None)
    if hidden_states is None:
        if len(args) == 0:
            raise ValueError("Cannot find hidden_states in attention forward inputs.")
        hidden_states = args[0]
        args = args[1:]

    attention_mask = kwargs.pop("attention_mask", None)
    if attention_mask is None and len(args) > 0:
        attention_mask = args[0]
        args = args[1:]

    output_attentions = bool(kwargs.pop("output_attentions", False))
    kwargs.pop("past_key_value", None)
    kwargs.pop("past_key_values", None)
    kwargs.pop("use_cache", None)
    kwargs.pop("cache_position", None)
    kwargs.pop("position_ids", None)

    required = ("q_proj", "k_proj", "v_proj", "out_proj")
    if not all(hasattr(self, name) for name in required):
        return self.original_forward(hidden_states, *args, attention_mask=attention_mask, **kwargs)

    bsz, tgt_len, _ = hidden_states.size()
    num_heads = int(getattr(self, "num_heads"))
    head_dim = int(getattr(self, "head_dim", hidden_states.size(-1) // num_heads))
    scaling = getattr(self, "scaling", head_dim ** -0.5)

    def _shape(x: torch.Tensor) -> torch.Tensor:
        return x.view(bsz, -1, num_heads, head_dim).transpose(1, 2).contiguous()

    query_states = _shape(self.q_proj(hidden_states) * scaling)
    key_states = _shape(self.k_proj(hidden_states))
    value_states = _shape(self.v_proj(hidden_states))

    if self.reparam:
        prefix_keys = self.prefix_mlp_keys(self.prefix_input_embeds)
        prefix_values = self.prefix_mlp_values(self.prefix_input_embeds)
    else:
        prefix_keys, prefix_values = self.prefix_keys, self.prefix_values

    prefix_keys = prefix_keys.to(device=hidden_states.device, dtype=hidden_states.dtype)
    prefix_values = prefix_values.to(device=hidden_states.device, dtype=hidden_states.dtype)

    prefix_keys = prefix_keys.view(self.num_prefix, num_heads, head_dim).permute(1, 0, 2).contiguous()
    prefix_values = prefix_values.view(self.num_prefix, num_heads, head_dim).permute(1, 0, 2).contiguous()
    prefix_keys = prefix_keys.unsqueeze(0).expand(bsz, -1, -1, -1).contiguous()
    prefix_values = prefix_values.unsqueeze(0).expand(bsz, -1, -1, -1).contiguous()

    key_states = torch.cat([prefix_keys, key_states], dim=2)
    value_states = torch.cat([prefix_values, value_states], dim=2)
    src_len = key_states.size(2)

    attn_mask = _prepare_attention_mask_for_prefix(
        attention_mask,
        bsz=bsz,
        tgt_len=tgt_len,
        src_len=src_len,
        num_prefix=self.num_prefix,
        dtype=query_states.dtype,
        device=query_states.device,
    )

    attn_weights = torch.matmul(query_states, key_states.transpose(-1, -2))
    if attn_mask is not None:
        attn_weights = attn_weights + attn_mask

    attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    dropout_p = getattr(self, "dropout", 0.0) if self.training else 0.0
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout_p, training=self.training)
    attn_output = torch.matmul(attn_weights, value_states)

    attn_output = attn_output.transpose(1, 2).reshape(bsz, tgt_len, num_heads * head_dim).contiguous()
    attn_output = self.out_proj(attn_output)

    return attn_output, attn_weights if output_attentions else None


def prepare_inputs_for_generation(
    self,
    input_ids,
    past_key_values=None,
    attention_mask=None,
    inputs_embeds=None,
    **kwargs,
):
    """
    Replace the original prepare_inputs_for_generation with a prefix-safe variant.
    """
    if past_key_values is not None:
        input_ids = input_ids[:, -1:]

    if inputs_embeds is not None and past_key_values is None:
        model_inputs = {"inputs_embeds": inputs_embeds}
    else:
        model_inputs = {"input_ids": input_ids}

    if past_key_values is not None and attention_mask is not None:
        try:
            legacy_cache = _to_legacy_cache(past_key_values)
            cached_len = legacy_cache[0][0].size(2)
            normal_len = attention_mask.size(1) - 1
            if cached_len != normal_len:
                num_prefix = max(0, cached_len - normal_len)
                if num_prefix > 0:
                    prefix_mask = torch.ones(
                        (attention_mask.size(0), num_prefix),
                        dtype=attention_mask.dtype,
                        device=attention_mask.device,
                    )
                    attention_mask = torch.cat([prefix_mask, attention_mask], dim=-1)
        except Exception:

            pass

    model_inputs.update(
        {
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": attention_mask,
        }
    )

    for extra_key in ("position_ids", "cache_position"):
        if extra_key in kwargs and kwargs[extra_key] is not None:
            model_inputs[extra_key] = kwargs[extra_key]

    return model_inputs


class PrefixTuning:
    def __init__(
        self,
        model,
        num_prefix,
        reparam=True,
        embed_dim=512,
        mid_dim=512,
        float16=False,
        init_by_real_act=False,
    ):
        """
        Prefix tuning module.

        Main compatibility changes:
        - removes hard-coded `.cuda()`;
        - supports model sharding with device_map='auto';
        - uses the model's actual dtype, including bfloat16;
        - avoids double-wrapping attention modules.
        """

        self.model = model
        self.num_prefix = num_prefix
        self.hidden_dim = model.config.hidden_size
        self.dtype = _get_model_dtype(model)
        self.float16 = float16

        # Reparameterization
        self.reparam = reparam
        self.embed_dim = embed_dim
        self.mid_dim = mid_dim

        input_embeds = None

        if model.config.model_type == "opt":
            attention_name = "attn"
            first_layer_name = "layers.0"
            layer_name = "layers."
        elif model.config.model_type == "roberta":
            attention_name = "attention"
            first_layer_name = "layer.0"
            layer_name = "layer."
        elif model.config.model_type == "llama":
            attention_name = "self_attn"
            first_layer_name = "layers.0"
            layer_name = "layers."
            logger.warning(
                "PrefixTuning for modern LLaMA may require a Cache-aware attention patch "
                "if your Transformers version no longer accepts legacy tuple past_key_value."
            )
        else:
            raise NotImplementedError(f"PrefixTuning does not support model_type={model.config.model_type}")

        if init_by_real_act:
            assert not reparam, "init_by_real_act is only supported when reparam=False."

            input_device = _get_input_device(model)
            input_tokens = torch.randint(
                low=0,
                high=model.config.vocab_size,
                size=(1, num_prefix),
                dtype=torch.long,
                device=input_device,
            )
            if model.config.model_type in ["opt", "llama"]:
                with torch.no_grad():
                    real_key_values = model(input_ids=input_tokens, use_cache=True).past_key_values
            else:
                raise NotImplementedError("init_by_real_act currently supports OPT/LLaMA-style causal LMs only.")

        for key, _ in list(model.named_modules()):
            if key.endswith(attention_name):
                try:
                    layer_id = int(key.split(layer_name)[1].split(".")[0])
                except Exception:
                    logger.warning(f"Skip prefix injection because layer id cannot be parsed from module key: {key}")
                    continue

                logger.info(f"Inject prefix to: {key}")
                _, _, attn = find_module(model, key)

                if not hasattr(attn, "original_forward"):
                    attn.original_forward = attn.forward
                    attn.forward = attn_forward_hook.__get__(attn, type(attn))
                else:
                    logger.warning(f"{key} already has original_forward; skip wrapping forward again.")

                if not hasattr(attn, "num_heads"):
                    attn.num_heads = _get_num_heads(attn, model)
                if not hasattr(attn, "num_key_value_heads"):
                    attn.num_key_value_heads = _get_num_key_value_heads(attn, model)
                if not hasattr(attn, "head_dim"):
                    attn.head_dim = _get_head_dim(attn, self.hidden_dim, int(attn.num_heads))

                first = first_layer_name in key
                self.add_prefix(attn, first=first, input_embeds=input_embeds)

                if first and self.reparam:
                    input_embeds = attn.prefix_input_embeds

                if init_by_real_act:
                    logger.info(f"Reinitialize with actual activation: {key} (layer {layer_id})")
                    layer_key, layer_value = _get_layer_key_value(real_key_values, layer_id)
                    keys = layer_key.squeeze(0).transpose(0, 1).reshape(num_prefix, -1)
                    values = layer_value.squeeze(0).transpose(0, 1).reshape(num_prefix, -1)

                    if keys.shape != attn.prefix_keys.shape:
                        logger.warning(
                            f"Real key shape {tuple(keys.shape)} != prefix key shape {tuple(attn.prefix_keys.shape)}; "
                            "falling back to random initialization for this layer."
                        )
                    else:
                        with torch.no_grad():
                            attn.prefix_keys.copy_(keys.to(device=attn.prefix_keys.device, dtype=attn.prefix_keys.dtype))
                            attn.prefix_values.copy_(
                                values.to(device=attn.prefix_values.device, dtype=attn.prefix_values.dtype)
                            )

        for n, p in model.named_parameters():
            if "prefix" not in n:
                p.requires_grad = False

        if hasattr(model, "prepare_inputs_for_generation"):
            model.prepare_inputs_for_generation = prepare_inputs_for_generation.__get__(model, type(model))

    def add_prefix(self, module, first, input_embeds=None):
        module_dtype, device = _get_module_dtype_device(module, self.dtype)
        prefix_dtype = torch.float16 if self.float16 else module_dtype

        module.num_prefix = self.num_prefix
        module.reparam = self.reparam

        num_kv_heads = int(getattr(module, "num_key_value_heads", getattr(module, "num_heads")))
        head_dim = int(getattr(module, "head_dim"))
        prefix_hidden_dim = num_kv_heads * head_dim
        module.prefix_hidden_dim = prefix_hidden_dim

        if self.reparam:
            if first:
                logger.info("For prefix+reparameterization, inject the embeddings in the first layer.")
                module.prefix_input_embeds = nn.Parameter(
                    torch.randn(self.num_prefix, self.embed_dim, device=device, dtype=prefix_dtype),
                    requires_grad=True,
                )
            else:
                assert input_embeds is not None
                module.prefix_input_embeds = input_embeds

            module.prefix_mlp_keys = nn.Sequential(
                nn.Linear(self.embed_dim, self.mid_dim),
                nn.Tanh(),
                nn.Linear(self.mid_dim, prefix_hidden_dim),
            ).to(device=device, dtype=prefix_dtype)

            module.prefix_mlp_values = nn.Sequential(
                nn.Linear(self.embed_dim, self.mid_dim),
                nn.Tanh(),
                nn.Linear(self.mid_dim, prefix_hidden_dim),
            ).to(device=device, dtype=prefix_dtype)

        else:
            module.prefix_keys = nn.Parameter(
                torch.randn(self.num_prefix, prefix_hidden_dim, device=device, dtype=prefix_dtype),
                requires_grad=True,
            )
            module.prefix_values = nn.Parameter(
                torch.randn(self.num_prefix, prefix_hidden_dim, device=device, dtype=prefix_dtype),
                requires_grad=True,
            )
