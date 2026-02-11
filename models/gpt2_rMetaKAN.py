from torch.nn import functional as F
import torch
import torch.nn as nn
import math
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.gpt2.modeling_gpt2 import GPT2Model, GPT2Block, GPT2MLP, GPT2LMHeadModel, GPT2PreTrainedModel, GPT2Attention
from transformers.activations import ACT2FN
from models.layers import MetaRationalLinearDense
import os


class GPT2MetaRKAN(GPT2MLP):
    def __init__(self, intermediate_size, config):
        super().__init__(intermediate_size, config)
        embed_dim = config.hidden_size
        self.c_fc = MetaRationalLinearDense(intermediate_size, embed_dim, m=int(config.numerator_degree), n=int(config.denominator_degree), bias=config.bias, gate_coeff=config.gate_coeff)
        self.c_proj = MetaRationalLinearDense(config.hidden_size, intermediate_size, m=int(config.numerator_degree), n=int(config.denominator_degree), bias=config.bias, gate_coeff=config.gate_coeff)
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.resid_pdrop)


class GPT2BlockWithMetaRKAN(GPT2Block):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx)
        hidden_size = config.hidden_size
        inner_dim = config.n_inner if config.n_inner is not None else 4 * hidden_size

        self.ln_1 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config=config, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)

        if config.add_cross_attention:
            self.crossattention = GPT2Attention(config=config, is_cross_attention=True, layer_idx=layer_idx)
            self.ln_cross_attn = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)

        self.mlp = GPT2MetaRKAN(inner_dim, config)

class GPT2ModelWithMetaRKAN(GPT2Model):
    def __init__(self, config):
        super().__init__(config)

        self.embed_dim = config.hidden_size

        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.max_position_embeddings, self.embed_dim)

        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList([GPT2BlockWithMetaRKAN(config, layer_idx=i) for i in range(config.num_hidden_layers)])
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)

        # Model parallel
        self.model_parallel = False
        self.device_map = None
        self.gradient_checkpointing = False
        self._attn_implementation = config._attn_implementation

        # Initialize weights and apply final processing
        self.post_init()


class GPT2LMHeadModelWithMetaRKAN(GPT2LMHeadModel):
    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPT2ModelWithMetaRKAN(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Model parallel
        self.model_parallel = False
        self.device_map = None

        # Initialize weights and apply final processing
        self.post_init()


def swap_gpt2_meta_state_dict(state_dict, new_model_state_dict, args):
    for key in state_dict.keys():
        if key.replace('transformer.', '') in new_model_state_dict.keys():
            new_model_state_dict[key.replace('transformer.', '')] = state_dict[key]
            continue

        for module in args.modules_to_include:
            if module in key or 'all' in args.modules_to_include:
                if 'weight' in key:
                    key = key.replace('.weight', '')
                    new_model_state_dict[key.replace('transformer.', '') + '.z'] = state_dict[key + '.weight'].transpose(0,1).flatten().contiguous()[:, None]
                    if args.meta_learner_path == None:
                        new_model_key = key + '.meta_learner.layers.0.weight'
                        new_weight = torch.zeros_like(new_model_state_dict[new_model_key.replace('transformer.', '')])
                        torch.nn.init.xavier_normal_(new_weight, gain=1)
                        new_weight[0] = abs(new_weight[0])
                        new_weight[1] = -abs(new_weight[1])
                        new_model_state_dict[new_model_key.replace('transformer.', '')] = new_weight
                        new_model_key = key + '.meta_learner.layers.2.weight'
                        new_model_state_dict[new_model_key.replace('transformer.', '')] = torch.zeros_like(new_model_state_dict[new_model_key.replace('transformer.', '')])
                        new_model_state_dict[new_model_key.replace('transformer.', '')][1][0] = 1/abs(new_weight[0])
                        new_model_state_dict[new_model_key.replace('transformer.', '')][1][1] = -1/abs(new_weight[1])
    return new_model_state_dict


def load_gpt2_meta_learners(model, args):
    if args.meta_learner_path is None:
        print("Not loading meta_learners", flush=True)
    elif os.path.isdir(args.meta_learner_path):
        for i in range(len(model.transformer.h)):
            model.transformer.h[i].mlp.c_proj.meta_learner.load_state_dict(torch.load(os.path.join(args.meta_learner_path, f"transformer.h.{i}.mlp.c_proj.weight.META_LEARNER_STATE_DICT.pt")))
            model.transformer.h[i].mlp.c_fc.meta_learner.load_state_dict(torch.load(os.path.join(args.meta_learner_path, f"transformer.h.{i}.mlp.c_fc.weight.META_LEARNER_STATE_DICT.pt")))
    else:
        for i in range(len(model.transformer.h)):
            model.transformer.h[i].mlp.c_proj.meta_learner.load_state_dict(torch.load(args.meta_learner_path))
            model.transformer.h[i].mlp.c_fc.meta_learner.load_state_dict(torch.load(args.meta_learner_path))
        

def get_pnorm(module, name_substr):
    return sum(p.data.norm().item() for n,p in module.named_parameters() if name_substr in n) 
