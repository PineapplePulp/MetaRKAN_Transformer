
from models.layers import MetaRationalLinearDense
from transformers.models.roberta.modeling_roberta import RobertaIntermediate, RobertaOutput, RobertaLayer, RobertaEncoder, RobertaModel, RobertaForMaskedLM
import torch.nn as nn
from .meta_learner import MetaLearner
import os
import torch

class RobertaMetaRKANIntermediate(RobertaIntermediate):
    def __init__(self, config):
        super().__init__(config)
        self.dense = MetaRationalLinearDense(config.hidden_size, config.intermediate_size, m=int(config.numerator_degree), n=int(config.denominator_degree), bias=config.bias, gate_coeff=config.gate_coeff)


class RobertaMetaRKANOutput(RobertaOutput):
    def __init__(self, config):
        super().__init__(config)
        self.dense = MetaRationalLinearDense(config.hidden_size, config.intermediate_size, m=int(config.numerator_degree), n=int(config.denominator_degree), bias=config.bias, gate_coeff=config.gate_coeff)


class RobertaMetaRKANLayer(RobertaLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx=layer_idx)
        self.intermediate = RobertaMetaRKANIntermediate(config)
        self.output = RobertaMetaRKANOutput(config)
    
class RobertaMetaRKANEncoder(RobertaEncoder):
    def __init__(self, config):
        super().__init__(config)
        self.layer = nn.ModuleList([RobertaMetaRKANLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)])


class RobertaMetaRKANModel(RobertaModel):
    _no_split_modules = ["RobertaEmbeddings", "RobertaMetaRKANLayer"]

    def __init__(self, config, add_pooling_layer=True):
        r"""
        add_pooling_layer (bool, *optional*, defaults to `True`):
            Whether to add a pooling layer
        """
        super().__init__(config)
        self.encoder = RobertaMetaRKANEncoder(config)

        # Initialize weights and apply final processing
        self.post_init()

    

class RobertaMetaRKANForMaskedLM(RobertaForMaskedLM):
    _tied_weights_keys = {
        "lm_head.decoder.weight": "roberta.embeddings.word_embeddings.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, config):
        super().__init__(config)

        self.roberta = RobertaMetaRKANModel(config, add_pooling_layer=False)

        # Initialize weights and apply final processing
        self.post_init()


def load_roberta_meta_learners(model, args):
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