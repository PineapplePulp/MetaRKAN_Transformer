import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import sys
import os
from transformers import GPT2LMHeadModel, RobertaForMaskedLM
from random import sample
from models.meta_learner import MetaLearner
import safetensors.torch
from models.gpt2_rMetaKAN import GPT2LMHeadModelWithMetaRKAN
from models.gpt2_rRational import GPT2LMHeadModelWithReducedRat
from models.roberta_rMetaKAN import RobertaMetaRKANForMaskedLM

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

OUTPUT_NODES = 4+3
torch.set_printoptions(precision=10)

print("Printing arguments", flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--save_path", type=str, default="")
parser.add_argument("--gate_coeff", type=float, default=None)
subparsers = parser.add_subparsers(help="subcommand help")
parser_manual = subparsers.add_parser("manual", help="Sets meta-learners to be the identity function on output[1], zero otherwise")
parser_train = subparsers.add_parser("train", help="Trains the meta-learner to be the identity function  on output[1], zero otherwise, using GPT2 weights to build a training set")

# training args
parser_train.add_argument("--batch_size", type=int, default=128)
parser_train.add_argument("--dataset_size", type=int, default=4096)
parser_train.add_argument("--epochs", type=int, default=32)
parser_train.add_argument("--source_path", type=str, default=None) # If default,, use GPT2LMHeadModel.from_pretrained('gpt')
parser_train.add_argument("--layer_type", type=str, default="reduced")
parser_train.add_argument("--model_name", type=str, default="gpt2")

args = parser.parse_args(sys.argv[1:])

device = "cuda" if torch.cuda.is_available() else "cpu"

source_model, source_weights = None, {}
mode = 1 if hasattr(args, "epochs") else 0 # 1 for training, 0 for manual
if mode == 1:
    source_model = None
    if 'gpt' in args.model_name:
        if args.source_path is None:
            source_model = GPT2LMHeadModel.from_pretrained('gpt2')
        else:
            if args.layer_type == "kan":
                source_model = GPT2LMHeadModelWithMetaRKAN.from_pretrained(args.source_path) 
            elif args.layer_type == "reduced":
                source_model = GPT2LMHeadModelWithReducedRat.from_pretrained(args.source_path)
            elif args.layer_type == "mlp":
                source_model = GPT2LMHeadModel.from_pretrained(args.source_path)
            else:
                raise Exception("Error: argument layer_type has unrecognized input")
            
        print("Weights from GPT2 that were loaded:", flush=True)
        for n, p in source_model.named_parameters():
            if n.find("mlp.c_fc.weight") != -1 or n.find("mlp.c_proj.weight") != -1:
                source_weights[n] = p.flatten()
                print(n, flush=True)
    elif 'bert' in args.model_name:
        if args.source_path is None:
            source_model = RobertaForMaskedLM.from_pretrained('gpt2')
        else:
            if args.layer_type == "kan":
                source_model = RobertaMetaRKANForMaskedLM.from_pretrained(args.source_path) 
            elif args.layer_type == "mlp":
                source_model = RobertaForMaskedLM.from_pretrained(args.source_path)
            else:
                raise Exception("Error: argument layer_type has unrecognized input")
            
        print("Weights from GPT2 that were loaded:", flush=True)
        for n, p in source_model.named_parameters():
            print(n)
            if 'attention' not in n and (n.find("intermediate.dense.weight") != -1 or n.find("output.dense.weight") != -1):
                source_weights[n] = p.flatten()
                print(n, flush=True)
    else:
        raise NotImplementedError
    
    i = 1
    for key in source_weights.keys():
        print(f"ITERATION {i}: Training a meta-learner for {key}", flush=True)
        i += 1
        model = MetaLearner(gate_coeff=args.gate_coeff).to(device)
        x = None
        source_weight = source_weights[key]
        x = sample(source_weight.tolist(), args.dataset_size)
        y = torch.zeros(args.dataset_size, model.k)
        x = torch.tensor(x).to(device)
        y[:,1] = x
        x = x.view(-1, 1)
        y = y.to(device)
        print(f"Datasets constructed:\nY={y[:2]}\nX={x[:2]}", flush=True)
        
        criterion = nn.MSELoss()
        opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
        dataset = torch.utils.data.TensorDataset(x, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
        
        print(f"Starting training loop.", flush=True)
        for epoch in range(args.epochs):
            model.train()
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                with torch.no_grad():
                    total_loss += loss
                loss.backward()
                opt.step()
    
            model.eval()
            with torch.no_grad():
                pred = model(x.to(device))
                mae_2nd = (pred[:,1] - y[:,1]).abs().mean().item()
                mae_others = (pred[:, [i for i in range(OUTPUT_NODES) if i != 1]] - 0).abs().mean().item()
                epoch_loss = total_loss / len(dataset)

            print(f"Epoch {epoch:02d} | Loss {epoch_loss:.6f} | MAE(2nd) {mae_2nd:.6f} | MAE(others) {mae_others:.6f}")
        
        torch.save(model.state_dict(), os.path.join(args.save_path, f"{key}.META_LEARNER_STATE_DICT.pt"))
elif mode == 0:
    model = MetaLearner(gate_coeff=args.gate_coeff).to(device)
    # adapted from swap_meta_state_dict
    with torch.no_grad():
        new_weight = torch.zeros_like(model.layers[0].weight.data)
        torch.nn.init.kaiming_normal(new_weight)
        new_weight[0] = abs(new_weight[0])
        new_weight[1] = -abs(new_weight[1])
        model.layers[0].weight.data = new_weight
        model.layers[2].weight.data = torch.zeros_like(model.layers[2].weight)
        model.layers[2].weight.data[1][0] = 1/abs(new_weight[0])
        model.layers[2].weight.data[1][1] = -1/abs(new_weight[1])
    # check model on a sample
    print(f"model(2.122)={model(torch.tensor([[2.122]]).to(device))}")
    torch.save(model.state_dict(), os.path.join(args.save_path, "meta_learner_state_dict.pt"))

    # in case per-layer changes are needed
    # for i in range(12):
    #     # keys as names of named parameters in gpt2
    #     proj_key = f"transformer.h.{i}.mlp.c_proj.weight"
    #     fc_key = f"transformer.h.{i}.mlp.c_fc.weight"
    #     torch.save(model, f"{args.save_path}/{proj_key}.META_LEARNER.pt")
    #     torch.save(model, f"{args.save_path}/{fc_key}.META_LEARNER.pt")
else:
    raise Exception("Mode not implemented yet")

print("Done", flush=True)
