from transformers import TrainingArguments, Trainer, AutoModel, DataCollatorForLanguageModeling
import safetensors.torch
from models.gpt2_rMetaKAN import GPT2LMHeadModelWithMetaRKAN, get_pnorm, load_gpt2_meta_learners, swap_gpt2_meta_state_dict
from models.roberta_rMetaKAN import RobertaMetaRKANForMaskedLM, load_roberta_meta_learners, swap_roberta_meta_state_dict
from transformers import GPT2LMHeadModel, GPT2Config, GPT2Tokenizer
from transformers import RobertaConfig, RobertaForMaskedLM, RobertaTokenizer
from datasets import load_dataset
from utils import build_config_checkpoint, build_model_for_layer_type
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
import numpy as np
from transformers import TrainerCallback

class PerplexityCallback(TrainerCallback):
    """
    Automatically computes and logs perplexity from eval_loss 
    every time evaluation is run.
    """
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            # 1. Handle Evaluation Perplexity
            # At this point, the Trainer has already prefixed the key with "eval_"
            if "eval_loss" in logs:
                try:
                    logs["eval_perplexity"] = np.exp(logs["eval_loss"]).item()
                except (OverflowError, RuntimeWarning):
                    logs["eval_perplexity"] = float('inf')

            # 2. Handle Training Perplexity
            if "loss" in logs:
                try:
                    logs["train_perplexity"] = np.exp(logs["loss"]).item()
                except (OverflowError, RuntimeWarning):
                    logs["train_perplexity"] = float('inf')

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        # The key "eval_loss" is standard in HF Trainer metrics
        if "eval_loss" in metrics:
            # Perplexity = e^(Loss)
            metrics["eval_perplexity"] = np.exp(metrics["eval_loss"]).item()


class TrainerWrapper:
    def __init__(self, args):
        torch.manual_seed(seed=args.seed)
        self.load_model(args)
        self.load_dataset(args)
        self.initialize_trainer(args)

    @classmethod
    def add_arguments(self, parser):
        #Loading hyperparameters
        parser.add_argument("--model_name", type=str, default="facebook/nllb-200-distilled-600M", help="Model name")
        parser.add_argument("--meta_learner_path", type=str, default=None, help="The path to the pretrained meta-learners")
        parser.add_argument("--swap_from_path", type=str, default=None)
        parser.add_argument("--snapshot_download", action="store_true")
        parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")
        parser.add_argument("--logging_dir", type=str, default="./logs", help="Logging directory")
        parser.add_argument("--layer_type", type=str, default="mlp", choices=["mlp", "kan"])
        parser.add_argument("--run_name", type=str, default="None")
        
        #dataset/training hyperparameters
        parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
        parser.add_argument("--per_device_train_batch_size", type=int, default=1, help="Batch size")
        parser.add_argument("--per_device_eval_batch_size", type=int, default=1, help="Evaluation batch size")
        parser.add_argument("--max_seq_length", type=int, default=512)
        parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
        parser.add_argument("--max_grad_norm", type=float, default=1.)
        parser.add_argument("--num_train_epochs", type=int, default=3, help="Number of training epochs")
        parser.add_argument("--logging_steps", type=int, default=10, help="Logging steps")
        parser.add_argument("--save_strategy", type=str, default="epoch", help="Save strategy")
        parser.add_argument('--save_steps', type=int, default=1000, help="Evaluation steps")
        parser.add_argument("--evaluation_strategy", type=str, default="epoch", help="Evaluation strategy")
        parser.add_argument('--eval_steps', type=int, default=1000, help="Evaluation steps")
        parser.add_argument("--max_steps", type=int, default=-1, help="Maximum number of steps")
        parser.add_argument("--warmup_steps", type=int, default=0, help="Warmup steps")
        parser.add_argument("--logging_strategy", type=str, default="epoch", help="Loggingn strategy")
        parser.add_argument("--lr_scheduler", type=str, default="linear", help="lr scheduler")
        parser.add_argument("--optimizer", type=str, default="adamw_torch", help="optimizer")
        parser.add_argument("--eval_on_start", action="store_true")


        #dataset hyperparameters
        parser.add_argument("--train_set", type=str, default="iwslt2017", help="Training dataset")
        parser.add_argument("--train_subset", type=str, default="iwslt2017-en-de", help="Validation dataset")
        parser.add_argument("--eval_set", type=str, default="iwslt2017", help="Evaluation dataset")
        parser.add_argument("--eval_subset", type=str, default="iwslt2017-en-de", help="Evaluation subset")
        

        parser.add_argument("--seed", type=int, default=1)
        parser.add_argument("--plot_attention", action="store_true")

        #Model hyper parameters
        parser.add_argument("--custom_module", type=str, default="")
        parser.add_argument("--modules_to_include", nargs='+', default=[])
        parser.add_argument("--modules_to_freeze", nargs='+', default=[])
        parser.add_argument("--numerator_degree", type=int, default=4)
        parser.add_argument("--denominator_degree", type=int, default=3)
        parser.add_argument("--insert_different_weights", action="store_true")
        parser.add_argument("--bias", action="store_true")
        parser.add_argument("--v_proj", action="store_true")
        parser.add_argument("--hidden_dim", type=int, default=32)
        parser.add_argument("--use_pretrained", action="store_true")
        parser.add_argument("--n_layer", type=int, default=12)
        parser.add_argument("--n_embd", type=int, default=768)
        parser.add_argument("--n_head", type=int, default=12)
        parser.add_argument("--n_inner", type=int, default=4*768)
        parser.add_argument("--gate_coeff", type=float, default=None)
        parser.add_argument("--mlm", action="store_true")
        

    def build_config_and_checkpoint(self, args):
        if args.snapshot_download:
            snapshot_download(
                repo_id=args.model_name, 
                local_dir=args.swap_from_path,
                local_dir_use_symlinks=False  # Set to False to get real files, not links
            )
        if 'gpt' in args.model_name.lower():
            config_class, pretrained_model_class = GPT2Config, GPT2LMHeadModel
        elif 'bert' in args.model_name.lower():
            config_class, pretrained_model_class = RobertaConfig, RobertaForMaskedLM
        else:
            raise NotImplementedError
        config, checkpoint_state_dict, source = build_config_checkpoint(args, config_class=config_class, pretrained_model_class=pretrained_model_class)

        return config, checkpoint_state_dict, source


    def build_model_for_layer_type(self, config, args):
        if 'gpt' in args.model_name.lower():
            model_class = GPT2LMHeadModelWithMetaRKAN if args.layer_type == "kan" else GPT2LMHeadModel
            load_meta_learner_func = load_gpt2_meta_learners
        elif 'bert' in args.model_name.lower():
            model_class = RobertaMetaRKANForMaskedLM if args.layer_type == "kan" else RobertaForMaskedLM
            load_meta_learner_func = load_roberta_meta_learners
        else:
            raise NotImplementedError
        model = build_model_for_layer_type(config, args, model_class, load_meta_learner_func)
        return model


    def load_or_init_weights(self, model, checkpoint_state_dict, args, source):
        """
        Handles all loading / init logic in one place.
        """
        if checkpoint_state_dict is None:
            # Fresh init
            model.init_weights()
            return

        if 'gpt' in args.model_name:
            swap_func = swap_gpt2_meta_state_dict
        elif 'bert' in args.model_name:
            swap_func = swap_roberta_meta_state_dict
        else:
            raise NotImplementedError

        # We have a checkpoint
        if args.layer_type == "kan":
            # KAN-specific state-dict surgery
            checkpoint_state_dict = swap_func(
                checkpoint_state_dict,
                model.state_dict(),
                args,
            )
            missing_keys, unexpected_keys = model.load_state_dict(
                checkpoint_state_dict,
                strict=False,
            )
            # print("Checking metalearner params after loading state dict")
            # self.check_metalearner_params()
            if missing_keys:
                print("Missing keys:", missing_keys)
            if unexpected_keys:
                print("Unexpected keys:", unexpected_keys)
        else:
            missing_keys, unexpected_keys = model.load_state_dict(
                checkpoint_state_dict,
                strict=False,
            )
            if missing_keys:
                print("Missing keys:", missing_keys)
            if unexpected_keys:
                print("Unexpected keys:", unexpected_keys)
   

    def load_model(self, args):
        # Loads the initial model
        config, checkpoint_state_dict, source = self.build_config_and_checkpoint(args)

        # Creates the new model
        self.model = self.build_model_for_layer_type(config, args)

        # Inserts weights checkpoint into new model
        self.load_or_init_weights(self.model, checkpoint_state_dict, args, source)

        print(self.model, flush=True)
    
    def load_dataset(self, args):
        train_dataset = load_dataset(args.train_set, args.train_subset, split="train[:10000]")
        validation_dataset = load_dataset(args.train_set, args.train_subset, split="validation")
        test_dataset = load_dataset(args.train_set, args.train_subset, split="test")
        if 'gpt' in args.model_name:
            tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        elif 'bert' in args.model_name:
            tokenizer = RobertaTokenizer.from_pretrained("FacebookAI/roberta-base")
        self.model.resize_token_embeddings(len(tokenizer))

        def tokenize_function(examples):
            return tokenizer(examples['text'], truncation=True, padding=True, max_length=128)
        
        self.tokenizer = tokenizer
        # Tokenize Datasets
        tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
        tokenized_validation = validation_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
        tokenized_eval = test_dataset.map(tokenize_function, batched=True, remove_columns=["text"]) 

        # Set Datasets
        self.train_dataset = tokenized_train
        self.eval_dataset = tokenized_validation
        self.test_dataset = tokenized_eval

        self.datacollator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=args.mlm)

    
    def initialize_trainer(self, args):
        def preprocess_logits_for_metrics(logits, labels):
            """
            Runs on each batch. Reduces [Batch, Seq, Vocab] -> [Batch, Seq].
            This prevents the 'slowdown' by not storing the full vocab distribution.
            """
            if isinstance(logits, tuple):
                # Many HF models return (logits, past_key_values, ...)
                logits = logits[0]
            
            # We only need the argmax for Accuracy
            return logits.argmax(dim=-1)

        def compute_metrics(eval_pred):
            """
            eval_pred.predictions now contains only the argmaxed IDs.
            """
            predictions, labels = eval_pred.predictions, eval_pred.label_ids

            # 1. Shift for Causal LM (align prediction t with label t+1)
            if not args.mlm:
                predictions = predictions[:, :-1]
                labels = labels[:, 1:]

            # 2. Mask out padding (-100)
            mask = labels != -100
            
            if not np.any(mask):
                return {"accuracy": 0.0}

            # 3. Calculate Accuracy
            # Note: 'predictions' and 'labels' are now numpy arrays here
            accuracy = (predictions[mask] == labels[mask]).mean()

            return {
                "accuracy": accuracy.item()
            }

        # Define training arguments
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            eval_strategy=args.evaluation_strategy,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            weight_decay=args.weight_decay,
            eval_steps=args.eval_steps,
            max_grad_norm=args.max_grad_norm,
            num_train_epochs=args.num_train_epochs,
            save_strategy=args.save_strategy,
            save_steps=args.save_steps,
            max_steps=args.max_steps,
            optim=args.optimizer,
            lr_scheduler_type=args.lr_scheduler,
            warmup_steps=args.warmup_steps,
            logging_strategy=args.logging_strategy,
            eval_accumulation_steps=8,
            logging_first_step=True,  # Log the first step
            eval_on_start=args.eval_on_start,
            metric_for_best_model="loss",
            report_to=["wandb"],
            run_name=args.run_name
        )

        # Initialize the trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=self.datacollator,
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            callbacks=[PerplexityCallback()]
        )

    def check_metalearner_params(self):
        print("Logging L2 sums of meta-learner weights")
        for i in range(len(self.model.transformer.h)):
            c_proj_ml = self.model.transformer.h[i].mlp.c_proj.meta_learner
            c_fc_ml = self.model.transformer.h[i].mlp.c_fc.meta_learner
            print(f"h[{i}].mlp.c_proj: {get_pnorm(c_proj_ml, 'weight')}")
            print(f"h[{i}].mlp.c_fc: {get_pnorm(c_fc_ml, 'weight')}")

    def train(self):
        self.trainer.train()

    def evaluate(self):
        results = self.trainer.evaluate()
        print(results)
