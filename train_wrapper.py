from transformers import TrainingArguments, Trainer, AutoModel, DataCollatorForLanguageModeling
import safetensors.torch
from models.gpt2_rMetaKAN import GPT2LMHeadModelWithMetaRKAN, get_pnorm, load_gpt2_meta_learners, swap_gpt2_meta_state_dict
from models.gpt2_rRational import GPT2LMHeadModelWithReducedRat, swap_reduced_state_dict, initialize_reducedrat_layers
from models.roberta_rMetaKAN import RobertaMetaRKANForMaskedLM, load_roberta_meta_learners
from transformers import GPT2LMHeadModel, GPT2Config, GPT2Tokenizer
from transformers import RobertaConfig, RobertaForMaskedLM, RobertaTokenizer
from datasets import load_dataset
from utils import strip_state_dict_prefix, add_prefix_to_state_dict, build_config_checkpoint, build_model_for_layer_type, freeze_modules
import torch
import torch.nn.functional as F
import sys
import time

# STOP_REQUESTED = False

class GradNormTrainer(Trainer):
    def training_step(self, model, inputs, num_items_in_batch) -> torch.Tensor:
        """
        1) do the normal forward+backward (but *not* optimizer.step/zero_grad)
        2) grab all of the .grad’s off of model.parameters()
        3) compute norms
        4) call self.log(...) so that Trainer will tensorboard/wandb/log them
        5) return the loss (Trainer will still do optimizer.step & zero_grad & logging on its own schedule)
        """
        # 1) do forward + backward
        loss = super().training_step(model, inputs, num_items_in_batch)

        # 2) collect all gradients
        grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
        if len(grads) == 0:
            # maybe nothing to do
            return loss

        # 3) compute the total norm
        total_norm = torch.norm(torch.stack([g.norm(2) for g in grads])).cpu().item()

        # 4) log it
        #   on_step=True means it will appear in the step-wise logs
        #   on_epoch=False so it won’t be averaged into epoch logs

        # 5) (optionally) also log *per-parameter* norms
        for name, p in model.named_parameters():
            if p.grad is not None:
                gn = p.grad.detach().norm(2).cpu().item()
                # prefixing with grad_norm/ per-param
                print(f"grad_norm/{name}", gn)

        return loss
    
    
    def log(self, logs, start_time=None):
        super().log(logs, start_time)
        sys.stdout.flush()
        sys.stderr.flush()


class TrainerWrapper:
    def __init__(self, args):
        torch.manual_seed(seed=args.seed)
        self.resume_from_checkpoint = args.resume_from_checkpoint
        self.checkpoint_path = args.checkpoint_path
        self.load_model(args)
        self.load_dataset(args)
        self.initialize_trainer(args)

    @classmethod
    def add_arguments(self, parser):
        parser.add_argument("--model_name", type=str, default="facebook/nllb-200-distilled-600M", help="Model name")
        parser.add_argument("--checkpoint_path", type=str, default=None, help="The path to the checkpoint")
        parser.add_argument("--meta_learner_path", type=str, default=None, help="The path to the pretrained meta-learners")
        parser.add_argument("--swap_from_path", type=str, default=None)
        parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")
        parser.add_argument("--logging_dir", type=str, default="./logs", help="Logging directory")
        parser.add_argument("--layer_type", type=str, default="mlp", choices=["mlp", "kan", "reduced"])
        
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
        parser.add_argument("--resume_from_checkpoint", action="store_true", help="Resume from checkpoint")
        parser.add_argument("--metric_for_best_model", type=str, default="loss", help="Metric for best model")
        parser.add_argument("--eval_on_start", action="store_true")

        parser.add_argument("--train_set", type=str, default="iwslt2017", help="Training dataset")
        parser.add_argument("--train_subset", type=str, default="iwslt2017-en-de", help="Validation dataset")
        parser.add_argument("--eval_set", type=str, default="iwslt2017", help="Evaluation dataset")
        parser.add_argument("--eval_subset", type=str, default="iwslt2017-en-de", help="Evaluation subset")
        

        parser.add_argument("--seed", type=int, default=1)
        parser.add_argument("--plot_attention", action="store_true")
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
    
    
    def insert_weights(self, args):
        if 'safetensor' in args.checkpoint_path:
            checkpoint_state_dict = safetensors.torch.load_file(args.checkpoint_path, device='cuda' if torch.cuda.is_available() else 'cpu')
        elif '.' not in args.checkpoint_path:
            checkpoint_state_dict = AutoModel.from_pretrained(args.checkpoint_path).state_dict()
        else:
            checkpoint_state_dict = torch.load(args.checkpoint_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
        
        if args.custom_module == "reduced_rational" :
            checkpoint_state_dict = swap_reduced_state_dict(strip_state_dict_prefix(checkpoint_state_dict), strip_state_dict_prefix(self.model.state_dict()), args)
        elif args.custom_module == "dense_rational":
            checkpoint_state_dict = swap_dense_state_dict(strip_state_dict_prefix(checkpoint_state_dict), strip_state_dict_prefix(self.model.state_dict()), args)
        elif args.custom_module == "meta_dense_rational":
            checkpoint_state_dict = swap_gpt2_meta_state_dict(strip_state_dict_prefix(checkpoint_state_dict), strip_state_dict_prefix(self.model.state_dict()), args)
        
        missing_keys, unexpected_keys = self.model.load_state_dict(add_prefix_to_state_dict(checkpoint_state_dict), strict=False)
    
        if missing_keys:
            print("Missing keys:", missing_keys)
        if unexpected_keys:
            print("Unexpected keys:", unexpected_keys)
        

    def build_config_and_checkpoint(self, args):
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
            model_class = GPT2LMHeadModelWithMetaRKAN if args.layer_type == "kan" else GPT2LMHeadModelWithReducedRat if args.layer_type == "reduced" else GPT2LMHeadModel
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
            if args.layer_type == "reduced":
                initialize_reducedrat_layers(model)
            return

        # We have a checkpoint
        if args.layer_type == "kan":
            # KAN-specific state-dict surgery
            checkpoint_state_dict = swap_gpt2_meta_state_dict(
                checkpoint_state_dict,
                strip_state_dict_prefix(model.state_dict()),
                args,
            )
            missing_keys, unexpected_keys = model.load_state_dict(
                add_prefix_to_state_dict(checkpoint_state_dict),
                strict=False,
            )
            # print("Checking metalearner params after loading state dict")
            # self.check_metalearner_params()
            if missing_keys:
                print("Missing keys:", missing_keys)
            if unexpected_keys:
                print("Unexpected keys:", unexpected_keys)
        elif args.layer_type == "reduced":
            checkpoint_state_dict = swap_reduced_state_dict(
                checkpoint_state_dict,
                strip_state_dict_prefix(model.state_dict()),
                args,
            )
            missing_keys, unexpected_keys = model.load_state_dict(
                add_prefix_to_state_dict(checkpoint_state_dict),
                strict=False,
            )
            if missing_keys:
                print("Missing keys:", missing_keys)
            if unexpected_keys:
                print("Unexpected keys:", unexpected_keys)
        else:
            # Non-KAN branch
            if source == "swap_from_path":
                raise Exception("Not implemented swap_from_path with MLP yet!")
            missing_keys, unexpected_keys = model.load_state_dict(
                checkpoint_state_dict,
                strict=False,
            )
            if missing_keys:
                print("Missing keys:", missing_keys)
            if unexpected_keys:
                print("Unexpected keys:", unexpected_keys)
   

    def load_model(self, args):
        config, checkpoint_state_dict, source = self.build_config_and_checkpoint(args)
        self.model = self.build_model_for_layer_type(config, args)
        self.load_or_init_weights(self.model, checkpoint_state_dict, args, source)
        # self.register_grad_divisors(self.model, args)
        print(self.model, flush=True)
    
    def load_dataset(self, args):
        train_dataset = load_dataset(args.train_set, args.train_subset, split="train")
        validation_dataset = load_dataset(args.train_set, args.train_subset, split="validation[:1000]")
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
        tokenized_train = train_dataset.map(tokenize_function, batched=True)
        tokenized_validation = validation_dataset.map(tokenize_function, batched=True)
        tokenized_eval = test_dataset.map(tokenize_function, batched=True) 

        # Set Datasets
        self.train_dataset = tokenized_train
        self.eval_dataset = tokenized_validation
        self.test_dataset = tokenized_eval

        self.datacollator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=args.mlm)

    
    def initialize_trainer(self, args):
        def compute_metrics(eval_pred):
                logits, labels = eval_pred.predictions, eval_pred.label_ids

                # Convert numpy arrays to PyTorch tensors
                logits = torch.tensor(logits[:, :-1])
                labels = torch.tensor(labels[:, 1:])

                # Mask out tokens where label_id is -100 (e.g., padding)
                mask = labels != -100
                masked_labels = labels[mask]
                masked_logits = logits[mask]

                if masked_labels.numel() == 0:
                    # If all labels are masked, return default values
                    return {
                        "accuracy": 0.0,
                        "perplexity": float('inf')
                    }

                # Compute cross-entropy loss
                # Note: F.cross_entropy expects logits and targets, and is numerically stable
                loss = F.cross_entropy(masked_logits, masked_labels, reduction='mean')

                # Compute perplexity as the exponentiation of the loss
                perplexity = torch.exp(loss)

                # Compute accuracy
                with torch.no_grad():
                    predictions = torch.argmax(masked_logits, dim=1)
                    correct = (predictions == masked_labels).float()
                    accuracy = correct.mean()

                # Convert tensors to Python floats for compatibility
                return {
                    "accuracy": accuracy.item(),
                    "perplexity": perplexity.item()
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
            warmup_steps=args.warmup_steps,
            logging_strategy=args.logging_strategy,
            eval_accumulation_steps=1,
            metric_for_best_model=args.metric_for_best_model,
            logging_first_step=True,  # Log the first step
            log_level="info",  # Set the logging level
            log_level_replica="info",  # Set the logging level for replicas
            eval_on_start=args.eval_on_start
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
        )
    
    def check_metalearner_params(self):
        print("Logging L2 sums of meta-learner weights")
        for i in range(len(self.model.transformer.h)):
            c_proj_ml = self.model.transformer.h[i].mlp.c_proj.meta_learner
            c_fc_ml = self.model.transformer.h[i].mlp.c_fc.meta_learner
            print(f"h[{i}].mlp.c_proj: {get_pnorm(c_proj_ml, 'weight')}")
            print(f"h[{i}].mlp.c_fc: {get_pnorm(c_fc_ml, 'weight')}")

    def train(self):
        checkpoint = self.resume_from_checkpoint
        if type(self.checkpoint_path) == str:
            checkpoint = self.checkpoint_path # prioritize specified path over boolean switch
            print(f"Loading checkpoint from {checkpoint}")
        elif checkpoint:
            print(f"Loading last saved checkpoint from {self.output_dir}")
        self.trainer.train(resume_from_checkpoint=checkpoint)

    def evaluate(self):
        results = self.trainer.evaluate()
        print(results)
