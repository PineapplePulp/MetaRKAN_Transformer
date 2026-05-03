from transformers import TrainingArguments, Trainer, AutoModel, DataCollatorForLanguageModeling
import safetensors.torch
from models.gpt2_rMetaKAN import GPT2ForSequenceClassificationWithMetaRKAN, get_pnorm, load_gpt2_meta_learners, swap_gpt2_meta_state_dict
from models.roberta_rMetaKAN import RobertaMetaRKANForSequenceClassification, load_roberta_meta_learners, swap_roberta_meta_state_dict
from transformers import GPT2ForSequenceClassification, GPT2Config, GPT2Tokenizer
from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer
from utils import build_config_checkpoint, build_model_for_layer_type
import torch
import numpy as np
from transformers import DataCollatorWithPadding, EvalPrediction
import evaluate
import datasets
from huggingface_hub import snapshot_download
from transformers import TrainerCallback


class StepTimingCallback(TrainerCallback):
    def __init__(self, warmup_steps=10, print_every=10):
        self.warmup_steps = warmup_steps
        self.print_every = print_every
        self.step_times = []

        self.start_time = None
        self.measure_this_step = False

    def on_step_begin(self, args, state, control, **kwargs):
        # Decide once, here, whether this step should be timed.
        self.measure_this_step = state.global_step >= self.warmup_steps

        if self.measure_this_step:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.start_time = time.perf_counter()
        else:
            self.start_time = None

    def on_step_end(self, args, state, control, **kwargs):
        if not self.measure_this_step or self.start_time is None:
            return

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - self.start_time
        self.step_times.append(elapsed)

        # Print every N measured steps
        if len(self.step_times) % self.print_every == 0:
            avg_step_time = sum(self.step_times[-self.print_every:]) / self.print_every

            # This is per-process batch size times visible GPUs.
            # For single-GPU training this is usually fine.
            bs = args.per_device_train_batch_size * max(1, args.n_gpu)
            samples_per_sec = bs / avg_step_time

            print(
                f"\n=== Timing Summary @ global_step={state.global_step} ===",
                flush=True
            )
            print(
                f"Avg step time over last {self.print_every} measured steps: "
                f"{avg_step_time:.4f} sec",
                flush=True
            )
            print(
                f"Samples/sec: {samples_per_sec:.2f}",
                flush=True
            )


class GradientDebugCallback(TrainerCallback):
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step > 3:  # only check first few steps
            return
        
        print(f"\n--- Step {state.global_step} ---")
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"{name}: NO GRADIENT")
            elif torch.isnan(param.grad).any():
                print(f"{name}: NaN GRADIENT ⚠️")
            elif param.grad.norm() == 0:
                print(f"{name}: ZERO GRADIENT")
            else:
                print(f"{name}: {param.grad.norm():.6f}")


class FineTuneWrapper:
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
        parser.add_argument("--metric_for_best_model", type=str, default="loss", help="Metric for best model")
        parser.add_argument("--eval_on_start", action="store_true")
        parser.add_argument("--lr_scheduler", type=str, default="linear", help="lr scheduler")
        parser.add_argument("--optimizer", type=str, default="adamw_torch", help="optimizer")
        parser.add_argument("--train_set", type=str, default="iwslt2017", help="Training dataset")
        parser.add_argument("--train_subset", type=str, default="iwslt2017-en-de", help="Validation dataset")
        parser.add_argument("--eval_set", type=str, default="iwslt2017", help="Evaluation dataset")
        parser.add_argument("--eval_subset", type=str, default="iwslt2017-en-de", help="Evaluation subset")
        

        parser.add_argument("--seed", type=int, default=1)
        parser.add_argument("--plot_attention", action="store_true")

        #Model hyperparameters
        parser.add_argument("--custom_module", type=str, default="")
        parser.add_argument("--modules_to_include", nargs='+', default=[])
        parser.add_argument("--modules_to_freeze", nargs='+', default=[])
        parser.add_argument("--numerator_degree", type=int, default=4)
        parser.add_argument("--denominator_degree", type=int, default=3)
        parser.add_argument("--insert_different_weights", action="store_true")
        parser.add_argument("--bias", action="store_true")
        parser.add_argument("--v_proj", action="store_true")
        parser.add_argument("--hidden_dim", type=int, default=32)
        parser.add_argument("--n_layer", type=int, default=12)
        parser.add_argument("--n_embd", type=int, default=768)
        parser.add_argument("--n_head", type=int, default=12)
        parser.add_argument("--n_inner", type=int, default=4*768)
        parser.add_argument("--gate_coeff", type=float, default=None)
        parser.add_argument("--mlm", action="store_true")
        parser.add_argument("--kernel", choices=["rational", "hermite"], default="hermite")
        

    def build_config_and_checkpoint(self, args):
        if args.snapshot_download:
            snapshot_download(
                repo_id=args.snapshot_download, 
                local_dir=args.swap_from_path,
                local_dir_use_symlinks=False  # Set to False to get real files, not links
            )
    
        if 'gpt' in args.model_name.lower():
            config_class, pretrained_model_class = GPT2Config, GPT2ForSequenceClassification
        elif 'bert' in args.model_name.lower():
            config_class, pretrained_model_class = RobertaConfig, RobertaForSequenceClassification
        else:
            raise NotImplementedError
        config, checkpoint_state_dict, source = build_config_checkpoint(args, config_class=config_class, pretrained_model_class=pretrained_model_class)
        num_labels = 3 if args.train_subset == "mnli" else (1 if args.train_subset == "stsb" else 2)
        config.num_labels = num_labels
        return config, checkpoint_state_dict, source


    def build_model_for_layer_type(self, config, args):
        if 'gpt' in args.model_name.lower():
            model_class = GPT2ForSequenceClassificationWithMetaRKAN if args.layer_type == "kan" else GPT2ForSequenceClassification
            load_meta_learner_func = load_gpt2_meta_learners
        elif 'bert' in args.model_name.lower():
            model_class = RobertaMetaRKANForSequenceClassification if args.layer_type == "kan" else RobertaForSequenceClassification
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
        # NEW: Load the raw datasets directly using the task name
        raw_datasets = datasets.load_dataset("glue", args.train_subset)
        if 'gpt' in args.model_name:
            tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        elif 'bert' in args.model_name:
            tokenizer = RobertaTokenizer.from_pretrained("FacebookAI/roberta-base")
        self.model.resize_token_embeddings(len(tokenizer))

        task_to_keys = {
            "cola": ("sentence", None),
            "mnli": ("premise", "hypothesis"),
            "mrpc": ("sentence1", "sentence2"),
            "qnli": ("question", "sentence"),
            "qqp": ("question1", "question2"),
            "rte": ("sentence1", "sentence2"),
            "sst2": ("sentence", None),
            "stsb": ("sentence1", "sentence2"),
            "wnli": ("sentence1", "sentence2"),
        }
        sentence1_key, sentence2_key = task_to_keys[args.train_subset]

        def tokenize_function(examples):
            args_tupl = (
                (examples[sentence1_key],) if sentence2_key is None 
                else (examples[sentence1_key], examples[sentence2_key])
            )
            return tokenizer(*args_tupl, padding="max_length", max_length=args.max_seq_length, truncation=True)

        tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)

        self.train_dataset = tokenized_datasets["train"]
        self.eval_dataset = tokenized_datasets["validation_matched" if args.train_subset == "mnli" else "validation"]
        
        self.datacollator = DataCollatorWithPadding(tokenizer=tokenizer)
        self.tokenizer = tokenizer

    def initialize_trainer(self, args):
        # Load standard GLUE metrics
        metric = evaluate.load("glue", args.train_subset)

        def compute_metrics(p: EvalPrediction):
            preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
            if args.train_subset == "stsb":
                preds = np.squeeze(preds)
            else:
                preds = np.argmax(preds, axis=1)
            
            return metric.compute(predictions=preds, references=p.label_ids)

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
            eval_accumulation_steps=1,
            logging_first_step=True,  # Log the first step
            # GLUE usually uses accuracy or f1 for "best" model
            metric_for_best_model="accuracy" if args.train_subset != "cola" else "matthews_correlation",
            report_to=["wandb"],
            eval_on_start=args.eval_on_start,
            run_name=args.run_name
        )
            

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=self.datacollator,
            compute_metrics=compute_metrics,
            callbacks=[StepTimingCallback(warmup_steps=10, print_every=10), GradientDebugCallback()]
        )

    def train(self):
        self.trainer.train()

    def evaluate(self):
        results = self.trainer.evaluate()
        print(results)
