import time
from transformers import TrainerCallback

class ProgressMetricsCallback(TrainerCallback):
    def __init__(self):
        super().__init__()
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        print(f"\n[TRAINING STARTED] Total Steps: {state.max_steps} | Total Epochs: {args.num_train_epochs}\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or state.max_steps == 0:
            return
        
        current_step = state.global_step
        total_steps = state.max_steps
        pct = (current_step / total_steps) * 100
        elapsed = time.time() - self.start_time

        # Extract primary metrics
        train_loss = logs.get("loss", "N/A")
        eval_loss = logs.get("eval_loss", "N/A")
        lr = logs.get("learning_rate", "N/A")

        if isinstance(train_loss, float):
            train_loss = f"{train_loss:.4f}"
        if isinstance(eval_loss, float):
            eval_loss = f"{eval_loss:.4f}"
        if isinstance(lr, float):
            lr = f"{lr:.2e}"

        print(
            f"Step [{current_step}/{total_steps}] ({pct:5.1f}%) | "
            f"Epoch {logs.get('epoch', 0):.2f} | "
            f"Train Loss: {train_loss} | "
            f"Eval Loss: {eval_loss} | "
            f"LR: {lr} | "
            f"Elapsed: {elapsed/60:.1f}m"
        )