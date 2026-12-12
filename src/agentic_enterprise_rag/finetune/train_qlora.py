import argparse


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    a = ap.parse_args(argv)

    from datasets import load_dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    model_kwargs = {}
    if a.four_bit:
        import torch
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                  bnb_4bit_compute_dtype=torch.bfloat16)
    dataset = load_dataset("json", data_files=a.data, split="train")           # rows have a "messages" list (chat format)
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules="all-linear")
    config = SFTConfig(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=2,
                       gradient_accumulation_steps=4, logging_steps=5, save_strategy="no", model_init_kwargs=model_kwargs)
    trainer = SFTTrainer(model=a.base, args=config, train_dataset=dataset, peft_config=peft_config)
    trainer.train()
    trainer.save_model(a.out)
    print("adapter saved to", a.out)


if __name__ == "__main__":
    main()
