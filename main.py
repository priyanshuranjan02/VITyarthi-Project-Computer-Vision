import argparse
import os
import torch

from src.train import train_model
from src.inference import remove_background
from src.model import U2NETP


def main():
    parser = argparse.ArgumentParser(description="AI Background Removal using U2-Net")

    # Modes
    parser.add_argument('--mode', required=True, choices=['train', 'infer'],
                        help="Choose mode: train or infer")

    # Training params
    parser.add_argument('--epochs', type=int, default=3, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=2, help="Batch size")

    # Inference params
    parser.add_argument('--input', type=str, help="Input image or folder path")
    parser.add_argument('--output', type=str, help="Output image or folder path")

    parser.add_argument('--bg', type=str, default="white", help="Background type: white / black")

    args = parser.parse_args()

    # Initialize model
    model = U2NETP(3, 1)

    # ---------------- TRAIN ----------------
    if args.mode == "train":
        print("Starting training...")

        train_model(
            model=model,
            image_dir="dataset/images",
            mask_dir="dataset/masks",
            epochs=args.epochs,
            batch_size=args.batch_size
        )

    # ---------------- INFERENCE ----------------
    elif args.mode == "infer":
        if not args.input or not args.output:
            print("❌ Please provide --input and --output paths for inference")
            return

        if not os.path.exists("models/u2net.pth"):
            print("❌ Model not found. Train first!")
            return

        print("Loading model...")
        model.load_state_dict(torch.load("models/u2net.pth", map_location="cpu"))

        # Single image
        if os.path.isfile(args.input):
            remove_background(model, args.input, args.output, args.bg)
            print(f"✅ Output saved at {args.output}")

        # Folder mode (batch processing)
        elif os.path.isdir(args.input):
            os.makedirs(args.output, exist_ok=True)

            for file in os.listdir(args.input):
                input_path = os.path.join(args.input, file)
                output_path = os.path.join(args.output, file)

                remove_background(model, input_path, output_path)

            print(f"✅ Batch processing done. Outputs saved in {args.output}")

        else:
            print("❌ Invalid input path")


if __name__ == "__main__":
    main()