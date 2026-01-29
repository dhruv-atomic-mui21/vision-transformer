"""
Vision Transformer (ViT) Image Classification

Main entry point for training, inference, and model management.
"""

import argparse
import torch
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Vision Transformer CLI')
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train model')
    train_parser.add_argument('--data-dir', type=str, required=True)
    train_parser.add_argument('--epochs', type=int, default=100)
    train_parser.add_argument('--batch-size', type=int, default=32)
    train_parser.add_argument('--lr', type=float, default=1e-4)
    train_parser.add_argument('--num-classes', type=int, required=True)
    train_parser.add_argument('--checkpoint-dir', type=str, default='checkpoints')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Predict image')
    predict_parser.add_argument('--image', type=str, required=True)
    predict_parser.add_argument('--model', type=str, default=None)
    predict_parser.add_argument('--top-k', type=int, default=5)
    
    # Export command
    export_parser = subparsers.add_parser('export', help='Export model')
    export_parser.add_argument('--checkpoint', type=str, required=True)
    export_parser.add_argument('--output', type=str, required=True)
    export_parser.add_argument('--format', choices=['onnx', 'torchscript'], default='onnx')
    
    # Serve command
    serve_parser = subparsers.add_parser('serve', help='Start API server')
    serve_parser.add_argument('--host', type=str, default='0.0.0.0')
    serve_parser.add_argument('--port', type=int, default=8000)
    
    args = parser.parse_args()
    
    if args.command == 'train':
        from src.train import train_vit
        train_vit(
            train_dir=f"{args.data_dir}/train",
            val_dir=f"{args.data_dir}/val",
            num_classes=args.num_classes,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            checkpoint_dir=args.checkpoint_dir
        )
    
    elif args.command == 'predict':
        from src.classifier import ViTClassifier
        classifier = ViTClassifier(model_name=args.model) if args.model else ViTClassifier()
        predictions = classifier.predict(args.image, top_k=args.top_k)
        for pred in predictions:
            print(f"{pred['label']}: {pred['confidence']:.2%}")
    
    elif args.command == 'export':
        from src.export import export_to_onnx, export_to_torchscript
        checkpoint = torch.load(args.checkpoint)
        
        from src.model import create_vit_base
        model = create_vit_base()
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if args.format == 'onnx':
            export_to_onnx(model, args.output)
        else:
            export_to_torchscript(model, args.output)
    
    elif args.command == 'serve':
        import uvicorn
        uvicorn.run('api.main:app', host=args.host, port=args.port, reload=True)
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
