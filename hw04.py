#Name: Sashwat Somas
#NetID: ss4194
#aid: https://pytorch.org/docs/stable/autograd.html, https://pytorch.org/vision/stable/models.html, class lecture materials

import argparse
import json
import numpy as np
import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dnn",
        required=False,
        type=str,
        default="convnext",
        choices=["convnext", "alexnet", "swin"],
        help="Model to use for feature extraction."
    )
    parser.add_argument(
        "--image",
        required=True,
        type=str,
        help="Path to an image file for feature extraction."
    )
    parser.add_argument(
        "--classname",
        required=False,
        type=str,
        default=None,
        help="Name of the class whose saliency map we want to save. Top 3 features if None."
    )
    parser.add_argument(
        "--output",
        required=True,
        type=str,
        help="Path prefix to save the extracted features."
    )

    args = parser.parse_args()

    with open("net_classids.json", "r") as f:
        class_locations = json.load(f)

    test_image = Image.open(args.image).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    input_data = transform(test_image).unsqueeze(0).requires_grad_(True)

    if args.dnn == "convnext":
        model = models.convnext_tiny(weights="DEFAULT")
    elif args.dnn == "alexnet":
        model = models.alexnet(weights="DEFAULT")
    elif args.dnn == "swin":
        model = models.swin_t(weights="DEFAULT")

    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    original = test_image.resize((224, 224))
    original.save(f"{args.output}_original.png")

    if args.classname is not None:
        if args.classname not in class_locations:
            raise ValueError("Class not found in net_classids.json")

        class_idx = int(class_locations[args.classname])

        output = model(input_data)

        model.zero_grad()
        if input_data.grad is not None:
            input_data.grad.zero_()

        output[0, class_idx].backward()

        grad = input_data.grad.detach().cpu().numpy()[0]
        grad = np.abs(grad)
        grad = np.transpose(grad, (1, 2, 0))

        grad = grad - grad.min()
        if grad.max() > 0:
            grad = grad / grad.max()
        grad = (grad * 255).astype(np.uint8)

        saliency = Image.fromarray(grad)
        saliency.save(f"{args.output}_saliency.png")

    else:
        if args.dnn == "swin":
            feature_maps = model.features(input_data)
            feature_maps = model.norm(feature_maps)

            fm = feature_maps.detach().cpu().numpy()[0]
            scores = np.sum(np.abs(fm), axis=(0, 1))
        else:
            feature_maps = model.features(input_data)

            fm = feature_maps.detach().cpu().numpy()[0]
            scores = np.sum(np.abs(fm), axis=(1, 2))

        top3 = np.argsort(scores)[-3:]

        masks = []

        for idx in top3:
            model.zero_grad()
            if input_data.grad is not None:
                input_data.grad.zero_()

            if args.dnn == "swin":
                feature_maps[0, :, :, idx].sum().backward(retain_graph=True)
            else:
                feature_maps[0, idx].sum().backward(retain_graph=True)

            grad = input_data.grad.detach().cpu().numpy()[0]
            grad = np.abs(grad)
            grad = np.sum(grad, axis=0)

            grad = grad - grad.min()
            if grad.max() > 0:
                grad = grad / grad.max()
            grad = (grad * 255).astype(np.uint8)

            masks.append(grad)

        saliency = np.stack(masks, axis=2)
        saliency = Image.fromarray(saliency)
        saliency.save(f"{args.output}_saliency.png")

    saliency_img = Image.open(f"{args.output}_saliency.png").convert("RGB").resize((224, 224))

    original_np = np.array(original).astype(np.float32)
    saliency_np = np.array(saliency_img).astype(np.float32)

    combined = 0.5 * original_np + 0.5 * saliency_np
    combined = np.clip(combined, 0, 255).astype(np.uint8)

    combined_img = Image.fromarray(combined)
    combined_img.save(f"{args.output}_combined.png")