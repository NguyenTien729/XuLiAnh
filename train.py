"""Huấn luyện: python train.py --task mnist|shapes --epochs 5."""
import argparse
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from networks import CNN, SHAPE_LABELS
from imaging import tensor_from_mask

ROOT = Path(__file__).resolve().parent


class Shapes(Dataset):
    """Bốn loại hình riêng biệt và lớp khác; seed cố định để tái lập."""
    def __init__(self, count, seed):
        self.count, self.seed = count, seed

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = random.Random(self.seed + index)
        label = index % len(SHAPE_LABELS)
        image = Image.new('L', (96, 96), 0)
        draw = ImageDraw.Draw(image)
        w = rng.randint(32, 56)
        h = w
        if label == 3:
            # Chữ nhật có tỉ lệ cạnh >= 1,4 để tách rõ với vuông.
            h = rng.randint(18, int(w / 1.4))
            if rng.random() < .5:
                w, h = h, w
        elif label == 2:
            h = rng.randint(30, 56)
        x = (96-w)//2 + rng.randint(-3, 3)
        y = (96-h)//2 + rng.randint(-3, 3)
        box = (x, y, x+w, y+h)
        fill = 255 if rng.random() < .5 else None
        stroke = rng.randint(2, 6)
        if label == 0:
            draw.ellipse(box, fill=fill, outline=255, width=stroke)
        elif label in (1, 3):
            draw.rectangle(box, fill=fill, outline=255, width=stroke)
        elif label == 2:
            points = [(x+rng.randint(w//4, 3*w//4),y),(x+w,y+h),(x,y+h)]
            if fill:
                draw.polygon(points, fill=255)
            else:
                draw.line(points + [points[0]], fill=255, width=stroke, joint='curve')
        else:
            if rng.random() < .5:
                draw.line([(x,y),(x+w,y+h)], fill=255, width=stroke)
            else:
                points = [(48+int(24*np.cos(a)),48+int(24*np.sin(a)))
                          for a in np.linspace(0, 2*np.pi, 6)[:-1]]
                if fill:
                    draw.polygon(points, fill=255)
                else:
                    draw.line(points + [points[0]], fill=255, width=stroke, joint='curve')
        image = image.rotate(rng.uniform(-180, 180), resample=Image.Resampling.BILINEAR)
        return tensor_from_mask(np.asarray(image) > 100, 64), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['mnist', 'shapes'], required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs và batch-size phải lớn hơn 0')
    torch.manual_seed(42)
    if args.task == 'mnist':
        transform = transforms.ToTensor()
        train = datasets.MNIST(ROOT/'data', train=True, download=True, transform=transform)
        test = datasets.MNIST(ROOT/'data', train=False, download=True, transform=transform)
        classes = 10
    else:
        train, test, classes = Shapes(10000, 42), Shapes(2000, 100000), len(SHAPE_LABELS)
        print('Thứ tự nhãn:', ', '.join(SHAPE_LABELS))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CNN(classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    print(f'Device: {device}', flush=True)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        model.eval()
        correct = 0
        confusion = torch.zeros(classes, classes, dtype=torch.int64)
        with torch.inference_mode():
            for inputs, labels in test_loader:
                predicted = model(inputs.to(device)).argmax(1).cpu()
                correct += (predicted == labels).sum().item()
                confusion += torch.bincount(labels * classes + predicted, minlength=classes**2).reshape(classes, classes)
        print(f'Epoch {epoch+1}/{args.epochs}: loss={total_loss/len(train):.4f}, test accuracy={correct/len(test):.2%}', flush=True)
    output = ROOT/'models'
    output.mkdir(exist_ok=True)
    torch.save(model.cpu().state_dict(), output/f'{args.task}.pt')
    print('Ma trận nhầm lẫn (hàng: nhãn thật, cột: dự đoán):\n', confusion.numpy())
    print(f'Đã lưu {output / (args.task + ".pt")}')


if __name__ == '__main__':
    main()
