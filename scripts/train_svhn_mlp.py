import os, json, copy, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, ConcatDataset
from torchvision.datasets import SVHN
from torchvision import transforms


class MLP(nn.Module):
    # depth = number of Linear layers, including output layer
    def __init__(self, width, depth, in_dim=3072, out_dim=10):
        super().__init__()
        assert depth >= 2
        layers = [nn.Flatten(), nn.Linear(in_dim, width), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.ReLU()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def train_svhn_mlp(
    width,
    depth,
    seed,
    steps=5000,
    batch_size=512,
    lr=1e-3,
    wd=1e-3,
    patience=5,
    eval_every=100,
    root="./data",
    save_dir="./trained_weights",
    use_extra=True,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.makedirs(save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    ])

    train_set = SVHN(root, split="train", transform=tfm, download=True)
    if use_extra:
        train_set = ConcatDataset([train_set, SVHN(root, split="extra", transform=tfm, download=True)])
    test_set = SVHN(root, split="test", transform=tfm, download=True)

    n_train = int(0.8 * len(train_set))
    n_hold = len(train_set) - n_train
    train_set, hold_set = random_split(
        train_set, [n_train, n_hold],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    hold_loader = DataLoader(hold_set, batch_size=2 * batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=2 * batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = MLP(width, depth).to(device)
    model.apply(init_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()

    best_acc, bad, best_state = -1.0, 0, copy.deepcopy(model.state_dict())
    step = 0

    while step < steps:
        model.train()
        for x, y in train_loader:
            if step >= steps:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            step += 1

            if step % eval_every == 0:
                acc = accuracy(model, hold_loader, device)
                print(f"step={step}, holdout_acc={acc:.4f}")

                if acc > best_acc:
                    best_acc, bad = acc, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad += 1
                    if bad >= patience:
                        step = steps
                        break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, test_loader, device)

    model_path = os.path.join(save_dir, f"MLP_{width}_{depth}_{seed}.pt")
    torch.save(
        {
            "width": width,
            "depth": depth,
            "seed": seed,
            "state_dict": model.cpu().state_dict(),
        },
        model_path,
    )

    log = {
        "width": width,
        "depth": depth,
        "seed": seed,
        "test_accuracy": test_acc,
    }
    with open(os.path.join(save_dir, "trained_results.jsonl"), "a") as f:
        f.write(json.dumps(log) + "\n")

    print(log)
    print(f"saved to: {model_path}")
    return model_path, test_acc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=1000)
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=100)
    args = p.parse_args()

    train_svhn_mlp(
        width=args.width,
        depth=args.depth,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        wd=args.wd,
        patience=args.patience,
        eval_every=args.eval_every,
    )