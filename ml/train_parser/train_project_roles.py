"""Train a small contextual classifier on synthetic project sections; export for CPU inference."""

import random
import textwrap

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from backend.project_roles import MODEL, ROLES, windows


def section(rng, held_out):
    names = (
        ("Orbit Desk", "ZENITH", "FieldLog 2.0", "কৃষি সহায়তা")
        if held_out
        else (
            "Campus Portal",
            "MAILROOM",
            "PayFlow",
            "Shop 3.0",
            "সেবা কেন্দ্র",
            "City Planner",
            "myNotes",
            "Cloud Inventory Management Portal",
            "Open Source SDK",
            "অনলাইন দোকান",
            "হিসাব",
            "পাঠাগার",
            "স্মার্ট কৃষি বাজার",
        )
    )
    descriptions = (
        (
            "Managed calendars, billing, and patient scheduling with secure role permissions.",
            "A mobile client for monitoring deliveries across multiple regional warehouses.",
            "দৈনিক হিসাব সংরক্ষণ এবং প্রতিবেদন তৈরির ব্যবস্থা।",
        )
        if held_out
        else (
            "Built a responsive dashboard with charts, reports, and notifications.",
            "Implemented role management and login for users across the network.",
            "The platform provides access to messages, alerts, history, and preferences.",
            "A system for handling orders, stock, shipping, returns and tracking.",
            "Reduced loading time by 40% with caching and automatic refresh.",
            "Developed integrations with external services and API documentation.",
            "শিক্ষার্থীদের জন্য অনলাইনে আবেদন ও তথ্য অনুসন্ধানের ব্যবস্থা।",
            "Designed a backend for online orders",
            "Enabled data exports, group access, and message delivery.",
            "নতুন তথ্য দেখার সুযোগ।",
            "তথ্য সংরক্ষণ করা যায়।",
            "Dashboard for tracking customer transactions.",
            "Fixed bugs",
            "Improved performance",
            "Optimized workflows with automated retries and backup jobs",
        )
    )
    tools = (
        ("Julia", "Swift", "Redis", "Azure Functions", "Kotlin", "Figma")
        if held_out
        else ("Go", "React", "Python", "SQL Server", "Node.js", "Docker", "C#", ".NET 8", "git", "Tailwind CSS", "Vue")
    )
    samples = []
    for _ in range(rng.randint(1, 5)):
        name = rng.choice(names)
        width = rng.randint(32, 105)
        style = rng.randrange(6)
        bullet = rng.choice(["• ", "- ", ""])
        if style in (1, 2):
            name += rng.choice([" - ", " | ", " – "]) + rng.choice(["Web Application", "Online Service", "2020 - 2022"])
        if style == 3:
            name = "• " + name + " - a service for managing online payments: "
        if style == 4:
            name = "• " + name + ": "
        if style == 5:
            name = "• " + name
            style = 0
        if style < 3:
            samples.append((name, "title"))
        stack = ", ".join(rng.sample(tools, rng.randint(2, len(tools))))
        position = rng.randrange(3)
        if position == 0 and style < 3:
            for k, line in enumerate(textwrap.wrap(stack, width)):
                samples.append((line, "continuation" if k else "stack"))
        link = rng.choice(["github.com/org/demo | gitlab.com/team/app", "https://example.org", "Source: Link"])
        if rng.random() < 0.35 and style < 3:
            samples.append((link, "link"))
        for j in range(rng.randint(1, 3)):
            inline = style >= 3 and j == 0
            body = rng.choice(descriptions)
            if inline:
                first, _, body = body.partition(" ")
                samples.append((name + first, "title"))
            for k, line in enumerate(textwrap.wrap(body, width)):
                samples.append(((bullet if not inline and not k else "") + line, "body"))
        if position == 1:
            prefix = rng.choice(["Tech: ", "Tools & Languages used: ", "Stack: ", "প্রযুক্তি: "])
            for k, line in enumerate(textwrap.wrap(prefix + stack, width)):
                samples.append((line, "continuation" if k else "stack"))
        if rng.random() < 0.3:
            samples.append((link, "link"))
    return samples


def dataset(count, held_out, device):
    rng = random.Random(73 if held_out else 42)
    x, y = [], []
    for _ in range(count):
        rows = section(rng, held_out)
        x.append(windows([line for line, _ in rows]))
        y.extend(ROLES.index(role) for _, role in rows)
    return torch.tensor(np.concatenate(x), device=device), torch.tensor(y, device=device)


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = dataset(15000, False, device)
    test, labels = dataset(800, True, device)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, len(ROLES))
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(18):
        for ids in torch.randperm(len(x), device=device).split(1024):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            loss.backward()
            opt.step()
    model = nn.Sequential(model.cpu(), nn.Softmax(dim=1)).eval()
    test = test.cpu()
    torch.onnx.export(
        model,
        test[:2],
        str(MODEL),
        input_names=["lines"],
        output_names=["scores"],
        dynamic_axes={"lines": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    scores = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"]).run(None, {"lines": test.numpy()})[0]
    np.testing.assert_allclose(scores, model(test).detach().numpy(), atol=1e-5)
    print(device, len(x), len(test), "accuracy", (scores.argmax(1) == labels.cpu().numpy()).mean())
    print("rows=true, columns=predicted", ROLES)
    print(
        torch.bincount(labels.cpu() * len(ROLES) + torch.tensor(scores.argmax(1)), minlength=len(ROLES) ** 2).reshape(
            len(ROLES), -1
        )
    )


if __name__ == "__main__":
    main()
