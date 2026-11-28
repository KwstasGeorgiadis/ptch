import sys
from pathlib import Path

THESIS_PARENT = Path("/Users/kostas/dev/git/aNCA")

if not (THESIS_PARENT / "thesis" / "model.py").exists():
    raise FileNotFoundError(
        "Set THESIS_PARENT to the folder containing your thesis folder."
    )
if str(THESIS_PARENT) not in sys.path:
    sys.path.insert(0, str(THESIS_PARENT))

import hashlib
import json
import random
import time
from functools import lru_cache
from numbers import Integral

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import ipywidgets as widgets
from IPython.display import HTML, display, clear_output

from thesis.encoder import RuleEncoder as OriginalRuleEncoder
from thesis.nca import RuleNCA as OriginalNCA, encode_query
from thesis.model import Architecture as OriginalArchitecture
from thesis.data import index_task_files, load_task_pairs, split_tasks, ARC_DIR
from thesis.losses import compute_loss


class TokenRuleEncoder(OriginalRuleEncoder):
    def forward(self, support_pairs, return_metadata=False):
        if not support_pairs:
            raise ValueError("At least one solved support pair is required.")

        device = self.rule_projection.weight.device
        sequences, metadata = [], []

        for pair_id, pair in enumerate(support_pairs):
            grids = [
                torch.as_tensor(pair[role], dtype=torch.long, device=device)
                .unsqueeze(0)
                for role in ("input", "output")
            ]
            embeddings = torch.cat(
                [
                    self.grid_encoder(grid, role)
                    for role, grid in enumerate(grids)
                ],
                dim=1,
            )
            state = torch.zeros_like(embeddings)

            for _ in range(3):
                state = self.stack(state + embeddings)

            sequences.append(self.rule_projection(state))

            if return_metadata:
                for role, grid in zip(("input", "output"), grids):
                    metadata.extend(
                        (pair_id, role, row, col)
                        for row in range(grid.shape[1])
                        for col in range(grid.shape[2])
                    )

        tokens = torch.cat(sequences, dim=1)
        return (tokens, metadata) if return_metadata else tokens


class TokenNCA(OriginalNCA):
    def __init__(self, original, chunk_size=256):
        super().__init__()
        self.load_state_dict(original.state_dict())

        self.q = nn.Linear(32, 64)
        self.k = nn.Linear(64, 64)
        self.v = nn.Linear(64, 64)
        self.out = nn.Linear(64, 64)
        self.chunk_size = chunk_size

    def prepare(self, memory):
        batch, count, _ = memory.shape
        return tuple(
            layer(memory).reshape(batch, count, 4, 16).transpose(1, 2)
            for layer in (self.k, self.v)
        )

    def attend(self, cells, kv, selected=None):
        batch, count, _ = cells.shape
        query = self.q(cells).reshape(batch, count, 4, 16).transpose(1, 2)
        key, value = kv

        pieces = [
            F.scaled_dot_product_attention(
                query[:, :, start:start + self.chunk_size],
                key,
                value,
                dropout_p=0.0,
            )
            for start in range(0, count, self.chunk_size)
        ]
        context = (
            torch.cat(pieces, dim=2)
            .transpose(1, 2)
            .reshape(batch, count, 64)
        )

        attention = None
        if selected is not None:
            attention = (
                (
                    query[:, :, selected:selected + 1]
                    @ key.transpose(-1, -2)
                )
                / 4.0
            ).softmax(dim=-1)[0, :, 0].detach().cpu()

        return self.out(context), attention


class SpatialSizeHead(nn.Module):
    def __init__(self):
        super().__init__()

        self.support_size = nn.Sequential(
            nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64)
        )
        self.row_query = nn.Linear(35, 64)
        self.col_query = nn.Linear(35, 64)
        self.read_sizes = nn.MultiheadAttention(
            64, 4, dropout=0.0, batch_first=True
        )
        self.height_score = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        self.width_score = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, state, input_sizes, support_sizes):
        batch, _, height, width = state.shape
        memory = self.support_size(support_sizes)

        def queries(features, count, projection):
            positions = (
                torch.arange(
                    1, count + 1, device=state.device, dtype=state.dtype
                )
                .view(1, count, 1)
                .expand(batch, -1, -1)
                / count
            )
            return projection(
                torch.cat(
                    (
                        features,
                        positions,
                        input_sizes[:, None].expand(-1, count, -1),
                    ),
                    dim=-1,
                )
            )

        rows = queries(
            state.mean(dim=3).transpose(1, 2), height, self.row_query
        )
        cols = queries(
            state.mean(dim=2).transpose(1, 2), width, self.col_query
        )
        row_context, _ = self.read_sizes(
            rows, memory, memory, need_weights=False
        )
        col_context, _ = self.read_sizes(
            cols, memory, memory, need_weights=False
        )

        return (
            self.height_score(rows + row_context).squeeze(-1),
            self.width_score(cols + col_context).squeeze(-1),
        )


class PlaygroundModel(OriginalArchitecture):
    def __init__(
        self, variant="both", nca_steps=16, checkpoint_steps=True
    ):
        if variant not in ("baseline", "attention", "size", "both"):
            raise ValueError("Unknown model variant.")
        if nca_steps < 1:
            raise ValueError("nca_steps must be positive.")

        super().__init__()
        self.variant = variant
        self.nca_steps = int(nca_steps)
        self.checkpoint_steps = bool(checkpoint_steps)
        self.use_tokens = variant in ("attention", "both")
        self.use_spatial_size = variant in ("size", "both")

        if self.use_tokens:
            encoder = TokenRuleEncoder()
            encoder.load_state_dict(self.trm.state_dict())
            self.trm = encoder
            self.nca = TokenNCA(self.nca)

        if self.use_spatial_size:
            self.spatial_size = SpatialSizeHead()
            del self.size_features, self.height_head, self.width_head

    def head_from_state(
        self, state, conditioning, input_sizes, support_sizes, kv=None
    ):
        if self.use_spatial_size:
            height_logits, width_logits = self.spatial_size(
                state, input_sizes, support_sizes
            )
        else:
            context = conditioning
            if self.use_tokens:
                context, _ = self.nca.attend(
                    state.mean(dim=(2, 3))[:, None], kv
                )
                context = context[:, 0]

            summary = torch.cat(
                (state.mean(dim=(2, 3)), context, input_sizes), dim=1
            )
            size_hidden = self.size_features(summary)
            height_logits = self.height_head(size_hidden)
            width_logits = self.width_head(size_hidden)

        return {
            "colour_logits": state[:, :10],
            "height_logits": height_logits,
            "width_logits": width_logits,
        }

    def forward(
        self, support_pairs, query_input, trace=False, cell=(0, 0)
    ):
        if not support_pairs:
            raise ValueError("At least one solved support pair is required.")

        metadata = []
        if self.use_tokens and trace:
            conditioning, metadata = self.trm(
                support_pairs, return_metadata=True
            )
        else:
            conditioning = self.trm(support_pairs)

        original, valid, input_sizes = encode_query(
            query_input, conditioning.device
        )
        support_sizes = original.new_tensor(
            [[
                [
                    len(p["input"]) / 39,
                    len(p["input"][0]) / 30,
                    len(p["output"]) / 39,
                    len(p["output"][0]) / 30,
                ]
                for p in support_pairs
            ]]
        )
        batch, _, height, width = original.shape
        row, col = map(int, cell)

        if not (0 <= row < height and 0 <= col < width):
            raise ValueError("Inspection cell is outside the workspace.")

        state = torch.cat(
            (original, original.new_zeros(batch, 22, height, width)),
            dim=1,
        )
        kv = self.nca.prepare(conditioning) if self.use_tokens else None
        states, sizes, attentions = [], [], []

        def record():
            states.append(state.detach().cpu())
            with torch.no_grad():
                heads = self.head_from_state(
                    state, conditioning, input_sizes, support_sizes, kv
                )
            sizes.append(
                (
                    int(heads["height_logits"].argmax(1).item()) + 1,
                    int(heads["width_logits"].argmax(1).item()) + 1,
                )
            )

        def one_step(state):
            if self.use_tokens:
                cells = state.flatten(2).transpose(1, 2)
                context, attention = self.nca.attend(
                    cells, kv, row * width + col if trace else None
                )
                context = context.transpose(1, 2).reshape(
                    batch, 64, height, width
                )
                if trace:
                    attentions.append(attention)
            else:
                context = conditioning[:, :, None, None].expand(
                    -1, -1, height, width
                )

            features = torch.cat(
                (self.nca.perception(state), original, valid, context),
                dim=1,
            )
            return state + self.nca.update(features)

        if trace:
            record()

        for _ in range(self.nca_steps):
            if (
                self.use_tokens
                and self.checkpoint_steps
                and self.training
                and torch.is_grad_enabled()
                and not trace
            ):
                state = checkpoint(one_step, state, use_reentrant=False)
            else:
                state = one_step(state)

            if trace:
                record()

        result = self.head_from_state(
            state, conditioning, input_sizes, support_sizes, kv
        )
        if trace:
            result["trace"] = {
                "states": states,
                "sizes": sizes,
                "attention": attentions,
                "token_metadata": metadata,
                "cell": (row, col),
            }
        return result


def grid_key(grid):
    return hashlib.sha256(
        json.dumps(grid, separators=(",", ":")).encode()
    ).hexdigest()


def validate_episode_grids(task_id, support, query):
    if not support:
        raise ValueError(f"Task {task_id}: support pairs are required.")

    pairs = [("query", query)] + [
        (f"support {i + 1}", p) for i, p in enumerate(support)
    ]

    for label, pair in pairs:
        for role in ("input", "output"):
            grid = pair[role]
            where = f"Task {task_id}, {label} {role}"

            if not isinstance(grid, (list, tuple)) or not 1 <= len(grid) <= 39:
                raise ValueError(f"{where}: height must be between 1 and 39.")
            if (
                not isinstance(grid[0], (list, tuple))
                or not 1 <= len(grid[0]) <= 30
            ):
                raise ValueError(f"{where}: width must be between 1 and 30.")
            if any(
                not isinstance(row, (list, tuple))
                or len(row) != len(grid[0])
                for row in grid
            ):
                raise ValueError(f"{where}: grid must be rectangular.")
            if any(
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or not 0 <= value <= 9
                for row in grid
                for value in row
            ):
                raise ValueError(
                    f"{where}: colour IDs must be integers from 0 to 9."
                )


def prepare_manifest(index, task_ids, count, seed):
    if count < 1 or not task_ids:
        raise ValueError("Use a positive episode count and nonempty split.")

    rng, manifest, used = random.Random(seed), [], set()

    @lru_cache(maxsize=8)
    def pairs_for(task_id):
        return load_task_pairs(index[task_id])

    order = list(task_ids)

    while len(manifest) < count:
        rng.shuffle(order)
        added = 0

        for task_id in order:
            pairs = pairs_for(task_id)
            eligible = [
                p for p in pairs
                if any(q["input"] != p["input"] for q in pairs)
            ]
            if not eligible:
                continue

            unused = [
                p for p in eligible
                if (task_id, grid_key(p["input"])) not in used
            ]
            query = rng.choice(unused or eligible)
            candidates = [
                p for p in pairs if p["input"] != query["input"]
            ]
            support = rng.sample(candidates, min(3, len(candidates)))
            validate_episode_grids(task_id, support, query)

            key = grid_key(query["input"])
            used.add((task_id, key))
            manifest.append(
                dict(
                    task_id=task_id,
                    family=task_id,
                    query_key=key,
                    support=support,
                    query=query,
                )
            )
            added += 1
            if len(manifest) == count:
                break

        if not added:
            raise ValueError("No task has separate support and query inputs.")

    pairs_for.cache_clear()
    return manifest


def prediction_metrics(prediction, target_grid):
    h = int(prediction["height_logits"].argmax(1).item()) + 1
    w = int(prediction["width_logits"].argmax(1).item()) + 1
    colours = prediction["colour_logits"].argmax(1)[0].detach().cpu()
    target = torch.tensor(target_grid, dtype=torch.long)
    th, tw = target.shape
    correct = int((colours[:th, :tw] == target).sum())
    output = colours[:h, :w].tolist()

    return dict(
        prediction=output,
        predicted_size=(h, w),
        target_size=(th, tw),
        correct_cells=correct,
        total_cells=target.numel(),
        size_correct=(h, w) == (th, tw),
        exact=output == target_grid,
    )


@torch.no_grad()
def score_manifest(model, manifest):
    training = model.training
    model.eval()
    details = []

    try:
        for episode in manifest:
            prediction = model(
                episode["support"], episode["query"]["input"]
            )
            row = prediction_metrics(
                prediction, episode["query"]["output"]
            )
            row.update(
                task_id=episode["task_id"],
                family=episode["family"],
                query_key=episode["query_key"],
            )
            details.append(row)
    finally:
        model.train(training)

    def summary(rows):
        return dict(
            episodes=len(rows),
            exact_grid_accuracy=sum(r["exact"] for r in rows) / len(rows),
            size_accuracy=sum(r["size_correct"] for r in rows) / len(rows),
            target_area_cell_accuracy=(
                sum(r["correct_cells"] for r in rows)
                / sum(r["total_cells"] for r in rows)
            ),
        )

    report = summary(details)
    report["by_family"] = {
        family: summary([r for r in details if r["family"] == family])
        for family in sorted({r["family"] for r in details})
    }
    report["details"] = details
    return report


def shared_initial_state(seed):
    torch.manual_seed(seed)
    state = {
        k: v.detach().cpu().clone()
        for k, v in PlaygroundModel(variant="baseline").state_dict().items()
    }

    torch.manual_seed(seed)
    for name, value in PlaygroundModel(variant="both").state_dict().items():
        if name not in state:
            state[name] = value.detach().cpu().clone()

    return state


def initialized_variant(variant, seed, shared):
    torch.manual_seed(seed)
    model = PlaygroundModel(variant=variant)
    state = model.state_dict()

    for name, value in state.items():
        if name not in shared or shared[name].shape != value.shape:
            raise RuntimeError(
                f"Missing compatible initial tensor: {variant}/{name}"
            )
        state[name] = shared[name].clone()

    model.load_state_dict(state)
    audit = {
        k: hashlib.sha256(v.numpy().tobytes()).hexdigest()
        for k, v in state.items()
    }
    return model, audit


def train_compare(
    steps=100,
    eval_episodes=40,
    device="auto",
    variants=("baseline", "attention", "size", "both"),
    seeds=(0,),
):
    if steps < 1 or not variants or not seeds:
        raise ValueError("Provide positive steps, variants, and seeds.")

    if device == "auto":
        device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

    index = index_task_files()
    train_ids, val_ids = split_tasks(index, seed=0)
    assert not set(train_ids) & set(val_ids)

    evaluation = prepare_manifest(index, val_ids, eval_episodes, 123)
    results = {}

    print(
        f"Device: {device}. Same episodes and update count for every variant.",
        flush=True,
    )

    for seed in seeds:
        training = prepare_manifest(index, train_ids, steps, 1000 + seed)
        common = shared_initial_state(seed)

        for variant in variants:
            model, initialization = initialized_variant(
                variant, seed, common
            )
            model.to(device).train()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=1e-3, weight_decay=1e-4
            )
            losses, started = [], time.perf_counter()

            for step, episode in enumerate(training, 1):
                optimizer.zero_grad(set_to_none=True)
                prediction = model(
                    episode["support"], episode["query"]["input"]
                )
                loss, _ = compute_loss(
                    prediction, episode["query"]["output"]
                )

                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(
                        f"Nonfinite loss in {variant}, update {step}."
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                losses.append(float(loss.detach()))

                if step == 1 or step % 25 == 0 or step == steps:
                    recent = sum(losses[-25:]) / len(losses[-25:])
                    print(
                        f"{variant} · seed {seed} · update {step}/{steps}"
                        f" · loss {recent:.5f}",
                        flush=True,
                    )

            elapsed = time.perf_counter() - started
            report = score_manifest(model, evaluation)
            name = variant if len(seeds) == 1 else f"{variant}/seed{seed}"

            results[name] = dict(
                model=model,
                report=report,
                variant=variant,
                seed=seed,
                losses=losses,
                initial_tensor_sha256=initialization,
                training_seconds=elapsed,
                parameters=sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                train_manifest=training,
                eval_manifest=evaluation,
                training_task_ids=train_ids,
                validation_task_ids=val_ids,
            )

            print(
                f"{name}: exact grids {report['exact_grid_accuracy']:.1%}"
                f" | sizes {report['size_accuracy']:.1%}"
                f" | target-area cells "
                f"{report['target_area_cell_accuracy']:.1%}",
                flush=True,
            )

    return results


@torch.no_grad()
def context_probe(results, arc_dir=ARC_DIR):
    contexts = []

    for task_id in ("a3df8b1e", "e179c5f4"):
        task = json.loads(
            (Path(arc_dir) / f"{task_id}.json").read_text()
        )
        query = task["test"][0]
        support = [
            p for p in task["train"] if p["input"] != query["input"]
        ]
        validate_episode_grids(task_id, support, query)
        contexts.append(
            dict(task_id=task_id, support=support, query=query)
        )

    assert contexts[0]["query"]["input"] == contexts[1]["query"]["input"]
    assert contexts[0]["query"]["output"] != contexts[1]["query"]["output"]

    probes = {}

    for name, saved in results.items():
        model = saved["model"]
        rows, was_training = [], model.training
        model.eval()

        try:
            for context in contexts:
                prediction = model(
                    context["support"], context["query"]["input"]
                )
                row = prediction_metrics(
                    prediction, context["query"]["output"]
                )
                row.update(context)

                row["family_split"] = (
                    "training"
                    if context["task_id"] in saved["training_task_ids"]
                    else "validation"
                )
                row["family_sampled"] = any(
                    e["task_id"] == context["task_id"]
                    for e in saved["train_manifest"]
                )
                row["query_input_used_as_training_query"] = any(
                    e["query"]["input"] == context["query"]["input"]
                    for e in saved["train_manifest"]
                )
                row["query_input_seen_in_support"] = any(
                    p["input"] == context["query"]["input"]
                    for e in saved["train_manifest"]
                    for p in e["support"]
                )
                rows.append(row)
        finally:
            model.train(was_training)

        probes[name] = dict(
            contexts=rows,
            prediction_changed=rows[0]["prediction"] != rows[1]["prediction"],
            both_correct=all(r["exact"] for r in rows),
        )

        print(
            f"{name}: prediction changed="
            f"{probes[name]['prediction_changed']}; "
            f"both answers correct={probes[name]['both_correct']}"
        )
        for row in rows:
            print(
                f"  {row['task_id']}: {row['family_split']} family;"
                f" family sampled={row['family_sampled']};"
                f" input used as training query="
                f"{row['query_input_used_as_training_query']};"
                f" input seen in supports="
                f"{row['query_input_seen_in_support']};"
                f" exact={row['exact']}"
            )

    return probes


PLAYGROUND_COLOURS = ListedColormap(
    [
        "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00",
        "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870E25",
    ]
)


def draw_grid(ax, grid, title):
    grid = np.asarray(grid)
    ax.imshow(
        grid,
        cmap=PLAYGROUND_COLOURS,
        vmin=0,
        vmax=9,
        interpolation="nearest",
    )
    ax.set_title(f"{title}\n{grid.shape[0]}×{grid.shape[1]}")
    ax.set_xticks(np.arange(-.5, grid.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, grid.shape[0], 1), minor=True)
    ax.grid(which="minor", color="#666", linewidth=.4)
    ax.tick_params(
        which="both",
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False,
    )


def show_comparison(results):
    rows = "".join(
        f"<tr><td>{name}</td><td>{r['parameters']:,}</td>"
        f"<td>{r['report']['exact_grid_accuracy']:.1%}</td>"
        f"<td>{r['report']['size_accuracy']:.1%}</td>"
        f"<td>{r['report']['target_area_cell_accuracy']:.1%}</td>"
        f"<td>{r['training_seconds']:.1f}s</td></tr>"
        for name, r in results.items()
    )
    display(HTML(
        "<table cellpadding='7'><tr>"
        "<th>Variant</th><th>Parameters</th><th>Exact grids</th>"
        "<th>Sizes</th><th>Cells in target area</th><th>Training time</th>"
        "</tr>" + rows + "</table>"
    ))

    family_rows = "".join(
        f"<tr><td>{name}</td><td>{family}</td>"
        f"<td>{stats['episodes']}</td>"
        f"<td>{stats['exact_grid_accuracy']:.1%}</td>"
        f"<td>{stats['size_accuracy']:.1%}</td></tr>"
        for name, r in results.items()
        for family, stats in r["report"]["by_family"].items()
    )
    display(HTML(
        "<details><summary>Results by rule family "
        "(original ARC task ID)</summary>"
        "<div style='max-height:300px;overflow:auto'>"
        "<table cellpadding='5'><tr><th>Variant</th><th>Family</th>"
        "<th>Examples</th><th>Exact grids</th><th>Sizes</th></tr>"
        + family_rows + "</table></div></details>"
    ))

    fig, ax = plt.subplots(figsize=(8, 3))
    for name, saved in results.items():
        ax.plot(
            np.arange(1, len(saved["losses"]) + 1),
            saved["losses"],
            label=name,
        )
    ax.set(
        xlabel="Training update",
        ylabel="Colour + height + width loss",
    )
    ax.legend()
    fig.tight_layout()
    plt.show()
    plt.close(fig)


class SupportPlayground:
    def __init__(self, results):
        if not results:
            raise ValueError("Train or load comparison results first.")

        self.results = results
        self.probes = context_probe(results)
        self.variant = widgets.Dropdown(
            options=list(results),
            value="both" if "both" in results else next(iter(results)),
            description="Variant:",
        )
        self.example = widgets.Dropdown(
            layout=widgets.Layout(width="650px")
        )
        self.row = widgets.BoundedIntText(
            value=0, min=0, max=38, description="Cell row:"
        )
        self.col = widgets.BoundedIntText(
            value=0, min=0, max=29, description="Cell column:"
        )
        self.inspect_button = widgets.Button(
            description="Inspect example", button_style="primary"
        )
        self.step = widgets.IntSlider(
            value=1,
            min=0,
            max=16,
            description="NCA step:",
            continuous_update=False,
        )
        self.head = widgets.Dropdown(
            options=[0, 1, 2, 3], description="Head:"
        )
        self.play = widgets.Play(
            value=1, min=0, max=16, interval=700
        )
        self.link = widgets.jslink(
            (self.play, "value"), (self.step, "value")
        )
        self.output, self.trace = widgets.Output(), None

        self.inspect_button.on_click(lambda _: self.inspect())
        self.variant.observe(lambda _: self.refresh(), names="value")
        self.example.observe(lambda _: self.invalidate(), names="value")
        self.step.observe(lambda _: self.render(), names="value")
        self.head.observe(lambda _: self.render(), names="value")

        self.box = widgets.VBox(
            [
                self.variant,
                self.example,
                widgets.HBox([self.row, self.col, self.inspect_button]),
                widgets.HBox([self.play, self.step, self.head]),
                self.output,
            ]
        )
        self.refresh()
        display(self.box)
        self.inspect()

    def invalidate(self):
        self.trace = None
        with self.output:
            clear_output(wait=True)
            print("Choose a cell, then click Inspect example.")

    def refresh(self):
        saved = self.results[self.variant.value]
        self.episodes = (
            list(saved["eval_manifest"])
            + self.probes[self.variant.value]["contexts"]
        )
        options = [
            (
                f"Validation {i + 1}: {e['task_id']} | "
                f"exact={saved['report']['details'][i]['exact']}",
                i,
            )
            for i, e in enumerate(saved["eval_manifest"])
        ]
        for i, row in enumerate(
            self.probes[self.variant.value]["contexts"]
        ):
            options.append(
                (
                    f"Same-input test: {row['task_id']} | "
                    f"{row['family_split']} family | exact={row['exact']}",
                    len(saved["eval_manifest"]) + i,
                )
            )

        self.example.options = options
        self.example.value = options[0][1]
        self.invalidate()

    @torch.no_grad()
    def inspect(self):
        self.trace = None
        model = self.results[self.variant.value]["model"]
        self.episode = self.episodes[self.example.value]
        was_training = model.training
        model.eval()
        self.inspect_button.disabled = True

        try:
            prediction = model(
                self.episode["support"],
                self.episode["query"]["input"],
                trace=True,
                cell=(self.row.value, self.col.value),
            )
            self.trace = prediction["trace"]
            self.metrics = prediction_metrics(
                prediction, self.episode["query"]["output"]
            )
        finally:
            model.train(was_training)
            self.inspect_button.disabled = False

        self.step.max = self.play.max = len(self.trace["states"]) - 1
        self.render()

    def render(self):
        if self.trace is None:
            return

        step, head = self.step.value, self.head.value
        state = self.trace["states"][step]
        height, width = self.trace["sizes"][step]
        current = state[0, :10].argmax(0)[:height, :width].numpy()
        query = self.episode["query"]
        target = np.asarray(query["output"])

        h = max(height, target.shape[0])
        w = max(width, target.shape[1])
        predicted_canvas = np.full((h, w), -1)
        target_canvas = np.full((h, w), -1)
        predicted_canvas[:height, :width] = current
        target_canvas[:target.shape[0], :target.shape[1]] = target
        wrong = predicted_canvas != target_canvas

        with self.output:
            clear_output(wait=True)
            print(
                f"{self.variant.value} · {self.episode['task_id']}"
                f" · final exact={self.metrics['exact']}"
                f" · final size={self.metrics['predicted_size']}"
                f", target={self.metrics['target_size']}"
            )
            print(
                f"Viewing state {step}. Weights stay fixed."
                f" Inspected cell: {self.trace['cell']}."
            )
            if "family_split" in self.episode:
                print(
                    f"Support test: {self.episode['family_split']} family;"
                    f" sampled={self.episode['family_sampled']};"
                    f" input used as training query="
                    f"{self.episode['query_input_used_as_training_query']};"
                    f" input seen in supports="
                    f"{self.episode['query_input_seen_in_support']}."
                )

            fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
            for ax, grid, title in zip(
                axes[:3],
                [query["input"], current, target],
                ["Input", f"Prediction at step {step}", "Correct output"],
            ):
                draw_grid(ax, grid, title)

            r, c = self.trace["cell"]
            if r < height and c < width:
                axes[1].add_patch(
                    Rectangle(
                        (c - .5, r - .5), 1, 1,
                        fill=False, edgecolor="white", linewidth=2,
                    )
                )

            axes[3].imshow(
                wrong, cmap="Reds", vmin=0, vmax=1,
                interpolation="nearest",
            )
            axes[3].set_title(
                f"Errors, including missing/extra cells\n{wrong.sum()}"
            )
            axes[3].axis("off")
            fig.tight_layout()
            plt.show()
            plt.close(fig)

            if not self.trace["attention"]:
                print(
                    "This variant broadcasts one support summary to every "
                    "cell; it has no cell-to-support attention map."
                )
                return
            if step == 0:
                print(
                    "Initial state. Advance to step 1 to inspect "
                    "the first attention read."
                )
                return

            weights = self.trace["attention"][step - 1][head].numpy()
            support = self.episode["support"]
            maps = {
                (i, role): np.zeros(np.shape(pair[role]))
                for i, pair in enumerate(support)
                for role in ("input", "output")
            }
            for value, (pair, role, row, col) in zip(
                weights, self.trace["token_metadata"]
            ):
                maps[pair, role][row, col] = value

            fig, axes = plt.subplots(
                len(support), 2,
                figsize=(9, 3 * len(support)), squeeze=False,
            )
            limit = max(float(weights.max()), 1e-8)

            for i, pair in enumerate(support):
                for j, role in enumerate(("input", "output")):
                    draw_grid(
                        axes[i, j], pair[role], f"Support {i + 1} {role}"
                    )
                    axes[i, j].imshow(
                        maps[i, role],
                        cmap="magma",
                        vmin=0,
                        vmax=limit,
                        alpha=.7,
                        interpolation="nearest",
                    )
                    axes[i, j].set_title(
                        f"Support {i + 1} {role}\n"
                        f"Attention mass {maps[i, role].sum():.1%}"
                    )

            fig.suptitle(
                f"Cell {self.trace['cell']}, head {head}: "
                f"attention used for step {step - 1} → {step}"
            )
            fig.tight_layout()
            plt.show()
            plt.close(fig)
            print(
                f"Attention over all support tokens sums to "
                f"{weights.sum():.6f}. These weights show information "
                "selection, not a proof of the learned rule."
            )


def launch_playground():
    display(HTML(
        "<b>Original</b>: support tokens → average into 64 numbers "
        "→ same context at every NCA cell.<br>"
        "<b>Attention change</b>: support tokens stay separate "
        "→ each NCA cell supplies a query → Q/K/V attention "
        "→ cell-specific context → local update.<br>"
        "<b>Size change</b>: keep row/column summaries and read "
        "the support input/output dimensions.<br>"
        "<b>Comparison</b>: four variants, identical episodes and "
        "shared initial weights. This starts new training; "
        "it does not reuse the paper's checkpoint."
    ))

    updates = widgets.BoundedIntText(
        value=100, min=1, max=1000000, description="Updates:"
    )
    evaluation = widgets.BoundedIntText(
        value=40, min=1, max=10000, description="Eval cases:"
    )
    button = widgets.Button(
        description="Train all 4 variants", button_style="primary"
    )
    output = widgets.Output()

    display(widgets.VBox(
        [
            widgets.HBox([updates, evaluation, button]),
            widgets.HTML(
                "100 updates is an execution check, not enough evidence "
                "of generalization. Training begins only when you "
                "press the button."
            ),
            output,
        ]
    ))

    def run(_):
        button.disabled = True

        with output:
            clear_output(wait=True)
            try:
                global comparison_results, support_playground
                comparison_results = train_compare(
                    steps=updates.value,
                    eval_episodes=evaluation.value,
                )
                show_comparison(comparison_results)
                support_playground = SupportPlayground(comparison_results)
            except Exception as error:
                print(type(error).__name__ + ": " + str(error))
                raise
            finally:
                button.disabled = False

    button.on_click(run)
    return button


playground_button = launch_playground()