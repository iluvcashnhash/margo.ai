# margo.ai

[Русская версия](README.ru.md)

margo.ai helps you find a good shape for 3D-printed gripper fingertips. It proposes designs, writes the STL files, takes in your test results and uses them to choose the next designs.

You need no robot. Rehearse in the built-in simulator, then print real fingertips and test them by hand.

> **The simulator is a toy.** Its formulas are simplified and its coefficients are invented. It shows that the loop works, not how a fingertip will hold real fabric. Only manual tests tell you that.

## Install

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/iluvcashnhash/margo.ai
cd margo.ai
uv sync
```

## Try it in the simulator

```bash
uv run margo init demo
uv run margo run demo --designs 40
uv run margo confirm demo
uv run margo report demo
```

Open `demo/report.html`. It shows the best design, how it holds each fabric, the progress of the search and who decided what. `confirm` pulls the three best designs again, because the search flatters its winner.

`--designs` is the total. If you stop the run, the same command continues where it left off.

## Test real prints

```bash
uv run margo init gripper --tester manual
```

1. Edit `gripper/experiment.yaml`: ranges, fabrics, forces, the screw holes of your gripper and the plate size of your printer.
2. `uv run margo suggest gripper` writes a batch of models and a result sheet to `gripper/sheets/`.
3. Print `gripper/plates/batch-001-1.stl`. It holds the whole batch, laid out for the printer. Each fingertip has its design number and finger engraved on the side, like `17A` and `17B`, unless it is too thin for that. The models already stand on their side, so the grip profile needs no supports. Single models are in `gripper/designs/`.
4. Mount the pair, clamp the fabric and pull it with a force gauge or a luggage scale. In the sheet, write the highest force each pull held, in newtons (1 kgf ≈ 9.8 N).
5. `uv run margo record gripper` imports the sheet. You can import a half-filled sheet, or correct a value and import it again. Without a file name `record` reads the latest sheet; to correct an older one, name it: `uv run margo record gripper gripper/sheets/batch-001.csv`. Commas or semicolons between columns both work; if your spreadsheet shows everything in one column, open the sheet through Data > From Text/CSV.
6. Go back to step 2.

If a print breaks, run `uv run margo fail gripper 7 "teeth broke off"`. The design scores zero and the search learns from it. `uv run margo unfail gripper 7` takes it back.

Pulling fabric by hand can end with a sudden slip. Clamp the gripper down, pull away from your face and stay within the load your gripper allows.

## Check the winner

The search picks its winner from noisy pulls, so luck makes the winner look better than it is. Before you rely on it, pull the best designs again, together with the fingertip you use now:

```bash
uv run margo confirm gripper
```

There is nothing new to print. Fill in `gripper/sheets/check-001.csv`; the rows marked `current` are for the fingertip already on your gripper. After `uv run margo record gripper` you get one of these answers, based only on the new pulls:

- the design is better than your current fingertip, and by how much;
- it is worse;
- there is no clear difference, and how many more pulls would settle it. `uv run margo confirm gripper --more 6` adds six pulls per fabric.

There is no verdict until every fingertip in the check has been pulled.

If you have no fingertip to compare with, add `--without-current`. `--top 5` checks five designs, `--pulls 10` asks for ten pulls per fabric.

## Change your mind

When the search stalls, edit `experiment.yaml`: move a range, or switch between the two shapes.

| `template` | Shape |
|---|---|
| `ridges` | Straight teeth with a flat crest |
| `waves` | Two different fingertips whose waves interlock |

Then say why:

```bash
uv run margo revise gripper "denim slips on straight teeth"
```

This starts a new stage. Earlier results are reused where they still apply, and the reason goes into the report. margo will not continue with an edited file until you do this.

## How it works

- **Score.** Each fabric gets 0 to 1: the held force divided by the target, capped at 1. The total mixes the average with the worst fabric, half and half by default, so one fabric that always slips cannot hide behind the others.
- **Search.** The first few designs are spread over the ranges. After that a Gaussian process predicts untested designs, and those with the highest expected improvement are proposed. Shapes that are too thin, too steep or do not fit the screw holes are skipped.
- **Check.** A design counts as better only if the whole 95% range of the gap is above zero. The scatter of pulls is estimated for each fabric separately, and the range widens with every extra design and every `--more`. In simulated trials with equal fingertips margo wrongly said "better" in fewer than 5% of checks. Small gaps need many pulls: with pulls scattered by 20%, five pulls per fabric reveal a gap of 0.1 in fewer than half of the checks.
- **History.** Everything is appended to `journal.jsonl`, one JSON object per line. Simulated and measured results are never compared with each other.

## Limits

- margo does not control printers or robots, and it does not invent new kinds of shapes.
- Scores in the search are probably a little too good, because the winner is picked from noisy tests. Only `margo confirm` corrects for that.
- Run one `margo` command at a time per experiment.

## Background

The idea comes from a preprint by Johannes Ringwald and Sami Haddadin, [An Interactive Self-driving Laboratory for Robot Component Discovery](https://arxiv.org/html/2612.45486v1), where robots printed and tested 380 fingertips in 45 hours. margo.ai is an independent project, not affiliated with the authors, and does not reproduce their method: they describe an evolutionary search, margo uses a Bayesian one.

## Development

```bash
uv run pytest
```

Licence: [Apache 2.0](LICENSE).
