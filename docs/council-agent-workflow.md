# How the way of work was decided

The evidence behind `docs/AGENT_WORKFLOW.md`, moved here so that the document itself stays short. You do not need it to make a film. "Section" means a section of that document.

Socrates (Opus 5.6, chair), Hypatia (Gemini Neon), Euler (Codex gpt-6.2-sol). Papers and trial: `C:/Developer/art-engine-refs/council/` (`r1-*`, `r2-*`, `trial/`).

**Trial.** The shot of section 3 as an order in words, written in three forms: `raw` (coordinates), `prog` (Python computing coordinates), `rel` (relations, solved). First tries by hand, checked by `trial/trial.py`: 71 checks of size, contact, overlap, place, person in frame and places on the screen; 72 for the last order.
Change 1: person from 82 to 72, castle 4/3 larger. Change 2: hall 1 m longer, camera walks 30 degrees round.
Each cell: failed checks at the first try / corrections needed / length in tokens (for a change: tokens changed).

| Form | Model | First order | Change 1 | Change 2 |
|---|---|---|---|---|
| raw | Opus | 2 / 1 / 607 | 0 / 0 / 35 | 2 / 2 / 10 |
| raw | Neon | 0 / 0 / 607 | 0 / 0 / 37 | 0 / 0 / 11 |
| raw | Codex | 0 / 0 / 607 | 0 / 0 / 35 | 0 / 0 / 10 |
| prog | Opus | 0 / 0 / 709 | 0 / 0 / 5 | 1 / 1 / 230 |
| prog | Neon | 0 / 0 / 1449 | 0 / 0 / 85 | 0 / 0 / 1073 |
| prog | Codex | 0 / 0 / 630 | 0 / 0 / 31 | 0 / 0 / 613 |
| rel | Opus | 0 / 0 / 759 | 0 / 0 / 8 | 0 / 0 / 7 |
| rel | Neon | 0 / 0 / 795 | 0 / 0 / 3 | 0 / 0 / 7 |
| rel | Codex | 0 / 0 / 835 | 0 / 0 / 8 | 0 / 0 / 7 |

**What it says, and what not.**
- **It does not show that relations are more often right.** All three of us had expected coordinates to fail, as in the papers. Two of three models wrote them without a fault, in raw even with the camera walked round. Relations are also longer than coordinates at the start, in all three.
- Relations win on **change**: 3 to 8 tokens each time. In raw, change 1 rewrote ten of twelve objects by hand. In raw, change 2 is short only because the model did the camera geometry in its head; Neon: "doing that across 17 moving shots is unsustainable". The programs had to grow a camera solver of their own.
- Limits: twelve boxes, one run per model, and the chair wrote grammar and checks. Euler's log shows that the files were written before the first run; for Hypatia we have only a report. A wrong class range of the chair's, for `hall`, was corrected for all.

**The documents were tried too.** Hypatia and Euler wrote a changed shot (lawn before the gate, camera 20 degrees to the left) from this text alone: 25 of 25 general checks at the first try, both. With the person moved to 108 the check printed `in_frame: person: screen box [106.1, 63.2, 109.9, 69.4]`, and both named the right repair, `rendom scene set person.screen.x 82`.

**What changed because of the council**

| Before | After | Because of |
|---|---|---|
| Socrates: size in real metres, scale divides | size in scene metres, scale only for the check | round 2, own second thought; Euler agreed |
| scale can never move anything | a shot can `show` a group at another scale | Hypatia: the film shows the same castle as a model and as a real place |
| Euler: a size outside its class only warns | refused without a reason | Socrates and Hypatia: the 8.2 m person stood in three drafts |
| Hypatia: fine stone detail may differ in the draft | same geometry | Socrates: that was the fault of `still.py` |
| Hypatia: the audio side owns the clock; Euler: computed times are stored | `rendom clock` writes, only bindings are stored | Euler: moving a line makes a stored time stale though the take's hash is the same |
| new take, later lines not thought of | overrun refused, `--ripple` | Socrates asked, Euler measured: only 0.28 to 0.77 s free between the lines |
| things placed by the screen follow the camera | solved at one time, then stand still | Hypatia |
| `covered_by` from boxes | `maybe_covered_by`; the truth needs a picture | Euler |
| relations had `shift` and a lasting `grow` | both gone; `scale` is a command; sizes may refer to others | trial: with `grow`, "one metre longer" had to be written as 0.75; `shift` undoes a contact silently |
| two keys for one direction: the later wins | refused | Euler |

**Objections.** In the last round Hypatia agreed to all sections. Euler objected to three: the camera's promise of one answer (5), `covered: 0.0` without a picture (6), no command for the start of a line and no pinned mix (8), and found three faults in the way to Video Studio (9). All are taken over above. None remains.

**The wishes of the brief (point 3) and where they are**

| Wish | Command |
|---|---|
| in frame, box on the screen, on the ground, size against another thing | `probe` |
| covered by what, contrast to the background | `probe --picture`; from boxes only a suspicion |
| camera by intent, kept over a time range | `camera` with `want`, section 5; between two times it is checked, not forced |
| sheets by time, strikes, shot | `sheet` |
| difference picture of two versions | `compare` |
| one frame at any time in under a second | `frame`; the time is a goal, it must be measured |
| exposure and black share, still stretches, jumps | `film check`; for one frame `probe --picture` |
| times from words, new take moves the picture | `clock` |
| change by name, undo, dry run | `scene set`, `scene undo`, `--dry-run` |
| variants side by side | `variant` |
| short text and summary | section 3, `scene show` |

**Open, to be decided by rendering:** lowest good contrast; limits of `film check`; whether half size can be seen; time of one frame; camera solved per frame or only at its keys; grain when a model is shown at 1:1; largest number of stones and dust in a draft.
