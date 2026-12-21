# Your Phase 1 calibration session

For the follow-up study with exhibition landing pages and magazine covers, start the existing packet with `python -m taste.calibrate private/real-designs-01 --port 8766` and open [the local evaluation](http://127.0.0.1:8766/). Click an image to see it at full size. The completed packet's **View predictions** link compares frozen fourth-block CLIP, ALADIN and CSD on the same primary judgments. It shows forced-choice accuracy, selective accuracy with coverage, and agreement on reversed repeats. Detailed predictions are written to the packet's local `scored.csv`.

The second commissioning packet uses 34 new artworks. Start it with `python -m taste.calibrate private/real-designs-02 --port 8767` and open [the second evaluation](http://127.0.0.1:8767/). It has 24 calibration designs and 52 held-out trials. If a brief ends calibration without at least one liked and one disliked design, up to eight more calibration designs for that brief appear before the held-out stage. Answer them as honestly as the others. **View predictions** also reports grayscale edge features as a cheap comparator.

The instructions below describe the earlier synthetic packet.

**Question.** After a small calibration session, can the system anticipate which design you pick for a given brief? Start with one person. This protocol measures within-person agreement on these stimuli. It cannot establish population-wide accuracy.

## Before looking at the results

Use the prepared packet under `private/phase1/`, or generate a fresh one as described in the README. Record the packet seed, repository commit, and your own short preference rule for each brief before labeling. Keep the same two briefs throughout:

- **library** — choose designs for a reading series. Which would you actually commission for this use?
- **concert** — choose designs for a live concert series. Which would you actually commission for this use?

Use the packet's numbered PNGs. Keep `key.json`, model outputs and score tables closed until you finish. Preparation shuffles the image filenames, order and left/right placement. The randomized layout cannot blind you to visible features. If you already know these templates from the Phase 0 report, record that fact. Use new personally sourced material for a consequential follow-up.

## Give feedback, then make choices

For the local browser interface, run `python -m taste.calibrate private/phase1` from the repository root and open [the local session](http://127.0.0.1:8765/). Click Like, Neutral or Dislike, then use Left, Right, Tie or Skip for the paired trials. Each click saves to the packet's CSV. Reopen the same URL or restart the server against the same directory to resume. The final screen offers the predictions and packet key. To label manually, follow the equivalent CSV procedure below.

1. Open `calibration.csv`. View each named image and enter 1 for preferred, -1 for rejected or 0 for neutral in that row's context. There are 24 judgments across three calibration subjects. Keep the original row identifiers. Save the file after each session.
2. Take a break. Open `held-out.csv`. Each row names two local images. Enter `left`, `right`, `tie` or `skip`. There are 24 primary comparisons across three different subjects, two domains and two contexts, plus four hidden reversed repeats. Enter your genuine judgment even if it contradicts a calibration label. Withhold all these choices from the model until scoring.
3. Freeze the responses. Run `python -m taste.panel score private/phase1`. The scorer builds memories solely from calibration. It reports repeat agreement, correct decisions, answered pairs and decisive human judgments. `scored.csv` preserves per-trial decisions for pixels, quantized CLIP and their fixed hybrid. This step uses the committed specimen vectors offline.

## Interpreting a session

Predeclare pixels with contextual neighbors as the simple retrieval baseline. Compare CLIP and hybrid on exactly the same decisive human choices. Chance has expected pairwise agreement of 50%. For a manual comparator, have a second reader apply the frozen written rules to the anonymized pairs without seeing your choices or retrieval results. Allow the reader to abstain. A user's ability to describe a rule may be as valuable as retrieving examples.

Count ties, skips, human repeat disagreements, model abstentions and ordinary errors separately. Report agreement among answered decisive trials **and** the fraction answered. Report paired wins/losses versus the baseline on common answered trials so selective abstention cannot masquerade as improvement. Separate web and cover results, and examine judgments that flip by context. With 24 primary pairs and three held-out subjects, even several extra wins are weak evidence. Record counts before estimating uncertainty. If repeating with more independent subjects or projects, resample whole projects rather than treating repeated design variants as independent.

Repeat once on a bank of new, permissioned designs. Before revealing predictions, include color-matched pairs with different typography, palette swaps that preserve layout, at least one unfamiliar domain and some genuinely unappealing choices. Use project-disjoint calibration and evaluation. Freeze settings before collecting the new judgments. Continue product development only if agreement and coverage beat simple manual and pixel baselines across sessions on cases the person cares about. Retain a simpler representation if additions yield no repeatable improvement.
