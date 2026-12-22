# Where the evidence stands

This page consolidates Phase 0, Phase 1A and the two blinded commissioning studies. It was written before Phase 2 began. The linked reports hold the full tables. Results from the participant's own judgments are kept outside this repository, so this page describes how those studies were run and what they changed about the method, and gives no personal scores.

## What has been measured

| Question | Result | Source |
|---|---|---|
| Does an ordinary image embedding retrieve style? | No, by default it retrieves subject. CLIP and SigLIP matched the illustrated subject in all 720 same-domain subject-versus-style triplets. Hiding the subject's name raised quantized CLIP to 39.7% style wins. | [Phase 0](findings.md) |
| Do cheap pixel features fix that? | Only while palette and style agree. A colour histogram won every ordinary comparison and lost all 30 palette conflicts. Concatenating it with CLIP inherited the same failure. | [Phase 0](findings.md) |
| Do style-trained encoders fix that? | They detect the cues but do not rank them usefully. CSD recognised the right font in 100% of controlled transfers and ALADIN in 94.2%. When palette conflicted with three other cues, they followed those cues in 4/24 and 0/24 trials. | [Phase 1A](../phase1a/FINDINGS.md) |
| What is the best cheap compromise? | Fourth-block CLIP patch statistics: 21/24 conflict wins, 100% texture transfer, 60% layout transfer and a 34.51 ms median on the reference laptop. | [Phase 1A](../phase1a/FINDINGS.md) |
| Is anything good at layout? | No. The best layout transfer of any frozen encoder is 60%, where chance is 50%. | [Phase 1A](../phase1a/FINDINGS.md) |
| Does a small trained head help? | A supervised head raised mean noncolor transfer from 65.3% to 76.5% and lowered conflict wins from 62.5% to 52.8%. | [Phase 1A](../phase1a/FINDINGS.md) |
| Does it run locally? | Yes. Quantized CLIP takes about 20–26 ms per image and under 400 MiB. CSD takes 1.15 s and 2 GiB. | [Phase 0](findings.md), [Phase 1A](../phase1a/FINDINGS.md) |

## What the commissioning studies taught about method

One participant completed two blinded packets of exhibition landing pages and magazine covers. Their protocols were frozen before any response ([log entries 9–11](../phase1a/LOG.md)). Four lessons carry forward regardless of the scores:

1. **A brief needs both a liked and a disliked example.** Without both signs, signed retrieval has nothing to subtract. The second packet added reserve designs for that case.
2. **Fixed abstention gates do not transfer between encoders.** The .55 similarity and .015 margin gates were chosen on Phase 0 specimens. Cosines are distributed differently in each space, so the same gate means "almost always answer" in one and "almost never answer" in another. Coverage must be set relative to each space.
3. **The stimuli were narrow.** Both packets came from one generator with eight layouts and six palettes. The second reused the first's layouts. Success there could mean learning a few template preferences.
4. **Explicit, inspectable factors deserve equal standing with embeddings.** The post hoc fusion analysis (`phase1a/fusion.py`) compared encoders with the generator's plain layout and palette factors. It was exploratory. Real designs have no such labels, so they must be measured.

## What remains unknown

- Whether any of this predicts taste on real designs made by many different people.
- Whether retrieval beats a few rules, or a paragraph, that the person could simply write down. No study so far has collected either from the participant beforehand.
- Whether retrieved references make an agent's **output** better. Every measurement so far is about retrieval or choosing between finished designs.
- Whether results hold for anyone other than one participant.

## Decisions for Phase 2

- Keep semantic and aesthetic evidence in separate, named spaces. Combine their verdicts, never their coordinates.
- Treat written rules and a written taste profile as first-class comparators, collected before the stimuli are seen.
- Build a small local product so references, contexts and reasons come from real use.
- Judge success on generated designs, blind, against no personalization and against a written profile.
- No GPU training. The existing evidence does not identify a repeatable deficit that training would fix.
