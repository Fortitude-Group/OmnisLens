# SC-008 first-look test sheet

**What we are checking (spec SC-008):** a first-time visitor can say what OmnisLens does, what
makes it different, how to install it and who makes it, within 60 seconds of opening the repo.
Five people who have not seen it, at least.

Run this before the repo goes public, on the README as it will ship (T093), and again after any
change to the top of the README. Nobody involved in building OmnisLens counts as a tester.

## Who to ask

Five people. Mix them: at least two who run models locally (Ollama, LM Studio or llama.cpp), at
least one who writes code but has never run a local model, and no more than one who knows Rob.
Write down who each person is by role only (no names in the results file).

## Setup

- Show the repo's front page (README rendered, as GitHub shows it) in a fresh browser window, at
  the size a laptop gives. No scrolling instructions, no hints.
- A timer you can see. Start it when the page is on screen, not when they start reading.
- Do not explain, answer questions about the project or react to their answers until the 60 seconds
  are up. If they ask something, say "just tell me what you can see".
- Same script for everyone. Read it out:

  > This is the front page of a project. Have a look at it. In about a minute I'll stop you and ask
  > four short questions. There are no wrong answers, and I'm testing the page, not you.

## The four questions

Ask them after 60 seconds, in this order, and write the answer down in their own words.

| # | Question | Counts as a pass when they say |
|---|----------|--------------------------------|
| 1 | What does it do? | It runs language models on your own machine (a local inference engine). Any rewording that gets the idea across is fine. |
| 2 | What makes it different? | You can see inside the model while it runs (the visualiser, attention, the logit lens), or that it is built to be fast on any GPU. One of the two is enough. |
| 3 | How would you install it? | They point at the one-line install command, or say "run the install command at the top". |
| 4 | Who makes it? | Fortitude Omnis Group (the name, or "a company called Fortitude something"). |

A person passes if they get all four right inside the 60 seconds. If they needed longer than 60
seconds for any answer, that answer is a miss. Record the time they actually took, to the second.

## Results table

Copy this into `docs/launch/sc008-results.md` (or the owner's notes) and fill it in.

| Tester (role) | Date | Q1 | Q2 | Q3 | Q4 | Time (s) | Where they got stuck |
|---------------|------|----|----|----|----|----------|----------------------|
|               |      |    |    |    |    |          |                      |
|               |      |    |    |    |    |          |                      |
|               |      |    |    |    |    |          |                      |
|               |      |    |    |    |    |          |                      |
|               |      |    |    |    |    |          |                      |

## Pass bar

SC-008 is met when at least 4 of 5 testers pass all four questions inside 60 seconds. The spec says
"a first-time visitor", with at least 5 people checked, so a miss is a reason to fix the page, not
to find a sixth tester until one passes. If it fails:

1. List every miss by question.
2. Change the README (the one-line description, the headline image, the install block or the
   footer), not the question.
3. Show the new page to five different people. Do not reuse testers: they have seen it now.

## What to look for beyond pass or fail

- Which sentence did they read aloud or point at when answering? That is the sentence doing the
  work. Make sure it stays near the top.
- Did anyone say "like Ollama" or "like llama.cpp" without prompting? Note it. It is how they
  will describe us to other people.
- Did anyone look for the licence, the benchmark table or the GitHub star count first? Note it.
