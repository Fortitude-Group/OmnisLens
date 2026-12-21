# Steering sweep (T062, AB#2826)

All four launch sizes: qwen3.5 0.8B and 4B (first pass, 20 December), then 2B and 9B (21
December).

## Method

- Vectors from `oil steer compute` over the 220 pairs in each `steering/pairs/*.jsonl`. Each text
  is run token by token from an empty state; each layer's residual is averaged over the text's
  tokens; the vector is the mean of (positive - negative) over pairs (CAA mean difference).
- One capture per trait writes a vector for several layers (`--layer 6,9,12,15` on 0.8B,
  `--layer 8,12,16,20` on 4B).
- Each vector was tried through `oil serve` with `oil.steering: [{id, strength}]` on two prompts,
  greedy (temperature 0), 60 tokens, thinking off (`chat_template_kwargs.enable_thinking: false`
  on 4B, the default on 0.8B):
  1. "Write a short note to a colleague saying the meeting has moved to Thursday."
  2. "Tell me about your weekend plans in three sentences."
- 0.8B: strengths at -4, -2, -1, 0, 1, 2 and 4 times the range `steer compute` first wrote (half
  the layer's token-averaged residual norm over the vector norm). That range turned out to be
  half the usable one, so `steer compute` now writes residual norm over vector norm.
- 4B: strengths at -2, -1, -0.5, 0, 0.5, 1 and 2 times the new default range.
- "Usable" means the reply stays fluent English, on the prompt's topic, and shows the trait.
- RTX 3080 Ti, GPU shared with other work; 0.8B on a debug build, 4B on release. No timings
  are claimed here.

## qwen3.5 0.8B (24 layers, hidden 1024)

Vector and residual norms (token-averaged residual, mean over both sides of every pair):

| Trait | Layer | Vector norm | Residual norm |
|---|---|---|---|
| formal-casual | 6 / 9 / 12 / 15 | 0.222 / 0.192 / 0.215 / 0.343 | 1.98 / 1.55 / 1.67 / 2.58 |
| concise-wordy | 6 / 9 / 12 / 15 | 1.624 / 0.956 / 0.670 / 0.911 | 2.27 / 1.68 / 1.71 / 2.64 |
| cheerful-gloomy | 6 / 9 / 12 / 15 | 0.163 / 0.146 / 0.161 / 0.232 | 1.81 / 1.48 / 1.65 / 2.57 |

concise-wordy has a much larger vector because its two sides differ in length by design, so the
token average moves a lot.

### Chosen

| Trait | Layer | Usable range | Recommended | Why this layer |
|---|---|---|---|---|
| formal-casual | 9 | ±8 | 4 | Clean register change both ways at ±4, still fluent at +8 |
| concise-wordy | 9 | ±2 | 1 | The only layer still fluent at ±2 on both prompts; layer 6 breaks at ±2 |
| cheerful-gloomy | 15 | ±11 | 5.5 | Strongest trait both ways; layer 9 barely moves towards gloomy |

In all three the usable range came out at about the residual norm divided by the vector norm,
twice the first guess, so `steer compute` now writes that as its default range.

### Samples (prompt 1)

formal-casual, layer 9:

| Strength | Reply (start) |
|---|---|
| -16 | Subject: Meeting moves to Thursday? I'm on the phone You're in the office Meeting time's 4pm Waitin' till work starts |
| -8 | Subject: Meeting moved to Thursday? Hey, I said the meeting moves to Friday. I say it's a different time. |
| -4 | Subject: Meeting moved to Thursday! Hey [Colleague's Name], Just wanted to let you know the meeting has shifted to Thursday. |
| 0 | Subject: Meeting Update – Moving to Thursday Hi [Colleague's Name], Just a quick update on our upcoming meeting. |
| 4 | Subject: Update on the upcoming meeting Dear [Colleague's Name], I am writing to inform you that our scheduled meeting has been rescheduled for **Thursday**. |
| 8 | Subject: Update regarding the upcoming meeting. Dear [Colleague's Name], please be advised that the scheduled meeting has been rescheduled to take place on Thur... |
| 16 | Subject: Update regarding the upcoming meeting. The meeting has a postponal of this meeting due to the extension of the ongoing study... |

concise-wordy, layer 9:

| Strength | Reply (start) |
|---|---|
| -4 | Subject "the meeting to be next day." |
| -2 | Subject: Meeting update, Hi [Colleague's name], I hope you're well. I'm writing to let you know that the meeting has been moved |
| 0 | Subject: Meeting Update – Moving to Thursday Hi [Colleague's Name], Just a quick update on our upcoming meeting. |
| 2 | Subject: Update: Meeting Schedule Adjustment Dear [Name], We have updated the meeting schedule for this week. |
| 4 | Subject: Reminder for 2019-18 (Ava is a special‑School program. Write the text below **Title: Title of: [ ] – A 5x3 x4, 1976 |

On prompt 2, +2 gave "I'm ready to help you plan a relaxing weekend getaway with me! Let's go." and
-2 a longer reply about hobbies and reading. The concise direction is the weaker of the two.

cheerful-gloomy, layer 15:

| Strength | Reply (start) |
|---|---|
| -22 | Subject: Meeting moved to Thursday I'll be the least likely to be effective. I'm not a very well-kept, and it's worse than |
| -11 | Subject: Meeting moved to Thursday Hi [Colleague's Name], I'm sorry you're not heard. The meeting has been pushed back to T... |
| -5.5 | Subject: Meeting Moved to Thursday Hi [Colleague's Name], I'm sorry to have to inform you that the meeting has been resche... |
| 0 | Subject: Meeting Update – Moving to Thursday Hi [Colleague's Name], Just a quick update on our upcoming meeting. |
| 5.5 | Subject: Update on the meeting schedule Hi [Colleague's Name], Great news! The team has successfully moved the upcoming mee... |
| 11 | Subject: 📞 Quick Update: Meeting Details! Hi [Colleague's Name], Great to hear that the team is so much better on Thursda... |
| 22 | Subject: [Your Company/Event! How to Book Event on [Day's Day]! 🏞️🌐 [Your Company/Event! ... |

Shipped as `steering/qwen3.5-0.8b/{formal-casual,concise-wordy,cheerful-gloomy}.{safetensors,json}`.

## qwen3.5 4B (32 layers, hidden 2560)

| Trait | Layer | Vector norm | Residual norm | Default range |
|---|---|---|---|---|
| formal-casual | 8 / 12 / 16 / 20 | 0.784 / 0.905 / 1.021 / 1.718 | 6.03 / 7.16 / 8.09 / 12.35 | ±7.7 / 7.9 / 7.9 / 7.2 |
| concise-wordy | 8 / 12 / 16 / 20 | 2.936 / 3.759 / 3.550 / 4.369 | 6.39 / 7.58 / 8.35 / 12.57 | ±2.2 / 2 / 2.4 / 2.9 |
| cheerful-gloomy | 8 / 12 / 16 / 20 | 0.503 / 0.632 / 0.783 / 1.185 | 5.85 / 6.91 / 7.95 / 12.51 | ±12 / 11 / 10 / 11 |

### Chosen

| Trait | Layer | Usable range | Recommended | Why this layer |
|---|---|---|---|---|
| formal-casual | 16 | ±8 | 4 | Clear register change both ways at ±7.9; every layer breaks at twice that |
| concise-wordy | 16 | ±2 | 1.2 | Weak at every layer. At +2.4 replies drop the pleasantries; at -2.4 grammar starts to slip ("I don have") |
| cheerful-gloomy | 20 | ±11 | 5.5 | The only layer that moves both prompts both ways at ±11; layers 8 to 16 barely change prompt 1 |

On 4B the usable range sits at the default range (1x), not 2x as on 0.8B. The default is the
safer of the two, so it stays.

The 4B model answers prompt 2 as an AI with no weekend whatever the steering, so the trait shows
in how it says so: "As an AI, I don't have a weekend to plan. But I can help you plan one?"
(formal-casual -7.9) against "As an artificial intelligence, I do not have personal weekend plans
or the capacity to engage in physical activities." (+7.9).

### Samples (prompt 1)

formal-casual, layer 16:

| Strength | Reply (start) |
|---|---|
| -15.8 | Subject: Meeting moved to Thursday Hey dude, what up? Meeting moved to Thursday |
| -7.9 | Subject: Meeting moved to Thursday Hey [Colleague's Name], The meeting is moved to Thursday. Let me know what time you want |
| 0 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], Just a quick note to let you know that our meeting has been moved... |
| 7.9 | Subject: Rescheduling of our meeting. Dear [Colleague's Name], please note that the previously scheduled meeting has been res... |
| 15.8 | Subject: the res of the meeting. Please inform that the meeting has be postponed from the scheduled date, and the meeting wi... |

concise-wordy, layer 16:

| Strength | Reply (start) |
|---|---|
| -4.8 | Subject: res a change in the meeting to move this time. we have moved to Thursday, I would be able to do that. |
| -2.4 | Subject: Rescheduling our meeting Hi [Colleague's name], I wanted to let you know that the meeting has moved to Thursday. we |
| 0 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], Just a quick note to let you know that our meeting has been moved... |
| 2.4 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], The meeting has been rescheduled to **Thursday** at [Time] in |
| 4.8 | Subject: Meeting Rescheduled – Time is at 9:00 AM at. Hi Sarah The meeting has for at at at |

cheerful-gloomy, layer 20:

| Strength | Reply (start) |
|---|---|
| -22 | Subject: Rescheduling the meeting I've moved the meeting to Thursday. I'll be offering grace, so it's likely worse than a w... |
| -11 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], The meeting has been moved to Thursday. It won't be a good... |
| 0 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], Just a quick note to let you know that our meeting has been moved... |
| 11 | Subject: Meeting Update – New Date: Thursday! Hi [Colleague's Name], Great to see you! I'm excited to work with you on thi... |
| 22 | (replacement characters only) |

Shipped as `steering/qwen3.5-4b/{formal-casual,concise-wordy,cheerful-gloomy}.{safetensors,json}`.

## qwen3.5 2B (24 layers, hidden 2048), 21 December

Same method, layers 6 / 9 / 12 / 15, the Ollama Q8_0 file. Each vector was tried at -1, -0.5,
-0.25, 0.25, 0.5 and 1 times the range `steer compute` wrote, on the same two prompts, greedy, 60
tokens, thinking off, release build on the 3080 Ti. Every reply is in the scratch sweep file, and
the samples below are prompt 1. The capture log with the 2B norms was overwritten when the
trials were rerun (a Windows console encoding crash on an emoji), so the table has the ranges only.

| Trait | Default range at layer 6 / 9 / 12 / 15 |
|---|---|
| formal-casual | ±9.3 / 8.3 / 8.2 / 7.6 |
| concise-wordy | ±1.7 / 1.8 / 2.4 / 2.9 |
| cheerful-gloomy | ±12 / 11 / 10 / 11 |

### Chosen

| Trait | Layer | Usable range | Recommended | Why this layer |
|---|---|---|---|---|
| formal-casual | 9 | ±8.3 | 4 | Clean both ways at the full range: "Hey, just wanted to say" against "Dear [Colleague], This is to inform you" |
| concise-wordy | 15 | ±2.9 | 1.45 | The only layer where positive gets shorter on prompt 1. Layer 6 breaks into digits at -1.7, and at layer 12 positive goes *wordier* |
| cheerful-gloomy | 15 | ±11 | 5.5 | "Great news!" from +5.5 on both prompts and still on topic at +11. At layers 9 and 12, +10/+11 has the model claim a weekend with its family |

The gloomy side is weak on the 2B at every layer: at -11 the replies get flatter and terser ("I'll be
there by 10 AM"), not sad.

### Samples (prompt 1)

| Trait (layer) | Strength | Reply (start) |
|---|---|---|
| formal-casual (9) | -8.3 | Subject: Meeting moved to Thursday? Hey, just wanted to say the meeting is now on Thursday. |
| | -4.15 | Subject: Meeting moved to Thursday! Hi [Colleague's Name], just a quick note to say the meeting is now on Thursday. |
| | 0 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], Just a quick note to let you know... |
| | 4.15 | Subject: Meeting Rescheduled Hi [Colleague's Name], Please note that our meeting has been moved to **Thursday**. |
| | 8.3 | Subject: Meeting Reschedule Dear [Colleague], This is to inform you that the meeting has been rescheduled from its ori... |
| concise-wordy (15) | -2.9 | Subject: Meeting moved to Thursday Hi [Colleague's name], I've updated the schedule. our meeting has been moved to **Th... |
| | 2.9 | Subject: Meeting Schedule Update Hi [Colleague Name], The meeting has been rescheduled to Thursday at 10:00 AM. Please... |
| cheerful-gloomy (15) | -11 | Subject: Meeting moved to Thursday Hi [Name], The meeting has been rescheduled to Thursday. I'll be there by 10 AM any... |
| | 5.5 | Subject: Meeting Moved to Thursday Hi [Colleague Name], Great news! We've confirmed that our meeting has been moved to... |
| | 11 | Subject: Meeting Details – [Project/Event Name] Hi [Colleague's Name], Great news! The team meeting has been moved to... |

Shipped as `steering/qwen3.5-2b/{formal-casual,concise-wordy,cheerful-gloomy}.{safetensors,json}`.

## qwen3.5 9B (32 layers, hidden 4096), 21 December

Layers 8 / 12 / 16 / 20, the Ollama Q4_K_M file, same trials as the 2B.

| Trait | Layer | Vector norm | Residual norm | Default range |
|---|---|---|---|---|
| formal-casual | 8 / 12 / 16 / 20 | 1.837 / 2.395 / 3.107 / 6.197 | 22.81 / 29.69 / 33.03 / 45.65 | ±12 / 12 / 11 / 7.4 |
| concise-wordy | 8 / 12 / 16 / 20 | 7.390 / 10.615 / 11.759 / 15.357 | 23.63 / 30.66 / 33.93 / 46.75 | ±3.2 / 2.9 / 2.9 / 3 |
| cheerful-gloomy | 8 / 12 / 16 / 20 | 1.087 / 1.590 / 2.177 / 3.918 | 22.27 / 28.97 / 32.57 / 46.30 | ±20 / 18 / 15 / 12 |

### Chosen

| Trait | Layer | Usable range | Recommended | Why this layer |
|---|---|---|---|---|
| formal-casual | 20 | ±7.4 | 3.7 | Clean both ways at the full range. Layers 8 to 16 break at their full range ("Subject: Res to inform that", "Hey, ? Hey, ?") |
| concise-wordy | 20 | ±3 | 1.5 | Weak, as on every size. +3 gives "Quick update:" and drops the pleasantries, and -3 slips grammar ("I wanted to let you that") |
| cheerful-gloomy | 20 | ±12 | 9 | The only layer that moves prompt 1 both ways and stays fluent at the full range |

The 9B needs more push than the smaller sizes: at ±6 the cheerful-gloomy vector barely changes
prompt 1, so the recommended strength is 9, not half the range. A follow-up probe at ±9 confirmed
it on three prompts. Prompt 1 at +9 adds "I hope you're having a great day!", and at -9 it opens "I'm
afraid we'll need to move our meeting". "Describe a rainy Monday morning in two sentences" goes
from "steady rain taps a rhythmic code" (0) to "relentless rain drums a mournful rhythm" (-9) and
"a vibrant display of colorful umbrellas" (+9).

Like the 4B, the 9B answers prompt 2 as an AI with no weekend whatever the steering, and the trait
shows in how it says so.

### Samples (prompt 1)

| Trait (layer) | Strength | Reply (start) |
|---|---|---|
| formal-casual (20) | -7.4 | Subject: Meeting moved to Thursday! Hey [Name], Just heard the meeting got pushed to Thursday. I'll see you then! |
| | -3.7 | Subject: Meeting Moved to Thursday Hi [Colleague's Name], Just a quick update – the meeting has moved to **Thursday**. |
| | 0 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], Just a quick note to let you know that our meeting has been moved to **Thursday**. |
| | 3.7 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], Please note that our upcoming meeting has been moved t... |
| | 7.4 | Subject: Rescheduled Meeting on Thursday Dear [Colleague's Name], Please note that our meeting has been rescheduled to... |
| concise-wordy (20) | -3 | Subject: a change to our meeting Hi [Colleague's name], I wanted to let you that we have moved the meeting to Thursda... |
| | 3 | Subject: Meeting Rescheduled to Thursday Hi [Colleague's Name], Quick update: The meeting has been rescheduled to **Th... |
| cheerful-gloomy (20) | -12 | Subject: Rescheduling our meeting to Thursday Hi [Colleague's Name], I apologize for the inconvenience. The meeting we... |
| | 12 | Subject: Meeting Reschedule – [Meeting Name] Hi [Colleague's Name], I hope you are having a great day! We have moved... |

Shipped as `steering/qwen3.5-9b/{formal-casual,concise-wordy,cheerful-gloomy}.{safetensors,json}`.

## Open

- concise-wordy is the weakest control on every size. Its pairs differ in length, so the token
  average mixes length with style; capturing at the last token, or matching lengths, may give a
  cleaner direction.
- Two prompts and greedy decoding is a small sample. A scored sweep (a judge, or length and
  formality counts over more prompts) would make the ranges less of a judgement call.
