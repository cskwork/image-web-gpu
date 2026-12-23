# 0004. Ask the vision model yes/no questions instead of one three-way question

Status: accepted (2026-12-23)

## Context

The app asked LFM2-VL to answer with one word out of "focused", "distracted", or "absent". Once photos could be analysed, the fault was easy to see: the 450M model answered "focused" for an empty chair.

The same model in the same browser describes that photo correctly ("a dimly lit office space with a desk, chair, and plant"), so the runner and the image processor were not at fault. We compared the two ways of asking on 8 AI-generated stills: 2 people facing the camera, 1 turned away, 1 with closed eyes, 1 looking down at a phone, 1 from behind, and 2 empty rooms.

| Model and capture size | One word out of three | Yes/no questions |
|---|---|---|
| 450M, 256 px | 2 of 8 as expected (always "focused") | 7 of 8 |
| 450M, 384 px (default) | 2 of 8 as expected (always "focused") | 8 of 8 |
| 450M, 512 px | 3 of 8 as expected | 7 of 8 |
| 1.6B Q4, 384 px | not run on all 8 | 8 of 8 |

The questions were chosen with these same images, so the numbers show that the old prompt was broken. They do not measure accuracy.

## Decision

`judgeByQuestions` in `src/focus-analyzer.js` asks up to three questions and stops at the first "no":

1. "Is there a person in this image?" No means absent.
2. "Is the person looking straight ahead?" No means distracted.
3. "Are the person's eyes open?" No means distracted. Three times yes means focused.

An answer that starts with neither yes nor no is reported as "판정 불가" (unknown).

The third question alone was enough for the 450M model, but the 1.6B model answers it literally and says yes for a person in profile. "Is the person looking at the camera?" was not used, because the 450M model said no for one of the two people who were facing the camera.

## Consequences

- The vision encoder runs once per image. Its output is reused for the later questions.
- Each answer is limited to 8 tokens, because only the first word is read.
- The interface shows each answer, so a wrong verdict can be traced to the question that caused it.
- The keyword scoring for free-text answers was removed.
