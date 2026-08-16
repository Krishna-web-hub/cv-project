# ASL Hand-Sign Guide

This documents exactly what `modules/sign_language.py` looks for when
classifying a letter, so signs you make match what the camera expects.
It's the same content shown in-app when you press **`h`** while in Sign
Language mode (`2`).

A few of these are simplified stand-ins for real ASL, not the textbook
signs - most notably **J** and **Z**, which are normally traced motions
in real ASL and here are approximated from a static pose instead.

## Tips for reliable detection

- Hold the sign steady for about half a second. Detection votes over the
  last 5 frames, so a single flickery frame won't change the letter, but
  it also means very fast sign changes won't register cleanly.
- Keep your hand roughly 30-60cm from the camera, palm facing it, with
  your hand clearly separated from the background.
- Good, even lighting on your palm matters more than camera resolution.
- **K vs V vs U vs R** all raise just the index and middle fingers - the
  thumb (extended out = K, folded in = R/U/V) plus how far the two
  fingers spread apart is what tells them apart. If these feel like
  they're swapping on you, check your thumb position first.

## Supported letters

| Letter | How to form it |
|---|---|
| A | Make a fist; rest your thumb against the side of it (not tucked in, not on top). |
| B | Hold four fingers straight up together; fold your thumb flat across your palm. |
| C | Curve your whole hand like you're holding a cup - fingers and thumb both bent, a gap between thumb and fingers. |
| D | Point only your index finger straight up; touch your thumb to your middle finger. |
| E | Curl all four fingers down into a tight fist; tuck your thumb underneath them. |
| F | Pinch your thumb and index fingertip together; keep middle, ring, and pinky straight up. |
| G | Point your thumb and index finger out sideways (like a gun, held horizontally); other fingers folded. |
| H | Point index and middle fingers out sideways together (horizontal); thumb folded in, other fingers down. |
| I | Fold everything except your pinky, which points straight up. |
| J* | Same as I (pinky up) but with your thumb also extended. *Real ASL traces a J in the air — this is a static stand-in.* |
| K | Raise index and middle fingers in a spread V; extend your thumb out to touch the gap between them. |
| L | Point your index finger straight up and thumb straight out to the side, forming a right angle. |
| O | Curl your fingers so every fingertip touches your thumb, forming a circle. |
| R | Raise index and middle fingers and cross them tightly together; thumb folded in. |
| S | Make a fist with your thumb wrapped over the **front** of your fingers (not tucked underneath — that's A). |
| U | Raise index and middle fingers straight up, held together, thumb folded in. |
| V | Raise index and middle fingers in a spread peace sign, thumb folded in. |
| W | Raise index, middle, and ring fingers, spread apart; thumb and pinky folded. |
| X | Curl your index finger's tip down at the top knuckle (a hook shape); other fingers folded. |
| Y | Extend your thumb and pinky out ("hang loose"); fold index, middle, and ring. |

## Not yet supported

**M, N, P, Q, T, Z** aren't implemented in the classifier yet - they need
finer-grained thumb-tucking detection (M/N/T) or motion tracing (Z) that
the current static, landmark-threshold approach doesn't attempt. If you
sign one of these, expect `?` rather than a wrong letter.

## Source of truth

`utils/asl_reference.py` holds this same data as a Python dict
(`ASL_LETTER_GUIDE`) so the in-app help overlay and this document can't
drift apart. If you tune a threshold in `sign_language.py`'s
`_classify_sign`, update the instructions there too.
