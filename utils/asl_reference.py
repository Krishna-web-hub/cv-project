"""Reference data describing exactly what modules/sign_language.py detects.

This intentionally documents the detector's actual rules rather than
textbook ASL, since a few letters here are simplified approximations
(most notably J and Z, which are normally traced motions and are detected
here from a static hand pose instead). Keeping this file as the single
source of truth means the in-app help overlay (main.py) and ASL_GUIDE.md
never drift out of sync with the classifier in sign_language.py.
"""

# Letters the classifier can currently recognize, with plain-language
# instructions for how to form each one so the camera reads it correctly.
ASL_LETTER_GUIDE = {
    "A": "Make a fist; rest your thumb against the side of it (not tucked in, not on top).",
    "B": "Hold four fingers straight up together; fold your thumb flat across your palm.",
    "C": "Curve your whole hand like you're holding a cup - fingers and thumb both bent, a gap between thumb and fingers.",
    "D": "Point only your index finger straight up; touch your thumb to your middle finger.",
    "E": "Curl all four fingers down into a tight fist; tuck your thumb underneath them.",
    "F": "Pinch your thumb and index fingertip together; keep middle, ring, and pinky straight up.",
    "G": "Point your thumb and index finger out sideways (like a gun, held horizontally); other fingers folded.",
    "H": "Point index and middle fingers out sideways together (horizontal); thumb folded in, other fingers down.",
    "I": "Fold everything except your pinky, which points straight up.",
    "J": "Same as I (pinky up) but with your thumb also extended. (Real ASL traces a J in the air - this is a static stand-in.)",
    "K": "Raise index and middle fingers in a spread V; extend your thumb out to touch the gap between them.",
    "L": "Point your index finger straight up and thumb straight out to the side, forming a right angle.",
    "O": "Curl your fingers so every fingertip touches your thumb, forming a circle.",
    "R": "Raise index and middle fingers and cross them tightly together; thumb folded in.",
    "S": "Make a fist with your thumb wrapped over the front of your fingers (not tucked underneath, that's A).",
    "U": "Raise index and middle fingers straight up, held together, thumb folded in.",
    "V": "Raise index and middle fingers in a spread peace sign, thumb folded in.",
    "W": "Raise index, middle, and ring fingers, spread apart; thumb and pinky folded.",
    "X": "Curl your index finger's tip down at the top knuckle (a hook shape); other fingers folded.",
    "Y": "Extend your thumb and pinky out ('hang loose'); fold index, middle, and ring.",
}

# Compact versions of the same instructions, sized to fit the narrow
# columns of the in-app grid overlay (main.py's help screen). The full
# sentences above are for ASL_GUIDE.md and are too long to lay out in a
# multi-column on-screen grid without overlapping neighboring text.
ASL_SHORT_GUIDE = {
    "A": "Fist, thumb on the side",
    "B": "4 fingers up, thumb folded in",
    "C": "Curved C-shape hand",
    "D": "Index up, thumb touches middle",
    "E": "Curled fist, thumb tucked under",
    "F": "Thumb+index pinch, 3 up",
    "G": "Thumb+index out sideways",
    "H": "Index+middle out sideways",
    "I": "Pinky up only",
    "J": "Pinky+thumb up (static approx.)",
    "K": "Index+mid spread V, thumb out",
    "L": "Index up, thumb out (L-shape)",
    "O": "Fingertips curled to thumb",
    "R": "Index+middle crossed",
    "S": "Fist, thumb over the front",
    "U": "Index+middle up, together",
    "V": "Index+middle spread (peace)",
    "W": "Index+mid+ring spread",
    "X": "Index hooked at the tip",
    "Y": "Thumb+pinky out",
}

# Letters not yet implemented in modules/sign_language.py - shown in the
# guide so users don't assume detection is broken when these don't register.
ASL_UNSUPPORTED_LETTERS = ["M", "N", "P", "Q", "T", "Z"]

ASL_TIPS = [
    "Hold the sign steady for half a second - detection votes over recent frames to avoid flicker.",
    "Keep your hand 30-60cm from the camera, palm facing it, fingers well separated from the background.",
    "Good lighting on your palm matters more than camera resolution.",
    "K vs V vs U vs R all raise index+middle - the thumb (extended = K, folded = R/U/V) and finger spread are what tell them apart.",
]
