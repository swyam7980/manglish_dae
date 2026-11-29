"""Digits used as sounds in chat Manglish, written out before the script model sees the text.

People write "gaya3" for Gayathri (3 = "three" ~ "thri"), "3ssur" for Thrissur, "2day" for today and "gr8" for great.
A digit stuck to letters is such a sound; a number standing on its own ("5 manikku", "25 vayassu", "9876543210",
"5:30") is a quantity and stays as it is, and so do units and model names ("10am", "4g", "1st", "100rs", "mp3", "ps5").

    speak_numbers("gaya3 2day 5 manikku varum")  ->  "gayathri today 5 manikku varum"
"""
import re

# whole chat words first: their sound is not the plain digit name
CHAT = {"2day": "today", "2dy": "today", "2moro": "tomorrow", "2morow": "tomorrow", "2morrow": "tomorrow",
        "2mrw": "tomorrow", "2mro": "tomorrow", "2nite": "tonight", "2nyt": "tonight", "2night": "tonight",
        "2gether": "together", "b4": "before", "4ever": "forever", "4get": "forget", "4got": "forgot", "4u": "for you",
        "2u": "to you", "gr8": "great", "l8": "late", "l8r": "later", "w8": "wait", "w8ing": "waiting", "m8": "mate",
        "h8": "hate", "d8": "date", "str8": "straight", "n8": "night", "f9": "fine", "1ce": "once", "any1": "anyone",
        "some1": "someone", "every1": "everyone", "no1": "no one", "sum1": "someone", "ne1": "anyone"}
# a digit inside a word, by itself: 3 is the "thr" of Malayalam names and places (Gayathri, Thrissur, Savithri)
SOUND = {"3": "thri", "2": "to", "4": "for", "8": "ate", "1": "one", "9": "ine"}
UNIT = re.compile(r"^\d+(st|nd|rd|th|am|pm|k|g|kg|km|m|cm|mm|ml|l|rs|mb|gb|tb|kb|x|s|hrs?|mins?|secs?|lakhs?|cr|crores?"
                  r"|p|fps|hz|v|w|d)$|^(rs|inr|no|ph)\.?\d+$")
VOWEL = set("aeiou")
TOKEN = re.compile(r"(\w+)")


def speak_word(w):
    """One word (letters and digits only) with its sound-digits written out; anything else comes back unchanged."""
    low = w.lower()
    if not (re.search(r"\d", w) and re.search(r"[a-z]", low)) or UNIT.match(low):
        return w
    if low in CHAT:
        return CHAT[low]
    letters = re.sub(r"\d", "", low)
    if re.search(r"\d\d", low) or len(letters) <= 2:
        return w  # "abc123", "mp3", "ps5", "h1n1", "ri2": a code, a model name or a note, not a sound
    out = []
    for i, ch in enumerate(low):
        if ch not in SOUND:
            out.append(ch)
            continue
        sound = SOUND[ch]
        if ch == "3" and i > 0 and low[i - 1].isalpha() and low[i - 1] not in VOWEL:
            sound = "ithri"  # "sav3" -> "savithri": the name keeps its vowel before thri
        out.append(sound)
    return "".join(out)


def speak_numbers(text):
    return TOKEN.sub(lambda m: speak_word(m.group(1)), text)
